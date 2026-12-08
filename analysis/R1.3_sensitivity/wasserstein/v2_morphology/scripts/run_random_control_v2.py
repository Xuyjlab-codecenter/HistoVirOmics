#!/usr/bin/env python
"""Random-neighbour control for the corrected morphology-Wasserstein metric (v2).

For one sample, pooling width and scaler, this evaluates the unchanged
geneXprotein downstream pipeline (53 protein-gene pairs, local Spearman over
k=9, five classes at |r|>0.1 on full float64 r, majority vote) under three
neighbourhoods:

  * euclid  -- Euclidean 9 nearest; must reproduce the production store exactly
               (sanity check of the reimplementation);
  * W       -- self + 8 spots chosen by the pooled standardised W distance from
               the 25 nearest Euclidean candidates;
  * random  -- self + 8 spots drawn uniformly from the same 24 non-self
               candidates, averaged over seeds.

The control asks whether W material beats a random draw from the same candidate
set on matrix Pearson vs the production store, per-pair five-class label
agreement, and majority-class agreement.

Usage:
  run_random_control_v2.py SAMPLE --pool-k 9 --scaler robust [--seeds 0,1,2,3,4]
"""
import argparse
import json
import os
import sys

import anndata as ad
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import morph_v2_common as mc
from run_geneXprotein_wa import R_THRESHOLD, clean_protein, spearman_columns

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLICES = "/path/to/histoviriomics/slices"
MAP_FILE = "/path/to/data/chenzhe/gene_protein.xls"


def load_expression(sample):
    p = os.path.join(SLICES, sample)
    adata_gene = ad.read_zarr(os.path.join(p, "gene_daixiepathway", "output_adata.zarr"))
    X_gene = adata_gene.X.toarray() if hasattr(adata_gene.X, "toarray") else adata_gene.X
    df_gene = pd.DataFrame(X_gene, index=adata_gene.obs_names, columns=adata_gene.var_names)
    df_protein_raw = pd.read_csv(os.path.join(p, "MIF", "MIF_expression_dynamic_radius.csv"),
                                 index_col=0).T
    df_protein_raw.columns = [clean_protein(c) for c in df_protein_raw.columns]
    orig = ad.read_zarr(os.path.join(p, "geneXprotein", "gene_protein_correlations.zarr"))
    # The 53 pairs, in production var order, are encoded in the store's var_names.
    # (Avoids an xlrd dependency on the source .xls map; the pilot verified the
    # map-derived order equals this var order.)
    feature_pairs = [tuple(str(v).split("*", 1)) for v in orig.var_names]
    common = df_protein_raw.index.intersection(df_gene.index)
    df_protein = df_protein_raw.loc[common]
    df_gene = df_gene.loc[common]
    protein_cols = [x for x, _ in feature_pairs]
    gene_cols = [y for _, y in feature_pairs]
    prot_ok = np.array([p in df_protein.columns for p in protein_cols])
    gene_ok = np.array([g in df_gene.columns for g in gene_cols])
    both = prot_ok & gene_ok
    P = np.full((len(common), len(feature_pairs)), np.nan, dtype=np.float64)
    G = np.full((len(common), len(feature_pairs)), np.nan, dtype=np.float64)
    P[:, prot_ok] = df_protein[list(np.array(protein_cols)[prot_ok])].to_numpy(dtype=np.float64)
    G[:, gene_ok] = df_gene[list(np.array(gene_cols)[gene_ok])].to_numpy(dtype=np.float64)
    if not orig.obs_names.equals(pd.Index(common)):
        # align by name (documented constraint: never by row number)
        orig = orig[common]
    return {
        "common": common, "P": P, "G": G, "both": both,
        "pairs": feature_pairs, "orig": orig,
        "label_cols": [c for c in orig.obs.columns if "_star_" in c],
    }


def evaluate_neighbours(neighbours, expr, n_spots, threshold_mode="float64"):
    """Unchanged downstream logic; returns corr64, labels, majority, class fractions.

    threshold_mode="float64" classifies on the full-precision Spearman r (the
    README constraint and the v2 requirement); "float32" reproduces the
    production store's thresholding and is used only for the euclid sanity check.
    """
    P, G, both = expr["P"], expr["G"], expr["both"]
    n_features = P.shape[1]
    ok_idx = np.where(both)[0]
    corr64 = np.zeros((n_spots, n_features), dtype=np.float64)
    labels = np.full((n_spots, n_features), "Null correlation", dtype=object)
    for i in range(n_spots):
        nb = np.asarray(neighbours[i][0], dtype=np.int64)
        if len(nb) < 3 or len(ok_idx) == 0:
            continue
        vals = spearman_columns(G[np.ix_(nb, ok_idx)], P[np.ix_(nb, ok_idx)])
        corr64[i, ok_idx] = vals
    corr64 = np.nan_to_num(corr64, nan=0.0)   # exactly as the production runner
    thr = corr64.astype(np.float32).astype(np.float64) if threshold_mode == "float32" else corr64
    for i in range(n_spots):
        nb = np.asarray(neighbours[i][0], dtype=np.int64)
        if len(nb) < 3 or len(ok_idx) == 0:
            continue
        c = thr[i, ok_idx]
        gene_cur = G[i, ok_idx]
        prot_cur = P[i, ok_idx]
        gene_med = np.median(G[np.ix_(nb, ok_idx)], axis=0)
        prot_med = np.median(P[np.ix_(nb, ok_idx)], axis=0)
        lab = np.full(len(ok_idx), "Null correlation", dtype=object)
        sig = np.abs(c) > R_THRESHOLD          # full float64 threshold, as required
        pos = sig & (c > 0)
        neg = sig & (c < 0)
        lab[pos] = "Positive correlation"
        m1 = neg & (gene_cur > gene_med) & (prot_cur < prot_med)
        m2 = neg & (gene_cur < gene_med) & (prot_cur > prot_med)
        lab[m1] = "mRNA+ protein-"
        lab[m2] = "mRNA- protein+"
        lab[neg & ~m1 & ~m2] = "Negative correlation (other)"
        labels[i, ok_idx] = lab
    class_df = pd.DataFrame(labels, columns=[f"{p}*{g}" for p, g in expr["pairs"]])
    majority = class_df.apply(lambda row: row.value_counts().idxmax() if not row.value_counts().empty
                              else "Null correlation", axis=1).values
    return corr64, labels, majority


def compare_to_original(corr64, labels, majority, expr):
    orig = expr["orig"]
    Xo = np.asarray(orig.X).astype(np.float64)
    cols = expr["label_cols"]
    # Production obs column order is not the var order; match labels by name.
    label_names = [f"{p}*{g}" for p, g in expr["pairs"]]
    name_to_idx = {name: j for j, name in enumerate(label_names)}
    pair_agree = np.array([
        np.mean(orig.obs[c].values == labels[:, name_to_idx[c.replace("_star_", "*", 1)]])
        for c in cols])
    maj_agree = float(np.mean(orig.obs["majority_class"].values == majority))
    return {
        "matrix_pearson_vs_orig": float(np.corrcoef(Xo.ravel(), corr64.astype(np.float32).astype(np.float64).ravel())[0, 1]),
        "pair_label_agreement_mean": float(pair_agree.mean()),
        "pair_label_agreement_min": float(pair_agree.min()),
        "majority_agreement": maj_agree,
        "class_fractions": {k: float(v) for k, v in
                            pd.Series(majority).value_counts(normalize=True).items()},
    }, pair_agree


def random_neighbours(cand_idx, seed, k=mc.SEL_K):
    rng = np.random.default_rng(seed)
    n = cand_idx.shape[0]
    out = []
    for i in range(n):
        c = cand_idx[i, 1:]
        take = min(k - 1, len(c))
        pick = rng.choice(len(c), size=take, replace=False) if take else np.array([], dtype=np.int64)
        idx = np.concatenate([[i], c[pick]]).astype(np.int64)
        out.append((idx, np.zeros(len(idx), dtype=np.float64)))
    return out


def distance_matched_neighbours(cand_idx, w_neigh, seed, band=2):
    """Random neighbours matched to the W selection's Euclidean-distance ranks.

    For every W-selected neighbour at Euclidean rank r among the 24 non-self
    candidates (1 = nearest), draw a candidate uniformly from ranks
    max(1,r-band)..min(24,r+band), excluding already chosen spots.  This keeps
    the distance profile of the W neighbourhood while randomising which spot is
    chosen within each local distance band.  If W still beats this control, its
    choice among near-equidistant spots carries information beyond distance.
    """
    rng = np.random.default_rng(seed)
    n = cand_idx.shape[0]
    kk = cand_idx.shape[1]
    out = []
    rank_shift = []
    forced = 0
    for i in range(n):
        sel = [int(j) for j in w_neigh[i][0] if int(j) != i]
        # Euclidean rank (1-based among non-self candidates)
        sel_ranks = []
        for j in sel:
            pos = int(np.where(cand_idx[i, 1:] == j)[0][0]) + 1
            sel_ranks.append(pos)
        chosen = []
        for r in sel_ranks:
            b = band
            while True:
                lo = max(1, r - b)
                hi = min(kk - 1, r + b)
                pool = [int(cand_idx[i, rr]) for rr in range(lo, hi + 1)
                        if int(cand_idx[i, rr]) not in chosen]
                if pool or b >= kk:
                    break
                b += 1
            if not pool:
                # no other candidate at all (tiny sample): reuse the W choice
                pick = int(cand_idx[i, r])
                forced += 1
                shift = 0
            else:
                pick = int(rng.choice(pool))
                shift = int(np.where(cand_idx[i, 1:] == pick)[0][0]) + 1 - r
            chosen.append(pick)
            rank_shift.append(shift)
        idx = np.concatenate([[i], np.array(chosen, dtype=np.int64)]).astype(np.int64)
        out.append((idx, np.zeros(len(idx), dtype=np.float64)))
    return out, {
        "band": int(band),
        "mean_abs_rank_shift": float(np.mean(np.abs(rank_shift))) if rank_shift else None,
        "max_abs_rank_shift": int(np.max(np.abs(rank_shift))) if rank_shift else None,
        "n_forced_same_choice": int(forced),
    }


def run(sample, pool_k, scaler, seeds):
    data = mc.load_sample(sample, scaler_mode=scaler)
    n = len(data["coords"])
    print("[%s k=%d %s] building pooled distributions" % (sample, pool_k, scaler), flush=True)
    pooled, pool_info = mc.build_pooled_windows(data["spot_cells_std"], data["coords"],
                                                pool_k=pool_k, min_cells=mc.MIN_POOL_CELLS)
    cand_idx, cand_dist, _ = mc.euclidean_candidates(data["coords"], k=mc.CAND_K)
    pi, pj = mc.unique_candidate_pairs(cand_idx)
    w, _ = mc.wasserstein_pair_features(pooled, pi, pj)
    cand_w = mc.candidate_weight_matrix(n, cand_idx, pi, pj, w)
    w_neigh = mc.select_w_neighbours(cand_idx, cand_dist, cand_w, k=mc.SEL_K)
    # Euclidean k=9 is queried separately (identical to the production/pilot
    # call; slicing a k=25 result can resolve distance ties differently).
    from scipy.spatial import KDTree
    k9 = min(mc.SEL_K, n)
    d9, i9 = KDTree(data["coords"]).query(data["coords"], k=k9)
    i9 = np.atleast_2d(i9)
    d9 = np.atleast_2d(d9)
    if i9.shape[0] != n:
        i9 = i9.reshape(n, -1)
        d9 = d9.reshape(n, -1)
    euc_neigh = [(i9[i].astype(np.int64), d9[i].astype(np.float64)) for i in range(n)]

    expr = load_expression(sample)
    if len(expr["common"]) != n:
        raise RuntimeError("spot set mismatch: metric n=%d, expression n=%d" %
                           (n, len(expr["common"])))
    print("evaluating euclid / W / random", flush=True)
    c_ef32, l_ef32, m_ef32 = evaluate_neighbours(euc_neigh, expr, n, threshold_mode="float32")
    euclid_sanity_float32, _ = compare_to_original(c_ef32, l_ef32, m_ef32, expr)
    c_e64, l_e64, m_e64 = evaluate_neighbours(euc_neigh, expr, n, threshold_mode="float64")
    euclid_float64, _ = compare_to_original(c_e64, l_e64, m_e64, expr)
    c_w, l_w, m_w = evaluate_neighbours(w_neigh, expr, n, threshold_mode="float64")
    w_metrics, w_pair_agree = compare_to_original(c_w, l_w, m_w, expr)

    random_runs = []
    for seed in seeds:
        r_neigh = random_neighbours(cand_idx, seed)
        c_r, l_r, m_r = evaluate_neighbours(r_neigh, expr, n, threshold_mode="float64")
        rm, r_pair = compare_to_original(c_r, l_r, m_r, expr)
        rm["seed"] = int(seed)
        rm["pair_label_agreement_by_pair"] = r_pair.tolist()
        random_runs.append(rm)
        print("  random seed %d: pearson %.4f pair %.4f maj %.4f" %
              (seed, rm["matrix_pearson_vs_orig"], rm["pair_label_agreement_mean"], rm["majority_agreement"]),
              flush=True)

    # distance-rank-matched control (preserves W's Euclidean distance profile)
    dm_runs = []
    dm_info = []
    for seed in seeds:
        dm_neigh, info = distance_matched_neighbours(cand_idx, w_neigh, seed)
        c_dm, l_dm, m_dm = evaluate_neighbours(dm_neigh, expr, n, threshold_mode="float64")
        dm, dm_pair = compare_to_original(c_dm, l_dm, m_dm, expr)
        dm["seed"] = int(seed)
        dm["pair_label_agreement_by_pair"] = dm_pair.tolist()
        dm_runs.append(dm)
        dm_info.append(info)
        print("  dist-matched seed %d: pearson %.4f pair %.4f maj %.4f" %
              (seed, dm["matrix_pearson_vs_orig"], dm["pair_label_agreement_mean"], dm["majority_agreement"]),
              flush=True)

    def agg(key):
        vals = np.array([r[key] for r in random_runs], dtype=np.float64)
        return float(vals.mean()), float(vals.std(ddof=1)) if len(vals) > 1 else 0.0

    random_summary = {k: {"mean": agg(k)[0], "sd": agg(k)[1]}
                      for k in ["matrix_pearson_vs_orig", "pair_label_agreement_mean", "majority_agreement"]}
    dm_summary = {k: {"mean": float(np.mean([r[k] for r in dm_runs])),
                      "sd": float(np.std([r[k] for r in dm_runs], ddof=1)) if len(dm_runs) > 1 else 0.0}
                  for k in ["matrix_pearson_vs_orig", "pair_label_agreement_mean", "majority_agreement"]}
    delta = {k: float(w_metrics[k] - random_summary[k]["mean"])
             for k in ["matrix_pearson_vs_orig", "pair_label_agreement_mean", "majority_agreement"]}
    delta_dm = {k: float(w_metrics[k] - dm_summary[k]["mean"])
                for k in ["matrix_pearson_vs_orig", "pair_label_agreement_mean", "majority_agreement"]}
    # Pre-registered materiality thresholds (set before looking at the numbers):
    #   +0.02 absolute matrix Pearson, +1 percentage point pair-label agreement,
    #   +0.02 absolute majority agreement, and W above random mean + 2 random SDs.
    material = {
        "matrix_pearson": bool(delta["matrix_pearson_vs_orig"] >= 0.02 and
                               w_metrics["matrix_pearson_vs_orig"] >=
                               random_summary["matrix_pearson_vs_orig"]["mean"] +
                               2 * random_summary["matrix_pearson_vs_orig"]["sd"]),
        "pair_label_agreement": bool(delta["pair_label_agreement_mean"] >= 0.01 and
                                     w_metrics["pair_label_agreement_mean"] >=
                                     random_summary["pair_label_agreement_mean"]["mean"] +
                                     2 * random_summary["pair_label_agreement_mean"]["sd"]),
        "majority_agreement": bool(delta["majority_agreement"] >= 0.02 and
                                   w_metrics["majority_agreement"] >=
                                   random_summary["majority_agreement"]["mean"] +
                                   2 * random_summary["majority_agreement"]["sd"]),
    }
    out = {
        "sample": sample, "pool_k": int(pool_k),
        "window": "3x3" if pool_k == 9 else ("5x5" if pool_k == 25 else "k%d" % pool_k),
        "scaler": scaler, "seeds": [int(s) for s in seeds],
        "n_spots": int(n), "n_pairs": len(expr["pairs"]),
        "pool": pool_info,
        "euclid_sanity_float32": euclid_sanity_float32,
        "euclid_float64": euclid_float64,
        "wasserstein": w_metrics,
        "random": random_runs,
        "random_summary": random_summary,
        "delta_w_minus_random": delta,
        "material_beats_random": material,
        "distance_matched": dm_runs,
        "distance_matched_summary": dm_summary,
        "distance_matched_info": dm_info,
        "delta_w_minus_distance_matched": delta_dm,
        "wasserstein_pair_agreement_min": float(w_pair_agree.min()),
    }
    print(json.dumps({k: out[k] for k in
                      ["euclid_sanity_float32", "euclid_float64", "wasserstein", "random_summary",
                       "distance_matched_summary", "delta_w_minus_random",
                       "delta_w_minus_distance_matched", "material_beats_random"]}, indent=1), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sample")
    ap.add_argument("--pool-k", type=int, default=9)
    ap.add_argument("--scaler", choices=["robust", "zscore"], default="robust")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(",")]
    out = run(args.sample, args.pool_k, args.scaler, seeds)
    if args.out is None:
        tag = args.sample[:8] if args.sample != "TENX174" else "TENX174"
        path = os.path.join(ROOT, "work", "random_control_%s_k%d_%s.json" %
                            (tag, args.pool_k, args.scaler))
    else:
        path = args.out
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print("WROTE", path)


if __name__ == "__main__":
    main()
