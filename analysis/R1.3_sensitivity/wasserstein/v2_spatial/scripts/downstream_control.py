#!/usr/bin/env python
"""Downstream acceptance control for the v2 spatial-W neighbourhood.

Runs the identical lixue mechanical-pressure and geneXprotein local-Spearman
pipelines for a chosen neighbourhood mode, and scores them against the
production stores:

  spatial_w : k=9 smallest exact 2-D W1 among the 25 nearest Euclidean spots
  bures     : k=9 smallest closed-form Gaussian/Bures W2 among the same 25
  random    : self + 8 uniformly drawn from the same 25 candidates (seed)
  euclid    : reference Euclidean k=9 (validation; should reproduce production)

No stores are written.  Output is a JSON of matrix correlations, pair-label
agreement, majority agreement and lixue score differences.
"""
import argparse
import glob
import json
import os
import sys
import time

import anndata as ad
import numpy as np
import pandas as pd
from scipy.spatial import KDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v2_common as vc
import wa_common as wc
import random_control as rc
import run_lixue_wa as rl

SLICES = "/path/to/histoviriomics/slices"
R_THRESHOLD = 0.1
K = 9
CORE_MECH = ["Vimentin", "aSMA", "CollagenIV"]


def dense(X):
    return np.asarray(X.toarray() if hasattr(X, "toarray") else X)


def build_cache_neighbours(cache, mode, seed=0):
    """Neighbours in cache-index space (valid spots only)."""
    ci = cache["cand_idx"]
    if mode == "spatial_w":
        return vc.select_neighbours(ci, cache["d_w1"][cache["pair_of"]], k=K)
    if mode == "bures":
        return vc.select_neighbours(ci, cache["d_bures"][cache["pair_of"]], k=K)
    if mode == "random":
        rng = np.random.default_rng(seed)
        n, m = ci.shape
        out = []
        for i in range(n):
            take = min(K - 1, m)
            pick = rng.choice(m, size=take, replace=False) if take else np.array([], int)
            idx = np.concatenate([[i], ci[i, pick]]).astype(np.int64)
            dd = np.concatenate([[0.0], cache["d_w1"][cache["pair_of"][i, pick]]]).astype(np.float64)
            out.append((idx, dd))
        return out
    if mode == "euclid":
        return wc.euclid_knn(cache["coords_valid"], k=K)
    raise ValueError(mode)


def lixue_scores(sample, cache, nbr_cache, mode, sigma_w):
    """Compute lixue Average/Gauss scores for the cached valid-spot set."""
    p = os.path.join(SLICES, sample)
    gene = ad.read_zarr(os.path.join(p, "gene_daixiepathway", "output_adata.zarr"))
    names = gene.obs_names.tolist()
    names_v = [str(x) for x in cache["names_valid"]]
    pos = {n: i for i, n in enumerate(names)}

    df_cell = wc.read_cell_measures(glob.glob(os.path.join(p, "cell", "*_measurements.txt"))[0])
    df_cell = wc.assign_cells_to_spots(df_cell, gene.obsm["spatial"], names)
    df_spot = df_cell.groupby("spot").agg(
        cell_count=("cell_area", "count"),
        area_mean=("cell_area", "mean"),
        perim_mean=("cell_perim", "mean"),
        ecc_mean=("cell_ecc", "mean"),
    ).loc[names_v]

    gene_var_lower = [g.lower().strip() for g in gene.var_names.tolist()]
    target = {}
    for g in ("piezo1", "yap1", "wwtr1"):
        target[g] = gene.var_names[gene_var_lower.index(g)] if g in gene_var_lower else None
    gi = np.array([pos[n] for n in names_v], dtype=np.int64)
    gene_sub = gene[names_v]

    df_prot = pd.read_csv(os.path.join(p, "MIF", "MIF_expression_dynamic_radius.csv"), index_col=0).T
    df_prot.columns = [rc.clean_protein(c) for c in df_prot.columns]
    df_prot = df_prot.loc[names_v]

    df_score = pd.DataFrame(index=names_v)
    df_score["cell_density"] = df_spot["cell_count"] / df_spot["area_mean"]
    df_score["compactness"] = df_spot["area_mean"] / (df_spot["perim_mean"] ** 2)
    df_score["eccentricity"] = df_spot["ecc_mean"]
    for g_key, g_name in target.items():
        df_score[g_key.capitalize()] = (gene_sub[:, g_name].X.ravel() if g_name else 0)
    for pc in CORE_MECH:
        df_score[pc] = df_prot[pc].to_numpy() if pc in df_prot.columns else 0.0
    df_score = df_score.fillna(0)
    all_features = ["cell_density", "eccentricity", "compactness",
                    "Piezo1", "Yap1", "Wwtr1"] + [c for c in CORE_MECH if c in df_prot.columns]

    for col in all_features:
        vals = df_score[col].to_numpy(np.float64)
        df_score[f"spatial_{col}"] = wc.neighbor_mean(vals, nbr_cache)
    if mode == "euclid":
        spatial_u16 = np.asarray(gene.obsm["spatial"], dtype=np.uint16)[gi]
        for col in all_features:
            df_score[f"gauss_spatial_{col}"] = rl.gaussian_spatial_smooth_uint16(
                spatial_u16, df_score[col].values, sigma=40, max_distance=224)
    else:
        sigma_w = float(sigma_w) if sigma_w > 0 else 1.0
        for col in all_features:
            vals = df_score[col].to_numpy(np.float64)
            df_score[f"gauss_spatial_{col}"] = wc.wasserstein_weighted_mean(vals, nbr_cache, sigma_w)

    def norm(s):
        return rl.normalize(np.asarray(s, dtype=np.float64))

    parts = [norm(df_score["spatial_cell_density"]),
             norm(df_score["spatial_eccentricity"]),
             1 - norm(df_score["spatial_compactness"]),
             norm(df_score["spatial_Piezo1"]),
             norm(df_score["spatial_Yap1"]),
             norm(df_score["spatial_Wwtr1"])]
    gparts = [norm(df_score["gauss_spatial_cell_density"]),
              norm(df_score["gauss_spatial_eccentricity"]),
              1 - norm(df_score["gauss_spatial_compactness"]),
              norm(df_score["gauss_spatial_Piezo1"]),
              norm(df_score["gauss_spatial_Yap1"]),
              norm(df_score["gauss_spatial_Wwtr1"])]
    for pc in CORE_MECH:
        if pc in df_prot.columns:
            parts.append(norm(df_score[f"spatial_{pc}"]))
            gparts.append(norm(df_score[f"gauss_spatial_{pc}"]))
        else:
            parts.append(0)
            gparts.append(0)
    avg = np.sum(parts, axis=0) / 9.0
    gau = np.sum(gparts, axis=0) / 9.0
    return names_v, avg, gau


def lixue_metrics(sample, cache, mode, seed=0):
    nbr = build_cache_neighbours(cache, mode, seed)
    if mode == "bures":
        sigma_w = float(np.median(cache["d_bures"]))
    else:
        sigma_w = float(np.median(cache["d_w1"]))
    names_v, avg, gau = lixue_scores(sample, cache, nbr, mode, sigma_w)
    orig = ad.read_zarr(os.path.join(SLICES, sample, "lixue", "lixue.zarr"))
    Xo = dense(orig.X).astype(np.float64)
    opos = {str(n): i for i, n in enumerate(orig.obs_names)}
    oi = np.array([opos[n] for n in names_v], dtype=np.int64)
    out = {"sample": sample, "mode": mode, "seed": seed, "n": len(names_v),
           "obs_order_matches_production_subset": bool(set(names_v) <= set(opos))}
    for j, nm in enumerate(["Average_pressure", "Gauss_pressure"]):
        new = avg if j == 0 else gau
        old = Xo[oi, j]
        d = np.abs(old - new)
        out[nm] = {
            "pearson": float(np.corrcoef(old, new)[0, 1]),
            "spearman": float(pd.Series(old).corr(pd.Series(new), method="spearman")),
            "median_abs_diff": float(np.median(d)),
            "p95_abs_diff": float(np.percentile(d, 95)),
            "max_abs_diff": float(d.max()),
            "orig_range": [float(old.min()), float(old.max())],
            "new_range": [float(new.min()), float(new.max())],
        }
    return out


def gxp_metrics(sample, cache, mode, seed=0):
    p = os.path.join(SLICES, sample)
    gene = ad.read_zarr(os.path.join(p, "gene_daixiepathway", "output_adata.zarr"))
    X_gene = dense(gene.X)
    df_gene = pd.DataFrame(X_gene, index=gene.obs_names, columns=gene.var_names)
    protein = pd.read_csv(os.path.join(p, "MIF", "MIF_expression_dynamic_radius.csv"), index_col=0).T
    protein.columns = [rc.clean_protein(c) for c in protein.columns]
    common = protein.index.intersection(df_gene.index)
    df_gene = df_gene.loc[common]
    df_protein = protein.loc[common]
    coords = pd.DataFrame(np.asarray(gene.obsm["spatial"], dtype=np.float64),
                          index=gene.obs_names, columns=["x", "y"]).loc[common]
    n = len(common)
    # The 53 protein-gene pairs are taken from the production store's var_names,
    # which are exactly "protein*gene" in the pilot's pair order (schema-verified).
    orig = ad.read_zarr(os.path.join(p, "geneXprotein", "gene_protein_correlations.zarr"))
    pairs = [tuple(str(v).split("*", 1)) for v in orig.var_names]
    prot_cols = [x for x, _ in pairs]
    gene_cols = [y for _, y in pairs]
    ok = np.array([(x in df_protein.columns) and (y in df_gene.columns) for x, y in pairs])
    P = np.full((n, len(pairs)), np.nan, dtype=np.float64)
    G = np.full((n, len(pairs)), np.nan, dtype=np.float64)
    for j, (pc, gc) in enumerate(pairs):
        if pc in df_protein.columns:
            P[:, j] = df_protein[pc].to_numpy(dtype=np.float64)
        if gc in df_gene.columns:
            G[:, j] = df_gene[gc].to_numpy(dtype=np.float64)

    # neighbours in geneXprotein common-row space
    names_v = [str(x) for x in cache["names_valid"]]
    valid_name = set(names_v)
    valid = np.array([str(s) in valid_name for s in common], dtype=bool)
    name_to_row = {str(s): i for i, s in enumerate(common)}
    cache_to_row = np.array([name_to_row[nm] for nm in names_v], dtype=np.int64)

    if mode == "euclid":
        tree = KDTree(coords.values)
        dist, idx = tree.query(coords.values, k=min(K, n))
        neighbours = [(idx[i].astype(np.int64), dist[i].astype(np.float64)) for i in range(n)]
    else:
        nbr_cache = build_cache_neighbours(cache, mode, seed)
        neighbours = [None] * n
        for ci, nm in enumerate(names_v):
            r = name_to_row[nm]
            idx, dd = nbr_cache[ci]
            neighbours[r] = (cache_to_row[idx], dd)
        fallback = wc.fallback_neighbors_euclid(coords.values, valid, k=K)
        for i in np.where(~valid)[0]:
            neighbours[i] = fallback[i]

    corr = np.zeros((n, len(pairs)), dtype=np.float64)
    ok_idx = np.where(ok)[0]
    for i in range(n):
        nb = np.asarray(neighbours[i][0], dtype=np.int64)
        if len(nb) < 3:
            continue
        corr[i, ok_idx] = rc.spearman_columns(G[np.ix_(nb, ok_idx)], P[np.ix_(nb, ok_idx)])
    corr = np.nan_to_num(corr, nan=0.0)

    labels = np.full((n, len(pairs)), "Null correlation", dtype=object)
    for i in range(n):
        nb = np.asarray(neighbours[i][0], dtype=np.int64)
        c = corr[i, ok_idx]
        gc, pc = G[i, ok_idx], P[i, ok_idx]
        gm = np.median(G[np.ix_(nb, ok_idx)], axis=0)
        pm = np.median(P[np.ix_(nb, ok_idx)], axis=0)
        lab = np.full(len(ok_idx), "Null correlation", dtype=object)
        sig = np.abs(c) > R_THRESHOLD
        pos, neg = sig & (c > 0), sig & (c < 0)
        lab[pos] = "Positive correlation"
        m1 = neg & (gc > gm) & (pc < pm)
        m2 = neg & (gc < gm) & (pc > pm)
        lab[m1] = "mRNA+ protein-"
        lab[m2] = "mRNA- protein+"
        lab[neg & ~m1 & ~m2] = "Negative correlation (other)"
        labels[i, ok_idx] = lab

    assert orig.obs_names.equals(pd.Index(common)), "obs order mismatch"
    Xo = dense(orig.X).astype(np.float64)
    cols = [c for c in orig.obs.columns if "_star_" in c]
    pair_agree = np.array([np.mean(orig.obs[c].values == labels[:, j]) for j, c in enumerate(cols)])
    maj = pd.DataFrame(labels, index=common).apply(lambda row: row.value_counts().idxmax(), axis=1)
    out = {
        "sample": sample, "mode": mode, "seed": seed, "n": n,
        "matrix_pearson_vs_orig": float(np.corrcoef(Xo.ravel(), corr.ravel())[0, 1]),
        "pair_label_agreement_mean": float(pair_agree.mean()),
        "pair_label_agreement_min": float(pair_agree.min()),
        "majority_agreement": float(np.mean(orig.obs["majority_class"].values == maj.values)),
        "class_fractions": {k: float(v) for k, v in maj.value_counts(normalize=True).items()},
        "n_fallback_zero_cell": int((~valid).sum()),
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sample")
    ap.add_argument("cache_npz")
    ap.add_argument("mode", choices=["spatial_w", "bures", "random", "euclid"])
    ap.add_argument("out_json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-lixue", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    z = np.load(args.cache_npz, allow_pickle=True)
    cache = {k: z[k] for k in z.files}
    result = {"sample": args.sample, "mode": args.mode, "seed": args.seed}
    result["gxp"] = gxp_metrics(args.sample, cache, args.mode, args.seed)
    if not args.skip_lixue:
        result["lixue"] = lixue_metrics(args.sample, cache, args.mode, args.seed)
    result["seconds"] = time.perf_counter() - t0
    print(json.dumps(result, indent=1))
    with open(args.out_json, "w") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
