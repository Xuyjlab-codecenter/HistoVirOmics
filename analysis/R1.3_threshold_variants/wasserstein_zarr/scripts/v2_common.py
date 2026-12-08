#!/usr/bin/env python
"""Shared helpers for the exploratory Plan-A v2 morphology-Wasserstein
geneXprotein_wa pilot (R1.3_threshold_variants/wasserstein_zarr).

The v2 neighbourhood itself is imported verbatim from the reference
implementation in R1.3_sensitivity/wasserstein/v2_morphology/scripts
(morph_v2_common.py) so that this pilot reproduces the reference metric
exactly.  The local Spearman / five-class logic is likewise the production
implementation from R1.3_sensitivity/wasserstein/scripts/run_geneXprotein_wa.py.

Design (Plan A v2):
  * per-spot cell distribution = cells assigned to the spot + its 8 nearest
    Euclidean spots (pool_k=9), standardised Area/Perimeter/Eccentricity
    (robust median/IQR);
  * W = mean of the three 1-D Wasserstein distances;
  * 25 nearest Euclidean spots (self included) are candidates;
  * k=9 selected by (W, Euclidean) ascending, self included;
  * local Spearman over those 9 spots; five-class labels at t=0.1.

Threshold rule (R1.3_threshold_variants/README.md):
  * cast X to float64;
  * r >  t + 1e-6 -> Positive correlation;
  * r < -t - 1e-6 -> directional subclass taken from the t=0.1 labels;
  * otherwise Null correlation.
"""
import os
import sys

import numpy as np
import pandas as pd

REF_V2_SCRIPTS = "/path/to/histoviriomics/analysis/R1.3_sensitivity/wasserstein/v2_morphology/scripts"
REF_WA_SCRIPTS = "/path/to/histoviriomics/analysis/R1.3_sensitivity/wasserstein/scripts"
for _p in (REF_V2_SCRIPTS, REF_WA_SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import morph_v2_common as mc  # noqa: E402
import wa_common as wc  # noqa: E402
import run_geneXprotein_wa as rg  # noqa: E402

# Five classes in the stored order / canonical spelling.
POS = "Positive correlation"
NULL = "Null correlation"
MRPP = "mRNA+ protein-"
MRNP = "mRNA- protein+"
NEGOTHER = "Negative correlation (other)"
CLASSES5 = [POS, NULL, MRPP, MRNP, NEGOTHER]
NEG_CLASSES = [MRPP, MRNP, NEGOTHER]
CODE = {c: i for i, c in enumerate(CLASSES5)}

EPS = 1e-6
THRESHOLDS = (0.1, 0.3, 0.5, 0.7)
MISSING_PAIR = "PanCK*KRT19"

SLICES = "/path/to/histoviriomics/slices"
WORKSPACE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------
def feature_pairs():
    return rg.load_feature_pairs(rg.MAP_FILE)


def prepare_pair_matrices(adata_gene, protein_csv, pairs):
    """Protein/gene matrices on the common spot set (production logic).

    Returns common index, P (n,53), G (n,53), both mask, prot_ok, gene_ok.
    """
    df_protein_raw = pd.read_csv(protein_csv, index_col=0).T
    df_protein_raw.columns = [rg.clean_protein(c) for c in df_protein_raw.columns]
    Xg = adata_gene.X.toarray() if hasattr(adata_gene.X, "toarray") else adata_gene.X
    df_gene = pd.DataFrame(Xg, index=adata_gene.obs_names, columns=adata_gene.var_names)

    common = df_protein_raw.index.intersection(df_gene.index)
    df_protein = df_protein_raw.loc[common]
    df_gene = df_gene.loc[common]

    protein_cols = [p for p, _ in pairs]
    gene_cols = [g for _, g in pairs]
    prot_ok = np.array([p in df_protein.columns for p in protein_cols], dtype=bool)
    gene_ok = np.array([g in df_gene.columns for g in gene_cols], dtype=bool)
    both = prot_ok & gene_ok

    n, p = len(common), len(pairs)
    P = np.full((n, p), np.nan, dtype=np.float64)
    G = np.full((n, p), np.nan, dtype=np.float64)
    P[:, prot_ok] = df_protein[list(np.array(protein_cols)[prot_ok])].to_numpy(dtype=np.float64)
    G[:, gene_ok] = df_gene[list(np.array(gene_cols)[gene_ok])].to_numpy(dtype=np.float64)
    return common, P, G, both, prot_ok, gene_ok


# --------------------------------------------------------------------------
# v2 neighbourhood (reference implementation)
# --------------------------------------------------------------------------
def build_neighbourhood(data, pool_k=9, cand_k=25, sel_k=9, timings=None):
    """Pooled morphology-W windows, 25 Euclidean candidates, k=9 by (W, Euclid)."""
    import time

    coords = np.asarray(data["coords"], dtype=np.float64)
    n = len(coords)

    t = time.perf_counter()
    pooled, pool_info = mc.build_pooled_windows(
        data["spot_cells_std"], coords, pool_k=pool_k, min_cells=mc.MIN_POOL_CELLS)
    if timings is not None:
        timings["pool"] = time.perf_counter() - t

    t = time.perf_counter()
    cand_idx, cand_dist, cand_kk = mc.euclidean_candidates(coords, k=cand_k)
    pi, pj = mc.unique_candidate_pairs(cand_idx)
    if timings is not None:
        timings["candidates"] = time.perf_counter() - t

    t = time.perf_counter()
    wlog = {}
    w, per = mc.wasserstein_pair_features(pooled, pi, pj, log=wlog)
    if timings is not None:
        timings["wasserstein"] = time.perf_counter() - t

    t = time.perf_counter()
    cand_w = mc.candidate_weight_matrix(n, cand_idx, pi, pj, w)
    neighbours = mc.select_w_neighbours(cand_idx, cand_dist, cand_w, k=sel_k)
    if timings is not None:
        timings["selection"] = time.perf_counter() - t

    k_eff = np.array([len(nb[0]) for nb in neighbours], dtype=np.int64)
    w_stats = {
        "n_candidate_pairs": int(len(pi)),
        "candidate_k": int(cand_kk),
        "w_median": float(np.median(w)),
        "w_mean": float(np.mean(w)),
        "w_p01": float(np.percentile(w, 1)),
        "w_p99": float(np.percentile(w, 99)),
        "feature_mean_share": wlog.get("feature_mean_share"),
        "feature_w_median": wlog.get("feature_w_median"),
        "k_eff_min": int(k_eff.min()),
        "k_eff_median": float(np.median(k_eff)),
        "truncation_spots_k_lt_9": int((k_eff < sel_k).sum()),
        "truncation_frac_k_lt_9": float((k_eff < sel_k).mean()),
    }
    return {
        "pooled": pooled, "pool_info": pool_info,
        "cand_idx": cand_idx, "cand_dist": cand_dist,
        "pi": pi, "pj": pj, "w": w, "per": per, "wlog": wlog,
        "cand_w": cand_w, "neighbours": neighbours,
        "k_eff": k_eff, "w_stats": w_stats,
    }


def neighbourhood_diagnostics(nb, coords, sel_k=9):
    """W vs Euclidean and overlap diagnostics (reference neighbour_diagnostics)."""
    from scipy.spatial import KDTree
    from scipy.stats import spearmanr

    coords = np.asarray(coords, dtype=np.float64)
    n = len(coords)
    cand_idx = nb["cand_idx"]
    cand_dist = nb["cand_dist"]
    pi, pj, w = nb["pi"], nb["pj"], nb["w"]

    ed = np.linalg.norm(coords[pi] - coords[pj], axis=1)
    sp = spearmanr(w, ed)
    k9 = min(sel_k, n)
    d9, i9 = KDTree(coords).query(coords, k=k9)
    i9 = np.atleast_2d(i9)
    if i9.shape[0] != n:
        i9 = i9.reshape(n, -1)
    diag = mc.neighbour_diagnostics(cand_idx, cand_dist, nb["neighbours"], coords,
                                    sel_k=sel_k, euclid_idx=i9)
    out = {
        "spearman_w_vs_euclid": float(sp.statistic),
        "spearman_pvalue": float(sp.pvalue),
        "pearson_w_vs_euclid": float(np.corrcoef(w, ed)[0, 1]),
        "euclid_median": float(np.median(ed)),
        "euclid_max": float(ed.max()),
    }
    out.update(diag)
    return out


# --------------------------------------------------------------------------
# Local Spearman and five-class labels
# --------------------------------------------------------------------------
def local_spearman(neighbours, G, P, both):
    """Local Spearman r over each neighbourhood (production implementation)."""
    n = len(neighbours)
    ok_idx = np.where(both)[0]
    corr = np.zeros((n, G.shape[1]), dtype=np.float64)
    for i in range(n):
        nb = np.asarray(neighbours[i][0], dtype=np.int64)
        if len(nb) < 3:
            continue
        corr[i, ok_idx] = rg.spearman_columns(
            G[np.ix_(nb, ok_idx)], P[np.ix_(nb, ok_idx)])
    return np.nan_to_num(corr, nan=0.0)


def directional_codes(corr64, G, P, neighbours, both, t=0.1, eps=EPS):
    """Directional negative subclass at t=0.1 for every spot x pair.

    The subclass depends on the central value vs the neighbourhood median and
    not on t, so the result is reusable for every threshold t >= 0.1.
    """
    n, p = corr64.shape
    codes = np.full((n, p), NULL, dtype=object)
    ok_idx = np.where(both)[0]
    for i in range(n):
        nb = np.asarray(neighbours[i][0], dtype=np.int64)
        neg = corr64[i, ok_idx] < (-t - eps)
        if not neg.any():
            continue
        gm = np.median(G[np.ix_(nb, ok_idx)], axis=0)
        pm = np.median(P[np.ix_(nb, ok_idx)], axis=0)
        lab = np.full(len(ok_idx), NULL, dtype=object)
        m1 = neg & (G[i, ok_idx] > gm) & (P[i, ok_idx] < pm)
        m2 = neg & (G[i, ok_idx] < gm) & (P[i, ok_idx] > pm)
        lab[m1] = MRPP
        lab[m2] = MRNP
        lab[neg & ~m1 & ~m2] = NEGOTHER
        codes[i, ok_idx] = lab
    return codes


def labels_at_threshold(corr64, dir_codes, t, eps=EPS):
    """Five-class labels: Positive / directional negative / Null at threshold t."""
    out = np.full(corr64.shape, NULL, dtype=object)
    pos = corr64 > (t + eps)
    neg = corr64 < (-t - eps)
    out[pos] = POS
    out[neg] = dir_codes[neg]
    return out


def majority_vote(class_df):
    """Production majority rule (pandas value_counts idxmax per spot)."""
    def f(row):
        counts = row.value_counts()
        return counts.idxmax() if not counts.empty else NULL
    return class_df.apply(f, axis=1).values


# --------------------------------------------------------------------------
# Label statistics
# --------------------------------------------------------------------------
def encode_labels(labels):
    return np.vectorize(CODE.__getitem__, otypes=[np.int8])(labels)


def label_stats(labels, var_names):
    """Counts / fractions over all 53 pairs and over the 52 valid pairs."""
    codes = encode_labels(labels)
    n, p = codes.shape
    names = list(var_names)
    valid = np.ones(p, dtype=bool)
    if MISSING_PAIR in names:
        valid[names.index(MISSING_PAIR)] = False
    nv = int(valid.sum())
    out = {"n_spots": int(n), "n_pairs": int(p), "n_valid_pairs": nv,
           "missing_pair": MISSING_PAIR if MISSING_PAIR in names else None}
    counts_all = {c: int((codes == i).sum()) for i, c in enumerate(CLASSES5)}
    counts_valid = {c: int((codes[:, valid] == i).sum()) for i, c in enumerate(CLASSES5)}
    out["counts_all53"] = counts_all
    out["fractions_all53"] = {c: counts_all[c] / float(n * p) for c in CLASSES5}
    out["counts_valid52"] = counts_valid
    out["fractions_valid52"] = {c: counts_valid[c] / float(n * nv) for c in CLASSES5}
    out["per_pair_counts"] = {
        name: {c: int((codes[:, j] == i).sum()) for i, c in enumerate(CLASSES5)}
        for j, name in enumerate(names)}
    return out


def majority_stats(majority, var_names=None):
    n = len(majority)
    counts = {c: int((majority == c).sum()) for c in CLASSES5}
    unknown = int(sum(counts.values()) != n)
    return {"n_spots": int(n), "counts": counts,
            "fractions": {c: counts[c] / float(n) for c in CLASSES5},
            "unknown_labels": unknown}


# --------------------------------------------------------------------------
# Zarr writing / patching (vitessce-compatible v2)
# --------------------------------------------------------------------------
def write_store(adata_corr, out_zarr):
    """Write an AnnData store exactly like the production geneXprotein writer."""
    import zarr
    adata_corr.write_zarr(out_zarr, chunks=[adata_corr.shape[0], 10])
    root = zarr.open_group(out_zarr, mode="a")
    obs_group = root["obs"]
    all_strings = []
    for col in adata_corr.obs.columns:
        if col == "clusters":
            continue
        all_strings.extend(adata_corr.obs[col].unique())
    max_str_len = max(len(str(s)) for s in all_strings) + 1
    for col_name in adata_corr.obs.columns:
        if col_name == "clusters":
            continue
        if col_name in obs_group:
            del obs_group[col_name]
        obs_group.create_dataset(
            col_name,
            data=np.array(adata_corr.obs[col_name], dtype="<U%d" % max_str_len),
            chunks=True)
    if "clusters" in obs_group:
        del obs_group["clusters"]
    obs_group.create_dataset(
        "clusters", data=adata_corr.obs["clusters"].values.astype(np.int32), chunks=True)
    return int(max_str_len)


def patch_obs_columns(store, column_values):
    """Replace obs columns in a zarr store, preserving dtype/chunks/compressor."""
    import zarr
    root = zarr.open_group(store, mode="a")
    obs_group = root["obs"]
    patched = []
    for col, vals in column_values.items():
        a = obs_group[col]
        dtype = a.dtype
        chunks = a.chunks
        compressor = a.compressor
        filters = a.filters
        fill_value = a.fill_value
        order = a.order
        del obs_group[col]
        obs_group.create_dataset(
            col, data=np.asarray(vals, dtype=dtype), chunks=chunks,
            compressor=compressor, filters=filters,
            fill_value=fill_value, order=order)
        patched.append(col)
    return patched


# --------------------------------------------------------------------------
# Misc
# --------------------------------------------------------------------------
def store_bytes(path):
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            p = os.path.join(root, f)
            if os.path.isfile(p):
                total += os.path.getsize(p)
    return int(total)


def to_py(obj):
    """Recursively convert numpy scalars/arrays to JSON-serialisable values."""
    if isinstance(obj, dict):
        return {str(k): to_py(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_py(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def read_obs_strings(store, col):
    import zarr
    root = zarr.open_group(store, mode="r")
    return np.asarray(root["obs/" + col][:], dtype=object)
