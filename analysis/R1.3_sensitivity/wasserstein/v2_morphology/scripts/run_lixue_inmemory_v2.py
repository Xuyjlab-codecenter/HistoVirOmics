#!/usr/bin/env python
"""In-memory lixue scoring under the v2 W neighbourhood (NO store written).

The metric failed the acceptance gate, so no `_wa` stores are produced.  This
script nevertheless exercises the unchanged lixue downstream path (nine
features, min-max normalisation, /9 average, uint16 Gaussian reproduction) to
validate the scoring code and to quantify how the v2 neighbours would move
Average_pressure / Gauss_pressure.

It reproduces the production store exactly in euclid mode (sanity check), then
scores the v2 W neighbourhood on the same spot subset.

Usage:
  run_lixue_inmemory_v2.py SAMPLE --pool-k 9 --scaler robust
"""
import argparse
import json
import os
import sys

import anndata as ad
import numpy as np
import pandas as pd
from scipy.spatial import KDTree
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import morph_v2_common as mc
import wa_common as wc
from run_lixue_wa import gaussian_spatial_smooth_uint16, normalize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLICES = "/path/to/histoviriomics/slices"


def score(neighbours, df_score, all_features, spatial_u16, metric, sigma_w=None):
    out = {}
    for col in all_features:
        vals = df_score[col].to_numpy(dtype=np.float64)
        out[f"spatial_{col}"] = wc.neighbor_mean(vals, neighbours)
    if metric == "euclid":
        for col in all_features:
            out[f"gauss_spatial_{col}"] = gaussian_spatial_smooth_uint16(
                spatial_u16, df_score[col].values, sigma=40, max_distance=224)
    else:
        for col in all_features:
            out[f"gauss_spatial_{col}"] = wc.wasserstein_weighted_mean(
                df_score[col].to_numpy(dtype=np.float64), neighbours, sigma_w)

    def avg(prefix):
        terms = [
            normalize(out[f"{prefix}cell_density"]),
            normalize(out[f"{prefix}eccentricity"]),
            1 - normalize(out[f"{prefix}compactness"]),
            normalize(out[f"{prefix}Piezo1"]),
            normalize(out[f"{prefix}Yap1"]),
            normalize(out[f"{prefix}Wwtr1"]),
        ]
        for p in ["Vimentin", "aSMA", "CollagenIV"]:
            key = f"{prefix}{p}"
            terms.append(normalize(out[key]) if key in out else 0)
        return sum(terms) / 9.0
    return avg("spatial_"), avg("gauss_spatial_")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sample")
    ap.add_argument("--pool-k", type=int, default=9)
    ap.add_argument("--scaler", choices=["robust", "zscore"], default="robust")
    args = ap.parse_args()

    sample, pool_k, scaler = args.sample, args.pool_k, args.scaler
    data = mc.load_sample(sample, scaler_mode=scaler)
    gene = data["gene"]
    names = data["names"]
    coords_all = data["coords"]
    df_cell = data["df_cell"]

    p = os.path.join(SLICES, sample)
    df_prot = pd.read_csv(os.path.join(p, "MIF", "MIF_expression_dynamic_radius.csv"),
                          index_col=0).T
    core = ["Vimentin", "aSMA", "CollagenIV"]
    df_prot = df_prot[[c for c in core if c in df_prot.columns]]

    df_spot = df_cell.groupby("spot").agg(
        cell_count=("cell_area", "count"),
        area_mean=("cell_area", "mean"),
        perim_mean=("cell_perim", "mean"),
        ecc_mean=("cell_ecc", "mean"))
    common = gene.obs_names.intersection(df_spot.index).intersection(df_prot.index)
    df_spot = df_spot.loc[common]
    df_prot = df_prot.loc[common]
    spatial_u16 = gene[common].obsm["spatial"]
    spatial_f = np.asarray(spatial_u16, dtype=np.float64)

    df_score = pd.DataFrame(index=common)
    df_score["cell_density"] = df_spot["cell_count"] / df_spot["area_mean"]
    df_score["compactness"] = df_spot["area_mean"] / (df_spot["perim_mean"] ** 2)
    df_score["eccentricity"] = df_spot["ecc_mean"]
    gene_list_lower = [g.lower().strip() for g in gene.var_names.tolist()]
    target_genes = {"piezo1": None, "yap1": None, "wwtr1": None}
    for g in target_genes:
        if g in gene_list_lower:
            target_genes[g] = gene.var_names[gene_list_lower.index(g)]
    for g_key, g_name in target_genes.items():
        df_score[g_key.capitalize()] = gene[common, g_name].X.ravel() if g_name else 0
    for c in df_prot.columns:
        df_score[c] = df_prot[c]
    df_score = df_score.fillna(0)
    all_features = ["cell_density", "eccentricity", "compactness",
                    "Piezo1", "Yap1", "Wwtr1"] + list(df_prot.columns)

    # production reference
    orig = ad.read_zarr(os.path.join(p, "lixue", "lixue.zarr"))
    if not orig.obs_names.equals(pd.Index(common)):
        orig = orig[common]
    Xo = np.asarray(orig.X).astype(np.float64)

    # euclid sanity: query the lixue spot subset separately
    k = min(mc.SEL_K, len(common))
    d9, i9 = KDTree(spatial_f).query(spatial_f, k=k)
    i9 = np.atleast_2d(i9)
    d9 = np.atleast_2d(d9)
    if i9.shape[0] != len(common):
        i9 = i9.reshape(len(common), -1)
        d9 = d9.reshape(len(common), -1)
    euc_neigh = [(i9[i].astype(np.int64), d9[i].astype(np.float64)) for i in range(len(common))]
    avg_e, gauss_e = score(euc_neigh, df_score, all_features, spatial_u16, "euclid")

    # v2 W neighbours on the lixue subset; pooled distributions from full grid
    pooled, pool_info = mc.build_pooled_windows(data["spot_cells_std"], coords_all,
                                                pool_k=pool_k, min_cells=mc.MIN_POOL_CELLS)
    pos = {n: i for i, n in enumerate(names)}
    cidx = np.array([pos[str(s)] for s in common], dtype=np.int64)
    cand_idx, cand_dist, _ = mc.euclidean_candidates(spatial_f, k=mc.CAND_K)
    pi, pj = mc.unique_candidate_pairs(cand_idx)
    w, _ = mc.wasserstein_pair_features([pooled[i] for i in cidx], pi, pj)
    cand_w = mc.candidate_weight_matrix(len(common), cand_idx, pi, pj, w)
    w_neigh = mc.select_w_neighbours(cand_idx, cand_dist, cand_w, k=mc.SEL_K)
    sigma_w = wc.sigma_from_pairs(w)
    avg_w, gauss_w = score(w_neigh, df_score, all_features, spatial_u16, "wasserstein",
                           sigma_w=sigma_w)

    def cmp(a, b):
        d = np.abs(a - b)
        return {
            "pearson": float(np.corrcoef(a, b)[0, 1]),
            "spearman": float(spearmanr(a, b).statistic),
            "median_abs_diff": float(np.median(d)),
            "p95_abs_diff": float(np.percentile(d, 95)),
            "max_abs_diff": float(d.max()),
            "range": [float(b.min()), float(b.max())],
            "max_abs_diff_frac_of_range": float(d.max() / (b.max() - b.min()))
            if b.max() > b.min() else None,
        }

    out = {
        "sample": sample, "pool_k": pool_k,
        "window": "3x3" if pool_k == 9 else ("5x5" if pool_k == 25 else "k%d" % pool_k),
        "scaler": scaler, "n_spots_lixue": int(len(common)),
        "pool": pool_info, "sigma_w": float(sigma_w),
        "euclid_validation": {
            "Average_pressure": cmp(avg_e, Xo[:, 0]),
            "Gauss_pressure": cmp(gauss_e, Xo[:, 1]),
        },
        "wasserstein_vs_production": {
            "Average_pressure": cmp(avg_w, Xo[:, 0]),
            "Gauss_pressure": cmp(gauss_w, Xo[:, 1]),
        },
        "note": "in-memory only; no store/CSV/HTML written",
    }
    tag = sample[:8] if sample != "TENX174" else "TENX174"
    path = os.path.join(ROOT, "work", "lixue_inmemory_%s_k%d_%s.json" % (tag, pool_k, scaler))
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))
    print("WROTE", path)


if __name__ == "__main__":
    main()
