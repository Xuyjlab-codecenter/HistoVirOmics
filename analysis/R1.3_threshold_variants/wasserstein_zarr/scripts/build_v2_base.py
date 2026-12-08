#!/usr/bin/env python
"""Build the exploratory base geneXprotein_wa store for one sample using the
Plan-A v2 morphology-Wasserstein neighbourhood.

Output:
  work/<sample>/base/gene_protein_correlations.zarr   (base store, t=0.1 labels)
  work/<sample>/base/run_stats.json
  work/<sample>/base/v2_x_float64.npy                 (audit copy of local r)
  work/<sample>/neighbourhood_v2.json

The store keeps the production geneXprotein schema: zarr v2, AnnData 0.1.0,
53 Protein*Gene vars, 55 obs columns (53 labels + majority_class + clusters),
X float32 (n,53), X_pca/UMAP/neighbors recomputed from the new X.

Usage:
  build_v2_base.py SAMPLE [--scaler robust|zscore] [--pool-k 9]
"""
import argparse
import json
import os
import resource
import shutil
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v2_common as vc

WORKSPACE = vc.WORKSPACE
SLICES = vc.SLICES

# Reference acceptance values (run_acceptance.py, k=9, robust) used as
# reproduction checks; a mismatch means the v2 metric was not reproduced.
REFERENCE = {
    "0f71fe6d-ffbd-489d-a378-e4d73057f828": {
        "w_median": 0.11179325079770973,
        "pool_size_median": 435.0,
        "n_spots_expanded": 0,
    },
    "5a8b25d2-c646-40aa-b9c7-f87de4a4757d": {
        "w_median": 0.104731470829351,
        "pool_size_median": 265.0,
        "n_spots_expanded": 344,
    },
}


def build(sample, scaler="robust", pool_k=9, sel_k=9, cand_k=25):
    timings = {}
    t_all = time.perf_counter()
    work_dir = os.path.join(WORKSPACE, "work", sample)
    base_dir = os.path.join(work_dir, "base")
    out_zarr = os.path.join(base_dir, "gene_protein_correlations.zarr")
    os.makedirs(base_dir, exist_ok=True)
    if os.path.exists(out_zarr):
        shutil.rmtree(out_zarr)

    sample_path = os.path.join(SLICES, sample)
    gene_zarr = os.path.join(sample_path, "gene_daixiepathway", "output_adata.zarr")
    protein_csv = os.path.join(sample_path, "MIF", "MIF_expression_dynamic_radius.csv")

    # ---- load gene + cells, assign and standardise ----
    t = time.perf_counter()
    data = vc.mc.load_sample(sample, scaler_mode=scaler)
    adata_gene = data["gene"]
    names = data["names"]
    coords = np.asarray(data["coords"], dtype=np.float64)
    n_spots = len(names)
    timings["load_sample"] = time.perf_counter() - t

    # ---- v2 neighbourhood ----
    t = time.perf_counter()
    nb = vc.build_neighbourhood(data, pool_k=pool_k, cand_k=cand_k, sel_k=sel_k,
                                timings=timings)
    timings["neighbourhood_total"] = time.perf_counter() - t
    diag = vc.neighbourhood_diagnostics(nb, coords, sel_k=sel_k)

    # ---- protein / gene matrices ----
    t = time.perf_counter()
    pairs = vc.feature_pairs()
    common, P, G, both, prot_ok, gene_ok = vc.prepare_pair_matrices(
        adata_gene, protein_csv, pairs)
    timings["read_protein_align"] = time.perf_counter() - t
    if not common.equals(pd.Index(names)):
        raise RuntimeError("spot order mismatch between protein/gene and gene grid")
    var_names = ["%s*%s" % (p, g) for p, g in pairs]

    # ---- local Spearman ----
    t = time.perf_counter()
    corr64 = vc.local_spearman(nb["neighbours"], G, P, both)
    timings["local_spearman"] = time.perf_counter() - t

    # ---- five-class labels at t=0.1 (README tolerance rule) ----
    t = time.perf_counter()
    dir_codes = vc.directional_codes(corr64, G, P, nb["neighbours"], both, t=0.1)
    labels = vc.labels_at_threshold(corr64, dir_codes, 0.1)
    class_df = pd.DataFrame(labels, index=common, columns=var_names)
    majority = vc.majority_vote(class_df)
    timings["labels_t01"] = time.perf_counter() - t

    # ---- AnnData + scanpy downstream from the new X ----
    t = time.perf_counter()
    adata_corr = ad.AnnData(X=corr64.astype(np.float32))
    adata_corr.obs_names = common
    adata_corr.var_names = var_names
    spatial = adata_gene.obsm["spatial"]
    if hasattr(spatial, "toarray"):
        spatial = spatial.toarray()
    adata_corr.obsm["spatial"] = np.asarray(spatial, dtype=np.float32)
    for col in class_df.columns:
        adata_corr.obs[col.replace("*", "_star_")] = class_df[col].values
    adata_corr.obs["majority_class"] = majority
    timings["anndata_init"] = time.perf_counter() - t

    t = time.perf_counter()
    if adata_corr.n_vars > 1:
        sc.pp.highly_variable_genes(
            adata_corr, n_top_genes=min(300, adata_corr.n_vars), flavor="cell_ranger")
    else:
        adata_corr.var["highly_variable"] = True
    n_comps = min(50, adata_corr.n_vars - 1) if adata_corr.n_vars > 1 else 1
    sc.pp.pca(adata_corr, n_comps=n_comps, svd_solver="arpack")
    n_neighbors = min(15, adata_corr.n_obs - 1) if adata_corr.n_obs > 1 else 1
    sc.pp.neighbors(adata_corr, n_neighbors=n_neighbors)
    sc.tl.umap(adata_corr)
    sc.tl.leiden(adata_corr, key_added="clusters")
    adata_corr.obsm["X_hvg"] = adata_corr[:, adata_corr.var["highly_variable"]].X.copy()
    timings["scanpy"] = time.perf_counter() - t

    t = time.perf_counter()
    n_cells = adata_corr.n_obs
    segmentations = np.zeros((n_cells, 4, 2), dtype=np.float32)
    for i in range(n_cells):
        cx, cy = adata_corr.obsm["spatial"][i, 0], adata_corr.obsm["spatial"][i, 1]
        segmentations[i, :, :] = vc.rg.to_square(cx, cy)
    adata_corr.obsm["segmentations"] = segmentations
    timings["segmentations"] = time.perf_counter() - t

    # ---- write base store ----
    t = time.perf_counter()
    max_str_len = vc.write_store(adata_corr, out_zarr)
    timings["zarr_write"] = time.perf_counter() - t

    # ---- audit arrays ----
    t = time.perf_counter()
    np.save(os.path.join(base_dir, "v2_x_float64.npy"), corr64)
    # compare with the production (Euclidean) store, same spots/order
    old_store = os.path.join(sample_path, "geneXprotein", "gene_protein_correlations.zarr")
    old = ad.read_zarr(old_store)
    Xo = np.asarray(old.X, dtype=np.float64)
    if Xo.shape != corr64.shape:
        raise RuntimeError("old store shape mismatch")
    from scipy.stats import spearmanr
    old_pearson = float(np.corrcoef(corr64.ravel(), Xo.ravel())[0, 1])
    old_spearman = float(spearmanr(corr64.ravel(), Xo.ravel()).statistic)
    absdiff = np.abs(corr64 - Xo)
    per_pair_pearson = [
        float(np.corrcoef(corr64[:, j], Xo[:, j])[0, 1]) if np.std(corr64[:, j]) > 0 else None
        for j in range(corr64.shape[1])]
    old_labels = np.column_stack([
        np.asarray(old.obs[c.replace("*", "_star_")].values, dtype=object)
        for c in var_names])
    pair_agreement = float((old_labels == labels).mean())
    old_majority = np.asarray(old.obs["majority_class"].values, dtype=object)
    majority_agreement = float((old_majority == majority).mean())
    timings["old_store_compare"] = time.perf_counter() - t

    class_stats = vc.label_stats(labels, var_names)
    maj_stats = vc.majority_stats(majority)

    # ---- reproduction checks ----
    ref = REFERENCE.get(sample)
    checks = {}
    if ref is not None:
        checks["w_median_match"] = bool(
            abs(nb["w_stats"]["w_median"] - ref["w_median"]) < 1e-12)
        checks["pool_size_median_match"] = bool(
            abs(nb["pool_info"]["pool_size_median"] - ref["pool_size_median"]) < 1e-12)
        checks["n_spots_expanded_match"] = bool(
            nb["pool_info"]["n_spots_expanded"] == ref["n_spots_expanded"])

    stats = {
        "sample": sample,
        "status": "EXPLORATORY - v2 morphology-W failed the pre-registered reliability gate",
        "metric": "morphology-W v2 (pool_k=%d, robust standardisation, 25 Euclid candidates, k=%d)"
                  % (pool_k, sel_k),
        "scaler": scaler,
        "pool_k": int(pool_k),
        "candidate_k": int(cand_k),
        "sel_k": int(sel_k),
        "threshold_mode": "float64 with 1e-6 tolerance (R1.3_threshold_variants/README.md)",
        "n_spots": int(n_spots),
        "n_cells": int(data["counts"].sum()),
        "n_zero_cell_spots": int((data["counts"] == 0).sum()),
        "n_pairs": len(var_names),
        "scaler_center": [float(x) for x in data["center"]],
        "scaler_scale": [float(x) for x in data["scale"]],
        "pool": nb["pool_info"],
        "wasserstein": nb["w_stats"],
        "neighbour_diagnostics": diag,
        "reproduction_checks_vs_v2_acceptance": checks,
        "max_str_len": int(max_str_len),
        "n_hvg": int(adata_corr.var["highly_variable"].sum()),
        "n_pca_comps": int(adata_corr.obsm["X_pca"].shape[1]),
        "n_clusters": int(len(np.unique(adata_corr.obs["clusters"]))),
        "class_stats_t01": class_stats,
        "majority_stats_t01": maj_stats,
        "x_summary": {
            "min": float(corr64.min()), "max": float(corr64.max()),
            "mean": float(corr64.mean()), "sd": float(corr64.std()),
            "frac_zero": float((corr64 == 0).mean()),
            "frac_pos_gt_0.1": float((corr64 > 0.1 + vc.EPS).mean()),
            "frac_neg_lt_-0.1": float((corr64 < -0.1 - vc.EPS).mean()),
            "frac_abs_le_0.1": float((np.abs(corr64) <= 0.1 + vc.EPS).mean()),
        },
        "vs_production_euclid_x": {
            "pearson": old_pearson,
            "spearman": old_spearman,
            "median_abs_diff": float(np.median(absdiff)),
            "mean_abs_diff": float(absdiff.mean()),
            "p95_abs_diff": float(np.percentile(absdiff, 95)),
            "max_abs_diff": float(absdiff.max()),
            "frac_abs_diff_gt_0.1": float((absdiff > 0.1).mean()),
            "per_pair_pearson_median": float(np.median(
                [v for v in per_pair_pearson if v is not None])),
            "per_pair_pearson_min": float(np.min(
                [v for v in per_pair_pearson if v is not None])),
            "per_pair_pearson_max": float(np.max(
                [v for v in per_pair_pearson if v is not None])),
            "label_agreement_all53": pair_agreement,
            "majority_agreement": majority_agreement,
            "production_label_boundary_convention": "float32 |r|>0.1 (old store)",
        },
        "store_bytes_base": vc.store_bytes(out_zarr),
        "timings_s": timings,
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        "total_s": time.perf_counter() - t_all,
    }

    with open(os.path.join(base_dir, "run_stats.json"), "w") as f:
        json.dump(vc.to_py(stats), f, indent=1)
    with open(os.path.join(work_dir, "neighbourhood_v2.json"), "w") as f:
        json.dump(vc.to_py({
            "sample": sample, "pool": nb["pool_info"],
            "wasserstein": nb["w_stats"], "diagnostics": diag,
            "k_eff": {"min": int(nb["k_eff"].min()),
                      "median": float(np.median(nb["k_eff"])),
                      "max": int(nb["k_eff"].max())},
            "reproduction_checks": checks,
        }), f, indent=1)

    print(json.dumps(vc.to_py({k: stats[k] for k in [
        "sample", "n_spots", "n_cells", "n_zero_cell_spots",
        "reproduction_checks_vs_v2_acceptance",
        "class_stats_t01", "majority_stats_t01", "x_summary",
        "vs_production_euclid_x", "store_bytes_base", "peak_rss_mb",
        "total_s"]}), indent=1))
    print("WROTE", out_zarr)
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sample")
    ap.add_argument("--scaler", choices=["robust", "zscore"], default="robust")
    ap.add_argument("--pool-k", type=int, default=9)
    args = ap.parse_args()
    build(args.sample, scaler=args.scaler, pool_k=args.pool_k)


if __name__ == "__main__":
    main()
