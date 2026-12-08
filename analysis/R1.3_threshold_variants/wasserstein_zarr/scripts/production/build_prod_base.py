#!/usr/bin/env python
"""Build the EXPLORATORY v2 morphology-Wasserstein base store for one sample.

Production adaptation of ../../scripts/build_v2_base.py:
  * outputs to wasserstein_zarr/work_prod/<sample>/base/
  * gene expression is read only for the 53 mapped genes (bit-identical X was
    validated against the pilot audit arrays on both pilot samples)
  * the pilot-only audit copies (v2_x_float64.npy, old-store comparison and
    neighbourhood diagnostics) are not recomputed; label verification happens
    in verify_prod.py from the delivered stores.

The store itself is identical to the pilot schema: zarr v2, AnnData 0.1.0,
blosc lz4, X float32 (n,53) chunks (n,10), 55 obs columns (<U29 labels), and
PCA/UMAP/neighbors/Leiden recomputed from the v2 X.

Usage:
  build_prod_base.py SAMPLE [--scaler robust|zscore] [--pool-k 9]
"""
import argparse
import json
import os
import resource
import shutil
import time
import warnings

warnings.filterwarnings("ignore")

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc

import prod_common as pc
import v2_common as vc

# Reference acceptance values (run_acceptance.py, k=9, robust) used as
# reproduction checks on the two pilot samples.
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
    base = pc.base_dir(sample)
    out_zarr = pc.base_store(sample)
    os.makedirs(base, exist_ok=True)
    if os.path.exists(out_zarr):
        shutil.rmtree(out_zarr)

    sample_path = os.path.join(pc.SLICES, sample)
    protein_csv = os.path.join(sample_path, "MIF", "MIF_expression_dynamic_radius.csv")

    # ---- load cells + spot grid, assign and standardise ----
    t = time.perf_counter()
    data = pc.load_sample_prod(sample, scaler_mode=scaler)
    names = data["names"]
    coords = np.asarray(data["coords"], dtype=np.float64)
    n_spots = len(names)
    n_cells = int(data["counts"].sum())
    n_zero_cell_spots = int((data["counts"] == 0).sum())
    scaler_center = [float(x) for x in data["center"]]
    scaler_scale = [float(x) for x in data["scale"]]
    timings["load_sample"] = time.perf_counter() - t

    # ---- v2 neighbourhood ----
    t = time.perf_counter()
    nb = vc.build_neighbourhood(data, pool_k=pool_k, cand_k=cand_k, sel_k=sel_k,
                                timings=timings)
    timings["neighbourhood_total"] = time.perf_counter() - t

    # ---- protein / gene matrices (53 mapped genes only) ----
    t = time.perf_counter()
    pairs = vc.feature_pairs()
    common, P, G, both, prot_ok, gene_ok, gene_read_s = pc.prepare_pair_matrices_prod(
        data, protein_csv, pairs)
    timings["read_protein_align"] = time.perf_counter() - t
    timings["gene_column_read"] = gene_read_s
    if not common.equals(pd.Index(names)):
        raise RuntimeError("spot order mismatch between protein/gene and gene grid")
    var_names = ["%s*%s" % (p, g) for p, g in pairs]

    # Free morphometry / expression holders before scanpy.
    del data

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
    adata_corr.obsm["spatial"] = np.asarray(coords, dtype=np.float32)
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
    n_obs = adata_corr.n_obs
    segmentations = np.zeros((n_obs, 4, 2), dtype=np.float32)
    for i in range(n_obs):
        cx, cy = adata_corr.obsm["spatial"][i, 0], adata_corr.obsm["spatial"][i, 1]
        segmentations[i, :, :] = vc.rg.to_square(cx, cy)
    adata_corr.obsm["segmentations"] = segmentations
    timings["segmentations"] = time.perf_counter() - t

    # ---- write base store ----
    t = time.perf_counter()
    max_str_len = vc.write_store(adata_corr, out_zarr)
    timings["zarr_write"] = time.perf_counter() - t

    class_stats = vc.label_stats(labels, var_names)
    maj_stats = vc.majority_stats(majority)

    # ---- reproduction checks (pilot samples only) ----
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
        "gene_loader": "column-selective read of the 53 mapped genes (validated bit-identical to pilot X)",
        "n_spots": int(n_spots),
        "n_cells": int(n_cells),
        "n_zero_cell_spots": int(n_zero_cell_spots),
        "n_pairs": len(var_names),
        "scaler_center": scaler_center,
        "scaler_scale": scaler_scale,
        "pool": nb["pool_info"],
        "wasserstein": nb["w_stats"],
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
        "store_bytes_base": pc.store_bytes(out_zarr),
        "timings_s": timings,
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        "total_s": time.perf_counter() - t_all,
    }

    with open(os.path.join(base, "run_stats.json"), "w") as f:
        json.dump(vc.to_py(stats), f, indent=1)
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sample")
    ap.add_argument("--scaler", choices=["robust", "zscore"], default="robust")
    ap.add_argument("--pool-k", type=int, default=9)
    args = ap.parse_args()
    stats = build(args.sample, scaler=args.scaler, pool_k=args.pool_k)
    print(json.dumps(vc.to_py({k: stats[k] for k in [
        "sample", "n_spots", "n_cells", "n_zero_cell_spots",
        "reproduction_checks_vs_v2_acceptance",
        "class_stats_t01", "majority_stats_t01", "x_summary",
        "store_bytes_base", "peak_rss_mb", "total_s"]}), indent=1))
    print("WROTE", pc.base_store(args.sample))


if __name__ == "__main__":
    main()
