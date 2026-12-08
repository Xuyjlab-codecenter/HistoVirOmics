#!/usr/bin/env python3
"""Build lixue_wa: lixue scores under the v2 morphology-Wasserstein neighbourhood.

Copies the original `lixue/` folder as a schema template, overwrites X with the
Wasserstein-neighbourhood scores, and regenerates CSV/HTML.  Everything else
(obs order, spatial uint16, segmentations, orphan obs array) is preserved.

Usage:
  python build_lixue_wa.py SAMPLE --out-root /path/to/histoviriomics/slices_lixue_wa_staging
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time

import anndata as ad
import numpy as np
import pandas as pd
import zarr
from scipy.spatial import KDTree

V2 = "/path/to/histoviriomics/analysis/R1.3_sensitivity/wasserstein/v2_morphology/scripts"
WS = "/path/to/histoviriomics/analysis/R1.3_sensitivity/wasserstein/scripts"
sys.path.insert(0, V2)
sys.path.insert(0, WS)
import morph_v2_common as mc  # noqa: E402
import wa_common as wc  # noqa: E402
from run_lixue_wa import draw_original_html, normalize  # noqa: E402

SLICES = "/path/to/histoviriomics/slices"
EPS = 1e-6


def score(neighbours, df_score, all_features, spatial_u16, metric, sigma_w=None):
    out = {}
    for col in all_features:
        vals = df_score[col].to_numpy(dtype=np.float64)
        out[f"spatial_{col}"] = wc.neighbor_mean(vals, neighbours)
    if metric == "euclid":
        from run_lixue_wa import gaussian_spatial_smooth_uint16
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


def build(sample: str, out_root: str) -> dict:
    t0 = time.perf_counter()
    p = os.path.join(SLICES, sample)
    src = os.path.join(p, "lixue")
    dst = os.path.join(out_root, sample, "lixue_wa")
    if not os.path.isdir(os.path.join(src, "lixue.zarr")):
        raise RuntimeError("missing lixue/lixue.zarr")
    if os.path.exists(dst):
        shutil.rmtree(dst)
    os.makedirs(os.path.dirname(dst), exist_ok=True)

    data = mc.load_sample(sample, scaler_mode="robust")
    gene = data["gene"]
    names = data["names"]
    coords_all = data["coords"]
    df_cell = data["df_cell"]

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
    gl = [g.lower().strip() for g in gene.var_names.tolist()]
    targets = {"piezo1": None, "yap1": None, "wwtr1": None}
    for g in targets:
        if g in gl:
            targets[g] = gene.var_names[gl.index(g)]
    for k, v in targets.items():
        df_score[k.capitalize()] = gene[common, v].X.ravel() if v else 0
    for c in df_prot.columns:
        df_score[c] = df_prot[c]
    df_score = df_score.fillna(0)
    all_features = ["cell_density", "eccentricity", "compactness",
                    "Piezo1", "Yap1", "Wwtr1"] + list(df_prot.columns)

    pooled, pool_info = mc.build_pooled_windows(
        data["spot_cells_std"], coords_all, pool_k=9, min_cells=mc.MIN_POOL_CELLS)
    pos = {n: i for i, n in enumerate(names)}
    cidx = np.array([pos[str(s)] for s in common], dtype=np.int64)
    cand_idx, cand_dist, _ = mc.euclidean_candidates(spatial_f, k=mc.CAND_K)
    pi, pj = mc.unique_candidate_pairs(cand_idx)
    w, _ = mc.wasserstein_pair_features([pooled[i] for i in cidx], pi, pj)
    cand_w = mc.candidate_weight_matrix(len(common), cand_idx, pi, pj, w)
    w_neigh = mc.select_w_neighbours(cand_idx, cand_dist, cand_w, k=mc.SEL_K)
    sigma_w = wc.sigma_from_pairs(w)
    avg_w, gauss_w = score(w_neigh, df_score, all_features, spatial_u16,
                           "wasserstein", sigma_w=sigma_w)

    orig = ad.read_zarr(os.path.join(src, "lixue.zarr"))
    if not orig.obs_names.equals(pd.Index(common)):
        raise RuntimeError(f"obs order mismatch: orig={orig.n_obs} common={len(common)}")
    n = len(common)
    X = np.hstack([avg_w.reshape(-1, 1), gauss_w.reshape(-1, 1)]).astype(np.float32)

    # Copy the original lixue folder (preserves zarr schema, obs/obsm/segmentation,
    # legacy HTML and orphan obs node), then patch X/CSV/HTML.
    subprocess.run(["cp", "-a", "--reflink=auto", src, dst], check=True)
    legacy_html = os.path.join(dst, "mechanical_pressure_3d.html")
    if os.path.exists(legacy_html):
        os.remove(legacy_html)
    zpath = os.path.join(dst, "lixue.zarr")
    g = zarr.open_group(zpath, mode="a")
    if g["X"].shape != X.shape:
        raise RuntimeError(f"X shape mismatch {g['X'].shape} vs {X.shape}")
    g["X"][:] = X
    if "mechanical_pressure_score" in g["obs"]:
        g["obs"]["mechanical_pressure_score"][:] = avg_w.astype(np.float64)

    pd.DataFrame({"spot": common, "Average_pressure": avg_w,
                  "Gauss_pressure": gauss_w}).to_csv(
        os.path.join(dst, "mechanical_pressure_scores.csv"),
        index=False, encoding="utf-8-sig")
    draw_original_html(spatial_f, avg_w, os.path.join(
        dst, "mechanical_pressure_3d_original.html"))
    draw_original_html(spatial_f, gauss_w, os.path.join(
        dst, "mechanical_pressure_3d_gaussian.html"))
    with open(os.path.join(dst, "EXPLORATORY.txt"), "w") as f:
        f.write("EXPLORATORY: lixue_wa uses the v2 morphology-Wasserstein "
                "neighbourhood, which failed the pre-registered split-half/"
                "random-control gate. Not confirmatory; main lixue is Euclidean.\n")

    return {"sample": sample, "n_spots": int(n), "n_cells": int(len(df_cell)),
            "sigma_w": float(sigma_w), "pool_median": float(pool_info.get("median", np.nan))
            if isinstance(pool_info, dict) else None,
            "seconds": round(time.perf_counter() - t0, 2),
            "avg_range": [float(avg_w.min()), float(avg_w.max())],
            "gauss_range": [float(gauss_w.min()), float(gauss_w.max())]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sample")
    ap.add_argument("--out-root", required=True)
    args = ap.parse_args()
    print(json.dumps(build(args.sample, args.out_root), indent=1))


if __name__ == "__main__":
    main()
