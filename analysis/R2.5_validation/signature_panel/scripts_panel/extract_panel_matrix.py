#!/usr/bin/env python3
"""Per-slide extraction of the A3 panel genes from predicted STPath RNA.

For one slide/component:
  * read only the 185 union panel-gene columns from the STPath h5ad
  * map STPath spots to the nearest Loki spot in source micrometres
  * tumour spot = nearest Loki spot with tumor > 0.5 (SAP A3 section 5.3)
  * save the panel matrix (float32), the tumour mask, and per-gene
    median-over-spots (tumour and all) plus streaming sums for the
    spot-level-z sensitivity

No outcome/OS data are read.  No primary score file is modified.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


def mpp_pair(value):
    if isinstance(value, (list, tuple)):
        return float(value[0]), float(value[1])
    return float(value), float(value)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slide", required=True)
    ap.add_argument("--case", required=True)
    ap.add_argument("--component", type=int, required=True)
    ap.add_argument("--stpath-root", required=True)
    ap.add_argument("--loki-root", required=True)
    ap.add_argument("--genes-json", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--expected-json", required=True)
    args = ap.parse_args(argv)

    t0 = time.time()
    outdir = Path(args.outdir)
    (outdir / "X").mkdir(parents=True, exist_ok=True)
    (outdir / "meta").mkdir(parents=True, exist_ok=True)

    genes_cfg = json.load(open(args.genes_json, encoding="utf-8"))
    union = list(genes_cfg["union"])

    h5 = Path(args.stpath_root) / "results" / args.slide / f"comp{args.component}" / "pred_gene_expression.h5ad"
    metrics_path = h5.parent / "metrics.json"
    loki_csv = Path(args.loki_root) / "per_component" / f"{args.slide}.comp{args.component:02d}" / "spots_with_coords.csv"
    for p in (h5, metrics_path, loki_csv):
        if not p.is_file():
            raise FileNotFoundError(str(p))

    adata = ad.read_h5ad(str(h5), backed="r")
    var_names = np.asarray([str(x) for x in adata.var_names])
    var_set = set(var_names.tolist())
    missing = [g for g in union if g not in var_set]
    if missing:
        raise ValueError(f"{args.slide}: panel genes absent from STPath: {missing}")
    if len(var_set) != len(var_names):
        raise ValueError(f"{args.slide}: duplicate gene symbols in STPath var_names")
    col_idx = [int(np.where(var_names == g)[0][0]) for g in union]
    # Column order follows the union list; np.where above is safe because the
    # var_names check above rejects duplicates.
    n_obs = int(adata.n_obs)
    X = np.asarray(adata[:, col_idx].X, dtype=np.float32)
    coords_level0 = np.asarray(adata.obsm["coordinates_level0"], dtype=np.float64)
    adata.file.close()
    del adata

    if X.shape != (n_obs, len(union)):
        raise ValueError(f"{args.slide}: X shape {X.shape} != {(n_obs, len(union))}")
    if not np.isfinite(X).all():
        n_bad = int((~np.isfinite(X)).sum())
        raise ValueError(f"{args.slide}: {n_bad} non-finite predicted values in panel genes")

    metrics = json.load(open(metrics_path, encoding="utf-8"))
    lx, ly = mpp_pair(metrics["level0_mpp"])
    xy_um = np.column_stack([coords_level0[:, 0] * lx, coords_level0[:, 1] * ly])

    loki = pd.read_csv(loki_csv, usecols=["spot", "tumor", "x_um", "y_um"])
    if loki[["tumor", "x_um", "y_um"]].isna().any().any():
        raise ValueError(f"{args.slide}: missing values in Loki mapping columns")
    tree = cKDTree(loki[["x_um", "y_um"]].to_numpy(dtype=float))
    dist, idx = tree.query(xy_um, k=1, workers=-1)
    loki_tumor = loki["tumor"].to_numpy(dtype=float)[idx]
    tumor = loki_tumor > 0.5
    n_spots = int(n_obs)
    n_tumor = int(tumor.sum())

    expected = json.load(open(args.expected_json, encoding="utf-8"))[args.slide]
    if int(expected["n_spots"]) != n_spots:
        raise ValueError(f"{args.slide}: n_spots {n_spots} != primary-score n_spots {expected['n_spots']}")
    if int(expected["n_tumor_spots"]) != n_tumor:
        raise ValueError(
            f"{args.slide}: tumour spots {n_tumor} != primary-score n_tumor_spots "
            f"{expected['n_tumor_spots']}"
        )
    if int(expected["selected_component_id"]) != args.component:
        raise ValueError(f"{args.slide}: component mismatch")

    # Per-gene patient-level values under the locked SAP aggregation.
    med_tumor = np.median(X[tumor], axis=0).astype(np.float64)
    med_all = np.median(X, axis=0).astype(np.float64)

    # Streaming moments for the spot-level-z sensitivity (all selected spots).
    X64 = X.astype(np.float64)
    gene_sum = X64.sum(axis=0)
    gene_sumsq = np.square(X64).sum(axis=0)
    del X64

    np.save(outdir / "X" / f"{args.slide}.X.npy", X, allow_pickle=False)
    np.save(outdir / "X" / f"{args.slide}.tumor.npy", tumor, allow_pickle=False)
    np.savez(
        outdir / "meta" / f"{args.slide}.npz",
        tumor_median=med_tumor,
        all_median=med_all,
        gene_sum=gene_sum,
        gene_sumsq=gene_sumsq,
        n_spots=np.int64(n_spots),
        n_tumor_spots=np.int64(n_tumor),
    )

    q = np.percentile(dist, [50, 95, 100])
    meta = {
        "slide": args.slide,
        "case": args.case,
        "component": args.component,
        "n_spots": n_spots,
        "n_tumor_spots": n_tumor,
        "tumor_fraction": float(n_tumor / n_spots),
        "n_genes_union": len(union),
        "stpath_n_vars": int(len(var_names)),
        "mpp_level0_x": lx,
        "mpp_level0_y": ly,
        "loki_spots_in_component": int(len(loki)),
        "mapping_distance_um_median": float(q[0]),
        "mapping_distance_um_p95": float(q[1]),
        "mapping_distance_um_max": float(q[2]),
        "mapping_within_0_01_um": int((dist <= 0.01).sum()),
        "mapping_within_1_um": int((dist <= 1.0).sum()),
        "runtime_s": time.time() - t0,
    }
    with open(outdir / "meta" / f"{args.slide}.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, sort_keys=True)
    print(f"[ok] {args.slide} spots={n_spots} tumor={n_tumor} "
          f"med_dist={q[0]:.4f}um {time.time()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
