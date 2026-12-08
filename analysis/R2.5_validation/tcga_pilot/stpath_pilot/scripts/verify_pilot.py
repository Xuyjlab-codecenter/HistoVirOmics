#!/usr/bin/env python
"""Verify STPath/ROSIE pilot outputs (shapes, NaNs, coordinates, masks)."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

PROTEINS = [
    "DAPI", "CD45", "CD68", "CD14", "PD1", "FoxP3", "CD8", "HLA-DR", "PanCK",
    "CD3e", "CD4", "aSMA", "CD31", "Vimentin", "CD45RO", "Ki67", "CD20",
    "CD11c", "Podoplanin", "PDL1", "GranzymeB", "CD38", "CD141", "CD21",
    "CD163", "BCL2", "LAG3", "EpCAM", "CD44", "ICOS", "GATA3", "Gal3",
    "CD39", "CD34", "TIGIT", "ECad", "CD40", "VISTA", "HLA-A", "MPO",
    "PCNA", "ATM", "TP63", "IFNg", "Keratin8/18", "IDO1", "CD79a", "HLA-E",
    "CollagenIV", "CD66",
]


def check_stpath(result_dir, meta):
    d = Path(result_dir)
    out = {"result_dir": str(d)}
    m = json.load(open(d / "metrics.json"))
    z = np.load(d / "pred_gene_expression.npz", allow_pickle=False)
    X = z["X"]; genes = z["genes"]; coords = z["coords_crop"]; coords_l0 = z["coords_level0"]
    spots = pd.read_csv(d / "spots.csv")
    feats = np.load(d / "img_features.npy", mmap_mode="r")
    slide = m["slide_id"]
    s = next(x for x in meta if x["slide_submitter_id"] == slide)
    c = s["crops"][0]
    out.update({
        "slide_id": slide,
        "project": s["project"],
        "n_spots": int(X.shape[0]),
        "n_genes": int(X.shape[1]),
        "shape_matches_metrics": list(X.shape) == m["shape"],
        "dtype": str(X.dtype),
        "genes_unique": bool(len(set(genes.tolist())) == len(genes)),
        "n_genes_metrics": m["n_genes"],
        "features_shape": list(feats.shape),
        "features_finite": bool(np.isfinite(feats).all()),
        "features_norm_mean": float(np.linalg.norm(np.asarray(feats[:100], dtype=np.float32), axis=1).mean()),
        "spots_csv_rows": int(len(spots)),
        "spots_rows_match": int(len(spots)) == int(X.shape[0]),
        "nan_count": int(np.isnan(X).sum()),
        "inf_count": int(np.isinf(X).sum()),
        "value_min": float(np.nanmin(X)), "value_max": float(np.nanmax(X)),
        "value_mean": float(np.nanmean(X)),
        "coords_crop_min": coords.min(axis=0).tolist(),
        "coords_crop_max": coords.max(axis=0).tolist(),
        "coords_in_crop": bool(coords[:, 0].min() >= 0 and coords[:, 0].max() <= c["saved_width"]
                               and coords[:, 1].min() >= 0 and coords[:, 1].max() <= c["saved_height"]),
        "coords_level0_min": coords_l0.min(axis=0).tolist(),
        "coords_level0_max": coords_l0.max(axis=0).tolist(),
        "coords_level0_in_slide": bool(coords_l0[:, 0].min() >= 0 and coords_l0[:, 0].max() <= s["slide_dimensions"][0]
                                       and coords_l0[:, 1].min() >= 0 and coords_l0[:, 1].max() <= s["slide_dimensions"][1]),
        "tile_tissue_frac_min": float(spots["tile_tissue_frac"].min()),
        "crop_tissue_frac_min": float(spots["crop_tissue_frac"].min()),
        "tile_mean_range": [float(spots["tile_mean"].min()), float(spots["tile_mean"].max())],
        "tile_std_range": [float(spots["tile_std"].min()), float(spots["tile_std"].max())],
        "duplicate_centers": int(len(spots) - len(spots[["center_x_crop", "center_y_crop"]].drop_duplicates())),
        "stages_s": m["stages_s"], "total_wall_s": m["total_wall_s"],
        "peak_rss_gb": m["peak_rss_gb"], "peak_gpu_alloc_gb": m.get("peak_gpu_alloc_gb"),
        "gigapath_tiles_per_s": m["gigapath_tiles_per_s"],
    })
    # h5ad check
    try:
        import anndata as ad
        a = ad.read_h5ad(d / "pred_gene_expression.h5ad")
        out["h5ad_shape"] = list(a.shape)
        out["h5ad_shape_matches"] = list(a.shape) == list(X.shape)
        out["h5ad_var_matches"] = bool(list(a.var_names) == [str(g) for g in genes])
        out["h5ad_obsm_coordinates"] = list(a.obsm["coordinates"].shape)
    except Exception as e:
        out["h5ad_error"] = f"{type(e).__name__}: {e}"
    return out


def check_rosie(result_dir, meta):
    d = Path(result_dir)
    out = {"result_dir": str(d)}
    m = json.load(open(d / "metrics.json"))
    z = np.load(d / "protein_predictions.npz", allow_pickle=False)
    X = z["X"]; centers = z["centers_crop"]; centers_l0 = z["centers_level0"]
    df = pd.read_csv(d / "protein_predictions.csv", nrows=5)
    dense = np.load(d / "protein_grid.npy", mmap_mode="r")
    slide = m["slide_id"]
    s = next(x for x in meta if x["slide_submitter_id"] == slide)
    c = s["crops"][0]
    total_cells = int(np.prod(m["grid_shape"]))
    out.update({
        "slide_id": slide,
        "project": s["project"],
        "n_patches": int(X.shape[0]),
        "n_proteins": int(X.shape[1]),
        "shape_matches_metrics": list(X.shape) == m["shape"],
        "proteins_match": m["n_proteins"] == 50,
        "dtype": str(X.dtype),
        "nan_count": int(np.isnan(X).sum()), "inf_count": int(np.isinf(X).sum()),
        "value_min": float(np.nanmin(X)), "value_max": float(np.nanmax(X)),
        "value_mean": float(np.nanmean(X)),
        "per_channel_nonfinite": int(sum(p["n_nonfinite"] for p in m["per_channel"])),
        "zero_variance_channels": [p["protein"] for p in m["per_channel"] if p["max"] - p["min"] == 0],
        "dense_grid_shape": list(dense.shape),
        "dense_nan": int(np.isnan(np.asarray(dense)).sum()),
        "dense_nan_cells_per_channel": int(np.isnan(np.asarray(dense[:, :, 0])).sum()),
        "dense_nan_expected_per_channel": total_cells - int(X.shape[0]),
        "dense_nan_ok": int(np.isnan(np.asarray(dense[:, :, 0])).sum()) == total_cells - int(X.shape[0]),
        "grid_matches_metrics": list(dense.shape) == list(m["grid_shape"]) + [50],
        "coverage": m["tissue_coverage_fraction"],
        "coords_crop_min": centers.min(axis=0).tolist(),
        "coords_crop_max": centers.max(axis=0).tolist(),
        "coords_in_crop": bool(centers[:, 0].min() >= 0 and centers[:, 0].max() <= c["saved_width"]
                               and centers[:, 1].min() >= 0 and centers[:, 1].max() <= c["saved_height"]),
        "coords_level0_min": centers_l0.min(axis=0).tolist(),
        "coords_level0_max": centers_l0.max(axis=0).tolist(),
        "coords_level0_in_slide": bool(centers_l0[:, 0].min() >= 0 and centers_l0[:, 0].max() <= s["slide_dimensions"][0]
                                       and centers_l0[:, 1].min() >= 0 and centers_l0[:, 1].max() <= s["slide_dimensions"][1]),
        "csv_columns": list(df.columns)[:8],
        "csv_has_proteins": all(p in df.columns for p in PROTEINS),
        "patch_um": m["patch_um"], "stride_um": m["stride_um"],
        "model_loading": m["model_loading"],
        "stages_s": m["stages_s"], "total_wall_s": m["total_wall_s"],
        "peak_rss_gb": m["peak_rss_gb"], "peak_gpu_alloc_gb": m.get("peak_gpu_alloc_gb"),
    })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/path/to/histoviriomics/analysis/R2.5_validation/tcga_pilot")
    ap.add_argument("--slides", nargs="*", default=None)
    args = ap.parse_args()
    root = Path(args.root)
    meta = json.load(open(root / "tissue_crops/crop_meta_all.json"))
    results = {"stpath": [], "rosie": []}
    for sub in ("stpath_pilot", "rosie_pilot"):
        rdir = root / sub / "results"
        if not rdir.exists():
            continue
        for d in sorted(rdir.iterdir()):
            if not d.is_dir():
                continue
            if args.slides and d.name not in args.slides:
                continue
            if (d / "pred_gene_expression.npz").exists():
                results["stpath"].append(check_stpath(d, meta))
            elif (d / "protein_predictions.npz").exists():
                results["rosie"].append(check_rosie(d, meta))
    # cross-checks
    projects = {r["project"] for r in results["stpath"] + results["rosie"]}
    results["summary"] = {
        "n_stpath_runs": len(results["stpath"]),
        "n_rosie_runs": len(results["rosie"]),
        "projects": sorted(projects),
        "single_cancer_type_ok": projects <= {"TCGA-BRCA"},
        "all_stpath_finite": all(r["nan_count"] == 0 and r["inf_count"] == 0 for r in results["stpath"]),
        "all_rosie_finite": all(r["nan_count"] == 0 and r["inf_count"] == 0 for r in results["rosie"]),
        "all_coords_in_bounds": all(r["coords_in_crop"] and r["coords_level0_in_slide"]
                                    for r in results["stpath"] + results["rosie"]),
    }
    with open(root / "VERIFY.json", "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
