#!/usr/bin/env python
"""ROSIE on a cropped pan-cancer tissue component.

Pan-cancer: project/cancer_type are taken from the cohort row recorded in
crop_meta_all.json (e.g. TCGA-KIRC -> project=TCGA-KIRC, cancer_type=KIRC).

Pipeline:
  crop TIFF @ ~0.5 um/px -> overlapping 128-px patches every `--stride` px
  (default 64) -> patch must overlap the curated tissue mask (default >=0.5)
  -> ConvNeXt-Small (ROSIE checkpoint, 50 protein outputs) -> per-patch raw
  protein predictions -> coordinates mapped back to crop and source level-0
  pixels -> dense grid map at stride resolution (NaN for non-tissue).

The official evaluate.py blends predictions with a Python per-patch loop at
stride 4, which is infeasible for a 27k x 20k crop. This pilot keeps the raw
per-patch predictions and a stride-resolution grid; no smoothing/blending is
applied. That is deliberate and reported in metrics.json.

Outputs under <out-root>/results/<slide_id>/comp<component_id>/:
  protein_predictions.csv     patch id, coords, tissue fraction, 50 proteins
  protein_predictions.npz     X, centres, grid indices
  protein_grid.npy            50-channel stride grid (NaN off tissue)
  metrics.json                runtime, memory, shapes, component_id
  qc/protein_montage.png      channel montage

--component-id selects the crop entry with that component_id in
crop_meta.json (required in production).  When omitted the first crop is
used, which keeps the single-component pilot behaviour.
"""
import argparse
import gc
import json
import logging
import os
import resource
import sys
import threading
import time
from pathlib import Path

import numpy as np

Image = None

PROTEINS = [
    "DAPI", "CD45", "CD68", "CD14", "PD1", "FoxP3", "CD8", "HLA-DR", "PanCK",
    "CD3e", "CD4", "aSMA", "CD31", "Vimentin", "CD45RO", "Ki67", "CD20",
    "CD11c", "Podoplanin", "PDL1", "GranzymeB", "CD38", "CD141", "CD21",
    "CD163", "BCL2", "LAG3", "EpCAM", "CD44", "ICOS", "GATA3", "Gal3",
    "CD39", "CD34", "TIGIT", "ECad", "CD40", "VISTA", "HLA-A", "MPO",
    "PCNA", "ATM", "TP63", "IFNg", "Keratin8/18", "IDO1", "CD79a", "HLA-E",
    "CollagenIV", "CD66",
]


def cancer_type_from_project(project, organ=None):
    """Derive the TCGA cancer type from the cohort project (TCGA-KIRC -> KIRC)."""
    if project:
        project = str(project).strip()
        if project.startswith("TCGA-") and "-" in project:
            return project.split("-", 1)[1]
        return project
    return organ or ""


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slide-id", required=True)
    ap.add_argument("--component-id", type=int, default=None,
                    help="crop component_id from crop_meta.json (production: required); "
                         "default: first crop (backward compatible)")
    ap.add_argument("--crops-root", default="/path/to/histoviriomics/analysis/R2.5_validation/tcga_pilot/tissue_crops")
    ap.add_argument("--out-root", default="/path/to/histoviriomics/analysis/R2.5_validation/tcga_pilot/rosie_pilot")
    ap.add_argument("--meta-json", default=None)
    ap.add_argument("--model", default="/path/to/data/raw_data/CZ/rosie-main/rosie-main/best_model_single.pth")
    ap.add_argument("--patch", type=int, default=128)
    ap.add_argument("--stride", type=int, default=64)
    ap.add_argument("--tissue-min", type=float, default=0.5)
    ap.add_argument("--blank-mean", type=float, default=235.0)
    ap.add_argument("--blank-std", type=float, default=8.0)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--gpu", type=int, default=1)
    return ap.parse_args()


class RunStats:
    def __init__(self):
        self.t0 = time.time()
        self.stages = {}
        self.peak_rss_gb = 0.0
        self._stop = threading.Event()

    def start_rss(self):
        try:
            import psutil
            proc = psutil.Process(os.getpid())
            def loop():
                while not self._stop.is_set():
                    try:
                        self.peak_rss_gb = max(self.peak_rss_gb, proc.memory_info().rss / 1e9)
                    except Exception:
                        pass
                    self._stop.wait(0.5)
            threading.Thread(target=loop, daemon=True).start()
        except Exception:
            pass

    def stop_rss(self):
        self._stop.set()
        if self.peak_rss_gb == 0.0:
            self.peak_rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
        self.peak_rss_gb = max(self.peak_rss_gb,
                               resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)

    def stage(self, name, seconds):
        self.stages[name] = round(float(seconds), 3)


def setup_logging(out_dir, out_root, slide_id, component_id):
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = Path(out_root) / "logs" / f"run_rosie_{slide_id}.comp{component_id}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(log_path, mode="w")])
    return logging.getLogger("rosie_pilot")


def load_crop_entry(meta_json, slide_id, component_id=None):
    """Return (slide entry, crop entry) for --component-id (first crop if None)."""
    meta = json.load(open(meta_json))
    entry = None
    for s in meta:
        if s["slide_submitter_id"] == slide_id:
            entry = s
            break
    if entry is None:
        raise KeyError(f"{slide_id} not in {meta_json}")
    crops = entry.get("crops") or []
    if not crops:
        raise KeyError(f"{slide_id}: no crops in {meta_json}")
    if component_id is None:
        return entry, crops[0]
    available = [int(c["component_id"]) for c in crops]
    for c in crops:
        if int(c["component_id"]) == int(component_id):
            return entry, c
    raise KeyError(
        f"{slide_id}: component_id={component_id} not in {meta_json}; "
        f"available component_ids={available}")


def mask_fraction(mask, sx, sy, x0, y0, w, h):
    xm0 = int(np.floor(x0 / sx)); xm1 = int(np.ceil((x0 + w) / sx))
    ym0 = int(np.floor(y0 / sy)); ym1 = int(np.ceil((y0 + h) / sy))
    xm0 = max(0, min(xm0, mask.shape[1])); xm1 = max(xm0 + 1, min(xm1, mask.shape[1]))
    ym0 = max(0, min(ym0, mask.shape[0])); ym1 = max(ym0 + 1, min(ym1, mask.shape[0]))
    sub = mask[ym0:ym1, xm0:xm1]
    return float(sub.mean()) if sub.size else 0.0


def build_grid(rgb, mask, sx, sy, args, log):
    H, W = rgb.shape[:2]
    ph = args.patch // 2
    xs = list(range(ph, W - ph + 1, args.stride))
    ys = list(range(ph, H - ph + 1, args.stride))
    log.info("grid centers: %d x %d = %d patches (stride=%d, patch=%d)",
             len(xs), len(ys), len(xs) * len(ys), args.stride, args.patch)
    recs = []
    n_tissue = 0
    for j, cy in enumerate(ys):
        for i, cx in enumerate(xs):
            x0, y0 = cx - ph, cy - ph
            frac = mask_fraction(mask, sx, sy, x0, y0, args.patch, args.patch)
            if frac < args.tissue_min:
                continue
            n_tissue += 1
            patch = rgb[y0:y0 + args.patch, x0:x0 + args.patch]
            mean = float(patch.mean()); std = float(patch.std())
            if mean >= args.blank_mean and std < args.blank_std:
                continue
            recs.append((j, i, cx, cy, frac, mean, std))
    log.info("patches passed tissue>=%.2f: %d; kept after blank filter: %d",
             args.tissue_min, n_tissue, len(recs))
    return np.asarray(recs, dtype=np.float64), len(xs), len(ys)


def load_model(model_path, log):
    import torch
    import torch.nn as nn
    from torchvision import models
    model = models.convnext_small(weights=None)
    model.classifier[2] = nn.Linear(model.classifier[2].in_features, 50)
    ck = torch.load(model_path, map_location="cpu", weights_only=False)
    sd = ck["model_state_dict"] if isinstance(ck, dict) and "model_state_dict" in ck else ck
    prefix = sum(k.startswith("module.") for k in sd)
    sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=True)
    model.eval().to(0)
    log.info("ROSIE checkpoint loaded: keys=%d, module-prefixed=%d, missing=%d, unexpected=%d",
             len(sd), prefix, len(missing), len(unexpected))
    n_params = sum(p.numel() for p in model.parameters())
    return model, {"checkpoint_keys": len(sd), "module_prefix_keys": int(prefix),
                   "missing_keys": len(missing), "unexpected_keys": len(unexpected),
                   "n_params_m": round(n_params / 1e6, 3)}


def run_model(rgb, recs, args, model, log, stats):
    import torch
    import torch.nn.functional as F

    MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    ph = args.patch // 2
    n = len(recs)
    X = np.empty((n, 50), dtype=np.float32)
    t0 = time.time()
    with torch.inference_mode():
        for start in range(0, n, args.batch):
            end = min(n, start + args.batch)
            crops = np.empty((end - start, args.patch, args.patch, 3), dtype=np.uint8)
            for i, r in enumerate(recs[start:end]):
                cx, cy = int(r[2]), int(r[3])
                crops[i] = rgb[cy - ph:cy + ph, cx - ph:cx + ph]
            # Resize on the GPU: CPU bilinear resize of 128 patches is the
            # bottleneck (~70 patches/s); GPU resize keeps the ConvNeXt fed.
            xb = torch.from_numpy(crops).permute(0, 3, 1, 2).to(0, non_blocking=True)
            xb = xb.float().div_(255.0)
            xb = F.interpolate(xb, size=(224, 224), mode="bilinear",
                               align_corners=False, antialias=True)
            xb = (xb - MEAN.to(0)) / STD.to(0)
            out = model(xb)
            X[start:end] = out.float().cpu().numpy()
            if (start // args.batch) % 100 == 0:
                log.info("ROSIE patches %d/%d (%.1f patches/s)", end, n, end / (time.time() - t0))
            del xb, out, crops
    stats.stage("rosie_inference_s", time.time() - t0)
    log.info("ROSIE inference done: %.1fs (%.1f patches/s)", time.time() - t0, n / (time.time() - t0))
    gc.collect(); torch.cuda.empty_cache()
    return X


def save_outputs(out_dir, recs, X, n_x, n_y, crop, slide_entry, args, slide_id,
                 component_id, model_meta, stats, log):
    import pandas as pd

    n = len(recs)
    center_x = recs[:, 2]
    center_y = recs[:, 3]
    ds = float(crop["downsample_from_level0"])
    level0_x = float(crop["x0"]) + center_x * ds + 0.5
    level0_y = float(crop["y0"]) + center_y * ds + 0.5
    spot_ids = [f"patch_{i:06d}" for i in range(n)]

    df = pd.DataFrame({
        "patch_id": spot_ids,
        "grid_row": recs[:, 0].astype(int), "grid_col": recs[:, 1].astype(int),
        "center_x_crop": center_x, "center_y_crop": center_y,
        "center_x_level0": level0_x, "center_y_level0": level0_y,
        "patch_tissue_frac": recs[:, 4],
        "patch_mean": recs[:, 5], "patch_std": recs[:, 6],
    })
    for k, p in enumerate(PROTEINS):
        df[p] = X[:, k]
    df.to_csv(out_dir / "protein_predictions.csv", index=False)

    dense = np.full((n_y, n_x, 50), np.nan, dtype=np.float32)
    dense[recs[:, 0].astype(int), recs[:, 1].astype(int), :] = X
    np.save(out_dir / "protein_grid.npy", dense)
    try:
        import tifffile
        tifffile.imwrite(out_dir / "protein_grid_50ch.tiff",
                         np.moveaxis(dense, -1, 0), photometric="minisblack")
    except Exception as e:
        log.warning("TIFF write failed: %s", e)

    np.savez_compressed(out_dir / "protein_predictions.npz", X=X,
                        centers_crop=np.stack([center_x, center_y], axis=1).astype(np.float32),
                        centers_level0=np.stack([level0_x, level0_y], axis=1).astype(np.float32),
                        grid_row=recs[:, 0].astype(np.int32), grid_col=recs[:, 1].astype(np.int32),
                        tissue_frac=recs[:, 4].astype(np.float32),
                        proteins=np.array(PROTEINS), patch=args.patch, stride=args.stride,
                        grid_shape=np.array([n_y, n_x]))

    finite = np.isfinite(X)
    project = (slide_entry or {}).get("project") or crop.get("project") or ""
    organ = (slide_entry or {}).get("organ") or crop.get("organ") or ""
    per_ch = []
    for k, p in enumerate(PROTEINS):
        col = X[:, k]
        per_ch.append({"protein": p, "min": float(col.min()), "max": float(col.max()),
                       "mean": float(col.mean()), "std": float(col.std()),
                       "p01": float(np.percentile(col, 1)), "p99": float(np.percentile(col, 99)),
                       "n_nonfinite": int((~np.isfinite(col)).sum())})
    metrics = {
        "slide_id": slide_id,
        "component_id": int(component_id),
        "project": project,
        "cancer_type": cancer_type_from_project(project, organ),
        "organ": organ,
        "model": "ROSIE ConvNeXt-Small (best_model_single.pth), 50 protein channels",
        "patch_px": args.patch, "stride_px": args.stride, "input_resize_px": 224,
        "crop_mpp": crop["microns_per_pixel"], "level0_mpp": crop["level0_microns_per_pixel"],
        "patch_um": round(args.patch * crop["microns_per_pixel"], 2),
        "stride_um": round(args.stride * crop["microns_per_pixel"], 2),
        "crop_size": [crop["saved_width"], crop["saved_height"]],
        "crop_level0_x0y0": [crop["x0"], crop["y0"]],
        "n_patches": int(X.shape[0]), "n_proteins": int(X.shape[1]),
        "shape": list(X.shape), "dtype": str(X.dtype),
        "grid_shape": [int(n_y), int(n_x)],
        "tissue_coverage_fraction": round(n / float(n_x * n_y), 4),
        "n_nonfinite": int((~finite).sum()), "nan_count": int(np.isnan(X).sum()),
        "inf_count": int(np.isinf(X).sum()),
        "value_min": float(X.min()), "value_max": float(X.max()),
        "value_mean": float(X.mean()),
        "coords_crop_min": [float(center_x.min()), float(center_y.min())],
        "coords_crop_max": [float(center_x.max()), float(center_y.max())],
        "coords_level0_min": [float(level0_x.min()), float(level0_y.min())],
        "coords_level0_max": [float(level0_x.max()), float(level0_y.max())],
        "model_loading": model_meta,
        "stages_s": stats.stages,
        "peak_rss_gb": round(stats.peak_rss_gb, 2),
        "notes": "Raw per-patch predictions, no blending/smoothing. Dense grid has NaN for non-tissue patches.",
        "per_channel": per_ch,
    }
    try:
        import torch
        metrics["peak_gpu_alloc_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    except Exception:
        pass
    metrics["total_wall_s"] = round(time.time() - stats.t0, 1)
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    return metrics


def save_qc(dense, out_dir, slide_id, log):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        qc = out_dir / "qc"
        qc.mkdir(parents=True, exist_ok=True)
        show = ["DAPI", "PanCK", "CD45", "CD8", "Ki67", "Vimentin"]
        fig, axes = plt.subplots(2, 3, figsize=(15, 9))
        for ax, p in zip(axes.ravel(), show):
            ch = dense[:, :, PROTEINS.index(p)]
            vmin, vmax = np.nanpercentile(ch, [1, 99])
            ax.imshow(ch, cmap="magma", vmin=vmin, vmax=vmax)
            ax.set_title(p); ax.axis("off")
        fig.suptitle(f"{slide_id}: ROSIE predicted protein (stride grid)")
        fig.tight_layout()
        fig.savefig(qc / "protein_montage.png", dpi=120, bbox_inches="tight")
        plt.close(fig)
        log.info("QC montage written")
    except Exception as e:
        log.warning("QC figure failed: %s", e)


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    global Image
    from PIL import Image as _Image
    Image = _Image
    Image.MAX_IMAGE_PIXELS = None

    out_dir = Path(args.out_root) / "results" / args.slide_id
    stats = RunStats(); stats.start_rss()
    meta_json = args.meta_json or os.path.join(args.crops_root, "crop_meta_all.json")
    entry, crop = load_crop_entry(meta_json, args.slide_id, args.component_id)
    component_id = int(crop["component_id"])
    out_dir = out_dir / f"comp{component_id}"
    log = setup_logging(out_dir, args.out_root, args.slide_id, component_id)
    crop_tif = os.path.join(args.crops_root, crop["file"])
    mask_png = os.path.join(args.crops_root, crop["mask_file"])
    log.info("slide=%s project=%s organ=%s component_id=%d",
             args.slide_id, entry.get("project"), entry.get("organ"), component_id)
    log.info("crop %dx%d mpp=%.4f", crop["saved_width"], crop["saved_height"], crop["microns_per_pixel"])

    t0 = time.time()
    rgb = np.asarray(Image.open(crop_tif).convert("RGB"))
    stats.stage("load_crop_s", time.time() - t0)
    log.info("crop loaded %s in %.1fs", rgb.shape, time.time() - t0)

    m = np.asarray(Image.open(mask_png).convert("L")) > 0
    sx = crop["saved_width"] / m.shape[1]; sy = crop["saved_height"] / m.shape[0]
    log.info("mask %s scale=(%.3f, %.3f)", m.shape, sx, sy)

    t0 = time.time()
    recs, n_x, n_y = build_grid(rgb, m, sx, sy, args, log)
    stats.stage("tiling_s", time.time() - t0)
    if len(recs) == 0:
        raise RuntimeError("no patches passed tissue filtering")

    t0 = time.time()
    model, model_meta = load_model(args.model, log)
    stats.stage("load_model_s", time.time() - t0)
    X = run_model(rgb, recs, args, model, log, stats)
    del model; gc.collect()

    t0 = time.time()
    metrics = save_outputs(out_dir, recs, X, n_x, n_y, crop, entry, args, args.slide_id,
                           component_id, model_meta, stats, log)
    stats.stage("save_s", time.time() - t0)
    # recompute metrics after save so stages/total are complete
    metrics["stages_s"] = stats.stages
    metrics["total_wall_s"] = round(time.time() - stats.t0, 1)
    stats.stop_rss()
    metrics["peak_rss_gb"] = round(stats.peak_rss_gb, 2)
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    dense = np.load(out_dir / "protein_grid.npy", mmap_mode="r")
    save_qc(np.array(dense), out_dir, args.slide_id, log)
    log.info("DONE %s comp%d: X=%s nonfinite=%d min=%.4f max=%.4f peak_rss=%.1fGB total=%.1fs",
             args.slide_id, component_id, X.shape, metrics["n_nonfinite"],
             metrics["value_min"], metrics["value_max"], metrics["peak_rss_gb"],
             metrics["total_wall_s"])


if __name__ == "__main__":
    main()
