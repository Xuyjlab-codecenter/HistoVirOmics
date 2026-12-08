#!/usr/bin/env python
"""STPath on a cropped pan-cancer tissue component.

Pipeline (pan-cancer, one organ token per slide):
  crop TIFF @ 0.5 um/px -> grid of 224-px crops (stride 224) -> central
  112-px tile must be completely inside the curated tissue mask -> 112-px
  image tile (224 crop resized 112, the local "database" convention) ->
  prov-gigapath tile encoder (1536-d) -> STPath STFM (organ / Visium) ->
  log1p gene expression per spot.

Outputs under <out-root>/results/<slide_id>/comp<component_id>/:
  pred_gene_expression.h5ad   X = spots x genes (log1p), obsm coords
  pred_gene_expression.npz    X, genes, crop/level0 coords
  spots.csv                   spot id, tile/crop coords, mask fractions
  img_features.npy            gigapath features (spots x 1536)
  metrics.json                runtime, memory, shapes, finite checks,
                              component_id
  qc/                         tile contact sheet + spot overlay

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

Image = None  # imported after MAX_IMAGE_PIXELS is relaxed


# STPath's organ tokenizer (stpath/utils/constants.py, organ_align_mapping)
# only has the lowercase keys "colon" and "stomach"; the capitalized forms
# "Colon" and "Stomach" silently align to "<pad>" (token id 0).  Normalize the
# cohort vocabulary to the tokenizer's keys in this caller, not in the model
# code.  The other pan-cancer organs are already valid capitalized keys.
ORGAN_TOKEN_ALIASES = {
    "Colon": "colon",
    "Stomach": "stomach",
}


def normalize_organ_token(organ):
    """Return the key STPath's organ tokenizer understands for a cohort organ."""
    if organ is None:
        return organ
    organ = str(organ).strip()
    if organ in ORGAN_TOKEN_ALIASES:
        return ORGAN_TOKEN_ALIASES[organ]
    low = organ.lower()
    if low in ("colon", "stomach"):
        return low
    return organ


def cancer_type_from_project(project, organ=None):
    """Derive the TCGA cancer type from the cohort project (TCGA-KIRC -> KIRC)."""
    if project:
        project = str(project).strip()
        if project.startswith("TCGA-") and "-" in project:
            return project.split("-", 1)[1]
        return project
    # Fallback when a caller supplies only an organ label.
    return {"colon": "COAD", "stomach": "STAD"}.get(
        normalize_organ_token(organ or ""), organ or "")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slide-id", required=True)
    ap.add_argument("--component-id", type=int, default=None,
                    help="crop component_id from crop_meta.json (production: required); "
                         "default: first crop (backward compatible)")
    ap.add_argument("--crops-root", default="/path/to/histoviriomics/analysis/R2.5_validation/tcga_pilot/tissue_crops")
    ap.add_argument("--out-root", default="/path/to/histoviriomics/analysis/R2.5_validation/tcga_pilot/stpath_pilot")
    ap.add_argument("--meta-json", default=None, help="crop_meta_all.json (default: <crops-root>/crop_meta_all.json)")
    ap.add_argument("--tile", type=int, default=112, help="model tile size (px at crop resolution)")
    ap.add_argument("--crop", type=int, default=224, help="saved crop size (px at crop resolution)")
    ap.add_argument("--stride", type=int, default=224, help="grid stride (px at crop resolution)")
    ap.add_argument("--tile-tissue-min", type=float, default=1.0, help="min tissue fraction of central tile")
    ap.add_argument("--crop-tissue-min", type=float, default=0.5, help="min tissue fraction of 224 crop")
    ap.add_argument("--blank-mean", type=float, default=235.0, help="skip tile if mean>=this and std<blank-std")
    ap.add_argument("--blank-std", type=float, default=8.0)
    ap.add_argument("--batch", type=int, default=64, help="gigapath batch size")
    ap.add_argument("--chunk", type=int, default=4000, help="STFM spots per forward chunk")
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--organ", default="Breast",
                    help="cohort organ label; Colon/Stomach are normalized to the "
                         "tokenizer's lowercase keys")
    ap.add_argument("--tech", default="Visium")
    return ap.parse_args()


class RunStats:
    def __init__(self):
        self.t0 = time.time()
        self.stages = {}
        self.peak_rss_gb = 0.0
        self._stop = threading.Event()
        self._thread = None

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
            self._thread = threading.Thread(target=loop, daemon=True)
            self._thread.start()
        except Exception:
            pass

    def stop_rss(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        self.peak_rss_gb = max(self.peak_rss_gb,
                               resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)

    def stage(self, name, seconds):
        self.stages[name] = round(float(seconds), 3)


def setup_logging(out_dir, out_root, slide_id, component_id):
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = Path(out_root) / "logs" / f"run_stpath_{slide_id}.comp{component_id}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fmt = "%(asctime)s %(levelname)s %(message)s"
    logging.basicConfig(level=logging.INFO, format=fmt,
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(log_path, mode="w")])
    return logging.getLogger("stpath_pilot")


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


def tissue_mask_for_crop(mask_path, saved_w, saved_h):
    m = np.asarray(Image.open(mask_path).convert("L")) > 0
    sx = saved_w / m.shape[1]
    sy = saved_h / m.shape[0]
    return m, sx, sy


def mask_fraction(mask, sx, sy, x0, y0, w, h):
    xm0 = int(np.floor(x0 / sx)); xm1 = int(np.ceil((x0 + w) / sx))
    ym0 = int(np.floor(y0 / sy)); ym1 = int(np.ceil((y0 + h) / sy))
    xm0 = max(0, min(xm0, mask.shape[1])); xm1 = max(xm0 + 1, min(xm1, mask.shape[1]))
    ym0 = max(0, min(ym0, mask.shape[0])); ym1 = max(ym0 + 1, min(ym1, mask.shape[0]))
    sub = mask[ym0:ym1, xm0:xm1]
    return float(sub.mean()) if sub.size else 0.0


def build_spots(rgb, mask, sx, sy, args, log):
    H, W = rgb.shape[:2]
    half = args.tile // 2
    spots = []
    n_grid = 0
    n_tile_ok = 0
    for y in range(0, H - args.crop + 1, args.stride):
        for x in range(0, W - args.crop + 1, args.stride):
            n_grid += 1
            tx, ty = x + (args.crop - args.tile) // 2, y + (args.crop - args.tile) // 2
            tile_frac = mask_fraction(mask, sx, sy, tx, ty, args.tile, args.tile)
            if tile_frac < args.tile_tissue_min:
                continue
            n_tile_ok += 1
            crop_frac = mask_fraction(mask, sx, sy, x, y, args.crop, args.crop)
            if crop_frac < args.crop_tissue_min:
                continue
            tile = rgb[ty:ty + args.tile, tx:tx + args.tile]
            mean = float(tile.mean())
            std = float(tile.std())
            if mean >= args.blank_mean and std < args.blank_std:
                continue
            spots.append((x, y, tx, ty, tile_frac, crop_frac, mean, std))
    log.info("grid=%d, central-tile-inside-tissue=%d, kept after crop/blank filters=%d",
             n_grid, n_tile_ok, len(spots))
    arr = np.asarray(spots, dtype=np.float64)
    return arr


def extract_features(rgb, spots, args, log, stats):
    import torch
    import torch.nn.functional as F
    import timm

    TILE = args.tile
    CROP = args.crop
    MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    def make_encoder():
        model = timm.create_model(
            "vit_giant_patch14_dinov2", img_size=TILE, in_chans=3, patch_size=16,
            embed_dim=1536, depth=40, num_heads=24, init_values=1e-5,
            mlp_ratio=5.33334, num_classes=0)
        ckpt_path = "/path/to/models/STPath-main/pretrained_weights/gigapath/pytorch_model.bin"
        ckpt = torch.load(ckpt_path, map_location="cpu")
        sd = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
        sd = {k.replace("module.", ""): v for k, v in sd.items()}
        if model.pos_embed.shape != sd["pos_embed"].shape:
            pe = sd["pos_embed"][:, 1:, :]
            side = int(pe.shape[1] ** 0.5)
            pe = pe.reshape(1, side, side, 1536).permute(0, 3, 1, 2)
            pe = F.interpolate(pe, size=(TILE // 16, TILE // 16), mode="bicubic", align_corners=False)
            pe = pe.permute(0, 2, 3, 1).reshape(1, -1, 1536)
            sd["pos_embed"] = torch.cat([sd["pos_embed"][:, :1, :], pe], dim=1)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if missing or unexpected:
            raise RuntimeError(f"gigapath checkpoint mismatch: missing={missing[:3]} unexpected={unexpected[:3]}")
        model.eval().to(0)
        return model

    t0 = time.time()
    log.info("loading prov-gigapath tile encoder (4.54 GB checkpoint)...")
    encoder = make_encoder()
    stats.stage("load_gigapath_s", time.time() - t0)
    log.info("gigapath loaded in %.1fs", time.time() - t0)

    n = len(spots)
    feats = np.empty((n, 1536), dtype=np.float32)
    t0 = time.time()
    for start in range(0, n, args.batch):
        end = min(n, start + args.batch)
        batch_spots = spots[start:end]
        crops = np.empty((end - start, CROP, CROP, 3), dtype=np.uint8)
        for i, s in enumerate(batch_spots):
            x, y = int(s[0]), int(s[1])
            crops[i] = rgb[y:y + CROP, x:x + CROP]
        xb = torch.from_numpy(crops).permute(0, 3, 1, 2).float().div_(255.0)
        xb = F.interpolate(xb, size=(TILE, TILE), mode="bilinear", align_corners=False, antialias=True)
        xb = (xb - MEAN) / STD
        xb = xb.to(0, non_blocking=True)
        with torch.inference_mode():
            fb = encoder(xb)
        feats[start:end] = fb.float().cpu().numpy()
        if (start // args.batch) % 20 == 0:
            log.info("features %d/%d (%.1f tiles/s)", end, n, end / (time.time() - t0))
        del xb, fb, crops
    stats.stage("gigapath_features_s", time.time() - t0)
    log.info("gigapath features done: %.1fs (%.1f tiles/s)", time.time() - t0, n / (time.time() - t0))
    del encoder
    gc.collect()
    torch.cuda.empty_cache()
    return feats


def run_stfm(coords, feats, args, log, stats):
    import torch
    import anndata as ad

    ROOT = "/path/to/models/STPath-main"
    stub = str(Path(__file__).resolve().parent / "_stubs")
    if stub not in sys.path:
        sys.path.insert(0, stub)
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    from stpath.app.pipeline.inference import STPathInference
    from stpath.data.dataset import rescale_coords

    gene_voc = os.path.join(ROOT, "utils_data/symbol2ensembl.json")
    model_path = os.path.join(ROOT, "pretrained_weights/stpath/stfm.pth")
    gene_csv = os.path.join(ROOT, "gene_st.csv")
    import pandas as pd
    df = pd.read_csv(gene_csv)
    raw_genes = df[df.columns[1]].dropna().unique().tolist()
    voc = set(json.load(open(gene_voc)).keys())
    genes = [g for g in raw_genes if g in voc]
    log.info("genes: %d in gene_st.csv, %d valid in STPath vocab", len(raw_genes), len(genes))

    t0 = time.time()
    agent = STPathInference(gene_voc, model_path, device=0)
    stats.stage("load_stfm_s", time.time() - t0)
    log.info("STFM loaded in %.1fs", time.time() - t0)

    c_all = rescale_coords(torch.from_numpy(coords.astype(np.float32))).numpy()
    agent._normalize_coords = lambda c: c
    preds = []
    t0 = time.time()
    n = len(coords)
    for start in range(0, n, args.chunk):
        end = min(n, start + args.chunk)
        log.info("STFM chunk %d-%d / %d", start, end, n)
        adata = agent.inference(
            coords=c_all[start:end], img_features=feats[start:end],
            organ_type=args.organ, tech_type=args.tech, save_gene_names=genes)
        preds.append(np.asarray(adata.X, dtype=np.float32))
        del adata
        gc.collect()
        torch.cuda.empty_cache()
    X = np.vstack(preds)
    stats.stage("stfm_inference_s", time.time() - t0)
    log.info("STFM inference done: %.1fs, X=%s", time.time() - t0, X.shape)
    return X, genes, c_all


def save_qc(rgb, spots, out_dir, slide_id, log):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        qc = out_dir / "qc"
        qc.mkdir(parents=True, exist_ok=True)
        # contact sheet of 12 kept tiles (224 crops)
        rng = np.random.default_rng(20261117)
        idx = rng.choice(len(spots), size=min(12, len(spots)), replace=False)
        fig, axes = plt.subplots(3, 4, figsize=(12, 9))
        for ax in axes.ravel():
            ax.axis("off")
        for ax, i in zip(axes.ravel(), idx):
            x, y = int(spots[i, 0]), int(spots[i, 1])
            ax.imshow(rgb[y:y + 224, x:x + 224])
            ax.set_title(f"spot {i}", fontsize=8)
        fig.tight_layout()
        fig.savefig(qc / "tile_contact_sheet.png", dpi=120, bbox_inches="tight")
        plt.close(fig)
        # spot centers on a downsampled crop
        step = max(1, int(max(rgb.shape[:2]) / 1200))
        small = rgb[::step, ::step]
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.imshow(small)
        cx = (spots[:, 0] + 112) / step
        cy = (spots[:, 1] + 112) / step
        ax.scatter(cx, cy, s=1, c="red", alpha=0.5, linewidths=0)
        ax.set_title(f"{slide_id}: {len(spots)} STPath spots")
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(qc / "spot_overlay.png", dpi=120, bbox_inches="tight")
        plt.close(fig)
        log.info("QC figures written")
    except Exception as e:
        log.warning("QC figure failed: %s", e)


def main():
    args = parse_args()
    organ_input = args.organ
    args.organ = normalize_organ_token(args.organ)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    global Image
    from PIL import Image as _Image
    Image = _Image
    Image.MAX_IMAGE_PIXELS = None

    out_dir = Path(args.out_root) / "results" / args.slide_id
    stats = RunStats()
    stats.start_rss()
    meta_json = args.meta_json or os.path.join(args.crops_root, "crop_meta_all.json")
    entry, crop = load_crop_entry(meta_json, args.slide_id, args.component_id)
    component_id = int(crop["component_id"])
    out_dir = out_dir / f"comp{component_id}"
    log = setup_logging(out_dir, args.out_root, args.slide_id, component_id)
    crop_tif = os.path.join(args.crops_root, crop["file"])
    mask_png = os.path.join(args.crops_root, crop["mask_file"])
    log.info("slide=%s project=%s component_id=%d crop=%s",
             args.slide_id, entry.get("project"), component_id, crop_tif)
    log.info("organ token: cohort=%r -> STPath=%r; tech=%r",
             organ_input, args.organ, args.tech)
    log.info("crop saved=%dx%d mpp=%.4f level0_mpp=%.4f downsample=%s",
             crop["saved_width"], crop["saved_height"], crop["microns_per_pixel"],
             crop["level0_microns_per_pixel"], crop["downsample_from_level0"])
    log.info("grid: tile=%d crop=%d stride=%d", args.tile, args.crop, args.stride)

    t0 = time.time()
    rgb = np.asarray(Image.open(crop_tif).convert("RGB"))
    stats.stage("load_crop_s", time.time() - t0)
    log.info("crop loaded %s in %.1fs", rgb.shape, time.time() - t0)

    mask, sx, sy = tissue_mask_for_crop(mask_png, crop["saved_width"], crop["saved_height"])
    log.info("mask %s, mask scale=(%.3f, %.3f) crop-px per mask-px", mask.shape, sx, sy)

    t0 = time.time()
    spots = build_spots(rgb, mask, sx, sy, args, log)
    stats.stage("tiling_s", time.time() - t0)
    if len(spots) == 0:
        raise RuntimeError("no spots passed tissue filtering")

    # spot-level metadata
    center_x = spots[:, 0] + args.crop / 2.0
    center_y = spots[:, 1] + args.crop / 2.0
    ds = float(crop["downsample_from_level0"])
    level0_x = float(crop["x0"]) + center_x * ds + 0.5
    level0_y = float(crop["y0"]) + center_y * ds + 0.5

    feats = extract_features(rgb, spots, args, log, stats)
    np.save(out_dir / "img_features.npy", feats)

    coords = np.stack([center_x, center_y], axis=1).astype(np.float32)
    X, genes, c_norm = run_stfm(coords, feats, args, log, stats)

    t0 = time.time()
    finite = np.isfinite(X)
    project = entry.get("project") or crop.get("project") or ""
    organ_cohort = entry.get("organ") or crop.get("organ") or organ_input
    stats_dict = {
        "slide_id": args.slide_id,
        "component_id": component_id,
        "project": project,
        "cancer_type": cancer_type_from_project(project, organ_cohort),
        "organ": args.organ,
        "organ_input": organ_input,
        "organ_cohort": organ_cohort,
        "tech": args.tech,
        "tile_px": args.tile, "crop_px": args.crop, "stride_px": args.stride,
        "crop_mpp": crop["microns_per_pixel"],
        "level0_mpp": crop["level0_microns_per_pixel"],
        "crop_size": [crop["saved_width"], crop["saved_height"]],
        "crop_level0_x0y0": [crop["x0"], crop["y0"]],
        "n_spots": int(X.shape[0]),
        "n_genes": int(X.shape[1]),
        "shape": list(X.shape),
        "dtype": str(X.dtype),
        "n_nonfinite": int((~finite).sum()),
        "nan_count": int(np.isnan(X).sum()),
        "inf_count": int(np.isinf(X).sum()),
        "value_min": float(np.nanmin(X)),
        "value_max": float(np.nanmax(X)),
        "value_mean": float(np.nanmean(X)),
        "value_p01": float(np.nanpercentile(X, 1)),
        "value_p99": float(np.nanpercentile(X, 99)),
        "n_zero_or_negative": int((X <= 0).sum()),
        "coords_crop_min": [float(center_x.min()), float(center_y.min())],
        "coords_crop_max": [float(center_x.max()), float(center_y.max())],
        "coords_level0_min": [float(level0_x.min()), float(level0_y.min())],
        "coords_level0_max": [float(level0_x.max()), float(level0_y.max())],
        "tissue_tile_frac_min": float(spots[:, 4].min()),
        "crop_tissue_frac_min": float(spots[:, 5].min()),
        "stages_s": stats.stages,
        "gigapath_tiles_per_s": round(len(spots) / stats.stages["gigapath_features_s"], 2),
        "peak_rss_gb": round(stats.peak_rss_gb, 2),
    }
    try:
        import torch
        stats_dict["peak_gpu_alloc_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    except Exception:
        pass

    # files
    spot_ids = [f"spot_{i:06d}" for i in range(len(X))]
    np.savez_compressed(out_dir / "pred_gene_expression.npz",
                        X=X, genes=np.array(genes), coords_crop=coords,
                        coords_level0=np.stack([level0_x, level0_y], axis=1).astype(np.float32),
                        spot_ids=np.array(spot_ids))
    import pandas as pd
    meta_df = pd.DataFrame({
        "spot_id": spot_ids,
        "crop_x0": spots[:, 0].astype(int), "crop_y0": spots[:, 1].astype(int),
        "tile_x0": spots[:, 2].astype(int), "tile_y0": spots[:, 3].astype(int),
        "center_x_crop": center_x, "center_y_crop": center_y,
        "center_x_level0": level0_x, "center_y_level0": level0_y,
        "tile_tissue_frac": spots[:, 4], "crop_tissue_frac": spots[:, 5],
        "tile_mean": spots[:, 6], "tile_std": spots[:, 7],
    })
    meta_df.to_csv(out_dir / "spots.csv", index=False)

    import anndata as ad
    adata = ad.AnnData(X=X)
    adata.obs_names = spot_ids
    adata.var_names = genes
    adata.obsm["coordinates"] = coords
    adata.obsm["coordinates_normalized"] = c_norm.astype(np.float32)
    adata.obsm["coordinates_level0"] = np.stack([level0_x, level0_y], axis=1).astype(np.float32)
    adata.obs["tile_tissue_frac"] = spots[:, 4]
    adata.obs["crop_tissue_frac"] = spots[:, 5]
    adata.write_h5ad(out_dir / "pred_gene_expression.h5ad", compression="gzip")
    stats.stage("save_s", time.time() - t0)

    save_qc(rgb, spots, out_dir, args.slide_id, log)
    stats.stop_rss()
    stats_dict["peak_rss_gb"] = round(stats.peak_rss_gb, 2)
    stats_dict["total_wall_s"] = round(time.time() - stats.t0, 1)
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(stats_dict, f, indent=2)
    log.info("DONE %s comp%d: X=%s nonfinite=%d min=%.4f max=%.4f peak_rss=%.1fGB total=%.1fs",
             args.slide_id, component_id, X.shape, stats_dict["n_nonfinite"],
             stats_dict["value_min"], stats_dict["value_max"],
             stats_dict["peak_rss_gb"], stats_dict["total_wall_s"])


if __name__ == "__main__":
    main()
