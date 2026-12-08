#!/usr/bin/env python3
"""STPath feature extraction + inference on HEST breast tissue crops.

Input : tissue_crops/crops/<sample>/<sample>.compNN.tif + crop_meta.json
Output: stpath/<sample>/<crop_stem>/{coords.npy,img_features.npy,pred_expression.npz,meta.json}

The 224-px tiles are laid on the crop at its saved resolution (TCGA crop rule,
~0.5 um/px). Tiles with little tissue (thumbnail mask) or blank glass are
skipped, so only cropped tissue is passed to STPath.
"""
import os
import sys
import json
import time
import argparse

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
sys.path.insert(0, "/tmp/stpath_stub")
sys.path.insert(0, "/path/to/models/STPath-main")

import numpy as np
import pandas as pd
import torch
import timm
from PIL import Image
import torchvision.transforms as transforms
from torch.cuda.amp import autocast

from stpath.app.pipeline.inference import STPathInference
from stpath.hest_utils.encoder import get_constants
from stpath.hest_utils.utils import get_eval_transforms
from stpath.data.dataset import rescale_coords

Image.MAX_IMAGE_PIXELS = None

SPOT_SIZE = 224
TILE_SIZE = 112
PATCH_SIZE = 16
EMBED_DIM_TILE = 1536
TECH_TYPE = "Visium"
ORGAN = "Breast"
CHUNK = 4000
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

ROOT = "/path/to/histoviriomics/analysis/R2.5_validation/hest_pilot/brca"
CROP_ROOT = os.path.join(ROOT, "tissue_crops")
OUT_ROOT = os.path.join(ROOT, "stpath")
STPATH_ROOT = "/path/to/models/STPath-main"
GIGAPATH_TILE_WEIGHT = "/path/to/models/prov-gigapath/weights/pytorch_model.bin"
STPATH_MODEL_WEIGHT = os.path.join(STPATH_ROOT, "pretrained_weights/stpath/stfm.pth")
GENE_VOC_PATH = os.path.join(STPATH_ROOT, "utils_data/symbol2ensembl.json")
GENE_ST_CSV_PATH = os.path.join(STPATH_ROOT, "gene_st.csv")


def load_tile_encoder():
    tile_encoder = timm.create_model(
        model_name="vit_giant_patch14_dinov2",
        img_size=TILE_SIZE, in_chans=3, patch_size=PATCH_SIZE,
        embed_dim=EMBED_DIM_TILE, depth=40, num_heads=24,
        init_values=1e-05, mlp_ratio=5.33334, num_classes=0,
    ).to(DEVICE)
    ckpt = torch.load(GIGAPATH_TILE_WEIGHT, map_location="cpu")
    sd = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    if tile_encoder.pos_embed.shape != sd["pos_embed"].shape:
        from torch.nn import functional as F
        pe = sd["pos_embed"][:, 1:, :]
        side = int(pe.shape[1] ** 0.5)
        pe = pe.reshape(1, side, side, EMBED_DIM_TILE).permute(0, 3, 1, 2)
        pe = F.interpolate(pe, size=(TILE_SIZE // PATCH_SIZE, TILE_SIZE // PATCH_SIZE),
                           mode="bicubic", align_corners=False)
        pe = pe.permute(0, 2, 3, 1).reshape(1, -1, EMBED_DIM_TILE)
        sd["pos_embed"] = torch.cat([sd["pos_embed"][:, :1, :], pe], dim=1)
    tile_encoder.load_state_dict(sd, strict=True)
    tile_encoder.eval()
    return tile_encoder


def tile_ok(mask, crop_mpp, mask_mpp, x, y):
    """Require the tile footprint to be mostly tissue in the thumbnail mask."""
    if mask is None:
        return True
    # tile centre in mask pixels
    cx = (x + SPOT_SIZE / 2) * crop_mpp / mask_mpp
    cy = (y + SPOT_SIZE / 2) * crop_mpp / mask_mpp
    # half tile side in mask px
    half = (SPOT_SIZE / 2) * crop_mpp / mask_mpp
    x0 = max(0, int(cx - half)); x1 = min(mask.shape[1], int(cx + half) + 1)
    y0 = max(0, int(cy - half)); y1 = min(mask.shape[0], int(cy + half) + 1)
    if x1 <= x0 or y1 <= y0:
        return False
    sub = mask[y0:y1, x0:x1]
    return sub.size > 0 and float(sub.mean()) > 0.35


def extract_features(crop_path, crop_mpp, mask, mask_mpp, batch_size=128):
    t0 = time.time()
    img = Image.open(crop_path).convert("RGB")
    w, h = img.size
    arr = np.asarray(img)
    del img
    transform = get_eval_transforms(*get_constants("imagenet"),
                                    target_img_size=TILE_SIZE, center_crop=True)
    coords, feats = [], []
    bt, bc = [], []
    tile_encoder = load_tile_encoder()
    n_kept = n_seen = 0
    with torch.no_grad():
        for y in range(0, h - SPOT_SIZE + 1, SPOT_SIZE):
            for x in range(0, w - SPOT_SIZE + 1, SPOT_SIZE):
                n_seen += 1
                if not tile_ok(mask, crop_mpp, mask_mpp, x, y):
                    continue
                spot = arr[y:y + SPOT_SIZE, x:x + SPOT_SIZE]
                mean_bright = float(spot.mean())
                if mean_bright > 220 and float(spot.std()) < 25:
                    continue
                bt.append(transform(Image.fromarray(spot)))
                bc.append([x, y])
                n_kept += 1
                if len(bt) == batch_size:
                    batch = torch.stack(bt).to(DEVICE)
                    with autocast():
                        f = tile_encoder(batch)
                    feats.append(f.float().cpu().numpy())
                    coords.extend(bc)
                    bt, bc = [], []
        if bt:
            batch = torch.stack(bt).to(DEVICE)
            with autocast():
                f = tile_encoder(batch)
            feats.append(f.float().cpu().numpy())
            coords.extend(bc)
    del arr, tile_encoder
    torch.cuda.empty_cache()
    X = np.concatenate(feats, axis=0) if feats else np.zeros((0, EMBED_DIM_TILE), np.float32)
    C = np.asarray(coords, dtype=np.int32) if coords else np.zeros((0, 2), np.int32)
    return C, X.astype(np.float32), dict(n_tiles_seen=n_seen, n_tiles_kept=n_kept,
                                        crop_w=w, crop_h=h,
                                        feature_seconds=round(time.time() - t0, 1))


def run_inference(coords, feats, sample, crop_stem, crop_meta, genes):
    t0 = time.time()
    out_dir = os.path.join(OUT_ROOT, sample, crop_stem)
    os.makedirs(out_dir, exist_ok=True)
    agent = STPathInference(GENE_VOC_PATH, STPATH_MODEL_WEIGHT, device=0)
    c_all = rescale_coords(torch.from_numpy(coords.astype(np.float32))).numpy()
    agent._normalize_coords = lambda c: c
    order = np.lexsort((coords[:, 0], coords[:, 1]))
    preds = []
    for start in range(0, len(order), CHUNK):
        idx = order[start:start + CHUNK]
        print(f"  inference chunk {start//CHUNK+1}/{(len(order)+CHUNK-1)//CHUNK} "
              f"({len(idx)} spots)", flush=True)
        adata = agent.inference(coords=c_all[idx], img_features=feats[idx],
                                organ_type=ORGAN, tech_type=TECH_TYPE,
                                save_gene_names=genes)
        preds.append(np.asarray(adata.X, dtype=np.float32))
        del adata
        torch.cuda.empty_cache()
    X = np.vstack(preds) if preds else np.zeros((0, len(genes)), np.float32)
    # chunks were processed in `order`; restore the original tile order
    if len(order) and not np.array_equal(order, np.arange(len(order))):
        X_orig = np.empty_like(X)
        X_orig[order] = X
        X = X_orig
    # full-res centre coordinates
    k = float(crop_meta["downsample_from_level0"])
    x0, y0 = float(crop_meta["x0"]), float(crop_meta["y0"])
    centers_full = np.column_stack([
        x0 + (coords[:, 0] + SPOT_SIZE / 2.0) * k,
        y0 + (coords[:, 1] + SPOT_SIZE / 2.0) * k,
    ])
    np.save(os.path.join(out_dir, "coords.npy"), coords)
    np.save(os.path.join(out_dir, "img_features.npy"), feats)
    np.savez_compressed(os.path.join(out_dir, "pred_expression.npz"),
                        X=X, genes=np.asarray(genes), coords_centers_full=centers_full,
                        coords_topleft_crop=coords)
    meta = dict(sample=sample, crop=crop_stem, n_spots=int(len(X)), n_genes=int(len(genes)),
                crop_meta=crop_meta, inference_seconds=round(time.time() - t0, 1))
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return X.shape


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="comma-separated sample ids")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()
    only = set(args.only.split(",")) if args.only else None

    df = pd.read_csv(GENE_ST_CSV_PATH)
    genes = df[df.columns[1]].dropna().unique().tolist()
    with open(GENE_VOC_PATH) as f:
        voc = set(json.load(f).keys())
    genes = [g for g in genes if g in voc]
    print(f"STPath target genes: {len(genes)}", flush=True)

    samples = [d for d in sorted(os.listdir(os.path.join(CROP_ROOT, "crops")))
               if os.path.isdir(os.path.join(CROP_ROOT, "crops", d))]
    for sample in samples:
        if only and sample not in only:
            continue
        crop_dir = os.path.join(CROP_ROOT, "crops", sample)
        meta_all = json.load(open(os.path.join(crop_dir, "crop_meta.json")))
        for cm in meta_all["crops"]:
            crop_stem = os.path.splitext(os.path.basename(cm["file"]))[0]
            out_dir = os.path.join(OUT_ROOT, sample, crop_stem)
            if args.skip_existing and os.path.exists(os.path.join(out_dir, "pred_expression.npz")):
                print(f"skip existing {sample}/{crop_stem}", flush=True)
                continue
            crop_tif = os.path.join(CROP_ROOT, cm["file"])
            mask = None
            mask_mpp = cm.get("mask_microns_per_pixel")
            mf = cm.get("mask_file")
            if mf and os.path.exists(os.path.join(CROP_ROOT, mf)):
                mask = (np.asarray(Image.open(os.path.join(CROP_ROOT, mf)).convert("L")) > 127)
            t0 = time.time()
            print(f"\n[{sample}/{crop_stem}] crop {cm['saved_width']}x{cm['saved_height']} "
                  f"@ {cm['microns_per_pixel']:.4f} um/px", flush=True)
            coords, feats, fmeta = extract_features(crop_tif, cm["microns_per_pixel"],
                                                    mask, mask_mpp)
            print(f"  tiles kept {fmeta['n_tiles_kept']}/{fmeta['n_tiles_seen']} "
                  f"in {fmeta['feature_seconds']}s", flush=True)
            if len(coords) == 0:
                print("  no tissue tiles; skip", flush=True)
                continue
            run_inference(coords, feats, sample, crop_stem, cm, genes)
            print(f"  total {round(time.time()-t0,1)}s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
