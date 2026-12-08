#!/usr/bin/env python3
"""Stage 1: extract GigaPath tile features from one Atera H&E image."""
import argparse
import os
import sys
import warnings

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
sys.path.insert(0, "/tmp/stpath_stub")
warnings.filterwarnings("ignore")

import numpy as np
import torch
from PIL import Image, ImageFile

Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = True

sys.path.append("/path/to/models/prov-gigapath")
sys.path.append("/path/to/models/STPath-main")
import timm
from torch.cuda.amp import autocast
from stpath.hest_utils.encoder import get_constants
from stpath.hest_utils.utils import get_eval_transforms

SPOT_SIZE = 224
TILE_SIZE = 112
PATCH_SIZE = 16
EMBED_DIM_TILE = 1536
GIGAPATH_TILE_WEIGHT = "/path/to/models/prov-gigapath/weights/pytorch_model.bin"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_encoder():
    enc = timm.create_model(
        model_name="vit_giant_patch14_dinov2", img_size=TILE_SIZE, in_chans=3,
        patch_size=PATCH_SIZE, embed_dim=EMBED_DIM_TILE, depth=40,
        num_heads=24, init_values=1e-05, mlp_ratio=5.33334, num_classes=0,
    ).to(DEVICE)
    ckpt = torch.load(GIGAPATH_TILE_WEIGHT, map_location="cpu")
    sd = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    if enc.pos_embed.shape != sd["pos_embed"].shape:
        from torch.nn import functional as F
        pe = sd["pos_embed"][:, 1:, :]
        side = int(pe.shape[1] ** 0.5)
        pe = pe.reshape(1, side, side, EMBED_DIM_TILE).permute(0, 3, 1, 2)
        pe = F.interpolate(pe, size=(TILE_SIZE // PATCH_SIZE, TILE_SIZE // PATCH_SIZE),
                           mode="bicubic", align_corners=False)
        pe = pe.permute(0, 2, 3, 1).reshape(1, -1, EMBED_DIM_TILE)
        sd["pos_embed"] = torch.cat([sd["pos_embed"][:, :1, :], pe], dim=1)
    enc.load_state_dict(sd, strict=True)
    enc.eval()
    return enc


def extract(slide_path, enc, batch_size=128):
    img = Image.open(slide_path).convert("RGB")
    w, h = img.size
    mean, std = get_constants("imagenet")
    transform = get_eval_transforms(mean, std, target_img_size=TILE_SIZE,
                                    center_crop=True)
    coords, feats, bt, bc = [], [], [], []
    with torch.no_grad():
        for y in range(0, h - SPOT_SIZE, SPOT_SIZE):
            for x in range(0, w - SPOT_SIZE, SPOT_SIZE):
                spot = img.crop((x, y, x + SPOT_SIZE, y + SPOT_SIZE))
                arr = np.array(spot)
                if arr.mean() > 220 and arr.std() < 25:
                    continue
                bt.append(transform(spot)); bc.append([x, y])
                if len(bt) == batch_size:
                    batch = torch.stack(bt).to(DEVICE)
                    with autocast():
                        out = enc(batch)
                    feats.extend(out.cpu().numpy()); coords.extend(bc)
                    bt, bc = [], []
        if bt:
            batch = torch.stack(bt).to(DEVICE)
            with autocast():
                out = enc(batch)
            feats.extend(out.cpu().numpy()); coords.extend(bc)
    if not coords:
        raise ValueError("no valid spots")
    return np.array(coords), np.array(feats, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--he", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--batch-size", type=int, default=128)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    enc = load_encoder()
    coords, feats = extract(args.he, enc, args.batch_size)
    np.save(os.path.join(args.out_dir, "coords.npy"), coords)
    np.save(os.path.join(args.out_dir, "img_features.npy"), feats)
    print("saved", coords.shape, feats.shape, flush=True)


if __name__ == "__main__":
    main()
