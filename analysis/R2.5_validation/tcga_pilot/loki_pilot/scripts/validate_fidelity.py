#!/usr/bin/env python
"""Post-hoc fidelity / marker-truncation sensitivity for one crop.

Runs on a fixed random sample of valid patches from one component and compares:
  A. author-style text: one concatenated marker string per region (what
     process_slide.py does; immunity/mesenchyme strings are truncated to the
     CLIP text context)
  B. full per-marker text: mean cosine over every marker in the CSV
  C. preprocessing: PIL+torchvision fp32 (author pipeline) vs GPU resize + AMP
     (what the pilot used)

Writes validation_fidelity.json next to the pilot outputs. Read-only w.r.t.
TCGA and does not touch the main per-component tables.
"""
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

import loki.utils

Image.MAX_IMAGE_PIXELS = None

ROOT = '/path/to/histoviriomics/analysis/R2.5_validation/tcga_pilot/loki_pilot'
CROP_ROOT = '/path/to/histoviriomics/analysis/R2.5_validation/tcga_pilot/tissue_crops'
META = os.path.join(CROP_ROOT, 'crop_meta_all.json')
MODEL_PATH = '/path/to/models/Loki-main/pretrained_weights/checkpoint.pt'
IMMUNITY_GENE_CSV = '/path/to/models/Loki-main/immunity_marker.csv'
MESENCHYE_GENE_CSV = '/path/to/models/Loki-main/mesenchye_marker.csv'
TUMOR_GENE_TEXT = ('TP53 EPCAM KRAS EGFR DEFA5 DEFA6 CEACAM5 CEA KRT18 KRT8 '
                   'KRT19 CDH17 CK20 MYO6 TP53BP2 PLA2G2A CLDN7 TJP1 PKP3 DSP')
PATCH_SIZE = 112
STRIDE = 56
HALF = 56
GRAY_WEIGHTS = np.array([0.2125, 0.7154, 0.0721], dtype=np.float32)
IMAGENET_MEAN = torch.tensor((0.48145466, 0.4578275, 0.40821073)).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor((0.26862954, 0.26130258, 0.27577711)).view(1, 3, 1, 1)
N_PATCHES = 3000
COMPONENT = os.environ.get("HV_PILOT_COMPONENT", "TCGA-XX-XXXX-01Z-00-DX1.comp01")


def read_marker_genes(path):
    df = pd.read_csv(path)
    col = [c for c in df.columns if c.lower() in ['gene', 'symbol', 'marker', 'cell_marker']][0]
    genes = [g.strip().upper() for g in df[col].dropna().unique() if str(g).strip()]
    return genes


def filter_band(patches):
    gray = (patches[..., 0].astype(np.float32) * GRAY_WEIGHTS[0]
            + patches[..., 1].astype(np.float32) * GRAY_WEIGHTS[1]
            + patches[..., 2].astype(np.float32) * GRAY_WEIGHTS[2]) / 255.0
    mean = gray.mean(axis=(1, 2))
    p1 = np.percentile(gray, 1, axis=(1, 2))
    p99 = np.percentile(gray, 99, axis=(1, 2))
    return (mean >= 50 / 255.0) & ((p99 - p1) >= 0.05)


def normalise(sim):
    s = np.asarray(sim, dtype=np.float64)
    s = (s - s.min()) / (s.max() - s.min() + 1e-8)
    return np.clip(s, np.quantile(s, 0.10), np.quantile(s, 0.99))


def main():
    with open(META, encoding='utf-8') as fh:
        slides = json.load(fh)
    crop = None
    for s in slides:
        for c in s['crops']:
            if f"{s['slide_submitter_id']}.comp{int(c['component_id']):02d}" == COMPONENT:
                crop = c
    if crop is None:
        raise SystemExit(f'component {COMPONENT} not found')
    tiff = os.path.join(CROP_ROOT, crop['file'])

    device = torch.device('cuda:0')
    model, preprocess, tokenizer = loki.utils.load_model(MODEL_PATH, device)
    model.eval()

    img = np.asarray(Image.open(tiff))
    H, W = img.shape[:2]
    ys = np.arange(HALF, H - HALF, STRIDE)
    xs = np.arange(HALF, W - HALF, STRIDE)
    rng = np.random.default_rng(20261117)
    band_ids = rng.choice(len(ys), size=min(len(ys), 80), replace=False)
    patches = []
    for y in ys[np.sort(band_ids)]:
        band = img[y - HALF:y + HALF, :, :]
        stack = np.stack([band[:, x - HALF:x + HALF] for x in xs], axis=0)
        keep = np.nonzero(filter_band(stack))[0]
        if len(keep):
            take = rng.choice(keep, size=min(len(keep), 40), replace=False)
            patches.append(stack[take])
        if sum(len(p) for p in patches) >= N_PATCHES:
            break
    patches = np.concatenate(patches, axis=0)[:N_PATCHES]
    print(f'sampled {len(patches)} valid patches from {len(band_ids)} bands')

    # ---- text embeddings: concatenated string (author) and per-marker ----
    regions = {
        'tumor': TUMOR_GENE_TEXT.split(),
        'immunity': read_marker_genes(IMMUNITY_GENE_CSV),
        'mesenchyme': read_marker_genes(MESENCHYE_GENE_CSV),
    }
    text_author, text_per_marker = {}, {}
    for name, genes in regions.items():
        joined = ' '.join(genes)
        tok = tokenizer([joined]).to(device)
        with torch.inference_mode():
            emb = model.encode_text(tok)
        text_author[name] = F.normalize(emb.float(), dim=-1)          # (1,768)
        toks = tokenizer(genes)
        toks = toks.to(device) if torch.is_tensor(toks) else {k: v.to(device) for k, v in toks.items()}
        with torch.inference_mode():
            emb_all = model.encode_text(toks)
        text_per_marker[name] = F.normalize(emb_all.float(), dim=-1)  # (n_marker,768)
        print(f'{name}: {len(genes)} markers, per-marker embedding {tuple(text_per_marker[name].shape)}')

    # ---- image embeddings: PIL fp32 (author) vs GPU+AMP (pilot) ----------
    # PIL path with torch threads=1 to avoid the 100+ ms small-op overhead
    torch.set_num_threads(1)
    t0 = time.time()
    pil_batches = []
    for i in range(0, len(patches), 64):
        x = torch.stack([preprocess(Image.fromarray(p)) for p in patches[i:i + 64]]).to(device)
        with torch.inference_mode():
            f = model.encode_image(x)
        pil_batches.append(F.normalize(f.float(), dim=-1).cpu())
    feats_pil = torch.cat(pil_batches, 0)
    t_pil = time.time() - t0

    torch.set_num_threads(32)
    t0 = time.time()
    gpu_batches = []
    for i in range(0, len(patches), 128):
        p = np.ascontiguousarray(patches[i:i + 128])
        x = torch.from_numpy(p).to(device).permute(0, 3, 1, 2).float().div_(255.0)
        x = F.interpolate(x, size=224, mode='bicubic', antialias=True, align_corners=False)
        x = (x - IMAGENET_MEAN.to(device)) / IMAGENET_STD.to(device)
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
            f = model.encode_image(x)
        gpu_batches.append(F.normalize(f.float(), dim=-1).cpu())
    feats_gpu = torch.cat(gpu_batches, 0)
    t_gpu = time.time() - t0
    cos_img = F.cosine_similarity(feats_pil, feats_gpu, dim=-1).numpy()

    # ---- region scores ----------------------------------------------------
    out = {'component': COMPONENT, 'n_patches': int(len(patches)),
           'preprocess': {
               'pil_fp32_sec': t_pil, 'gpu_amp_sec': t_gpu,
               'embedding_cosine_mean': float(cos_img.mean()),
               'embedding_cosine_min': float(cos_img.min()),
               'embedding_cosine_p01': float(np.quantile(cos_img, 0.01)),
           },
           'text_token_truncation': {}}
    for name, genes in regions.items():
        ids = tokenizer([' '.join(genes)])[0]
        n_tok = int((ids != 0).sum())
        used, fit = 0, 0
        for g in genes:
            n = int((tokenizer([g])[0] != 0).sum()) - 2
            if used + n <= 75:
                used += n
                fit += 1
            else:
                break
        out['text_token_truncation'][name] = {
            'n_markers': len(genes), 'n_tokens_incl_special': n_tok,
            'approx_markers_fully_encoded': fit}

    for feats, tag in [(feats_pil, 'author_pil_fp32'), (feats_gpu, 'pilot_gpu_amp')]:
        for name in regions:
            sim_cat = (feats @ text_author[name].cpu().T).squeeze(1).numpy()
            sim_mean = (feats @ text_per_marker[name].cpu().T).mean(dim=1).numpy()
            key = f'{tag}__{name}'
            out[key] = {
                'concat_text': {
                    'raw_mean': float(sim_cat.mean()),
                    'raw_median': float(np.median(sim_cat)),
                    'normalised_median': float(np.median(normalise(sim_cat))),
                    'frac_gt_0_5': float((normalise(sim_cat) > 0.5).mean()),
                },
                'per_marker_mean': {
                    'raw_mean': float(sim_mean.mean()),
                    'raw_median': float(np.median(sim_mean)),
                    'normalised_median': float(np.median(normalise(sim_mean))),
                    'frac_gt_0_5': float((normalise(sim_mean) > 0.5).mean()),
                },
                'spearman_concat_vs_per_marker': float(
                    pd.Series(sim_cat).corr(pd.Series(sim_mean), method='spearman')),
            }
    # cross-preprocess agreement of the production score
    for name in regions:
        a = normalise((feats_pil @ text_author[name].cpu().T).squeeze(1).numpy())
        b = normalise((feats_gpu @ text_author[name].cpu().T).squeeze(1).numpy())
        out[f'cross_preprocess__{name}'] = {
            'spearman': float(pd.Series(a).corr(pd.Series(b), method='spearman')),
            'mean_abs_diff': float(np.mean(np.abs(a - b))),
            'frac_gt_0_5_author': float((a > 0.5).mean()),
            'frac_gt_0_5_pilot': float((b > 0.5).mean()),
        }

    path = os.path.join(ROOT, 'validation_fidelity.json')
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump(out, fh, indent=2)
    print('wrote', path)
    print(json.dumps(out['preprocess'], indent=2))
    for name in regions:
        print(name, 'truncation:', out['text_token_truncation'][name])
        print('  cross-preprocess:', out[f'cross_preprocess__{name}'])


if __name__ == '__main__':
    main()
