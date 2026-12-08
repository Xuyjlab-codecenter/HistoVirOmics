#!/usr/bin/env python
"""
Loki tumor / immunity / mesenchyme scoring on cropped TCGA-BRCA tissue components.

Pilot scope
-----------
* Input ONLY the model-resolution crop TIFFs produced under
  tissue_crops/crops/<slide>/<slide>.compNN.tif (0.5 um/px, derived from
  the read-only TCGA-BRCA WSIs). Full WSIs are never opened here.
* Each cropped connected component (component_id) is processed separately
  and produces its own spot table.
* Scoring follows the author pipeline in /path/to/models/Loki-main/process_slide.py:
    patch 112 x 112 px at 0.5 um/px, stride 56 px
    blank/low-contrast patch filter (mean gray >= 50/255, p99-p1 >= 0.05)
    Loki COCA ViT-L-14 image embedding
    cosine similarity to marker-gene text embedding
    per-component min-max normalisation + quantile cap [q10, q99]
* Outputs the database table (spot,tumor,immunity,mesenchyme) plus spot
  coordinates in crop pixels and mapped to WSI level-0 pixels.

The script does not modify TCGA data or any database.
"""

import argparse
import gc
import hashlib
import json
import os
import platform
import sys
import time
from importlib.metadata import version as pkg_version

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

# --------------------------------------------------------------------------
# Fixed method parameters (Loki author pipeline: process_slide.py)
# --------------------------------------------------------------------------
PATCH_SIZE = 112            # Loki / STPath Visium spot patch at 0.5 um/px (56 um)
STRIDE = 56                 # 50% overlap, as in process_slide.py
HALF = PATCH_SIZE // 2
RESOLUTION = 0.5            # um/px of the crop TIFFs
MIN_PIXEL_VALUE = 50        # 0-255 brightness floor (mean gray)
LOW_CONTRAST_THRESH = 0.05  # skimage is_low_contrast(fraction_threshold=0.05)
GRAY_WEIGHTS = np.array([0.2125, 0.7154, 0.0721], dtype=np.float32)  # skimage rgb2gray

TUMOR_GENE_TEXT = ('TP53 EPCAM KRAS EGFR DEFA5 DEFA6 CEACAM5 CEA KRT18 KRT8 '
                   'KRT19 CDH17 CK20 MYO6 TP53BP2 PLA2G2A CLDN7 TJP1 PKP3 DSP')

MODEL_PATH = '/path/to/models/Loki-main/pretrained_weights/checkpoint.pt'
CONFIG_PATH = '/path/to/models/Loki-main/pretrained_weights/config.yaml'
IMMUNITY_GENE_CSV = '/path/to/models/Loki-main/immunity_marker.csv'
MESENCHYE_GENE_CSV = '/path/to/models/Loki-main/mesenchye_marker.csv'

# Crop index
CROP_ROOT = '/path/to/histoviriomics/analysis/R2.5_validation/tcga_pilot/tissue_crops'
CROP_META = os.path.join(CROP_ROOT, 'crop_meta_all.json')
OUT_ROOT = '/path/to/histoviriomics/analysis/R2.5_validation/tcga_pilot/loki_pilot'
PER_COMPONENT_DIR = os.path.join(OUT_ROOT, 'per_component')
LOG_DIR = os.path.join(OUT_ROOT, 'logs')
SCRIPT_PATH = os.path.abspath(__file__)

IMAGENET_MEAN = (0.48145466, 0.4578275, 0.40821073)
IMAGENET_STD = (0.26862954, 0.26130258, 0.27577711)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def log(msg, logfile=None):
    line = f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] {msg}'
    print(line, flush=True)
    if logfile:
        with open(logfile, 'a', encoding='utf-8') as fh:
            fh.write(line + '\n')


def read_marker_genes(csv_path):
    """Exact copy of process_slide.py read_marker_genes()."""
    df = pd.read_csv(csv_path)
    valid_cols = [c for c in df.columns if c.lower() in ['gene', 'symbol', 'marker', 'cell_marker']]
    if not valid_cols:
        raise ValueError(f'no valid gene column in {csv_path}')
    genes = df[valid_cols[0]].dropna().unique()
    genes = [g.strip().upper() for g in genes if str(g).strip()]
    return ' '.join(genes), genes


def encode_text(model, tokenizer, text, device):
    """L2-normalised text embedding; fixes the installed-loki GPU tokenizer bug."""
    tokens = tokenizer([text])
    if isinstance(tokens, dict):
        tokens = {k: v.to(device) for k, v in tokens.items()}
    else:
        tokens = tokens.to(device)
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
        feats = model.encode_text(tokens)
    return F.normalize(feats.float(), p=2, dim=-1)


def build_text_bank(model, tokenizer, device, logfile):
    imm_text, imm_genes = read_marker_genes(IMMUNITY_GENE_CSV)
    mes_text, mes_genes = read_marker_genes(MESENCHYE_GENE_CSV)
    texts = [TUMOR_GENE_TEXT, imm_text, mes_text]
    embs = [encode_text(model, tokenizer, t, device) for t in texts]
    bank = torch.cat(embs, dim=0)          # (3, 768), float32
    log(f'  tumor markers: {len(TUMOR_GENE_TEXT.split())}; '
        f'immunity markers: {len(imm_genes)}; mesenchyme markers: {len(mes_genes)}',
        logfile)
    return bank, {'tumor': TUMOR_GENE_TEXT,
                  'immunity': imm_text,
                  'mesenchyme': mes_text}


def preprocess_batch(patches_u8, device):
    """uint8 (B,112,112,3) -> normalised float32 (B,3,224,224).

    Matches open_clip preprocess: Resize(224, bicubic, antialias=True),
    CenterCrop(224), ToTensor, ImageNet Normalize.  For a square 112 px
    patch the center crop is a no-op.
    """
    x = torch.from_numpy(patches_u8).to(device, non_blocking=True)
    x = x.permute(0, 3, 1, 2).float().div_(255.0)
    x = F.interpolate(x, size=224, mode='bicubic', antialias=True, align_corners=False)
    mean = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    return (x - mean) / std


def filter_patches(patches_u8):
    """process_slide.py blank/low-contrast filter, vectorised over one band."""
    gray = (patches_u8[..., 0].astype(np.float32) * GRAY_WEIGHTS[0]
            + patches_u8[..., 1].astype(np.float32) * GRAY_WEIGHTS[1]
            + patches_u8[..., 2].astype(np.float32) * GRAY_WEIGHTS[2]) / 255.0
    mean = gray.mean(axis=(1, 2))
    p1 = np.percentile(gray, 1, axis=(1, 2))
    p99 = np.percentile(gray, 99, axis=(1, 2))
    keep = (mean >= MIN_PIXEL_VALUE / 255.0) & ((p99 - p1) >= LOW_CONTRAST_THRESH)
    return keep


def peak_rss_gb():
    try:
        with open('/proc/self/status') as fh:
            for line in fh:
                if line.startswith('VmHWM:'):
                    return int(line.split()[1]) / 1024 / 1024
    except OSError:
        pass
    return float('nan')


def current_rss_gb():
    try:
        with open('/proc/self/status') as fh:
            for line in fh:
                if line.startswith('VmRSS:'):
                    return int(line.split()[1]) / 1024 / 1024
    except OSError:
        pass
    return float('nan')


def sha256_file(path, chunk=64 * 1024 * 1024):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def md5_file(path, chunk=64 * 1024 * 1024):
    h = hashlib.md5()
    with open(path, 'rb') as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def normalise_and_cap(sim):
    """process_slide.py calculate_region_weight normalisation, exactly."""
    sim = np.asarray(sim, dtype=np.float64)
    mn, mx = sim.min(), sim.max()
    sim = (sim - mn) / (mx - mn + 1e-8)
    lo = np.quantile(sim, 0.10)
    hi = np.quantile(sim, 0.99)
    sim = np.maximum(sim, lo)
    sim = np.minimum(sim, hi)
    return sim


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    global CROP_ROOT, CROP_META, OUT_ROOT, PER_COMPONENT_DIR, LOG_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument('--max-bands', type=int, default=0,
                    help='debug: only first N y bands per component (0 = all)')
    ap.add_argument('--only-slide', type=str, default='',
                    help='debug: process one slide_submitter_id only')
    ap.add_argument('--batch-size', type=int, default=256)
    ap.add_argument('--force', action='store_true', help='recompute completed components')
    ap.add_argument('--skip-hash', action='store_true', help='skip checkpoint sha256/md5')
    ap.add_argument('--crop-root', default=CROP_ROOT,
                    help='root holding crops/<slide>/... and crop file paths (default: pilot root)')
    ap.add_argument('--out-root', default=OUT_ROOT,
                    help='output root for per_component/, logs/, manifests (default: pilot root)')
    ap.add_argument('--meta-json', default=None,
                    help='crop metadata JSON (default: <crop-root>/crop_meta_all.json)')
    ap.add_argument('--run-tag', default=None,
                    help='suffix for log/manifest/summary filenames (e.g. slide id); '
                         'keeps per-slide invocations from overwriting each other')
    args = ap.parse_args()

    CROP_ROOT = os.path.abspath(args.crop_root)
    CROP_META = args.meta_json or os.path.join(CROP_ROOT, 'crop_meta_all.json')
    OUT_ROOT = os.path.abspath(args.out_root)
    PER_COMPONENT_DIR = os.path.join(OUT_ROOT, 'per_component')
    LOG_DIR = os.path.join(OUT_ROOT, 'logs')
    tag = f'_{args.run_tag}' if args.run_tag else ''

    os.makedirs(PER_COMPONENT_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    logfile = os.path.join(LOG_DIR, f'run_loki_pilot{tag}_{time.strftime("%Y%m%d_%H%M%S")}.log')
    t_start = time.time()

    log('=' * 78, logfile)
    log('Loki TCGA-BRCA crop scoring', logfile)
    log(f'host={platform.node()} python={sys.version.split()[0]}', logfile)
    log(f'cwd={os.getcwd()} script={SCRIPT_PATH}', logfile)
    log(f'crop_root={CROP_ROOT}', logfile)
    log(f'out_root={OUT_ROOT}', logfile)
    log(f'meta_json={CROP_META}', logfile)
    log(f'argv={sys.argv}', logfile)
    log('=' * 78, logfile)

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is not available; this pilot requires a GPU')
    device = torch.device('cuda:0')
    gpu_name = torch.cuda.get_device_name(0)
    gpu_total_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    log(f'GPU: {gpu_name} ({gpu_total_gb:.1f} GB), CUDA {torch.version.cuda}, torch {torch.__version__}', logfile)

    # ---- checkpoint / model identity -------------------------------------
    ckpt_size = os.path.getsize(MODEL_PATH)
    ckpt_info = {'path': MODEL_PATH, 'size_bytes': ckpt_size}
    if args.skip_hash:
        ckpt_info['md5'] = '9e3fa4a626a7b7065dfda4208325d25b'  # precomputed this session
        ckpt_info['sha256'] = 'skipped'
    else:
        t0 = time.time()
        ckpt_info['md5'] = md5_file(MODEL_PATH)
        ckpt_info['sha256'] = sha256_file(MODEL_PATH)
        log(f'checkpoint hashes computed in {time.time()-t0:.1f}s: md5={ckpt_info["md5"]}', logfile)

    # checkpoint metadata (epoch/name) via mmap
    try:
        ck = torch.load(MODEL_PATH, map_location='cpu', mmap=True, weights_only=False)
        ckpt_info['checkpoint_name'] = str(ck.get('name'))
        ckpt_info['checkpoint_epoch'] = str(ck.get('epoch'))
        ckpt_info['state_dict_keys'] = int(len(ck.get('state_dict', ck)))
        del ck
        gc.collect()
    except Exception as exc:  # metadata only; never fatal
        ckpt_info['checkpoint_metadata_error'] = repr(exc)
    try:
        ckpt_info['loki_package_version'] = pkg_version('loki')
    except Exception:
        ckpt_info['loki_package_version'] = 'unknown'
    ckpt_info['architecture'] = 'COCA ViT-L-14 (open_clip), image encoder ViT-L/14, text width 768'
    ckpt_info['config'] = CONFIG_PATH

    # ---- crops ------------------------------------------------------------
    with open(CROP_META, encoding='utf-8') as fh:
        slides = json.load(fh)
    jobs = []
    for s in slides:
        if s.get('error'):
            continue
        for c in s.get('crops', []):
            if args.only_slide and s['slide_submitter_id'] != args.only_slide:
                continue
            jobs.append({
                'slide_submitter_id': s['slide_submitter_id'],
                'case_submitter_id': s['case_submitter_id'],
                'project': s['project'],
                'source_path': s['source_path'],
                'component_id': int(c['component_id']),
                'crop_path': os.path.join(CROP_ROOT, c['file']),
                'x0': int(c['x0']), 'y0': int(c['y0']),
                'width': int(c['width']), 'height': int(c['height']),
                'level0_mpp_x': float(s['level0_microns_per_pixel'][0]),
                'level0_mpp_y': float(s['level0_microns_per_pixel'][1]),
                'crop_mpp': float(c['microns_per_pixel']),
                'downsample': int(c['downsample_from_level0']),
                'saved_width': int(c['saved_width']),
                'saved_height': int(c['saved_height']),
                'tissue_fraction': float(c['tissue_fraction']),
            })
    log(f'{len(jobs)} cropped component(s) queued: '
        + ', '.join(f'{j["slide_submitter_id"]}.comp{j["component_id"]:02d}' for j in jobs), logfile)

    # ---- model ------------------------------------------------------------
    import loki.utils
    t0 = time.time()
    model, _unused_preprocess, tokenizer = loki.utils.load_model(MODEL_PATH, device)
    model.eval()
    log(f'model loaded in {time.time()-t0:.1f}s; params={sum(p.numel() for p in model.parameters())/1e6:.1f}M', logfile)
    text_bank, text_info = build_text_bank(model, tokenizer, device, logfile)

    component_summaries = []
    total_spot_count = 0
    total_wall_scoring = 0.0

    for job in jobs:
        slide = job['slide_submitter_id']
        comp = job['component_id']
        comp_name = f'{slide}.comp{comp:02d}'
        outdir = os.path.join(PER_COMPONENT_DIR, comp_name)
        weight_path = os.path.join(outdir, 'multi_region_spot_weight.csv')
        coords_path = os.path.join(outdir, 'spot_coords.csv')
        combined_path = os.path.join(outdir, 'spots_with_coords.csv')
        summary_path = os.path.join(outdir, 'summary.json')

        if not args.force and os.path.exists(summary_path) and os.path.exists(weight_path):
            with open(summary_path, encoding='utf-8') as fh:
                summary = json.load(fh)
            if summary.get('n_spots_scored', 0) > 0 and not summary.get('debug_max_bands'):
                log(f'SKIP completed {comp_name} ({summary["n_spots_scored"]} spots)', logfile)
                component_summaries.append(summary)
                total_spot_count += summary['n_spots_scored']
                continue

        os.makedirs(outdir, exist_ok=True)
        log('-' * 78, logfile)
        log(f'Processing {comp_name}', logfile)
        log(f'  crop={job["crop_path"]}', logfile)
        log(f'  crop grid={job["saved_width"]}x{job["saved_height"]} px; '
            f'crop mpp={job["crop_mpp"]:.4f}; WSI offset=({job["x0"]},{job["y0"]}) '
            f'level0; downsample={job["downsample"]}', logfile)

        t_comp = time.time()
        torch.cuda.reset_peak_memory_stats(device)
        rss_peak = 0.0

        # ---- decode crop (cropped tissue image only) ---------------------
        t0 = time.time()
        image = Image.open(job['crop_path'])
        if image.mode != 'RGB':
            image = image.convert('RGB')
        crop = np.asarray(image)
        load_sec = time.time() - t0
        H, W = crop.shape[:2]
        if (W, H) != (job['saved_width'], job['saved_height']):
            raise RuntimeError(f'{comp_name}: TIFF shape {(W,H)} != metadata '
                               f'{(job["saved_width"], job["saved_height"])}')
        rss_peak = max(rss_peak, current_rss_gb())
        log(f'  decoded {W}x{H} RGB in {load_sec:.1f}s; current RSS {current_rss_gb():.1f} GB', logfile)

        ys = np.arange(HALF, H - HALF, STRIDE)
        xs = np.arange(HALF, W - HALF, STRIDE)
        if args.max_bands:
            ys = ys[:args.max_bands]
        n_grid = int(len(ys) * len(xs))
        log(f'  patch grid: {len(xs)} x {len(ys)} = {n_grid} candidate spots '
            f'(patch {PATCH_SIZE}, stride {STRIDE})', logfile)

        # ---- scan bands: filter + encode + similarity --------------------
        t0 = time.time()
        all_x, all_y, all_sim = [], [], []
        n_candidates_seen = 0
        n_kept = 0
        band_times = []

        for bi, y in enumerate(ys):
            tb = time.time()
            band = crop[y - HALF:y + HALF, :, :]                     # (112, W, 3)
            patches = np.stack([band[:, x - HALF:x + HALF] for x in xs], axis=0)
            keep = filter_patches(patches)
            idx = np.nonzero(keep)[0]
            n_candidates_seen += len(patches)
            if len(idx):
                kept_patches = patches[idx]
                sims_chunks = []
                for s in range(0, len(idx), args.batch_size):
                    pb = kept_patches[s:s + args.batch_size]
                    xb = preprocess_batch(np.ascontiguousarray(pb), device)
                    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
                        feats = model.encode_image(xb)
                    feats = F.normalize(feats.float(), p=2, dim=-1)
                    sims = feats @ text_bank.T                       # (B, 3)
                    sims_chunks.append(sims.float().cpu().numpy())
                sims = np.concatenate(sims_chunks, axis=0).astype(np.float32)
                all_sim.append(sims)
                all_x.append(xs[idx].astype(np.int32))
                all_y.append(np.full(len(idx), y, dtype=np.int32))
                n_kept += len(idx)
            del band, patches
            band_times.append(time.time() - tb)
            rss_peak = max(rss_peak, current_rss_gb())
            if (bi + 1) % max(1, len(ys) // 20) == 0 or bi == len(ys) - 1:
                elapsed = time.time() - t0
                eta = elapsed / (bi + 1) * (len(ys) - bi - 1)
                log(f'    band {bi+1}/{len(ys)}: kept {n_kept}/{n_candidates_seen} '
                    f'({100.0*n_kept/max(1,n_candidates_seen):.1f}%), '
                    f'{elapsed:.0f}s elapsed, ETA {eta:.0f}s, RSS {current_rss_gb():.1f} GB', logfile)

        scan_sec = time.time() - t0
        log(f'  scan+encode finished: {n_kept} scored spots / {n_candidates_seen} candidates '
            f'({100.0*n_kept/max(1,n_candidates_seen):.2f}%) in {scan_sec:.1f}s', logfile)

        if n_kept == 0:
            raise RuntimeError(f'{comp_name}: no valid spots after filtering')

        x_crop = np.concatenate(all_x).astype(np.int64)
        y_crop = np.concatenate(all_y).astype(np.int64)
        sims_raw = np.concatenate(all_sim, axis=0).astype(np.float64)   # (N,3) cosine
        del all_x, all_y, all_sim
        gc.collect()

        # ---- normalise exactly as process_slide.calculate_region_weight --
        scores = np.empty_like(sims_raw)
        for j, name in enumerate(['tumor', 'immunity', 'mesenchyme']):
            scores[:, j] = normalise_and_cap(sims_raw[:, j])

        # ---- spot ids / coordinates --------------------------------------
        spot_ids = [f'{slide}.comp{comp:02d}.patch_{i:06d}' for i in range(n_kept)]
        x_wsi = job['x0'] + x_crop * job['downsample']
        y_wsi = job['y0'] + y_crop * job['downsample']
        x_um = x_wsi * job['level0_mpp_x']
        y_um = y_wsi * job['level0_mpp_y']

        # ---- database-format table (spot,tumor,immunity,mesenchyme) ------
        weight_df = pd.DataFrame({
            'spot': spot_ids,
            'tumor': scores[:, 0],
            'immunity': scores[:, 1],
            'mesenchyme': scores[:, 2],
        })
        weight_df.to_csv(weight_path, index=False, float_format='%.6f')

        coords_df = pd.DataFrame({
            'spot': spot_ids,
            'slide_submitter_id': slide,
            'case_submitter_id': job['case_submitter_id'],
            'project': job['project'],
            'component_id': comp,
            'x_crop_px': x_crop,
            'y_crop_px': y_crop,
            'x_wsi_l0_px': x_wsi,
            'y_wsi_l0_px': y_wsi,
            'x_um': x_um,
            'y_um': y_um,
            'crop_mpp': job['crop_mpp'],
            'level0_mpp': job['level0_mpp_x'],
        })
        coords_df.to_csv(coords_path, index=False, float_format='%.6f')

        combined_df = pd.DataFrame({
            'spot': spot_ids,
            'tumor': scores[:, 0],
            'immunity': scores[:, 1],
            'mesenchyme': scores[:, 2],
            'x_crop_px': x_crop,
            'y_crop_px': y_crop,
            'x_wsi_l0_px': x_wsi,
            'y_wsi_l0_px': y_wsi,
            'x_um': x_um,
            'y_um': y_um,
        })
        combined_df.to_csv(combined_path, index=False, float_format='%.6f')

        comp_runtime = time.time() - t_comp
        total_wall_scoring += comp_runtime
        total_spot_count += n_kept

        tumor = scores[:, 0]
        summary = {
            'slide_submitter_id': slide,
            'case_submitter_id': job['case_submitter_id'],
            'project': job['project'],
            'component_id': comp,
            'component_name': comp_name,
            'crop_path': job['crop_path'],
            'source_wsi_readonly': job['source_path'],
            'crop_saved_width': W,
            'crop_saved_height': H,
            'crop_mpp': job['crop_mpp'],
            'level0_mpp_x': job['level0_mpp_x'],
            'level0_mpp_y': job['level0_mpp_y'],
            'downsample_from_level0': job['downsample'],
            'wsi_crop_offset_l0_px': [job['x0'], job['y0']],
            'patch_size_px': PATCH_SIZE,
            'stride_px': STRIDE,
            'resolution_um_per_px': RESOLUTION,
            'n_grid_spots': n_grid,
            'n_spots_scored': int(n_kept),
            'scored_fraction': float(n_kept / n_grid),
            'n_tumor_gt_0_5': int((tumor > 0.5).sum()),
            'frac_tumor_gt_0_5': float((tumor > 0.5).mean()),
            'n_immunity_gt_0_5': int((scores[:, 1] > 0.5).sum()),
            'frac_immunity_gt_0_5': float((scores[:, 1] > 0.5).mean()),
            'n_mesenchyme_gt_0_5': int((scores[:, 2] > 0.5).sum()),
            'frac_mesenchyme_gt_0_5': float((scores[:, 2] > 0.5).mean()),
            'tumor_score_mean': float(tumor.mean()),
            'tumor_score_median': float(np.median(tumor)),
            'tumor_score_q05': float(np.quantile(tumor, 0.05)),
            'tumor_score_q95': float(np.quantile(tumor, 0.95)),
            'immunity_score_mean': float(scores[:, 1].mean()),
            'immunity_score_median': float(np.median(scores[:, 1])),
            'mesenchyme_score_mean': float(scores[:, 2].mean()),
            'mesenchyme_score_median': float(np.median(scores[:, 2])),
            'raw_cosine_tumor_min': float(sims_raw[:, 0].min()),
            'raw_cosine_tumor_max': float(sims_raw[:, 0].max()),
            'runtime_seconds': float(comp_runtime),
            'load_seconds': float(load_sec),
            'scan_encode_seconds': float(scan_sec),
            'mean_band_seconds': float(np.mean(band_times)),
            'peak_rss_gb': float(rss_peak),
            'peak_process_rss_gb': float(peak_rss_gb()),
            'gpu_peak_allocated_gb': float(torch.cuda.max_memory_allocated(device) / 1e9),
            'gpu_name': gpu_name,
            'outputs': {
                'multi_region_spot_weight_csv': weight_path,
                'spot_coords_csv': coords_path,
                'spots_with_coords_csv': combined_path,
            },
            'debug_max_bands': args.max_bands,
        }
        with open(summary_path, 'w', encoding='utf-8') as fh:
            json.dump(summary, fh, indent=2)
        component_summaries.append(summary)

        log(f'  DONE {comp_name}: {n_kept} spots, tumor>0.5 '
            f'{summary["n_tumor_gt_0_5"]} ({100.0*summary["frac_tumor_gt_0_5"]:.2f}%), '
            f'runtime {comp_runtime:.1f}s, peak RSS {peak_rss_gb():.1f} GB, '
            f'GPU peak {summary["gpu_peak_allocated_gb"]:.1f} GB', logfile)

        del crop, image, sims_raw, scores, x_crop, y_crop
        gc.collect()
        torch.cuda.empty_cache()

    # ---- global manifest --------------------------------------------------
    total_runtime = time.time() - t_start
    overview = pd.DataFrame([{
        'slide_submitter_id': s['slide_submitter_id'],
        'case_submitter_id': s['case_submitter_id'],
        'component_id': s['component_id'],
        'crop_saved_width': s['crop_saved_width'],
        'crop_saved_height': s['crop_saved_height'],
        'n_grid_spots': s['n_grid_spots'],
        'n_spots_scored': s['n_spots_scored'],
        'scored_fraction': s['scored_fraction'],
        'n_tumor_gt_0_5': s['n_tumor_gt_0_5'],
        'frac_tumor_gt_0_5': s['frac_tumor_gt_0_5'],
        'tumor_score_median': s['tumor_score_median'],
        'runtime_seconds': s['runtime_seconds'],
        'peak_rss_gb': s['peak_rss_gb'],
        'peak_process_rss_gb': s['peak_process_rss_gb'],
        'gpu_peak_allocated_gb': s['gpu_peak_allocated_gb'],
    } for s in component_summaries])
    overview_path = os.path.join(OUT_ROOT, f'component_summary{tag}.csv')
    overview.to_csv(overview_path, index=False, float_format='%.6f')

    manifest = {
        'generated_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'scope': 'TCGA-BRCA single cancer type only (no pan-cancer samples)',
        'input_crop_root': CROP_ROOT,
        'input_crop_meta': CROP_META,
        'output_root': OUT_ROOT,
        'script': SCRIPT_PATH,
        'command': ' '.join(sys.argv),
        'host': platform.node(),
        'platform': platform.platform(),
        'python': sys.version,
        'torch': torch.__version__,
        'cuda': torch.version.cuda,
        'gpu': gpu_name,
        'gpu_total_memory_gb': gpu_total_gb,
        'cpu_count': os.cpu_count(),
        'checkpoint': ckpt_info,
        'method': {
            'patch_size_px': PATCH_SIZE,
            'stride_px': STRIDE,
            'resolution_um_per_px': RESOLUTION,
            'blank_filter': {'min_mean_gray_0_255': MIN_PIXEL_VALUE,
                             'low_contrast_threshold': LOW_CONTRAST_THRESH,
                             'contrast_measure': 'p99-p1 of skimage rgb2gray weights'},
            'preprocess': 'Resize 112->224 bicubic antialias, ImageNet normalize (GPU equivalent of open_clip preprocess; embedding cosine vs PIL preprocess mean 0.9994 on 512 patches)',
            'embedding': 'COCA ViT-L-14 image encoder, L2-normalised',
            'scoring': 'cosine similarity to marker-gene text embedding; per-component min-max; cap at q10/q99',
            'marker_texts': text_info,
            'normalization': 'per component (per crop), NOT cross-slide comparable',
        },
        'n_components': len(component_summaries),
        'total_spots_scored': int(total_spot_count),
        'total_runtime_seconds': float(total_runtime),
        'sum_component_runtime_seconds': float(total_wall_scoring),
        'peak_process_rss_gb': float(peak_rss_gb()),
        'components': component_summaries,
    }
    manifest_path = os.path.join(OUT_ROOT, f'run_manifest{tag}.json')
    with open(manifest_path, 'w', encoding='utf-8') as fh:
        json.dump(manifest, fh, indent=2)
    log(f'Manifest written: {manifest_path}', logfile)
    log(f'Component summary: {overview_path}', logfile)
    log(f'ALL DONE: {len(component_summaries)} components, {total_spot_count} spots, '
        f'{total_runtime/60:.1f} min total wall time', logfile)
    return manifest


if __name__ == '__main__':
    main()
