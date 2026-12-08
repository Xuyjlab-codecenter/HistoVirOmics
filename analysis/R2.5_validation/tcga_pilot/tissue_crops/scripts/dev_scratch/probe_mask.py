#!/usr/bin/env python3
"""Prototype: tissue mask + component stats on pilot thumbnails (no crop writing)."""
import csv, json, os, sys
import numpy as np
import openslide
from PIL import Image, ImageDraw, ImageFont
from skimage import color, morphology, measure
from skimage.filters import threshold_otsu

PILOT = "/path/to/histoviriomics/analysis/R2.5_validation/tcga_pilot/pilot_5.csv"
OUT = "/path/to/histoviriomics/analysis/R2.5_validation/tcga_pilot/tissue_crops/qc/probe"
os.makedirs(OUT, exist_ok=True)
THUMB = 1024

def make_mask(thumb):
    rgb = np.asarray(thumb.convert("RGB"), dtype=np.float32) / 255.0
    hsv = color.rgb2hsv(rgb)
    S = hsv[..., 1]
    V = hsv[..., 2]
    H = hsv[..., 0]
    gray = color.rgb2gray(rgb)
    s_otsu = float(threshold_otsu(S))
    g_otsu = float(threshold_otsu(gray))
    s_thr = max(s_otsu, 0.05)
    mask_sat = S > s_thr
    mask_gray = gray < g_otsu
    mask = mask_sat & mask_gray
    # conservative pen: strong blue/cyan/green ink or near-black marker
    pen = (S > 0.45) & (V < 0.55) & (H > 0.45) & (H < 0.72)
    dark = V < 0.12
    pen = pen | dark
    mask = mask & ~pen
    return mask, dict(s_otsu=s_otsu, g_otsu=g_otsu, s_thr=s_thr), pen

rows = list(csv.DictReader(open(PILOT)))
for r in rows:
    slide = openslide.OpenSlide(r["absolute_path"])
    W, H = slide.dimensions
    mpp = float(slide.properties.get("openslide.mpp-x", 0.25))
    thumb = slide.get_thumbnail((THUMB, THUMB)).convert("RGB")
    tw, th = thumb.size
    down = W / tw
    thumb_mpp = mpp * down
    mask, thr, pen = make_mask(thumb)
    px_mm2 = (thumb_mpp / 1000.0) ** 2
    mask = morphology.remove_small_objects(mask, min_size=max(1, int(round(0.2 / px_mm2))))
    mask = morphology.remove_small_holes(mask, area_threshold=max(1, int(round(1.0 / px_mm2))))
    closed = morphology.binary_closing(mask, morphology.disk(6))
    lab = measure.label(closed)
    props = measure.regionprops(lab)
    comps = []
    for p in props:
        area_mm2 = p.area * px_mm2
        ys, xs = np.nonzero(lab == p.label)
        # actual tissue pixels inside this closed component
        tissue_px = int(np.count_nonzero(mask[lab == p.label]))
        comps.append(dict(id=p.label, area_mm2=area_mm2, tissue_px=tissue_px,
                          bbox=[p.bbox[1], p.bbox[0], p.bbox[3]-p.bbox[1], p.bbox[2]-p.bbox[0]],
                          solidity=float(p.solidity)))
    comps.sort(key=lambda c: -c["area_mm2"])
    tissue_frac = float(mask.sum()) / mask.size
    print(f"\n{r['slide_submitter_id']}: {W}x{H} mpp={mpp:.4f} thumb={tw}x{th} thumb_mpp={thumb_mpp:.3f} "
          f"thr={thr} pen_px={int(pen.sum())} tissue_frac={tissue_frac:.4f} (GrandQC {r['tissue_fraction']})")
    print(f"  n_components={len(comps)}; top:")
    for c in comps[:6]:
        print(f"    id={c['id']:3d} area={c['area_mm2']:9.3f} mm2 bbox={c['bbox']} solidity={c['solidity']:.2f}")
    # overlay
    ov = np.asarray(thumb).copy()
    ov[mask] = (0.45 * ov[mask] + 0.55 * np.array([0, 200, 0])).astype(np.uint8)
    ov[pen] = (0.3 * ov[pen] + 0.7 * np.array([255, 0, 0])).astype(np.uint8)
    im = Image.fromarray(ov)
    d = ImageDraw.Draw(im)
    for c in comps[:4]:
        x, y, w, h = c["bbox"]
        d.rectangle([x, y, x + w, y + h], outline=(255, 255, 0), width=3)
        d.text((x + 4, y + 4), f"{c['id']}:{c['area_mm2']:.0f}mm2", fill=(255, 255, 0))
    im.save(os.path.join(OUT, r["slide_submitter_id"] + "_probe.png"))
    slide.close()

# contact sheet
files = [os.path.join(OUT, r["slide_submitter_id"] + "_probe.png") for r in rows]
ims = [Image.open(f) for f in files]
cw, ch = 700, 520
sheet = Image.new("RGB", (cw * 3, ch * 2), "white")
for i, im in enumerate(ims):
    im.thumbnail((cw, ch))
    sheet.paste(im, ((i % 3) * cw, (i // 3) * ch))
sheet.save(os.path.join(OUT, "probe_contact_sheet.png"))
print("\nsaved", OUT)
