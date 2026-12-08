#!/usr/bin/env python3
"""Compare tissue-mask variants against GrandQC slide masks (thumbnail scale)."""
import csv, os
import numpy as np
import openslide
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
from skimage import color, morphology, measure
from skimage.filters import threshold_otsu

PILOT = "/path/to/histoviriomics/analysis/R2.5_validation/tcga_pilot/pilot_5.csv"
OUT = "/path/to/histoviriomics/analysis/R2.5_validation/tcga_pilot/tissue_crops/qc/probe2"
os.makedirs(OUT, exist_ok=True)
MASK_DIR = "/path/to/tcga/tcga/qc_masks/masks/BRCA/mask_qc"
THUMB = 1024


def variants(thumb):
    rgb = np.asarray(thumb.convert("RGB"), dtype=np.float32) / 255.0
    hsv = color.rgb2hsv(rgb)
    S, V, H = hsv[..., 1], hsv[..., 2], hsv[..., 0]
    gray = color.rgb2gray(rgb)
    sg = float(threshold_otsu(S))
    gg = float(threshold_otsu(gray))
    out = {}
    out["A_sat&gray"] = (S > max(sg, .05)) & (gray < gg)
    out["B_gray"] = gray < gg
    out["C_gray+sat0.02"] = (gray < gg) & (S > 0.02)
    out["D_gray<gg+0.05"] = (gray < min(gg + 0.05, 0.97)) & (S > 0.02)
    seeds = (S > max(sg, .05)) & (gray < gg)
    soft = gray < min(gg + 0.10, 0.97)
    rec = morphology.reconstruction(seeds.astype(np.uint8), soft.astype(np.uint8), method="dilation")
    out["E_hyst_seedA"] = rec.astype(bool)
    seeds2 = gray < gg
    rec2 = morphology.reconstruction(seeds2.astype(np.uint8), soft.astype(np.uint8), method="dilation")
    out["F_hyst_seedB"] = rec2.astype(bool)
    return out, dict(s_gray=gg, s_sat=sg)


rows = list(csv.DictReader(open(PILOT)))
for r in rows:
    slide = openslide.OpenSlide(r["absolute_path"])
    W, Hh = slide.dimensions
    thumb = slide.get_thumbnail((THUMB, THUMB)).convert("RGB")
    tw, th = thumb.size
    gq = np.array(Image.open(os.path.join(MASK_DIR, r["file_name"] + "_mask.png")).resize((tw, th), Image.NEAREST))
    gq_tissue = np.isin(gq, [1, 2, 6])
    vs, thr = variants(thumb)
    print(f"\n{r['slide_submitter_id']} thr={thr} GrandQC tissue_frac={gq_tissue.mean():.4f} (csv {float(r['tissue_fraction']):.4f})")
    for name, m in vs.items():
        inter = np.logical_and(m, gq_tissue).sum()
        union = np.logical_or(m, gq_tissue).sum()
        iou = inter / max(union, 1)
        prec = inter / max(m.sum(), 1)
        rec = inter / max(gq_tissue.sum(), 1)
        print(f"  {name:18s} frac={m.mean():.4f} IoU={iou:.3f} prec={prec:.3f} rec={rec:.3f}")
    # save overlays of top candidates
    ov = np.asarray(thumb).copy()
    m = vs["E_hyst_seedA"]
    ov[m] = (0.45 * ov[m] + 0.55 * np.array([0, 200, 0])).astype(np.uint8)
    Image.fromarray(ov).save(os.path.join(OUT, r["slide_submitter_id"] + "_E.png"))
    ov2 = np.asarray(thumb).copy()
    m2 = vs["C_gray+sat0.02"]
    ov2[m2] = (0.45 * ov2[m2] + 0.55 * np.array([0, 200, 0])).astype(np.uint8)
    Image.fromarray(ov2).save(os.path.join(OUT, r["slide_submitter_id"] + "_C.png"))
    slide.close()

files = [os.path.join(OUT, r["slide_submitter_id"] + "_E.png") for r in rows]
ims = [Image.open(f) for f in files]
cw, ch = 650, 500
sheet = Image.new("RGB", (cw * 3, ch * 2), "white")
for i, im in enumerate(ims):
    im.thumbnail((cw, ch))
    sheet.paste(im, ((i % 3) * cw, (i // 3) * ch))
sheet.save(os.path.join(OUT, "E_contact_sheet.png"))
print("\nsaved", OUT)
