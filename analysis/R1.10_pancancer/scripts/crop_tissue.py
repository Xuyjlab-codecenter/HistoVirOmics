#!/usr/bin/env python3
"""Pan-cancer cohort: tissue detection + WSI crops for Loki / ROSIE / STPath.

Reads each SVS read-only, builds a tissue mask on a ~1024 px thumbnail
(HSV saturation + Otsu gray + texture hysteresis), removes pen / dark
artifacts and small fragments, finds connected tissue components, crops a
rectangle per kept component (max 2 per slide, largest kept) with a
5%-or-128-level0-px margin, and writes each crop at ~0.5 um/px
(20x-equivalent, the input resolution used by Loki / STPath / ROSIE).

Outputs (under --out-dir):
  thumbnails/<slide>.png                 original thumbnail
  masks/<slide>.tissue_mask.png          thumbnail-scale tissue mask
  masks/<slide>.compNN.mask.png          mask for each crop (thumbnail scale)
  crops/<slide>/<slide>.compNN.tif       tiled deflate TIFF at ~0.5 um/px
  crops/<slide>/crop_meta.json           crop metadata (see task spec)
  qc/<slide>_overlay.png                 mask + crop boxes QC
  qc/contact_sheet.png                   all slides
  crop_stats.csv / slide_summary.csv     flat stats tables
  crop_meta_all.json                     aggregated metadata
"""
import argparse
import csv
import json
import math
import os
import sys
import time
import traceback
from multiprocessing import Pool

import numpy as np
import openslide
from PIL import Image, ImageDraw, ImageFont

Image.MAX_IMAGE_PIXELS = None

from scipy.ndimage import uniform_filter
from skimage import color, measure, morphology
from skimage.filters import threshold_otsu
import tifffile

# ----------------------------- parameters ---------------------------------
THUMB_MAX = 1024                 # thumbnail longest side (px)
TARGET_MPP = 0.5                 # model input resolution (um/px, 20x)
MIN_COMPONENT_MM2 = 2.0          # components below this are fragments
MAX_COMPONENTS = 2               # keep at most this many large components
MARGIN_FRAC = 0.05               # 5% margin ...
MARGIN_MIN_PX = 128              # ... or 128 level-0 px, whichever is larger
LOCAL_STD_WIN = 9                # window for local texture (thumbnail px)
LOCAL_STD_THR = 0.012            # texture threshold (on 0-1 gray)
TEXTURE_GRAY_MAX = 0.94          # texture term only below this gray
SAT_FLOOR = 0.005                # minimal saturation for texture term
SAT_SEED = 0.02                  # minimal saturation for dense tissue seeds
HOLE_FILL_MM2 = 1.0              # fill holes smaller than this for grouping
CLOSE_RADIUS_PX = 6              # thumbnail closing radius for grouping
SMALL_OBJ_MM2 = 0.2              # drop specks smaller than this
BORDER_CLEAR_PX = 2              # clear scan-edge lines at thumbnail border
STRIP_OUT_ROWS = 512             # output rows per read/write iteration
DEFLATE_LEVEL = 6


# ------------------------------ utilities ---------------------------------
def wsi_mpp(slide):
    for k in ("openslide.mpp-x", "openslide.mpp-y"):
        v = slide.properties.get(k)
        if v:
            try:
                return float(v)
            except ValueError:
                pass
    try:
        obj = float(slide.properties.get("openslide.objective-power", "40"))
        return 10.0 / obj
    except Exception:
        return 0.25


def build_masks(thumb):
    """Return (tissue_mask, group_mask, pen_mask, info).

    tissue_mask: actual tissue pixels (used for fractions).
    group_mask: hole-filled + closed mask (used for component grouping/bbox).
    """
    rgb = np.asarray(thumb.convert("RGB"), dtype=np.float32) / 255.0
    hsv = color.rgb2hsv(rgb)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    gray = color.rgb2gray(rgb)

    s_otsu = float(threshold_otsu(S))
    g_otsu = float(threshold_otsu(gray))

    # dense tissue seeds: Otsu-dark and not saturation-free glass
    seeds = ((gray < g_otsu) & (S > SAT_SEED)).astype(np.uint8)

    # soft support: near-Otsu gray OR textured pale tissue (fat, stroma);
    # hysteresis reconstruction keeps only soft pixels connected to seeds
    m1 = uniform_filter(gray, LOCAL_STD_WIN)
    m2 = uniform_filter(gray * gray, LOCAL_STD_WIN)
    local_std = np.sqrt(np.maximum(m2 - m1 * m1, 0.0))
    soft = ((gray < min(g_otsu + 0.05, 0.97)) |
            ((local_std > LOCAL_STD_THR) & (gray < TEXTURE_GRAY_MAX) & (S > SAT_FLOOR)))
    tissue = morphology.reconstruction(seeds, soft.astype(np.uint8), method="dilation").astype(bool)

    # pen / marker removal: strongly saturated blue-green ink or near-black
    pen = (S > 0.5) & (V < 0.55) & (H > 0.45) & (H < 0.72)
    dark = V < 0.12
    tissue = tissue & ~(pen | dark)

    # drop thin scan-edge lines / border artifacts (2 thumbnail px)
    if BORDER_CLEAR_PX > 0:
        b = BORDER_CLEAR_PX
        tissue[:b, :] = False
        tissue[-b:, :] = False
        tissue[:, :b] = False
        tissue[:, -b:] = False

    info = dict(saturation_otsu=s_otsu, gray_otsu=g_otsu,
                local_std_thr=LOCAL_STD_THR, gray_max_texture=TEXTURE_GRAY_MAX)
    return tissue, pen | dark, info


def components_from_mask(tissue, px_mm2):
    """Connected components + geometry. Returns list of dicts sorted by area."""
    min_obj = max(1, int(round(SMALL_OBJ_MM2 / px_mm2)))
    tissue = morphology.remove_small_objects(tissue, min_size=min_obj)
    group = morphology.remove_small_holes(tissue, area_threshold=max(1, int(round(HOLE_FILL_MM2 / px_mm2))))
    group = morphology.binary_closing(group, morphology.disk(CLOSE_RADIUS_PX))
    lab = measure.label(group)
    comps = []
    for p in measure.regionprops(lab):
        comp_mask = lab == p.label
        tissue_px = int(np.count_nonzero(tissue & comp_mask))
        if tissue_px == 0:
            continue
        y0, x0, y1, x1 = p.bbox
        comps.append(dict(
            id=int(p.label),
            tissue_area_mm2=float(tissue_px * px_mm2),
            group_area_mm2=float(p.area * px_mm2),
            bbox_thumb=[int(x0), int(y0), int(x1 - x0), int(y1 - y0)],
            solidity=float(p.solidity),
        ))
    comps.sort(key=lambda c: -c["tissue_area_mm2"])
    return comps, tissue, lab


def read_rgb_white(slide, x, y, w, h):
    """Read a level-0 region; pad outside slide bounds with white."""
    W, H = slide.dimensions
    out = np.full((h, w, 3), 255, dtype=np.uint8)
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(W, x + w), min(H, y + h)
    if x2 > x1 and y2 > y1:
        reg = slide.read_region((x1, y1), 0, (x2 - x1, y2 - y1)).convert("RGB")
        out[y1 - y:y2 - y, x1 - x:x2 - x] = np.asarray(reg)
    return out


def write_crop(slide, box, out_path, preview_path, mpp0, project=None):
    """Write crop at ~TARGET_MPP as tiled deflate TIFF; block-average from level 0.

    ``project`` is the cohort project (e.g. TCGA-KIRC) and is written into the
    TIFF ImageDescription so the crop is not mislabelled as the BRCA pilot.
    """
    x0, y0, w0, h0 = box
    k = max(1, int(round(TARGET_MPP / mpp0)))          # integer downsample
    out_w, out_h = int(math.ceil(w0 / k)), int(math.ceil(h0 / k))
    out = np.empty((out_h, out_w, 3), dtype=np.uint8)

    pw = min(1024, out_w)
    ps = out_w / pw
    ph = max(1, int(round(out_h / ps)))
    prev_im = Image.new("RGB", (pw, ph), "white")

    t0 = time.time()
    for oy in range(0, out_h, STRIP_OUT_ROWS):
        sh = min(STRIP_OUT_ROWS, out_h - oy)
        sy = y0 + oy * k
        arr = read_rgb_white(slide, x0, sy, out_w * k, sh * k)   # (sh*k, out_w*k, 3)
        block = arr.reshape(sh, k, out_w, k, 3).mean(axis=(1, 3), dtype=np.float32)
        out[oy:oy + sh] = np.clip(block + 0.5, 0, 255).astype(np.uint8)
        small = Image.fromarray(out[oy:oy + sh]).resize(
            (pw, max(1, int(math.ceil(sh / ps)) + 1)), Image.BOX)
        prev_im.paste(small, (0, int(math.floor(oy / ps))))
    prev_im.save(preview_path)

    out_mpp = mpp0 * k
    source = f"{project} WSI crop" if project else "WSI crop"
    desc = json.dumps({"source": source, "project": project,
                       "level0_box": [x0, y0, w0, h0],
                       "downsample_from_level0": k, "microns_per_pixel": out_mpp})
    tifffile.imwrite(
        out_path, out, tile=(256, 256), compression="deflate",
        compressionargs={"level": DEFLATE_LEVEL}, photometric="rgb",
        bigtiff=True, resolution=(10000.0 / out_mpp, 10000.0 / out_mpp),
        resolutionunit="CENTIMETER", description=desc, metadata=None,
    )
    del out
    return dict(saved_width=int(out_w), saved_height=int(out_h),
                downsample_from_level0=int(k), microns_per_pixel=float(out_mpp),
                write_seconds=round(time.time() - t0, 1))


def qc_overlay(thumb, tissue, pen, crop_boxes_thumb, comps, slide_id, out_path, extra_lines):
    ov = np.asarray(thumb.convert("RGB")).copy()
    ov[tissue] = (0.45 * ov[tissue] + 0.55 * np.array([0, 200, 0])).astype(np.uint8)
    ov[pen & ~tissue] = (0.35 * ov[pen & ~tissue] + 0.65 * np.array([255, 0, 0])).astype(np.uint8)
    im = Image.fromarray(ov)
    d = ImageDraw.Draw(im)
    for i, (bx, by, bw, bh) in enumerate(crop_boxes_thumb):
        d.rectangle([bx, by, bx + bw, by + bh], outline=(255, 215, 0), width=4)
        d.text((bx + 6, by + 6), f"crop {i}", fill=(255, 0, 0))
    y = 4
    for line in extra_lines:
        d.text((6, y), line, fill=(0, 0, 0))
        y += 14
    im.save(out_path)


# ------------------------------- per slide --------------------------------
def process_slide(args):
    row, out_dir, mask_cov = args
    t_start = time.time()
    sid = row["slide_submitter_id"]
    path = row["absolute_path"]
    slide_out = os.path.join(out_dir, "crops", sid)
    os.makedirs(slide_out, exist_ok=True)
    for d in ("thumbnails", "masks", "qc"):
        os.makedirs(os.path.join(out_dir, d), exist_ok=True)
    result = dict(slide_submitter_id=sid, case_submitter_id=row.get("case_submitter_id"),
                  project=row.get("project"), organ=row.get("organ"),
                  file_name=row["file_name"], source_path=path)
    try:
        slide = openslide.OpenSlide(path)
        W, H = slide.dimensions
        mpp0 = wsi_mpp(slide)
        mpp_y = float(slide.properties.get("openslide.mpp-y", mpp0))
        thumb = slide.get_thumbnail((THUMB_MAX, THUMB_MAX)).convert("RGB")
        tw, th = thumb.size
        down = W / tw
        thumb_mpp = mpp0 * down

        tissue, pen, thr = build_masks(thumb)
        px_mm2 = (thumb_mpp / 1000.0) ** 2
        comps, tissue2, lab = components_from_mask(tissue, px_mm2)
        tissue = tissue2

        # keep largest 2 components >= MIN_COMPONENT_MM2
        major = [c for c in comps if c["tissue_area_mm2"] >= MIN_COMPONENT_MM2]
        if not major and comps:
            kept = comps[:1]
            keep_rule = "fallback_largest"
        else:
            kept = major[:MAX_COMPONENTS]
            keep_rule = "largest_1_2" if len(major) > MAX_COMPONENTS else "all_major"
        dropped = [c for c in comps if c not in kept]
        for c in comps:
            c["kept"] = c in kept

        thumb.save(os.path.join(out_dir, "thumbnails", sid + ".png"))
        Image.fromarray((tissue * 255).astype(np.uint8)).save(
            os.path.join(out_dir, "masks", sid + ".tissue_mask.png"))

        # ---- crop boxes ----
        crops_meta = []
        boxes_thumb = []
        for idx, c in enumerate(kept):
            bx, by, bw, bh = c["bbox_thumb"]
            x0 = int(math.floor(bx * down)); y0 = int(math.floor(by * down))
            x1 = int(math.ceil((bx + bw) * down)); y1 = int(math.ceil((by + bh) * down))
            mx = max(MARGIN_MIN_PX, int(math.ceil(MARGIN_FRAC * (x1 - x0))))
            my = max(MARGIN_MIN_PX, int(math.ceil(MARGIN_FRAC * (y1 - y0))))
            X0 = max(0, x0 - mx); Y0 = max(0, y0 - my)
            X1 = min(W, x1 + mx); Y1 = min(H, y1 + my)
            margin_rule = "5pct_or_128px"
            if (X1 - X0) >= W and (Y1 - Y0) >= H:
                # full-slide guard: never emit the whole scan footprint
                mx = my = MARGIN_MIN_PX
                X0 = max(0, x0 - mx); Y0 = max(0, y0 - my)
                X1 = min(W, x1 + mx); Y1 = min(H, y1 + my)
                margin_rule = "full_slide_guard_128px"
                if (X1 - X0) >= W and (Y1 - Y0) >= H:
                    # last resort: trim 0.5% of the component bbox on each side
                    tbx = max(1, int(round(0.005 * (x1 - x0))))
                    tby = max(1, int(round(0.005 * (y1 - y0))))
                    X0 = max(0, x0 + tbx - mx); Y0 = max(0, y0 + tby - my)
                    X1 = min(W, x1 - tbx + mx); Y1 = min(H, y1 - tby + my)
                    margin_rule = "full_slide_guard_trim0.5pct_128px"
            bw0, bh0 = X1 - X0, Y1 - Y0

            # stats at thumbnail resolution
            tx0 = max(0, int(math.floor(X0 / down))); ty0 = max(0, int(math.floor(Y0 / down)))
            tx1 = min(tw, int(math.ceil(X1 / down))); ty1 = min(th, int(math.ceil(Y1 / down)))
            box_mask = np.zeros_like(tissue)
            box_mask[ty0:ty1, tx0:tx1] = True
            tis_mm2 = float(np.count_nonzero(tissue & box_mask) * px_mm2)
            crop_mm2 = (bw0 * mpp0 / 1000.0) * (bh0 * mpp_y / 1000.0)
            frac = tis_mm2 / crop_mm2 if crop_mm2 > 0 else 0.0
            pen_frac = float(np.count_nonzero(pen & box_mask) * px_mm2 / crop_mm2) if crop_mm2 > 0 else 0.0
            boxes_thumb.append((tx0, ty0, tx1 - tx0, ty1 - ty0))

            name = f"{sid}.comp{c['id']:02d}"
            tif_path = os.path.join(slide_out, name + ".tif")
            prev_path = os.path.join(slide_out, name + ".preview.png")
            wr = write_crop(slide, (X0, Y0, bw0, bh0), tif_path, prev_path, mpp0,
                            project=row.get("project"))
            # per-crop tissue mask (thumbnail scale) for downstream tile filtering
            mpath = os.path.join(out_dir, "masks", name + ".mask.png")
            Image.fromarray((tissue[ty0:ty1, tx0:tx1] * 255).astype(np.uint8)).save(mpath)

            crops_meta.append(dict(
                component_id=int(c["id"]),
                project=row.get("project"), organ=row.get("organ"),
                x0=int(X0), y0=int(Y0), width=int(bw0), height=int(bh0),
                level=0,
                microns_per_pixel=wr["microns_per_pixel"],
                level0_microns_per_pixel=float(mpp0),
                downsample_from_level0=wr["downsample_from_level0"],
                saved_width=wr["saved_width"], saved_height=wr["saved_height"],
                component_box_thumb=[int(v) for v in c["bbox_thumb"]],
                margin_px=[int(mx), int(my)],
                margin_rule=margin_rule,
                tissue_fraction=round(frac, 6), blank_fraction=round(1 - frac, 6),
                pen_fraction=round(pen_frac, 6),
                tissue_area_mm2=round(tis_mm2, 3), crop_area_mm2=round(crop_mm2, 3),
                file=os.path.relpath(tif_path, out_dir),
                preview=os.path.relpath(prev_path, out_dir),
                mask_file=os.path.relpath(mpath, out_dir),
                mask_microns_per_pixel=round(thumb_mpp, 4),
                file_bytes=int(os.path.getsize(tif_path)),
                write_seconds=wr["write_seconds"],
            ))

        # ---- slide-level stats ----
        slide_tissue_mm2 = float(np.count_nonzero(tissue) * px_mm2)
        slide_area_mm2 = (W * mpp0 / 1000.0) * (H * mpp_y / 1000.0)
        after_box = np.zeros_like(tissue)
        for (tx, ty, twd, tht) in boxes_thumb:
            after_box[ty:ty + tht, tx:tx + twd] = True
        after_mm2 = float(np.count_nonzero(tissue & after_box) * px_mm2)
        # physical area of union of crop boxes (thumbnail pixels -> mm2)
        union_crop_mm2 = float(np.count_nonzero(after_box) * px_mm2)
        after_frac = after_mm2 / union_crop_mm2 if union_crop_mm2 > 0 else 0.0

        # GrandQC comparison
        gq_frac = gq_iou = gq_prec = gq_rec = None
        if mask_cov and mask_cov.get("mask_exists") == "1" and mask_cov.get("mask_level") == "slide":
            try:
                mp = os.path.join("/path/to/tcga/tcga", mask_cov["mask_relpath"])
                gm = np.array(Image.open(mp).resize((tw, th), Image.NEAREST))
                gt = np.isin(gm, [1, 2, 6])
                gq_frac = float(gt.mean())
                inter = np.count_nonzero(tissue & gt)
                gq_iou = float(inter / max(1, np.count_nonzero(tissue | gt)))
                gq_prec = float(inter / max(1, np.count_nonzero(tissue)))
                gq_rec = float(inter / max(1, np.count_nonzero(gt)))
            except Exception as e:
                result["grandqc_error"] = str(e)

        extra = [
            f"{sid}  {W}x{H}px  {mpp0:.4f}um/px",
            f"tissue before={slide_tissue_mm2 / slide_area_mm2:.3f}  after={after_frac:.3f}",
            f"components={len(comps)} major={len(major)} crops={len(kept)}",
        ]
        qc_overlay(thumb, tissue, pen, boxes_thumb, comps, sid,
                   os.path.join(out_dir, "qc", sid + "_overlay.png"), extra)

        meta = dict(
            slide_submitter_id=sid, case_submitter_id=row.get("case_submitter_id"),
            project=row.get("project"), organ=row.get("organ"),
            file_name=row["file_name"], source_path=path,
            slide_dimensions=[int(W), int(H)],
            level0_microns_per_pixel=[float(mpp0), float(mpp_y)],
            objective_power=slide.properties.get("openslide.objective-power"),
            level_count=int(slide.level_count),
            level_downsamples=[float(v) for v in slide.level_downsamples],
            thumbnail_px=[int(tw), int(th)],
            thumbnail_downsample=float(down),
            thumbnail_microns_per_pixel=float(thumb_mpp),
            mask_method=dict(
                description="HSV saturation + Otsu gray + texture hysteresis on thumbnail; "
                            "pen/dark removal; small-object removal; hole fill + closing for grouping",
                **{k: round(v, 6) for k, v in thr.items()}),
            tissue_fraction_slide=round(slide_tissue_mm2 / slide_area_mm2, 6),
            blank_fraction_slide=round(1 - slide_tissue_mm2 / slide_area_mm2, 6),
            pen_fraction_slide=round(float(np.count_nonzero(pen) * px_mm2 / slide_area_mm2), 6),
            grandqc_tissue_fraction=gq_frac,
            mask_agreement_vs_grandqc=dict(iou=gq_iou, precision=gq_prec, recall=gq_rec),
            n_components_total=len(comps), n_components_major=len(major),
            keep_rule=keep_rule,
            components=[dict(component_id=c["id"], tissue_area_mm2=round(c["tissue_area_mm2"], 3),
                             group_area_mm2=round(c["group_area_mm2"], 3),
                             bbox_thumb=c["bbox_thumb"], solidity=round(c["solidity"], 3),
                             kept=bool(c["kept"])) for c in comps],
            dropped_components=[dict(component_id=c["id"],
                                     tissue_area_mm2=round(c["tissue_area_mm2"], 3),
                                     reason="below_min_area_or_rank>%d" % MAX_COMPONENTS)
                                for c in dropped],
            n_crops=len(kept),
            crops=crops_meta,
            tissue_area_after_crop_mm2=round(after_mm2, 3),
            crop_union_area_mm2=round(union_crop_mm2, 3),
            tissue_fraction_after_crop=round(after_frac, 6),
            blank_fraction_after_crop=round(1 - after_frac, 6),
            runtime_seconds=None,
        )
        meta["runtime_seconds"] = round(time.time() - t_start, 1)
        with open(os.path.join(slide_out, "crop_meta.json"), "w") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
        result.update(meta)
        slide.close()
        return result
    except Exception:
        result["error"] = traceback.format_exc()
        result["runtime_seconds"] = round(time.time() - t_start, 1)
        return result


# -------------------------------- main ------------------------------------
def crop_outputs_exist(row, out_dir):
    """True if complete crops + crop_meta.json already exist under out_dir."""
    sid = row["slide_submitter_id"]
    meta_path = os.path.join(out_dir, "crops", sid, "crop_meta.json")
    if not os.path.exists(meta_path):
        return False, "missing crop_meta.json"
    try:
        with open(meta_path, encoding="utf-8") as fh:
            meta = json.load(fh)
    except Exception as exc:
        return False, f"unreadable crop_meta.json: {exc}"
    if meta.get("error"):
        return False, "crop_meta.json contains error"
    crops = meta.get("crops") or []
    if not crops:
        return False, "no crops in crop_meta.json"
    for c in crops:
        p = os.path.join(out_dir, c["file"])
        if not os.path.exists(p):
            return False, f"missing crop file {c['file']}"
        expected = c.get("file_bytes")
        if expected and os.path.getsize(p) != int(expected):
            return False, f"size mismatch for {c['file']}"
    return True, f"{len(crops)} crop(s)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot-csv", dest="pilot_csv",
                    default="/path/to/histoviriomics/analysis/R2.5_validation/tcga_pilot/pilot_5.csv",
                    help="input CSV with slide_submitter_id/absolute_path/file_name/... "
                         "(legacy name; any cohort CSV works)")
    ap.add_argument("--cohort-csv", dest="pilot_csv", default=argparse.SUPPRESS,
                    help="alias of --pilot-csv (for production cohorts such as cohort_200_casecohort.csv)")
    ap.add_argument("--out-dir", default="/path/to/histoviriomics/analysis/R2.5_validation/tcga_pilot/tissue_crops")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--only", default=None, help="comma-separated slide ids (debug)")
    ap.add_argument("--skip-existing", action="store_true",
                    help="skip slides whose crops already exist and are complete under --out-dir")
    ap.add_argument("--no-aggregate", action="store_true",
                    help="per-slide / parallel mode: do not write aggregate CSVs, JSON or contact sheet; "
                         "write one result JSON per slide instead")
    ap.add_argument("--result-json", default=None,
                    help="path for the per-slide result JSON (only with --no-aggregate and one selected row)")
    ap.add_argument("--plan", action="store_true",
                    help="print selected slides and existing-crop status as JSON, then exit")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.pilot_csv)))
    if args.only:
        want = set(x.strip() for x in args.only.split(","))
        rows = [r for r in rows if r["slide_submitter_id"] in want]
    if not rows:
        print("no slides selected", file=sys.stderr)
        sys.exit(2)
    if args.result_json and len(rows) > 1:
        ap.error("--result-json requires exactly one selected slide")
    if args.plan:
        plan = []
        for r in rows:
            ok, why = crop_outputs_exist(r, args.out_dir)
            plan.append(dict(slide_submitter_id=r["slide_submitter_id"],
                             case_submitter_id=r.get("case_submitter_id"),
                             project=r.get("project"),
                             source_path=r.get("absolute_path"),
                             crop_exists=bool(ok), detail=why))
        print(json.dumps(dict(input_csv=args.pilot_csv, out_dir=args.out_dir,
                              n_rows=len(rows),
                              n_existing=sum(1 for p in plan if p["crop_exists"]),
                              n_missing=sum(1 for p in plan if not p["crop_exists"]),
                              slides=plan), indent=2, ensure_ascii=False))
        return
    if args.skip_existing:
        kept, n_skip = [], 0
        for r in rows:
            ok, why = crop_outputs_exist(r, args.out_dir)
            if ok:
                n_skip += 1
                print(f"SKIP existing {r['slide_submitter_id']} ({why})")
            else:
                kept.append(r)
        print(f"skip-existing: {n_skip} complete, {len(kept)} to process")
        rows = kept
        if not rows:
            print("nothing to do")
            return
    # GrandQC mask index
    mask_cov = {}
    mc_path = "/path/to/tcga/tcga/meta/mask_coverage.tsv"
    if os.path.exists(mc_path):
        for r in csv.DictReader(open(mc_path), delimiter="\t"):
            if r["file_name"] in {x["file_name"] for x in rows}:
                mask_cov[r["file_name"]] = r

    os.makedirs(args.out_dir, exist_ok=True)
    payload = [(r, args.out_dir, mask_cov.get(r["file_name"])) for r in rows]
    with Pool(min(args.workers, len(payload))) as pool:
        results = pool.map(process_slide, payload)

    n_errors = sum(1 for r in results if "error" in r)
    if args.no_aggregate:
        # Parallel / per-slide mode: independent result JSON per slide, no
        # shared aggregate files (safe to run several processes concurrently).
        os.makedirs(os.path.join(args.out_dir, "per_slide"), exist_ok=True)
        for r in results:
            sid = r["slide_submitter_id"]
            path = args.result_json or os.path.join(args.out_dir, "per_slide", sid + ".json")
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(r, fh, indent=2, ensure_ascii=False)
            if "error" in r:
                print("ERROR", sid, r["error"], file=sys.stderr)
            else:
                print(f"{sid}: crops={len(r['crops'])} "
                      f"tissue_before={r['tissue_fraction_slide']:.3f} "
                      f"after={r['tissue_fraction_after_crop']:.3f} "
                      f"time={r['runtime_seconds']}s -> {path}")
        sys.exit(1 if n_errors else 0)

    # ---------------- aggregate ----------------
    crop_rows = []
    slide_rows = []
    for r in results:
        if "error" in r:
            print("ERROR", r["slide_submitter_id"], r["error"], file=sys.stderr)
            slide_rows.append(dict(slide_submitter_id=r["slide_submitter_id"], error=r["error"]))
            continue
        slide_rows.append(dict(
            slide_submitter_id=r["slide_submitter_id"], case_submitter_id=r["case_submitter_id"],
            project=r["project"], width=r["slide_dimensions"][0], height=r["slide_dimensions"][1],
            mpp_x=r["level0_microns_per_pixel"][0], mpp_y=r["level0_microns_per_pixel"][1],
            objective_power=r["objective_power"], thumbnail_px=f"{r['thumbnail_px'][0]}x{r['thumbnail_px'][1]}",
            thumbnail_downsample=round(r["thumbnail_downsample"], 4),
            tissue_fraction_slide=r["tissue_fraction_slide"],
            grandqc_tissue_fraction=r["grandqc_tissue_fraction"],
            iou_vs_grandqc=r["mask_agreement_vs_grandqc"]["iou"],
            precision_vs_grandqc=r["mask_agreement_vs_grandqc"]["precision"],
            recall_vs_grandqc=r["mask_agreement_vs_grandqc"]["recall"],
            pen_fraction_slide=r["pen_fraction_slide"],
            n_components_total=r["n_components_total"], n_components_major=r["n_components_major"],
            keep_rule=r["keep_rule"], n_crops=r["n_crops"],
            tissue_area_after_crop_mm2=r["tissue_area_after_crop_mm2"],
            crop_union_area_mm2=r["crop_union_area_mm2"],
            tissue_fraction_after_crop=r["tissue_fraction_after_crop"],
            blank_fraction_after_crop=r["blank_fraction_after_crop"],
            runtime_seconds=r["runtime_seconds"],
        ))
        for c in r["crops"]:
            crop_rows.append(dict(
                slide_submitter_id=r["slide_submitter_id"], component_id=c["component_id"],
                x0=c["x0"], y0=c["y0"], width=c["width"], height=c["height"], level=c["level"],
                microns_per_pixel=c["microns_per_pixel"],
                downsample_from_level0=c["downsample_from_level0"],
                saved_width=c["saved_width"], saved_height=c["saved_height"],
                margin_x=c["margin_px"][0], margin_y=c["margin_px"][1],
                tissue_fraction=c["tissue_fraction"], blank_fraction=c["blank_fraction"],
                tissue_area_mm2=c["tissue_area_mm2"], crop_area_mm2=c["crop_area_mm2"],
                file=c["file"], file_bytes=c["file_bytes"],
            ))

    if crop_rows:
        with open(os.path.join(args.out_dir, "crop_stats.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(crop_rows[0].keys()))
            w.writeheader(); w.writerows(crop_rows)
    if slide_rows:
        keys = sorted({k for r in slide_rows for k in r})
        with open(os.path.join(args.out_dir, "slide_summary.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader(); w.writerows(slide_rows)
    with open(os.path.join(args.out_dir, "crop_meta_all.json"), "w") as f:
        json.dump([r for r in results], f, indent=2, ensure_ascii=False)

    # contact sheet
    overlays = [os.path.join(args.out_dir, "qc", r["slide_submitter_id"] + "_overlay.png")
                for r in results if "error" not in r]
    if overlays:
        ims = [Image.open(p) for p in overlays]
        cw, ch = 700, 520
        ncol = 3
        nrow = int(math.ceil(len(ims) / ncol))
        sheet = Image.new("RGB", (cw * ncol, ch * nrow), "white")
        for i, im in enumerate(ims):
            im.thumbnail((cw, ch))
            sheet.paste(im, ((i % ncol) * cw, (i // ncol) * ch))
        sheet.save(os.path.join(args.out_dir, "qc", "contact_sheet.png"))

    # console summary
    print("\n=== slide summary ===")
    for r in slide_rows:
        if "error" in r:
            print(f"{r['slide_submitter_id']}: ERROR")
            continue
        print(f"{r['slide_submitter_id']}: comps={r['n_components_total']} major={r['n_components_major']} "
              f"crops={r['n_crops']} tissue_before={r['tissue_fraction_slide']:.3f} "
              f"after={r['tissue_fraction_after_crop']:.3f} blank_after={r['blank_fraction_after_crop']:.3f} "
              f"GQ={r['grandqc_tissue_fraction']} IoU={r['iou_vs_grandqc']} time={r['runtime_seconds']}s")
    print("\n=== crops ===")
    for c in crop_rows:
        print(f"{c['slide_submitter_id']} comp{c['component_id']}: "
              f"({c['x0']},{c['y0']},{c['width']},{c['height']}) L{c['level']} "
              f"{c['microns_per_pixel']:.3f}um/px {c['saved_width']}x{c['saved_height']} "
              f"tissue={c['tissue_fraction']:.3f} file={c['file_bytes']/1e6:.1f}MB")
    print("\nwrote", args.out_dir)
    sys.exit(1 if n_errors else 0)


if __name__ == "__main__":
    main()
