#!/usr/bin/env python3
"""Generate README.txt (data dictionary + run summary) from crop outputs."""
import csv, json, os

BASE = "/path/to/histoviriomics/analysis/R2.5_validation/tcga_pilot/tissue_crops"

slides = list(csv.DictReader(open(os.path.join(BASE, "slide_summary.csv"))))
crops = list(csv.DictReader(open(os.path.join(BASE, "crop_stats.csv"))))
metas = {}
for s in slides:
    p = os.path.join(BASE, "crops", s["slide_submitter_id"], "crop_meta.json")
    if os.path.exists(p):
        metas[s["slide_submitter_id"]] = json.load(open(p))

lines = []
lines.append("TCGA-BRCA pilot (5 WSIs) - tissue masks and model-resolution crops")
lines.append("=" * 74)
lines.append("")
lines.append("Scope: TCGA-BRCA only (single cancer type). This pilot and the 100-case")
lines.append("cohort are BRCA-only by design; no pan-cancer samples are included.")
lines.append("")
lines.append("Source WSIs are READ-ONLY (/path/to/tcga/tcga/wsi/TCGA-BRCA/*.svs).")
lines.append("All outputs live under this directory. Nothing in /data4 was modified.")
lines.append("")
lines.append("Method")
lines.append("------")
lines.append("- ~1024 px thumbnail per SVS; tissue mask = HSV saturation seeds (Otsu gray)")
lines.append("  + Otsu-gray/texture hysteresis (captures pale fat/stroma), then pen/dark")
lines.append("  artifact removal and small-object removal (0.2 mm2).")
lines.append("- Component grouping: fill holes <1 mm2, closing r=6 thumbnail px; connected")
lines.append("  components. Components >= 2 mm2 are 'major'; largest 1-2 major components are")
lines.append("  cropped (one rectangle each); smaller fragments are reported but not cropped.")
lines.append("- Crop margin: max(5% of bbox side, 128 level-0 px). If that would")
lines.append("  reproduce the whole scan footprint (tissue spans the scan), a full-slide")
lines.append("  guard uses a 128 px margin and a 0.5% bbox trim instead, so no crop is")
lines.append("  identical to the input WSI. This guard triggered for one pilot case.")
lines.append("- Crops are saved at 0.5 um/px (20x-equivalent) by exact 2x2 block averaging")
lines.append("  from source level 0 (TCGA-BRCA scans are ~0.248-0.2505 um/px at level 0).")
lines.append("  0.5 um/px is the input resolution of Loki (RESOLUTION=0.5) and STPath")
lines.append("  (112 px Visium spots); ROSIE uses 128 px patches and consumes the same crop.")
lines.append("- Crop files are single-level tiled TIFFs (deflate lossless, 256x256 tiles),")
lines.append("  with TIFF resolution tags set to the crop mpp, readable by openslide.")
lines.append("")
lines.append("Coordinate conventions in crop_meta.json")
lines.append("-----------------------------------------")
lines.append("x0,y0,width,height : source level-0 pixel coordinates of the saved crop")
lines.append("                     (margin included, clipped to slide bounds).")
lines.append("level              : level index of the saved crop TIFF (always 0 here; the")
lines.append("                     file is single-level).")
lines.append("downsample_from_level0 : integer block factor used from source level 0 (2).")
lines.append("microns_per_pixel  : exact mpp of the saved crop (~0.496-0.501).")
lines.append("component_id       : connected-component label kept in this crop.")
lines.append("tissue_fraction    : tissue area / crop area (thumbnail-scale mask).")
lines.append("blank_fraction     : 1 - tissue_fraction.")
lines.append("margin_rule        : '5pct_or_128px' normally; 'full_slide_guard_*' when")
lines.append("                     5% margins would reproduce the whole scan footprint.")
lines.append("")
lines.append("Files")
lines.append("-----")
lines.append("crops/<slide>/<slide>.compNN.tif        model-resolution crop (0.5 um/px)")
lines.append("crops/<slide>/crop_meta.json            per-slide components + crop metadata")
lines.append("crops/<slide>/<slide>.compNN.preview.png  downsampled crop preview")
lines.append("masks/<slide>.tissue_mask.png           thumbnail-scale tissue mask (0/255)")
lines.append("masks/<slide>.compNN.mask.png           tissue mask inside each crop bbox, at")
lines.append("                                        thumbnail scale (mask_microns_per_pixel)")
lines.append("thumbnails/<slide>.png                  original ~1024 px thumbnail")
lines.append("qc/<slide>_overlay.png                  mask + crop box QC overlay")
lines.append("qc/contact_sheet.png                    all five slides")
lines.append("crop_stats.csv                          per-crop stats")
lines.append("slide_summary.csv                       per-slide stats")
lines.append("crop_meta_all.json                      all crop metadata")
lines.append("crop_manifest.csv                       absolute paths + sha256 + sizes")
lines.append("")
lines.append("Per-slide results")
lines.append("-----------------")
hdr = ("slide", "comps(all/major)", "crops", "tissue_before", "tissue_after",
       "blank_after", "GrandQC_frac", "IoU_vs_GrandQC")
lines.append(("{:<28} {:>12} {:>5} {:>13} {:>12} {:>11} {:>11} {:>13}").format(*hdr))
for s in slides:
    lines.append(("{:<28} {:>12} {:>5} {:>13} {:>12} {:>11} {:>11} {:>13}").format(
        s["slide_submitter_id"],
        f"{s['n_components_total']}/{s['n_components_major']}",
        s["n_crops"],
        f"{float(s['tissue_fraction_slide']):.3f}",
        f"{float(s['tissue_fraction_after_crop']):.3f}",
        f"{float(s['blank_fraction_after_crop']):.3f}",
        f"{float(s['grandqc_tissue_fraction']):.3f}" if s["grandqc_tissue_fraction"] else "NA",
        f"{float(s['iou_vs_grandqc']):.3f}" if s["iou_vs_grandqc"] else "NA"))
lines.append("")
lines.append("Per-crop results")
lines.append("----------------")
lines.append("{:<28} {:>4} {:>24} {:>16} {:>9} {:>9} {:>12}".format(
    "slide", "comp", "level0 x0,y0,w,h", "saved px", "tissue", "blank", "size MB"))
for c in crops:
    lines.append("{:<28} {:>4} {:>24} {:>16} {:>9} {:>9} {:>12}".format(
        c["slide_submitter_id"], c["component_id"],
        f"{c['x0']},{c['y0']},{c['width']},{c['height']}",
        f"{c['saved_width']}x{c['saved_height']}",
        f"{float(c['tissue_fraction']):.3f}",
        f"{float(c['blank_fraction']):.3f}",
        f"{int(c['file_bytes'])/1e6:.1f}"))
lines.append("")
notes = []
for sid, m in metas.items():
    if m.get("n_components_total", 0) > m.get("n_components_major", 0):
        dropped = [f"comp{d['component_id']} ({d['tissue_area_mm2']:.2f} mm2)"
                   for d in m.get("dropped_components", [])]
        notes.append(f"- {sid}: ignored small component(s): " + ", ".join(dropped))
    if m.get("n_crops", 0) > 1:
        notes.append(f"- {sid}: {m['n_crops']} large sections cropped separately.")
if notes:
    lines.append("Component notes")
    lines.append("--------------")
    lines.extend(notes)
    lines.append("")
lines.append("Validation")
lines.append("----------")
lines.append("- Crop TIFFs re-opened with OpenSlide: dimensions and mpp tags match metadata;")
lines.append("  sampled 256x256 patches reproduce the source level-0 region after 2x2")
lines.append("  block averaging (mean |diff| < 1 intensity unit).")
lines.append("- Mask agreement with the independent GrandQC slide masks (tissue=1+2+6)")
lines.append("  is reported per slide in slide_summary.csv (IoU/precision/recall).")
lines.append("")

with open(os.path.join(BASE, "README.txt"), "w") as f:
    f.write("\n".join(lines))
print("wrote", os.path.join(BASE, "README.txt"))
