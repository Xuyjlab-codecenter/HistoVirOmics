#!/usr/bin/env python3
"""Build a filtered crop root containing only the leftmost major component.

Rule (pre-specified, outcome-blinded):
  For each slide, among the crops retained by crop_tissue.py (max 2 major
  components), select the crop with the smallest level-0 x0; ties -> smallest y0.
  If a slide has one crop, select it.

The filtered root is a symlink view of the existing crops/masks; no image data
are copied. Model scripts and the production driver can use:

  --crop-root  production_200/leftmost_crops
  --meta-json  production_200/leftmost_crops/crop_meta_all.json

Outputs:
  leftmost_crops/crops/<slide>/<selected files> (symlinks)
  leftmost_crops/crops/<slide>/crop_meta.json   (filtered, one crop)
  leftmost_crops/masks/<selected mask>          (symlink)
  leftmost_crops/crop_meta_all.json
  leftmost_crops/leftmost_selection.csv
  leftmost_crops/crop_stats.csv
  leftmost_crops/slide_summary.csv
"""
import csv
import json
import os
import shutil

SRC = "/path/to/histoviriomics/analysis/R2.5_validation/production_200/tissue_crops"
DST = "/path/to/histoviriomics/analysis/R2.5_validation/production_200/leftmost_crops"


def link_or_copy(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.lexists(dst):
        os.remove(dst)
    os.symlink(os.path.abspath(src), dst)


def main():
    if os.path.exists(DST):
        shutil.rmtree(DST)
    os.makedirs(os.path.join(DST, "crops"), exist_ok=True)
    os.makedirs(os.path.join(DST, "masks"), exist_ok=True)

    src_meta = json.load(open(os.path.join(SRC, "crop_meta_all.json")))
    filtered = []
    selection_rows = []

    for slide in src_meta:
        sid = slide["slide_submitter_id"]
        crops = slide.get("crops") or []
        if not crops:
            raise SystemExit(f"no crops: {sid}")
        # leftmost = smallest x0, then smallest y0
        leftmost = sorted(crops, key=lambda c: (float(c["x0"]), float(c["y0"])))[0]
        largest = max(crops, key=lambda c: float(c.get("tissue_area_mm2") or 0))
        left_area = float(leftmost.get("tissue_area_mm2") or 0)
        max_area = float(largest.get("tissue_area_mm2") or 0)
        # Guard: a tiny left-edge fragment is not the second serial section.
        # If the leftmost component is <50% of the largest component's tissue
        # area, use the largest component instead. Pre-specified, outcome-blinded.
        if max_area > 0 and left_area < 0.5 * max_area:
            chosen = largest
            selection_rule = "largest_fallback_leftmost_fragment_lt50pct"
        else:
            chosen = leftmost
            selection_rule = "leftmost_level0_x0_then_y0"
        others = [c for c in crops if c is not chosen]

        out_slide = dict(slide)
        out_slide["crops"] = [chosen]
        out_slide["n_crops_available"] = len(crops)
        out_slide["selected_component_id"] = int(chosen["component_id"])
        out_slide["selection_rule"] = selection_rule
        out_slide["leftmost_component_id"] = int(leftmost["component_id"])
        out_slide["leftmost_area_mm2"] = left_area
        out_slide["largest_area_mm2"] = max_area
        out_slide["selection_rationale"] = (
            "TCGA-BRCA slides often contain two adjacent serial sections that are "
            "near-identical; one representative component avoids pseudo-replication. "
            "Primary rule: leftmost level-0 x0. Guard: if the leftmost component is "
            "<50% of the largest component's tissue area (a small fragment, not a "
            "serial section), use the largest component. Selection is geometric and "
            "outcome-blinded."
        )

        slide_dir = os.path.join(DST, "crops", sid)
        os.makedirs(slide_dir, exist_ok=True)

        # symlink selected image, preview, mask
        for key in ("file", "preview", "mask_file"):
            rel = chosen.get(key)
            if not rel:
                continue
            src = os.path.join(SRC, rel)
            if not os.path.exists(src):
                raise SystemExit(f"missing {key} for {sid}: {src}")
            # preserve the relative layout: crops/... -> crops/..., masks/... -> masks/...
            dst = os.path.join(DST, rel)
            link_or_copy(src, dst)

        with open(os.path.join(slide_dir, "crop_meta.json"), "w",
                  encoding="utf-8") as fh:
            json.dump(out_slide, fh, indent=1, ensure_ascii=False)
        filtered.append(out_slide)

        selection_rows.append(dict(
            slide_submitter_id=sid,
            case_submitter_id=slide.get("case_submitter_id", ""),
            n_crops_available=len(crops),
            selection_rule=selection_rule,
            leftmost_component_id=int(leftmost["component_id"]),
            leftmost_area_mm2=left_area,
            largest_area_mm2=max_area,
            leftmost_area_ratio=(left_area / max_area if max_area else ""),
            selected_component_id=int(chosen["component_id"]),
            selected_x0=chosen["x0"],
            selected_y0=chosen["y0"],
            selected_tissue_area_mm2=chosen.get("tissue_area_mm2", ""),
            selected_tissue_fraction=chosen.get("tissue_fraction", ""),
            other_component_ids=";".join(str(c["component_id"]) for c in others),
            other_x0=";".join(str(c["x0"]) for c in others),
            other_tissue_area_mm2=";".join(str(c.get("tissue_area_mm2", "")) for c in others),
            selected_is_largest=(
                "yes" if chosen.get("tissue_area_mm2", 0) >= max(
                    (c.get("tissue_area_mm2", 0) for c in crops), default=0
                ) else "no"
            ),
        ))

    with open(os.path.join(DST, "crop_meta_all.json"), "w",
              encoding="utf-8") as fh:
        json.dump(filtered, fh, indent=1, ensure_ascii=False)

    fields = list(selection_rows[0].keys())
    with open(os.path.join(DST, "leftmost_selection.csv"), "w",
              newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(selection_rows)

    # filtered crop_stats.csv
    src_stats = os.path.join(SRC, "crop_stats.csv")
    if os.path.exists(src_stats):
        rows = list(csv.DictReader(open(src_stats)))
        selected = {(r["slide_submitter_id"], str(r["selected_component_id"]))
                    for r in selection_rows}
        keep = [r for r in rows
                if (r["slide_submitter_id"], str(r["component_id"])) in selected]
        if keep:
            with open(os.path.join(DST, "crop_stats.csv"), "w",
                      newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(keep[0].keys()))
                w.writeheader()
                w.writerows(keep)

    # filtered slide_summary.csv
    src_slide = os.path.join(SRC, "slide_summary.csv")
    if os.path.exists(src_slide):
        rows = list(csv.DictReader(open(src_slide)))
        keep = [r for r in rows if r["slide_submitter_id"] in {x["slide_submitter_id"] for x in selection_rows}]
        if keep:
            with open(os.path.join(DST, "slide_summary.csv"), "w",
                      newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(keep[0].keys()))
                w.writeheader()
                w.writerows(keep)

    n_multi = sum(1 for r in selection_rows if int(r["n_crops_available"]) > 1)
    print(f"wrote {DST}")
    print(f"slides={len(selection_rows)} multi_crop={n_multi} "
          f"selected_comp_ids={sorted({r['selected_component_id'] for r in selection_rows})}")
    print("selected_is_largest:",
          {k: sum(1 for r in selection_rows if r["selected_is_largest"] == k)
           for k in ("yes", "no")})


if __name__ == "__main__":
    main()
