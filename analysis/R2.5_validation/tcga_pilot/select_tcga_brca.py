#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Read-only selection of a TCGA-BRCA clinical-validation cohort for R2.5.

Single cancer type only: TCGA-BRCA.  No pan-cancer mixing.

Outputs (under /path/to/histoviriomics/analysis/R2.5_validation/tcga_pilot):
  - cohort_100_brca.csv        100 BRCA candidate slides (40 events / 60 censored),
                               stratified by OS event and slide-size tertile
  - pilot_5.csv                5 BRCA pilot slides spanning event status and size
  - selection_summary_brca.csv BRCA totals and cohort/pilot counts
  - README_brca.md             human-readable description

Nothing under /path/to/tcga/tcga is written or modified.

Selection rules
---------------
1. project == TCGA-BRCA.
2. slide_type == DX.
3. sample_type == Primary Tumor (tumor_descriptor == Primary).
4. os_time_days > 0 and os_event in {0,1}.
5. has_rnaseq_same_sample == 1.
6. WSI file exists under /path/to/tcga/tcga/wsi/TCGA-BRCA/<file_name>.
7. One slide per case: prefer a unique is_largest_slide == 1; else a unique
   is_first_slide == 1; else the largest file.

100-slide candidate list
------------------------
Slide size is size_bytes of the case-level selected slide, split into
tertiles (cut points computed on the eligible case set).  The cohort
deliberately oversamples events (40 of 145 eligible events) so that a
survival model can actually be fitted; the remaining 60 slides are
censored.  Within each event stratum, slides are allocated across the
three size tertiles proportionally to stratum size (largest-remainder
rounding, minimum 1 per cell).  Random seed = 20261117.

Pilot 5
-------
Pilot slides are drawn from the 100-slide cohort and must have
qc_small_file == 0 and a usable, unambiguous slide-level GrandQC mask.
Two event slides are chosen (small and large tissue area halves of the
event pool) and three censored slides (small / medium / large thirds of
the censored pool), so the pilot spans both event status and tissue size.
"""

import collections
import csv
import math
import os
import random
import statistics

import numpy as np
from PIL import Image
from scipy import ndimage

Image.MAX_IMAGE_PIXELS = None

PROJECT = "TCGA-BRCA"
TCGA_ROOT = "/path/to/tcga/tcga"
SLIDES_TSV = os.path.join(TCGA_ROOT, "meta", "slides_master.tsv")
CASES_TSV = os.path.join(TCGA_ROOT, "meta", "cases_master.tsv")
MASKS_TSV = os.path.join(TCGA_ROOT, "meta", "mask_coverage.tsv")
HEADERS_TSV = os.path.join(TCGA_ROOT, "meta", "slide_headers.tsv")
OUT_DIR = "/path/to/histoviriomics/analysis/R2.5_validation/tcga_pilot"
SEED = 20261117
N_COHORT = 100
N_EVENT_COHORT = 40          # 40 of 145 eligible events (27.6%)
N_CENSORED_COHORT = 60
N_PILOT = 5
N_PILOT_EVENTS = 2
N_PILOT_CENSORED = 3


def read_tsv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def write_csv(path, fieldnames, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def os_valid(row):
    try:
        return float(row["os_time_days"]) > 0 and row["os_event"] in ("0", "1")
    except (TypeError, ValueError):
        return False


def slide_path(row):
    return os.path.join(TCGA_ROOT, "wsi", row["project"], row["file_name"])


def allocate_largest_remainder(total, counts):
    """Allocate `total` across keys proportional to counts, min 1 per key."""
    keys = sorted(counts)
    denom = sum(counts.values())
    if total < len(keys):
        raise SystemExit("quota smaller than number of strata")
    raw = {k: total * counts[k] / denom for k in keys}
    alloc = {k: max(1, int(math.floor(raw[k]))) for k in keys}
    remaining = total - sum(alloc.values())
    if remaining < 0:
        # Trim from the smallest fractional parts, never below 1.
        order = sorted(keys, key=lambda k: raw[k] - math.floor(raw[k]))
        for k in order:
            while remaining < 0 and alloc[k] > 1:
                alloc[k] -= 1
                remaining += 1
    elif remaining > 0:
        order = sorted(
            keys,
            key=lambda k: (-(raw[k] - math.floor(raw[k])), k),
        )
        i = 0
        while remaining > 0:
            alloc[order[i % len(order)]] += 1
            remaining -= 1
            i += 1
    if sum(alloc.values()) != total:
        raise SystemExit("allocation sum mismatch")
    return alloc


def mask_metrics(file_name, mask_map, header_map):
    """Tissue geometry from a slide-level GrandQC artifact mask.

    GrandQC artifact-mask classes:
      0 unannotated, 1 normal tissue, 2 tissue fold, 3 dark spot /
      foreign object, 4 pen marking, 5 edge / air bubble,
      6 out of focus, 7 background.

    Tissue = classes 1+2+6.  Metrics use a nearest-neighbour downsample
    (max dimension 2,000 px) scaled to mm with the SVS MPP.
    """
    out = {
        "mask_exists": "",
        "mask_level": "",
        "mask_ambiguous": "",
        "mask_usable": 0,
        "tissue_fraction": "",
        "tissue_area_mm2": "",
        "foreground_fraction": "",
        "blank_fraction": "",
        "artifact_fraction": "",
        "pen_fraction": "",
        "tissue_bbox_width_mm": "",
        "tissue_bbox_height_mm": "",
        "tissue_bbox_area_mm2": "",
        "bbox_fill": "",
        "n_components": "",
        "n_major_components": "",
        "largest_component_frac": "",
        "mask_width_px": "",
        "mask_height_px": "",
        "mask_sampling_factor": "",
    }
    m = mask_map.get(file_name)
    if not m:
        return out
    out["mask_exists"] = int(m["mask_exists"])
    out["mask_level"] = m["mask_level"]
    out["mask_ambiguous"] = m["mask_ambiguous"]
    if (
        m["mask_exists"] != "1"
        or m["mask_level"] != "slide"
        or m["mask_ambiguous"] != "0"
    ):
        return out

    mask_path = os.path.join(TCGA_ROOT, m["mask_relpath"])
    hdr = header_map.get(file_name)
    if not os.path.isfile(mask_path) or not hdr or hdr["header_ok"] != "1":
        return out
    try:
        width_mm = float(hdr["width"]) * float(hdr["mpp_x"]) / 1000.0
        height_mm = float(hdr["height"]) * float(hdr["mpp_y"]) / 1000.0
    except (TypeError, ValueError, ZeroDivisionError):
        return out
    if width_mm <= 0 or height_mm <= 0:
        return out

    try:
        im = Image.open(mask_path)
        mask_w, mask_h = im.size
        factor = max(1, int(math.ceil(max(mask_w, mask_h) / 2000.0)))
        small = im.resize(
            (max(1, mask_w // factor), max(1, mask_h // factor)),
            Image.NEAREST,
        )
        arr = np.asarray(small)
        im.close()
        del im, small
    except Exception:  # defensive: unreadable mask -> not usable
        return out

    total_px = int(arr.size)
    counts = np.bincount(arr.ravel().astype(np.int64), minlength=8)
    tissue_px = int(counts[1]) + int(counts[2]) + int(counts[6])
    tissue_fraction = tissue_px / total_px
    tissue_area_mm2 = tissue_fraction * width_mm * height_mm
    foreground_fraction = int(counts[1:7].sum()) / total_px
    blank_fraction = (int(counts[0]) + int(counts[7])) / total_px
    artifact_fraction = int(counts[2:7].sum()) / total_px
    pen_fraction = int(counts[4]) / total_px
    out.update(
        tissue_fraction=round(tissue_fraction, 6),
        tissue_area_mm2=round(tissue_area_mm2, 4),
        foreground_fraction=round(foreground_fraction, 6),
        blank_fraction=round(blank_fraction, 6),
        artifact_fraction=round(artifact_fraction, 6),
        pen_fraction=round(pen_fraction, 6),
        mask_width_px=int(mask_w),
        mask_height_px=int(mask_h),
        mask_sampling_factor=int(factor),
    )

    binary = np.isin(arr, (1, 2, 6))
    if tissue_px:
        ys, xs = np.where(binary)
        bbox_w_px = int(xs.max() - xs.min() + 1)
        bbox_h_px = int(ys.max() - ys.min() + 1)
        bbox_w_mm = (bbox_w_px / binary.shape[1]) * width_mm
        bbox_h_mm = (bbox_h_px / binary.shape[0]) * height_mm
        bbox_area_mm2 = bbox_w_mm * bbox_h_mm
        labels, n_components = ndimage.label(
            binary, structure=np.ones((3, 3), dtype=int)
        )
        sizes = np.bincount(labels.ravel())[1:]
        sizes = np.sort(sizes)[::-1]
        major_threshold = max(10, tissue_px * 0.01)
        n_major = int((sizes >= major_threshold).sum()) if sizes.size else 0
        out.update(
            tissue_bbox_width_mm=round(bbox_w_mm, 4),
            tissue_bbox_height_mm=round(bbox_h_mm, 4),
            tissue_bbox_area_mm2=round(bbox_area_mm2, 4),
            bbox_fill=round(tissue_area_mm2 / bbox_area_mm2, 6)
            if bbox_area_mm2
            else 0.0,
            n_components=int(n_components),
            n_major_components=n_major,
            largest_component_frac=round(float(sizes[0] / tissue_px), 6)
            if sizes.size
            else 0.0,
        )
    else:
        out.update(
            tissue_fraction=0.0,
            tissue_area_mm2=0.0,
            tissue_bbox_width_mm=0.0,
            tissue_bbox_height_mm=0.0,
            tissue_bbox_area_mm2=0.0,
            bbox_fill=0.0,
            n_components=0,
            n_major_components=0,
            largest_component_frac=0.0,
        )
    out["mask_usable"] = 1
    return out


def size_stratum(value, cut1, cut2):
    if value <= cut1:
        return 1
    if value <= cut2:
        return 2
    return 3


def pick_median_of_bin(pool, lo_frac, hi_frac):
    """Pick the slide nearest the median log10 tissue area of a pool bin."""
    ordered = sorted(pool, key=lambda r: (float(r["tissue_area_mm2"]), r["file_name"]))
    lo = int(math.floor(lo_frac * len(ordered)))
    hi = int(math.ceil(hi_frac * len(ordered)))
    lo = max(0, min(lo, len(ordered) - 1))
    hi = max(lo + 1, min(hi, len(ordered)))
    chunk = ordered[lo:hi]
    vals = [math.log10(float(r["tissue_area_mm2"])) for r in chunk]
    target = float(statistics.median(vals))
    return min(
        chunk,
        key=lambda r: (
            abs(math.log10(float(r["tissue_area_mm2"])) - target),
            r["file_name"],
        ),
    )


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    slides_all = read_tsv(SLIDES_TSV)
    cases_all = read_tsv(CASES_TSV)
    mask_map = {r["file_name"]: r for r in read_tsv(MASKS_TSV)}
    header_map = {r["file_name"]: r for r in read_tsv(HEADERS_TSV)}

    slides = [r for r in slides_all if r["project"] == PROJECT]
    cases = [r for r in cases_all if r["project"] == PROJECT]
    case_by_id = {r["case_submitter_id"]: r for r in cases}

    # ------------------------------------------------------------- funnel
    n_slides_total = len(slides)
    n_slides_dx = sum(r["slide_type"] == "DX" for r in slides)
    primary = [
        r
        for r in slides
        if r["slide_type"] == "DX" and r["sample_type"] == "Primary Tumor"
    ]
    n_primary = len(primary)
    primary_os = [r for r in primary if os_valid(r)]
    n_primary_os = len(primary_os)
    n_primary_os_events = sum(r["os_event"] == "1" for r in primary_os)
    rna_slides = [r for r in slides if r["has_rnaseq_same_sample"] == "1"]
    n_rna_slides = len(rna_slides)
    base = [r for r in primary_os if r["has_rnaseq_same_sample"] == "1"]
    n_base = len(base)

    n_missing_all = sum(
        1 for r in slides if not os.path.isfile(slide_path(r))
    )
    missing_eligible = [
        slide_path(r) for r in base if not os.path.isfile(slide_path(r))
    ]
    if missing_eligible:
        raise SystemExit(
            "WSI file(s) missing for eligible BRCA rows: "
            + ", ".join(missing_eligible[:10])
        )

    # ------------------------------------------------ one slide per case
    by_case = collections.defaultdict(list)
    for row in base:
        by_case[row["case_submitter_id"]].append(row)

    selected = []
    rule_counts = collections.Counter()
    for case_id in sorted(by_case):
        rows = by_case[case_id]
        largest = [r for r in rows if r["is_largest_slide"] == "1"]
        first = [r for r in rows if r["is_first_slide"] == "1"]
        if len(largest) == 1:
            pick, rule = largest[0], "largest_flag"
        elif len(first) == 1:
            pick, rule = first[0], "first_flag"
        else:
            pick, rule = (
                max(
                    rows,
                    key=lambda r: (
                        int(r["size_bytes"]),
                        int(r["slide_number"]) if r["slide_number"].isdigit() else -1,
                    ),
                ),
                "fallback_size",
            )
        selected.append((pick, rule))
        rule_counts[rule] += 1

    n_cases_eligible = len(selected)
    if n_cases_eligible != len(
        {r["case_submitter_id"] for r, _ in selected}
    ):
        raise SystemExit("duplicate case after one-slide-per-case selection")

    # Cross-check slide-level OS against cases_master.
    os_mismatch = 0
    for row, _ in selected:
        case = case_by_id.get(row["case_submitter_id"])
        if case is None or (case["os_time_days"], case["os_event"]) != (
            row["os_time_days"],
            row["os_event"],
        ):
            os_mismatch += 1
    if os_mismatch:
        raise SystemExit(
            f"OS mismatch between slides_master and cases_master: {os_mismatch}"
        )

    n_events = sum(r["os_event"] == "1" for r, _ in selected)
    n_censored = n_cases_eligible - n_events
    if n_events < N_EVENT_COHORT:
        raise SystemExit("not enough event cases for the requested cohort")

    # --------------------------------------------------- size tertiles
    sizes = sorted(int(r["size_bytes"]) for r, _ in selected)
    cut1 = sizes[len(sizes) // 3]
    cut2 = sizes[2 * len(sizes) // 3]
    by_event_size = collections.defaultdict(list)
    for row, _ in selected:
        s = size_stratum(int(row["size_bytes"]), cut1, cut2)
        row["_size_stratum"] = str(s)
        by_event_size[(row["os_event"], s)].append(row)

    # -------------------------------------------------- stratified draw
    rng = random.Random(SEED)
    cohort = []
    for event, quota in (("1", N_EVENT_COHORT), ("0", N_CENSORED_COHORT)):
        counts = {s: len(by_event_size[(event, s)]) for s in (1, 2, 3)}
        alloc = allocate_largest_remainder(quota, counts)
        for s in (1, 2, 3):
            pool = sorted(
                by_event_size[(event, s)], key=lambda r: r["case_submitter_id"]
            )
            if alloc[s] > len(pool):
                raise SystemExit(
                    f"quota {alloc[s]} exceeds stratum size {len(pool)} "
                    f"for event={event} size={s}"
                )
            cohort.extend(rng.sample(pool, alloc[s]))

    if len(cohort) != N_COHORT:
        raise SystemExit("cohort is not 100 slides")
    if len({r["case_submitter_id"] for r in cohort}) != N_COHORT:
        raise SystemExit("cohort is not 100 unique cases")
    if sum(r["os_event"] == "1" for r in cohort) != N_EVENT_COHORT:
        raise SystemExit("cohort event count mismatch")

    cohort.sort(
        key=lambda r: (
            -int(r["os_event"]),
            int(r["_size_stratum"]),
            r["case_submitter_id"],
        )
    )

    # ---------------------------------------- mask geometry for cohort
    for row in cohort:
        row.update(mask_metrics(row["file_name"], mask_map, header_map))

    # ---------------------------------------------------------- pilot 5
    pilot_pool = [
        r
        for r in cohort
        if r["mask_usable"] == 1
        and r["qc_small_file"] == "0"
        and float(r["tissue_area_mm2"]) > 0
    ]
    event_pool = [r for r in pilot_pool if r["os_event"] == "1"]
    censored_pool = [r for r in pilot_pool if r["os_event"] == "0"]
    if len(event_pool) < N_PILOT_EVENTS or len(censored_pool) < N_PILOT_CENSORED:
        raise SystemExit("insufficient usable-mask slides for the pilot")

    # Events: one from the small half, one from the large half.
    ev_small = pick_median_of_bin(event_pool, 0.0, 0.5)
    ev_large = pick_median_of_bin(event_pool, 0.5, 1.0)
    if ev_small is ev_large:
        raise SystemExit("event pilot picks are not distinct")
    # Censored: one each from the small / medium / large third.
    ce_small = pick_median_of_bin(censored_pool, 0.0, 1.0 / 3.0)
    ce_medium = pick_median_of_bin(censored_pool, 1.0 / 3.0, 2.0 / 3.0)
    ce_large = pick_median_of_bin(censored_pool, 2.0 / 3.0, 1.0)
    chosen = [ev_small, ev_large, ce_small, ce_medium, ce_large]
    if len({r["file_name"] for r in chosen}) != N_PILOT:
        raise SystemExit("pilot slides are not distinct")

    # Describe each pilot slide before sorting by tissue area.
    def stratum_label(row, pool):
        ordered = sorted(
            pool, key=lambda r: (float(r["tissue_area_mm2"]), r["file_name"])
        )
        rank = ordered.index(row) / max(1, len(ordered) - 1)
        if rank < 1.0 / 3.0:
            return "small"
        if rank < 2.0 / 3.0:
            return "medium"
        return "large"

    reasons = {}
    for row in chosen:
        status = "event" if row["os_event"] == "1" else "censored"
        pool = event_pool if row["os_event"] == "1" else censored_pool
        area = float(row["tissue_area_mm2"])
        reasons[row["file_name"]] = (
            f"{status} case ({stratum_label(row, pool)} third of the "
            f"{status} pilot pool); tissue area {area:.1f} mm2; "
            f"bbox fill {float(row['bbox_fill']):.2f}; "
            f"{int(row['n_major_components'])} major tissue component(s); "
            f"artifact-class fraction {float(row['artifact_fraction']):.1%}"
        )

    chosen.sort(key=lambda r: (float(r["tissue_area_mm2"]), r["file_name"]))
    for idx, row in enumerate(chosen):
        row["pilot_order"] = idx + 1
        row["pilot_reason"] = reasons[row["file_name"]]

    # ------------------------------------------------------ summary row
    summary = {
        "project": PROJECT,
        "n_slides_total": n_slides_total,
        "n_slides_dx": n_slides_dx,
        "n_cases_total": len(cases),
        "n_cases_os_valid": sum(os_valid(r) for r in cases),
        "n_cases_os_events": sum(
            r["os_event"] == "1" for r in cases if os_valid(r)
        ),
        "n_slides_os_valid": sum(os_valid(r) for r in slides),
        "n_slides_os_events": sum(
            r["os_event"] == "1" for r in slides if os_valid(r)
        ),
        "n_primary_tumor_dx": n_primary,
        "n_primary_tumor_dx_os_valid": n_primary_os,
        "n_primary_tumor_dx_os_events": n_primary_os_events,
        "n_has_rnaseq_same_sample_slides": n_rna_slides,
        "n_eligible_slides_before_dedup": n_base,
        "n_eligible_cases": n_cases_eligible,
        "n_events": n_events,
        "n_censored": n_censored,
        "event_rate": round(n_events / n_cases_eligible, 6),
        "n_missing_wsi_total": n_missing_all,
        "n_missing_wsi_eligible": 0,
        "slide_size_cut1_bytes": cut1,
        "slide_size_cut2_bytes": cut2,
        "n_cohort100": len(cohort),
        "n_cohort100_events": sum(r["os_event"] == "1" for r in cohort),
        "n_cohort100_censored": sum(r["os_event"] == "0" for r in cohort),
        "cohort_event_fraction": round(
            sum(r["os_event"] == "1" for r in cohort) / len(cohort), 6
        ),
        "n_cohort100_mask_usable": sum(r["mask_usable"] == 1 for r in cohort),
        "n_pilot": len(chosen),
        "n_pilot_events": sum(r["os_event"] == "1" for r in chosen),
        "n_pilot_censored": sum(r["os_event"] == "0" for r in chosen),
        "random_seed": SEED,
    }

    # ----------------------------------------------------------- write
    rule_by_file = {r["file_name"]: rule for r, rule in selected}

    cohort_fields = [
        "cohort_order",
        "project",
        "case_submitter_id",
        "case_id",
        "slide_submitter_id",
        "slide_id",
        "file_name",
        "absolute_path",
        "sample_type",
        "tumor_descriptor",
        "slide_type",
        "sample_submitter_id",
        "os_time_days",
        "os_event",
        "vital_status",
        "age_at_index",
        "sex_at_birth",
        "ajcc_pathologic_stage",
        "tumor_grade",
        "primary_diagnosis",
        "size_bytes",
        "slide_size_tertile",
        "case_dx_slide_count",
        "is_largest_slide",
        "is_first_slide",
        "slide_selection_rule",
        "qc_small_file",
        "has_rnaseq_same_sample",
        "mask_exists",
        "mask_level",
        "mask_ambiguous",
        "mask_usable",
        "tissue_area_mm2",
        "tissue_fraction",
        "tissue_bbox_width_mm",
        "tissue_bbox_height_mm",
        "tissue_bbox_area_mm2",
        "bbox_fill",
        "n_components",
        "n_major_components",
        "largest_component_frac",
        "foreground_fraction",
        "blank_fraction",
        "artifact_fraction",
        "pen_fraction",
        "mask_width_px",
        "mask_height_px",
        "mask_sampling_factor",
        "pilot",
    ]
    pilot_files = {r["file_name"] for r in chosen}
    cohort_out = []
    for order, row in enumerate(cohort, 1):
        out = dict(row)
        out["cohort_order"] = order
        out["absolute_path"] = slide_path(row)
        out["slide_selection_rule"] = rule_by_file[row["file_name"]]
        out["slide_size_tertile"] = row["_size_stratum"]
        out["pilot"] = 1 if row["file_name"] in pilot_files else 0
        cohort_out.append(out)
    write_csv(os.path.join(OUT_DIR, "cohort_100_brca.csv"), cohort_fields, cohort_out)

    pilot_fields = [
        "pilot_order",
        "project",
        "case_submitter_id",
        "case_id",
        "slide_submitter_id",
        "slide_id",
        "file_name",
        "absolute_path",
        "os_time_days",
        "os_event",
        "vital_status",
        "size_bytes",
        "slide_size_tertile",
        "tissue_area_mm2",
        "tissue_fraction",
        "tissue_bbox_width_mm",
        "tissue_bbox_height_mm",
        "tissue_bbox_area_mm2",
        "bbox_fill",
        "n_components",
        "n_major_components",
        "largest_component_frac",
        "foreground_fraction",
        "blank_fraction",
        "artifact_fraction",
        "pen_fraction",
        "mask_level",
        "mask_ambiguous",
        "pilot_reason",
    ]
    pilot_out = []
    for row in chosen:
        out = dict(row)
        out["absolute_path"] = slide_path(row)
        out["slide_size_tertile"] = row["_size_stratum"]
        pilot_out.append(out)
    write_csv(os.path.join(OUT_DIR, "pilot_5.csv"), pilot_fields, pilot_out)

    write_csv(
        os.path.join(OUT_DIR, "selection_summary_brca.csv"),
        list(summary.keys()),
        [summary],
    )

    # ---------------------------------------------------------- report
    print("TCGA root:", TCGA_ROOT, "(read-only)")
    print(
        "BRCA funnel: slides=%d DX=%d primary_DX=%d primary_os=%d "
        "(events=%d) rna_same=%d eligible_slides=%d"
        % (
            n_slides_total,
            n_slides_dx,
            n_primary,
            n_primary_os,
            n_primary_os_events,
            n_base,
            n_rna_slides,
        )
    )
    print(
        "Eligible cases=%d events=%d censored=%d; missing WSI=%d; "
        "one-slide rules=%s; OS mismatches=%d"
        % (
            n_cases_eligible,
            n_events,
            n_censored,
            n_missing_all,
            dict(rule_counts),
            os_mismatch,
        )
    )
    print(
        "Size tertiles: cut1=%d cut2=%d bytes; cells=%s"
        % (
            cut1,
            cut2,
            {
                f"event_{e}_size_{s}": len(by_event_size[(e, s)])
                for e in ("1", "0")
                for s in (1, 2, 3)
            },
        )
    )
    print(
        "Cohort100: %d slides, events=%d censored=%d; by cell=%s"
        % (
            len(cohort),
            sum(r["os_event"] == "1" for r in cohort),
            sum(r["os_event"] == "0" for r in cohort),
            dict(
                collections.Counter(
                    (r["os_event"], r["_size_stratum"]) for r in cohort
                )
            ),
        )
    )
    print(
        "Cohort mask usable=%d/100" % sum(r["mask_usable"] == 1 for r in cohort)
    )
    print("Pilot5:")
    for row in chosen:
        print(
            "  %d %s event=%s time=%s area=%.2f mm2 tertile=%s"
            % (
                row["pilot_order"],
                row["case_submitter_id"],
                row["os_event"],
                row["os_time_days"],
                float(row["tissue_area_mm2"]),
                row["_size_stratum"],
            )
        )
    print("Wrote:", OUT_DIR)


if __name__ == "__main__":
    main()
