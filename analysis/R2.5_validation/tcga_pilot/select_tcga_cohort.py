#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Read-only selection of a TCGA clinical-validation cohort for R2.5.

Outputs (under /path/to/histoviriomics/analysis/R2.5_validation/tcga_pilot):
  - cohort_100.csv       100 candidate slides, stratified by project and OS event
  - pilot_5.csv          5 pilot slides spanning projects and tissue sizes
  - selection_summary.csv project-level eligibility / event totals / sample counts

No file under /path/to/tcga/tcga is written or modified.

Selection rules
---------------
1. slide_type == DX (all 11,901 local slides are DX).
2. sample_type == Primary Tumor (tumor_descriptor == Primary).
3. os_time_days > 0 and os_event in {0,1}.
4. has_rnaseq_same_sample == 1.
5. WSI file exists under /path/to/tcga/tcga/wsi/<PROJECT>/<file_name>.
6. One slide per case: prefer is_largest_slide == 1; if the eligible
   subset of a case has no unique largest flag, use is_first_slide == 1;
   otherwise fall back to the largest file.  (Observed: 8,765 largest,
   10 first, 0 fallback.)

100-slide candidate sample
--------------------------
Project quotas are proportional to eligible case counts with a minimum of
1 per project (largest-remainder rounding).  Within each project, event
slides are allocated proportionally to the event stratum, with at least
one event and one censored slide whenever the quota is >= 2.  Projects
with quota 1 receive the majority event stratum.  Random seed = 20261117.

Pilot 5
-------
Pilot slides must have a usable slide-level, unambiguous GrandQC mask and
qc_small_file == 0.  Five log-spaced targets across the eligible tissue
area range (10th ... 90th percentile in log10 space) are filled greedily
with the nearest slide from an unused project.  At least two pilot slides
have >= 2 major tissue components; the observed selection exercises
tissue-aware cropping of multi-fragment / blank-heavy WSIs rather than a
naive single bounding box.
"""

import collections
import csv
import json
import math
import os
import random
import statistics

import numpy as np
from PIL import Image
from scipy import ndimage

Image.MAX_IMAGE_PIXELS = None

TCGA_ROOT = "/path/to/tcga/tcga"
SLIDES_TSV = os.path.join(TCGA_ROOT, "meta", "slides_master.tsv")
CASES_TSV = os.path.join(TCGA_ROOT, "meta", "cases_master.tsv")
MASKS_TSV = os.path.join(TCGA_ROOT, "meta", "mask_coverage.tsv")
HEADERS_TSV = os.path.join(TCGA_ROOT, "meta", "slide_headers.tsv")
OUT_DIR = "/path/to/histoviriomics/analysis/R2.5_validation/tcga_pilot"
SEED = 20261117
N_COHORT = 100
N_PILOT = 5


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


def mask_metrics(file_name, mask_map, header_map):
    """Tissue geometry from a slide-level GrandQC artifact mask.

    GrandQC artifact-mask classes:
      0 unannotated, 1 normal tissue, 2 tissue fold, 3 dark spot /
      foreign object, 4 pen marking, 5 edge / air bubble,
      6 out of focus, 7 background.

    For tissue geometry we use classes 1+2+6 (normal tissue, folded
    tissue, out-of-focus tissue).  Pen / foreign-object / edge classes are
    excluded from the tissue mask but are visible as artifact fractions.
    Blank = classes 0+7.  Metrics are computed on a nearest-neighbour
    downsample (max dimension 2,000 px) and scaled to mm using the SVS MPP.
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
    except Exception as exc:  # pragma: no cover - defensive
        out["mask_error"] = str(exc)
        return out

    total_px = int(arr.size)
    counts = np.bincount(arr.ravel().astype(np.int64), minlength=8)
    # tissue = normal tissue + tissue fold + out-of-focus tissue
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


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    slides = read_tsv(SLIDES_TSV)
    cases = read_tsv(CASES_TSV)
    mask_map = {r["file_name"]: r for r in read_tsv(MASKS_TSV)}
    header_map = {r["file_name"]: r for r in read_tsv(HEADERS_TSV)}
    case_by_id = {r["case_submitter_id"]: r for r in cases}

    # ---------------------------------------------------------------- funnel
    n_all = len(slides)
    n_dx = sum(r["slide_type"] == "DX" for r in slides)
    primary = [
        r for r in slides if r["slide_type"] == "DX" and r["sample_type"] == "Primary Tumor"
    ]
    n_primary = len(primary)
    primary_os = [r for r in primary if os_valid(r)]
    n_primary_os = len(primary_os)
    base = [r for r in primary_os if r["has_rnaseq_same_sample"] == "1"]
    n_base = len(base)
    missing_wsi = [slide_path(r) for r in base if not os.path.isfile(slide_path(r))]
    if missing_wsi:
        raise SystemExit(
            "WSI file(s) missing for eligible rows: " + ", ".join(missing_wsi[:10])
        )
    n_missing_all = sum(
        1 for r in slides if not os.path.isfile(slide_path(r))
    )

    # ------------------------------------------------- one slide per case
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
    if len(selected) != len({r["case_submitter_id"] for r, _ in selected}):
        raise SystemExit("duplicate case after one-slide-per-case selection")

    # cross-check OS against cases_master
    os_mismatch = 0
    for row, _ in selected:
        case = case_by_id[row["case_submitter_id"]]
        if (case["os_time_days"], case["os_event"]) != (
            row["os_time_days"],
            row["os_event"],
        ):
            os_mismatch += 1
    if os_mismatch:
        raise SystemExit(f"OS mismatch between slides_master and cases_master: {os_mismatch}")

    # ---------------------------------------------------- project strata
    project_stats = collections.defaultdict(lambda: {"n": 0, "events": 0})
    for row, _ in selected:
        project_stats[row["project"]]["n"] += 1
        project_stats[row["project"]]["events"] += int(row["os_event"])
    n_cases = len(selected)

    quotas = {}
    for project, st in project_stats.items():
        raw = N_COHORT * st["n"] / n_cases
        quotas[project] = max(1, int(math.floor(raw)))
    remainder = N_COHORT - sum(quotas.values())
    order = sorted(
        project_stats,
        key=lambda p: (
            -(N_COHORT * project_stats[p]["n"] / n_cases
              - math.floor(N_COHORT * project_stats[p]["n"] / n_cases)),
            p,
        ),
    )
    for project in order[:remainder]:
        quotas[project] += 1
    if sum(quotas.values()) != N_COHORT:
        raise SystemExit("project quota sum != 100")

    rng = random.Random(SEED)
    cohort = []
    for project in sorted(project_stats):
        st = project_stats[project]
        quota = quotas[project]
        event_rate = st["events"] / st["n"]
        if quota == 1:
            n_events = 1 if st["events"] >= st["n"] - st["events"] else 0
        else:
            n_events = int(round(quota * event_rate))
            n_events = max(1, min(quota - 1, n_events))
        pool_e = sorted(
            [r for r, _ in selected if r["project"] == project and r["os_event"] == "1"],
            key=lambda r: r["case_submitter_id"],
        )
        pool_c = sorted(
            [r for r, _ in selected if r["project"] == project and r["os_event"] == "0"],
            key=lambda r: r["case_submitter_id"],
        )
        if n_events > len(pool_e) or quota - n_events > len(pool_c):
            raise SystemExit(f"quota exceeds stratum size for {project}")
        cohort.extend(rng.sample(pool_e, n_events))
        cohort.extend(rng.sample(pool_c, quota - n_events))

    if len(cohort) != N_COHORT or len({r["case_submitter_id"] for r in cohort}) != N_COHORT:
        raise SystemExit("cohort_100 is not 100 unique cases")
    cohort.sort(key=lambda r: (r["project"], r["os_event"], r["case_submitter_id"]))

    # -------------------------------------------- mask / tissue geometry
    # Only the 100 candidate rows need tissue geometry.  They are the same
    # dict objects that were drawn from `selected`.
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
    pilot_pool.sort(key=lambda r: (float(r["tissue_area_mm2"]), r["file_name"]))
    if len(pilot_pool) < N_PILOT:
        raise SystemExit("fewer than 5 cohort slides with usable slide-level mask")

    lo = math.log10(float(pilot_pool[0]["tissue_area_mm2"]))
    hi = math.log10(float(pilot_pool[-1]["tissue_area_mm2"]))
    targets = [lo + (hi - lo) * i / (N_PILOT - 1) for i in range(N_PILOT)]
    chosen = []
    used_projects = set()
    for target in targets:
        candidates = [
            r
            for r in pilot_pool
            if r["project"] not in used_projects
            and r not in chosen
        ]
        pick = min(
            candidates,
            key=lambda r: (
                abs(math.log10(float(r["tissue_area_mm2"])) - target),
                float(r["tissue_area_mm2"]),
                r["file_name"],
            ),
        )
        chosen.append(pick)
        used_projects.add(pick["project"])
    if len({r["project"] for r in chosen}) != N_PILOT:
        raise SystemExit("pilot projects are not distinct")

    # Guarantee at least two multi-fragment slides.  This is already true in
    # the observed selection; the branch keeps the rule explicit if data change.
    if sum(int(r["n_major_components"]) >= 2 for r in chosen) < 2:
        multi = [r for r in pilot_pool if int(r["n_major_components"]) >= 2]
        if not multi:
            raise SystemExit("no multi-fragment slide available for pilot")
        replacement = min(
            multi,
            key=lambda r: (
                abs(float(r["tissue_area_mm2"]) - statistics.median(
                    [float(x["tissue_area_mm2"]) for x in chosen]
                )),
                r["file_name"],
            ),
        )
        if replacement["project"] in used_projects:
            alternatives = [r for r in multi if r["project"] not in used_projects]
            if alternatives:
                replacement = min(
                    alternatives,
                    key=lambda r: abs(
                        math.log10(float(r["tissue_area_mm2"])) - targets[2]
                    ),
                )
        chosen[2] = replacement
        used_projects = {r["project"] for r in chosen}

    chosen.sort(key=lambda r: (float(r["tissue_area_mm2"]), r["file_name"]))
    for idx, row in enumerate(chosen):
        area = float(row["tissue_area_mm2"])
        fill = float(row["bbox_fill"])
        major = int(row["n_major_components"])
        artifact = float(row["artifact_fraction"])
        labels = [
            "smallest",
            "low",
            "medium",
            "medium-large",
            "largest",
        ]
        row["pilot_order"] = idx + 1
        row["pilot_reason"] = (
            f"{labels[idx]} valid tissue area ({area:.1f} mm2); "
            f"{major} major tissue components; bbox fill {fill:.2f}; "
            f"artifact-class fraction {artifact:.1%}"
        )

    # ------------------------------------------------------ summary table
    project_rows = []
    for project in sorted(project_stats):
        st = project_stats[project]
        proj_all = [r for r in slides if r["project"] == project]
        proj_primary = [r for r in primary if r["project"] == project]
        proj_os = [r for r in primary_os if r["project"] == project]
        proj_base = [r for r in base if r["project"] == project]
        c100 = [r for r in cohort if r["project"] == project]
        pilot_n = sum(1 for r in chosen if r["project"] == project)
        project_rows.append(
            {
                "project": project,
                "n_slides_total": len(proj_all),
                "n_primary_tumor_dx": len(proj_primary),
                "n_primary_os_valid": len(proj_os),
                "n_eligible_slides_before_dedup": len(proj_base),
                "n_eligible_cases": st["n"],
                "n_events": st["events"],
                "n_censored": st["n"] - st["events"],
                "event_rate": round(st["events"] / st["n"], 6),
                "n_cohort100": len(c100),
                "n_cohort100_events": sum(int(r["os_event"]) for r in c100),
                "n_cohort100_censored": sum(1 - int(r["os_event"]) for r in c100),
                "n_pilot": pilot_n,
                "n_missing_wsi": sum(
                    1 for r in proj_all if not os.path.isfile(slide_path(r))
                ),
            }
        )
    totals = {
        "project": "ALL",
        "n_slides_total": n_all,
        "n_primary_tumor_dx": n_primary,
        "n_primary_os_valid": n_primary_os,
        "n_eligible_slides_before_dedup": n_base,
        "n_eligible_cases": n_cases,
        "n_events": sum(st["events"] for st in project_stats.values()),
        "n_censored": n_cases - sum(st["events"] for st in project_stats.values()),
        "event_rate": round(
            sum(st["events"] for st in project_stats.values()) / n_cases, 6
        ),
        "n_cohort100": len(cohort),
        "n_cohort100_events": sum(int(r["os_event"]) for r in cohort),
        "n_cohort100_censored": sum(1 - int(r["os_event"]) for r in cohort),
        "n_pilot": len(chosen),
        "n_missing_wsi": n_missing_all,
    }
    project_rows.append(totals)

    # ---------------------------------------------------------- write CSV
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
    rule_by_file = {r["file_name"]: rule for r, rule in selected}
    pilot_files = {r["file_name"] for r in chosen}
    cohort_out = []
    for order, row in enumerate(cohort, 1):
        out = dict(row)
        out["cohort_order"] = order
        out["absolute_path"] = slide_path(row)
        out["slide_selection_rule"] = rule_by_file[row["file_name"]]
        out["pilot"] = 1 if row["file_name"] in pilot_files else 0
        cohort_out.append(out)
    write_csv(os.path.join(OUT_DIR, "cohort_100.csv"), cohort_fields, cohort_out)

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
        pilot_out.append(out)
    write_csv(os.path.join(OUT_DIR, "pilot_5.csv"), pilot_fields, pilot_out)

    summary_fields = list(project_rows[0].keys())
    write_csv(os.path.join(OUT_DIR, "selection_summary.csv"), summary_fields, project_rows)

    # ------------------------------------------------------------- report
    print("TCGA root:", TCGA_ROOT)
    print("Funnel: all=%d DX=%d primary=%d primary_os=%d rna_same=%d "
          "missing_wsi=%d" % (n_all, n_dx, n_primary, n_primary_os, n_base, len(missing_wsi)))
    print("One slide/case: %d cases; rules=%s; OS mismatches=%d"
          % (n_cases, dict(rule_counts), os_mismatch))
    print("Eligible events (case-level): %d / %d"
          % (totals["n_events"], n_cases))
    print("Cohort100: %d slides, %d events, %d censored, %d projects"
          % (len(cohort), totals["n_cohort100_events"],
             totals["n_cohort100_censored"],
             len({r["project"] for r in cohort})))
    print("Mask in cohort100: usable slide-level=%d; case-level=%d; none=%d"
          % (sum(r["mask_usable"] == 1 for r in cohort),
             sum(r["mask_level"] == "case" for r in cohort),
             sum(r["mask_level"] == "none" for r in cohort)))
    print("Pilot5:")
    for row in chosen:
        print("  %d %s %s area=%.2f mm2 fill=%.3f major=%d event=%s time=%s"
              % (row["pilot_order"], row["project"], row["case_submitter_id"],
                 float(row["tissue_area_mm2"]), float(row["bbox_fill"]),
                 int(row["n_major_components"]), row["os_event"], row["os_time_days"]))
    print("Wrote:", OUT_DIR)


if __name__ == "__main__":
    main()
