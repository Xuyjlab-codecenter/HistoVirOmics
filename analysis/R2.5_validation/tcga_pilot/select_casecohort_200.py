#!/usr/bin/env python3
"""Select a 200-case TCGA-BRCA case-cohort: all events + random censored.

Design
------
- Single cancer type: TCGA-BRCA only.
- Eligible: DX, Primary Tumor, OS valid (os_time_days>0, os_event in {0,1}),
  has_rnaseq_same_sample == 1, WSI exists.
- One slide per case, same rule as select_tcga_brca.py:
  unique is_largest_slide -> unique is_first_slide -> largest size.
- Case-cohort: all eligible event cases (145) + 55 randomly sampled
  censored cases (fixed seed), total 200.
- The 100-case technical cohort is not used for effect estimation.

Outputs (in tcga_pilot/):
  cohort_200_casecohort.csv
  cohort_200_all_eligible.csv
  selection_summary_200_casecohort.csv
  README_200_casecohort.md
"""
import collections
import csv
import os
import random

BASE = "/path/to/histoviriomics/analysis/R2.5_validation/tcga_pilot"
SLIDES = "/path/to/tcga/tcga/meta/slides_master.tsv"
CASES = "/path/to/tcga/tcga/meta/cases_master.tsv"
WSI_ROOT = "/path/to/tcga/tcga/wsi/TCGA-BRCA"
PROJECT = "TCGA-BRCA"
SEED = 20261117
N_EVENTS = 145
N_CENSORED = 55
N_TOTAL = 200


def read_tsv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def os_valid(row):
    try:
        return float(row["os_time_days"]) > 0 and row["os_event"] in ("0", "1")
    except (TypeError, ValueError):
        return False


def slide_path(row):
    return os.path.join(WSI_ROOT, row["file_name"])


def main():
    slides = [r for r in read_tsv(SLIDES) if r["project"] == PROJECT]
    cases = {r["case_submitter_id"]: r for r in read_tsv(CASES)
             if r["project"] == PROJECT}

    base = [
        r for r in slides
        if r["slide_type"] == "DX"
        and r["sample_type"] == "Primary Tumor"
        and os_valid(r)
        and r["has_rnaseq_same_sample"] == "1"
    ]
    missing = [slide_path(r) for r in base if not os.path.isfile(slide_path(r))]
    if missing:
        raise SystemExit(f"missing WSI files: {missing[:5]} (n={len(missing)})")

    # one slide per case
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
            pick, rule = max(
                rows,
                key=lambda r: (
                    int(r["size_bytes"]),
                    int(r["slide_number"]) if r["slide_number"].isdigit() else -1,
                ),
            ), "fallback_size"
        selected.append((pick, rule))
        rule_counts[rule] += 1

    if len({r["case_submitter_id"] for r, _ in selected}) != len(selected):
        raise SystemExit("duplicate case after one-slide-per-case selection")

    # OS cross-check against cases_master
    for row, _ in selected:
        case = cases.get(row["case_submitter_id"])
        if case is None or (case["os_time_days"], case["os_event"]) != (
            row["os_time_days"], row["os_event"]
        ):
            raise SystemExit(f"OS mismatch: {row['case_submitter_id']}")

    n_events = sum(r["os_event"] == "1" for r, _ in selected)
    n_censored = len(selected) - n_events
    if n_events != N_EVENTS:
        raise SystemExit(f"expected {N_EVENTS} events, found {n_events}")
    if n_censored < N_CENSORED:
        raise SystemExit(f"only {n_censored} censored cases")

    rng = random.Random(SEED)
    event_rows = [r for r, _ in selected if r["os_event"] == "1"]
    censored_rows = [r for r, _ in selected if r["os_event"] == "0"]
    sampled_censored = rng.sample(censored_rows, N_CENSORED)
    cohort = event_rows + sampled_censored
    cohort.sort(key=lambda r: (-int(r["os_event"]), r["case_submitter_id"]))
    if len(cohort) != N_TOTAL:
        raise SystemExit(f"cohort size {len(cohort)} != {N_TOTAL}")

    # annotate
    for i, row in enumerate(cohort, 1):
        row["cohort_order"] = str(i)
        row["cohort_design"] = "case_cohort_all_events_plus_random_censored"
        row["sampling_weight"] = (
            "1.0" if row["os_event"] == "1"
            else f"{(n_censored / N_CENSORED):.6f}"
        )
        row["technical_100_overlap"] = ""

    technical = os.path.join(BASE, "cohort_100_brca.csv")
    tech_ids = set()
    if os.path.isfile(technical):
        tech_ids = {r["case_submitter_id"] for r in read_tsv_csv(technical)}
        for row in cohort:
            row["technical_100_overlap"] = (
                "yes" if row["case_submitter_id"] in tech_ids else "no"
            )

    cols = [
        "cohort_order", "cohort_design", "sampling_weight", "project",
        "case_submitter_id", "case_id", "slide_submitter_id", "slide_id",
        "file_name", "absolute_path", "sample_type", "tumor_descriptor",
        "slide_type", "sample_submitter_id", "os_time_days", "os_event",
        "vital_status", "age_at_index", "sex_at_birth",
        "ajcc_pathologic_stage", "tumor_grade", "primary_diagnosis",
        "size_bytes", "slide_size_tertile", "case_dx_slide_count",
        "is_largest_slide", "is_first_slide", "slide_selection_rule",
        "qc_small_file", "has_rnaseq_same_sample", "mask_exists",
        "mask_level", "mask_ambiguous", "mask_usable", "tissue_area_mm2",
        "tissue_fraction", "tissue_bbox_width_mm", "tissue_bbox_height_mm",
        "tissue_bbox_area_mm2", "bbox_fill", "n_components",
        "n_major_components", "largest_component_frac",
        "foreground_fraction", "blank_fraction", "artifact_fraction",
        "pen_fraction", "technical_100_overlap",
    ]
    # fill missing keys
    for row in cohort:
        row.setdefault("absolute_path", slide_path(row))
        for c in cols:
            row.setdefault(c, "")

    os.makedirs(BASE, exist_ok=True)
    out = os.path.join(BASE, "cohort_200_casecohort.csv")
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(cohort)

    # all eligible one-per-case, for reproducibility/audit
    all_out = os.path.join(BASE, "cohort_200_all_eligible.csv")
    all_rows = []
    for row, rule in selected:
        row = dict(row)
        row["slide_selection_rule"] = rule
        row.setdefault("absolute_path", slide_path(row))
        all_rows.append(row)
    all_cols = [c for c in cols if c not in
                ("cohort_order", "cohort_design", "sampling_weight")]
    all_cols = [c for c in all_cols if c in all_rows[0]]
    with open(all_out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=all_cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(all_rows)

    # summary
    overlap = sum(1 for r in cohort if r["technical_100_overlap"] == "yes")
    summary = [
        ("project", PROJECT),
        ("seed", SEED),
        ("n_eligible_cases", len(selected)),
        ("n_eligible_events", n_events),
        ("n_eligible_censored", n_censored),
        ("n_cohort", len(cohort)),
        ("n_cohort_events", sum(r["os_event"] == "1" for r in cohort)),
        ("n_cohort_censored", sum(r["os_event"] == "0" for r in cohort)),
        ("subcohort_fraction", f"{N_CENSORED / n_censored:.6f}"),
        ("censored_sampling_weight", f"{n_censored / N_CENSORED:.6f}"),
        ("technical_100_overlap_cases", overlap),
        ("slide_selection_rules", ";".join(f"{k}={v}" for k, v in rule_counts.items())),
        ("n_missing_wsi", len(missing)),
    ]
    with open(os.path.join(BASE, "selection_summary_200_casecohort.csv"),
              "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["key", "value"])
        w.writerows(summary)

    with open(os.path.join(BASE, "README_200_casecohort.md"),
              "w", encoding="utf-8") as fh:
        fh.write(
            "# TCGA-BRCA 200-case case-cohort\n\n"
            f"- Project: {PROJECT} only; no pan-cancer.\n"
            f"- Eligible one-slide-per-case: {len(selected)} cases "
            f"({n_events} events, {n_censored} censored).\n"
            f"- Cohort: all {n_events} events + {N_CENSORED} random censored "
            f"= {len(cohort)} cases.\n"
            f"- Seed: {SEED}.\n"
            f"- Censored subcohort fraction: {N_CENSORED}/{n_censored} = "
            f"{N_CENSORED / n_censored:.6f}; Prentice weight for censored = "
            f"{n_censored / N_CENSORED:.6f}.\n"
            f"- Overlap with 100-case technical cohort: {overlap} cases.\n"
            "- The 100-case technical cohort is NOT used for effect estimation; "
            "the 200-case case-cohort is the clinical analysis set.\n"
            "- Analysis must use case-cohort weights (Prentice); unweighted Cox "
            "on the 200 cases is not valid for absolute risk/calibration.\n"
        )

    print(f"Wrote {out}")
    print(f"Wrote {all_out}")
    print(f"n_eligible={len(selected)} events={n_events} censored={n_censored}")
    print(f"cohort={len(cohort)} events={sum(r['os_event']=='1' for r in cohort)} "
          f"censored={sum(r['os_event']=='0' for r in cohort)}")
    print(f"technical_100_overlap={overlap}")
    print("rules:", dict(rule_counts))


def read_tsv_csv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


if __name__ == "__main__":
    main()
