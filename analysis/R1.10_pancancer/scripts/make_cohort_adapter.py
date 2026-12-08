#!/usr/bin/env python3
"""Build the R1.10 pan-cancer crop/model adapter CSV.

The selection cohort uses the raw TCGA column names

    slide_barcode / slide_path / slide_file_name

while crop_tissue.py and run_stpath_pilot.py / run_rosie_pilot.py expect

    slide_submitter_id / absolute_path / file_name

This script writes a new CSV with all original columns preserved and the three
alias columns appended.  The source cohort file is never modified.

Usage:
  python make_cohort_adapter.py \
      --cohort /path/to/histoviriomics/analysis/R1.10_pancancer/cohort/cohort_80_pancancer.csv \
      --out    /path/to/histoviriomics/analysis/R1.10_pancancer/cohort/cohort_80_adapter.csv
"""
import argparse
import csv
import json
import os
import sys

ALIASES = (
    ("slide_submitter_id", "slide_barcode"),
    ("absolute_path", "slide_path"),
    ("file_name", "slide_file_name"),
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary-json", default=None)
    args = ap.parse_args()

    with open(args.cohort, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        src_fields = list(reader.fieldnames or [])
        rows = list(reader)
    if not rows:
        raise SystemExit(f"empty cohort CSV: {args.cohort}")

    missing = [src for _alias, src in ALIASES if src not in src_fields]
    if missing:
        raise SystemExit(f"cohort CSV missing source column(s): {missing}")

    out_fields = list(src_fields)
    for alias, _src in ALIASES:
        if alias not in out_fields:
            out_fields.append(alias)

    problems = []
    for i, row in enumerate(rows, 1):
        for alias, src in ALIASES:
            val = (row.get(src) or "").strip()
            row[alias] = val
            if not val:
                problems.append({"line": i, "column": src, "problem": "empty"})
        for col in ("project", "organ", "case_submitter_id", "rna_path", "rppa_path"):
            if col not in src_fields:
                problems.append({"line": i, "column": col, "problem": "column absent"})
                break
    if problems:
        raise SystemExit(f"adapter validation failed: {problems[:10]}")

    if os.path.abspath(args.out) == os.path.abspath(args.cohort):
        raise SystemExit("refusing to overwrite the source cohort CSV")

    tmp = args.out + ".tmp"
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=out_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, args.out)

    summary = {
        "source": os.path.abspath(args.cohort),
        "adapter": os.path.abspath(args.out),
        "n_rows": len(rows),
        "source_columns": len(src_fields),
        "adapter_columns": len(out_fields),
        "aliases": {alias: src for alias, src in ALIASES},
        "all_aliases_nonempty": True,
        "projects": sorted({r["project"] for r in rows}),
        "organs": sorted({r["organ"] for r in rows}),
    }
    if args.summary_json:
        with open(args.summary_json, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
    sys.exit(0)
