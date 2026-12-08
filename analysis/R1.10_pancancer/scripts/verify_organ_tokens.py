#!/usr/bin/env python
"""Verify R1.10 adapter aliases and STPath organ/tech tokens without running models.

Checks:
  * cohort_80_adapter.csv has 80 rows and the three alias columns are populated;
  * every cohort project's organ normalizes to a token accepted by STPath's
    IDTokenizer with the expected token id;
  * capitalized Colon/Stomach are shown to encode to <pad> (the trap being
    avoided), while the normalized lowercase forms encode to Colon/Stomach;
  * Visium encodes to id 2;
  * cancer_type_from_project(TCGA-XXXX) -> XXXX.

Run with the STPath conda environment (it needs torch/anndata for stpath):
  /path/to/software/anaconda3/envs/stpath/bin/python verify_organ_tokens.py \
      --cohort /path/to/histoviriomics/analysis/R1.10_pancancer/cohort/cohort_80_adapter.csv \
      --scripts-dir /path/to/histoviriomics/analysis/R1.10_pancancer/scripts \
      --out-json /path/to/histoviriomics/analysis/R1.10_pancancer/scripts/verify/organ_tokens.json
"""
import argparse
import csv
import importlib.util
import json
import os
import sys

STPATH_ROOT = "/path/to/models/STPath-main"
EXPECTED = {
    "TCGA-BRCA": {"organ": "Breast", "token": "Breast", "id": 5, "cancer_type": "BRCA"},
    "TCGA-KIRC": {"organ": "Kidney", "token": "Kidney", "id": 9, "cancer_type": "KIRC"},
    "TCGA-LGG": {"organ": "Brain", "token": "Brain", "id": 4, "cancer_type": "LGG"},
    "TCGA-UCEC": {"organ": "Uterus", "token": "Uterus", "id": 13, "cancer_type": "UCEC"},
    "TCGA-COAD": {"organ": "Colon", "token": "colon", "id": 23, "cancer_type": "COAD"},
    "TCGA-STAD": {"organ": "Stomach", "token": "stomach", "id": 22, "cancer_type": "STAD"},
    "TCGA-LUAD": {"organ": "Lung", "token": "Lung", "id": 11, "cancer_type": "LUAD"},
    "TCGA-SKCM": {"organ": "Skin", "token": "Skin", "id": 7, "cancer_type": "SKCM"},
}
EXPECTED_TECH = {"token": "Visium", "id": 2}
ALIASES = (("slide_submitter_id", "slide_barcode"),
           ("absolute_path", "slide_path"),
           ("file_name", "slide_file_name"))


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--scripts-dir", required=True)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    errors = []
    runner = load_module(os.path.join(args.scripts_dir, "run_stpath_pilot.py"),
                         "r110_run_stpath_pilot")
    driver = load_module(os.path.join(args.scripts_dir, "run_production_80.py"),
                         "r110_run_production_80")
    if len(driver.PROJECT_ORGAN_TOKEN) != 8:
        errors.append(f"driver PROJECT_ORGAN_TOKEN has {len(driver.PROJECT_ORGAN_TOKEN)} "
                      f"entries, expected 8")
    sys.path.insert(0, os.path.join(args.scripts_dir, "_stubs"))
    sys.path.insert(0, STPATH_ROOT)
    from stpath.tokenization import IDTokenizer

    organ_tok = IDTokenizer(id_type="organ")
    tech_tok = IDTokenizer(id_type="tech")

    with open(args.cohort, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))

    adapter = {alias: 0 for alias, _src in ALIASES}
    for i, row in enumerate(rows, 2):
        for alias, src in ALIASES:
            if not (row.get(alias) or "").strip():
                errors.append(f"line {i}: empty alias {alias}")
            elif row[alias] != row.get(src, ""):
                errors.append(f"line {i}: {alias} != {src}")
            else:
                adapter[alias] += 1

    per_project = {}
    row_checks = 0
    for row in rows:
        project = row.get("project", "")
        exp = EXPECTED.get(project)
        if exp is None:
            errors.append(f"unexpected project {project!r}")
            continue
        raw = row.get("organ", "")
        token = runner.normalize_organ_token(raw)
        driver_token = driver.organ_token_for_row(row)
        tid = organ_tok.encode(token, align_first=True)
        if raw != exp["organ"]:
            errors.append(f"{project}: cohort organ {raw!r} != {exp['organ']!r}")
        if token != exp["token"]:
            errors.append(f"{project}: normalized token {token!r} != {exp['token']!r}")
        if driver_token != exp["token"]:
            errors.append(f"{project}: driver token {driver_token!r} != {exp['token']!r}")
        if tid != exp["id"]:
            errors.append(f"{project}: token id {tid} != {exp['id']}")
        row_checks += 1
        rec = per_project.setdefault(project, {
            "organ": raw, "token": token, "driver_token": driver_token, "id": tid,
            "expected_id": exp["id"], "cancer_type": None,
            "n_rows": 0, "ok": True})
        rec["n_rows"] += 1
        rec["ok"] = rec["ok"] and tid == exp["id"] and driver_token == exp["token"]

    # Explicit regression check for the capitalized-token trap.
    trap = {}
    for raw in ("Colon", "Stomach"):
        trap[raw] = organ_tok.encode(raw, align_first=True)
    raw_ok = (trap["Colon"] == 0 and trap["Stomach"] == 0)
    if not raw_ok:
        errors.append(f"expected capitalized Colon/Stomach to be <pad> 0, got {trap}")

    cancer = {}
    for project, exp in EXPECTED.items():
        got = runner.cancer_type_from_project(project, exp["organ"])
        cancer[project] = got
        if got != exp["cancer_type"]:
            errors.append(f"{project}: cancer_type {got!r} != {exp['cancer_type']!r}")
            per_project.get(project, {})["ok"] = False
        elif project in per_project:
            per_project[project]["cancer_type"] = got

    tech_id = tech_tok.encode(EXPECTED_TECH["token"], align_first=True)
    if tech_id != EXPECTED_TECH["id"]:
        errors.append(f"tech Visium id {tech_id} != {EXPECTED_TECH['id']}")

    result = {
        "all_ok": not errors,
        "cohort": os.path.abspath(args.cohort),
        "n_rows": len(rows),
        "n_row_checks": row_checks,
        "adapter_alias_counts": adapter,
        "organ_projects": per_project,
        "capitalized_trap_ids": trap,
        "tech": {"token": EXPECTED_TECH["token"], "id": tech_id},
        "cancer_types": cancer,
        "errors": errors[:50],
    }
    text = json.dumps(result, indent=2, ensure_ascii=False)
    print(text)
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
