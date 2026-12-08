#!/usr/bin/env python
"""Finalise the full EXPLORATORY v2 geneXprotein_wa cohort.

Combines reports/production/batch_state.json (build) and
reports/production/verification_manifest.json (verification) into:

  /path/to/histoviriomics/slices_wa_staging/COHORT_STATUS.json   (EXPLORATORY marker)
  /path/to/histoviriomics/slices_wa_staging/README_EXPLORATORY.txt
  <workspace>/COHORT_STATUS.json                        (workspace copy)
  <workspace>/PRODUCTION_REPORT.md                      (human summary)
  reports/production/run_manifest.json                  (build + verify manifest)
  reports/production/batch_manifest.csv                 (per-sample build rows)

Nothing under /path/to/histoviriomics/slices is touched.
"""
import json
import os
import time

import pandas as pd

import prod_common as pc

DECISION_DOC = "/path/to/histoviriomics/analysis/R1.3_sensitivity/wasserstein/v2_DECISION.md"
GATE_SUMMARY = (
    "G1 split-half noise failed in all six sample x window settings "
    "(sqrt(2)-corrected ratio 0.63-0.99 vs target < 0.20); the distance-rank-matched "
    "control matches or beats W on every downstream metric, so the apparent gain over "
    "random neighbours is spatial proximity, not morphology.")


def load_json(path, default):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return default


def main():
    batch = load_json(os.path.join(pc.REPORTS, "batch_state.json"), {})
    verify = load_json(os.path.join(pc.REPORTS, "verification_manifest.json"), {})
    samples_all = pc.all_samples()

    # per-sample build rows (completeness on disk is the source of truth)
    rows = []
    report_status = {}
    for s in samples_all:
        r = load_json(os.path.join(pc.PER_SAMPLE_REPORTS, s + ".json"), {})
        report_status[s] = r.get("status", "not_run")
        ok, _reason = pc.is_complete(s)
        rows.append({
            "sample": s,
            "status": "ok" if ok else report_status[s],
            "report_status": report_status[s],
            "output_complete": bool(ok),
            "base_action": r.get("base_action", ""),
            "n_spots": r.get("n_spots") if r.get("n_spots") is not None else pc.old_n_spots(s),
            "n_cells": r.get("n_cells"),
            "store_bytes": r.get("store_bytes") if ok else None,
            "peak_rss_mb": r.get("peak_rss_mb"),
            "wall_s": r.get("wall_s"),
            "error": r.get("error", ""),
        })
    build_df = pd.DataFrame(rows)
    build_csv = os.path.join(pc.REPORTS, "batch_manifest.csv")
    build_df.to_csv(build_csv, index=False)

    n_ok = int(build_df["output_complete"].sum())
    n_failed = int(((build_df["output_complete"] == False)
                    & (build_df["report_status"] == "failed")).sum())
    n_not_run = int(len(build_df) - n_ok - n_failed)
    n_skipped = int((build_df["report_status"] == "skipped").sum())
    failed_samples = build_df[(build_df["output_complete"] == False)
                              & (build_df["report_status"] == "failed")]["sample"].tolist()
    peak_rss = float(pd.to_numeric(build_df["peak_rss_mb"], errors="coerce").max()
                     if len(build_df) else 0.0)
    store_bytes = int(pd.to_numeric(build_df["store_bytes"], errors="coerce").fillna(0).sum()
                      if len(build_df) else 0)

    n_spots_total = int(sum(pc.old_n_spots(s) for s in samples_all))
    n_with_output = int(sum(1 for s in samples_all if pc.is_complete(s)[0]))

    status_payload = {
        "dataset": "geneXprotein_wa four-threshold morphology-Wasserstein stores (v2)",
        "status": "EXPLORATORY",
        "not_confirmatory": True,
        "exploratory_label": (
            "EXPLORATORY ONLY - the Plan-A v2 morphology-Wasserstein metric failed its "
            "pre-registered reliability gate (G1); these stores must not be presented "
            "as confirmatory output."),
        "reliability_gate": {
            "passed": False,
            "summary": GATE_SUMMARY,
            "reference_decision": DECISION_DOC,
        },
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "staging_root": pc.STAGING,
        "layout": "%s/<sample>/geneXprotein_wa/gene_protein_correlations_wa_{0.1,0.3,0.5,0.7}.zarr"
                  % pc.STAGING,
        "cohort": {
            "n_samples": len(samples_all),
            "n_spots_total": n_spots_total,
            "n_samples_with_complete_output": n_with_output,
        },
        "build": {
            "n_ok": n_ok,
            "n_skipped_already_complete": batch.get("n_skipped_before_run", n_skipped),
            "n_failed": n_failed,
            "n_not_run": n_not_run,
            "failed_samples": failed_samples,
            "wall_s": batch.get("wall_s"),
            "workers": batch.get("workers"),
            "peak_rss_mb_observed": peak_rss,
            "four_store_bytes_total": store_bytes,
            "four_store_gib_total": store_bytes / float(1024 ** 3),
            "batch_state": os.path.join(pc.REPORTS, "batch_state.json"),
            "batch_manifest_csv": build_csv,
        },
        "verification": {
            "n_complete_verified": verify.get("n_complete_verified"),
            "n_ok": verify.get("n_ok"),
            "n_failed": verify.get("n_failed"),
            "pass_counts": verify.get("pass_counts"),
            "wall_s": verify.get("wall_s"),
            "failures": verify.get("failures", []),
            "manifest": os.path.join(pc.REPORTS, "verification_manifest.json"),
            "per_sample_json_dir": pc.VERIFICATION_DIR,
            "cohort_manifest_csv": os.path.join(pc.REPORTS, "cohort_manifest.csv"),
        },
        "total_wall_s": ((batch.get("wall_s") or 0) + (verify.get("wall_s") or 0))
                        or None,
        "slices_modified": False,
        "note": ("Built at explicit request as an exploratory variant. /path/to/histoviriomics/slices "
                 "was read-only: nothing was renamed, promoted or modified."),
    }

    # staging status files (the output root the user will point at)
    os.makedirs(pc.STAGING, exist_ok=True)
    pc.atomic_write_json(os.path.join(pc.STAGING, "COHORT_STATUS.json"), status_payload)
    with open(os.path.join(pc.STAGING, "README_EXPLORATORY.txt"), "w") as f:
        f.write(
            "EXPLORATORY ONLY - DO NOT USE AS A CONFIRMATORY RESULT\n"
            "=====================================================\n\n"
            "This directory holds four-threshold geneXprotein_wa stores for the full\n"
            "1,007-sample cohort, built with the Plan-A v2 morphology-Wasserstein\n"
            "neighbourhood at the user's explicit request.\n\n"
            "The v2 metric FAILED its pre-registered reliability gate:\n%s\n\n"
            "Reference: %s\n\n"
            "Layout: <sample>/geneXprotein_wa/gene_protein_correlations_wa_{0.1,0.3,0.5,0.7}.zarr\n"
            "Status: %s\n"
            "Cohort status JSON: %s/COHORT_STATUS.json\n\n"
            "Nothing under /path/to/histoviriomics/slices was renamed, promoted or modified.\n"
            % (GATE_SUMMARY, DECISION_DOC, status_payload["status"], pc.STAGING))

    # workspace copies
    pc.atomic_write_json(os.path.join(pc.WORKSPACE, "COHORT_STATUS.json"), status_payload)

    run_manifest = {
        "generated_at": status_payload["generated_at"],
        "status": "EXPLORATORY",
        "batch": {k: v for k, v in batch.items() if k != "samples"},
        "verification": verify,
        "build_manifest_csv": build_csv,
        "cohort_manifest_csv": os.path.join(pc.REPORTS, "cohort_manifest.csv"),
        "per_sample_build_json_dir": pc.PER_SAMPLE_REPORTS,
        "per_sample_verify_json_dir": pc.VERIFICATION_DIR,
    }
    pc.atomic_write_json(os.path.join(pc.REPORTS, "run_manifest.json"), run_manifest)

    with open(os.path.join(pc.WORKSPACE, "PRODUCTION_REPORT.md"), "w") as f:
        f.write(
            "# Full-cohort EXPLORATORY geneXprotein_wa stores (1,007 samples)\n\n"
            "STATUS: **EXPLORATORY** - the Plan-A v2 morphology-Wasserstein metric failed\n"
            "its pre-registered reliability gate (G1 split-half noise 0.63-0.99 vs\n"
            "target <0.20; distance-rank-matched control shows no morphology-specific\n"
            "gain).  These stores are not confirmatory output.\n\n"
            "## Build\n\n"
            "- Samples: %d; spots: %d\n"
            "- Complete outputs: %d / %d\n"
            "- Build status: %d ok (+%d already complete), %d failed, %d not run\n"
            "- Build wall time: %s s; workers: %s\n"
            "- Peak per-sample RSS observed: %.0f MB\n"
            "- Four-store disk: %d bytes (%.2f GiB)\n"
            "- Build manifest: %s\n"
            "- Failures: %s\n\n"
            "## Verification\n\n"
            "- Verified complete samples: %s; ok: %s; failed: %s\n"
            "- Verification wall time: %.1f s (%s workers)\n"
            "- Pass counts: %s\n"
            "- Cohort manifest: %s\n"
            "- Per-sample JSON: %s\n\n"
            "## Total\n\n"
            "- Build + verification wall time: %.1f s (%.2f h)\n\n"
            "## Status files\n\n"
            "- %s/COHORT_STATUS.json\n"
            "- %s/COHORT_STATUS.json\n\n"
            "Nothing under /path/to/histoviriomics/slices was renamed, promoted or modified.\n"
            % (len(samples_all), n_spots_total, n_with_output, len(samples_all),
               n_ok, n_skipped, n_failed, n_not_run,
               ("%.1f" % batch["wall_s"]) if batch.get("wall_s") is not None else "n/a",
               batch.get("workers"), peak_rss, store_bytes, store_bytes / float(1024 ** 3),
               build_csv, failed_samples,
               verify.get("n_complete_verified"), verify.get("n_ok"), verify.get("n_failed"),
               float(verify.get("wall_s") or 0.0), batch.get("workers"),
               verify.get("pass_counts"),
               os.path.join(pc.REPORTS, "cohort_manifest.csv"), pc.VERIFICATION_DIR,
               float((batch.get("wall_s") or 0) + (verify.get("wall_s") or 0)),
               float((batch.get("wall_s") or 0) + (verify.get("wall_s") or 0)) / 3600.0,
               pc.STAGING, pc.WORKSPACE))
    print(json.dumps({"n_ok": n_ok, "n_skipped": n_skipped, "n_failed": n_failed,
                      "n_not_run": n_not_run, "n_complete_outputs": n_with_output,
                      "n_spots_total": n_spots_total,
                      "four_store_bytes": store_bytes,
                      "peak_rss_mb": peak_rss,
                      "build_wall_s": batch.get("wall_s"),
                      "verification_wall_s": verify.get("wall_s"),
                      "total_wall_s": (batch.get("wall_s") or 0) + (verify.get("wall_s") or 0)},
                     indent=1))
    print("WROTE", os.path.join(pc.STAGING, "COHORT_STATUS.json"))


if __name__ == "__main__":
    main()
