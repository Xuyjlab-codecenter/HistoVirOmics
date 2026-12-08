#!/usr/bin/env python
"""Assemble the pilot status document and supplementary X-threshold statistics.

Reads the outputs of build_v2_base.py / make_threshold_stores.py /
verify_stores.py / benchmark_extrapolate.py and writes:

  EXPLORATORY_STATUS.json            (workspace-level status and verdict)
  README.txt                         (plain-text layout / reproduction notes)
  statistics/x_threshold_fractions.csv
  statistics/per_pair_label_fractions.csv
  statistics/pilot_summary.json

No narrative .md report is produced; the machine-readable JSON/CSV files and
the final response carry the findings.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import zarr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v2_common as vc

WORKSPACE = vc.WORKSPACE
STATS_DIR = os.path.join(WORKSPACE, "statistics")
SAMPLES = [
    "0f71fe6d-ffbd-489d-a378-e4d73057f828",
    "5a8b25d2-c646-40aa-b9c7-f87de4a4757d",
]
REF_FINAL = ("/path/to/histoviriomics/analysis/R1.3_sensitivity/wasserstein/"
             "v2_morphology/work/final_summary.json")
REF_DECISION = ("/path/to/histoviriomics/analysis/R1.3_sensitivity/wasserstein/"
                "v2_DECISION.md")


def load_json(path):
    with open(path) as f:
        return json.load(f)


def main():
    os.makedirs(STATS_DIR, exist_ok=True)
    verification = load_json(os.path.join(STATS_DIR, "verification.json"))
    bench = load_json(os.path.join(STATS_DIR, "benchmark_extrapolation.json"))
    ref = load_json(REF_FINAL) if os.path.exists(REF_FINAL) else {}

    x_rows = []
    pair_rows = []
    per_sample = {}
    for sample in SAMPLES:
        base_stats = load_json(os.path.join(
            WORKSPACE, "work", sample, "base", "run_stats.json"))
        tstats = load_json(os.path.join(
            WORKSPACE, "pilot", sample, "geneXprotein_wa", "threshold_stats.json"))
        # var order from the base zarr
        root = zarr.open_group(os.path.join(
            WORKSPACE, "work", sample, "base", "gene_protein_correlations.zarr"),
            mode="r")
        var_names = [str(x) for x in root["var/_index"][:]]
        missing = var_names.index(vc.MISSING_PAIR) if vc.MISSING_PAIR in var_names else -1
        valid = np.ones(len(var_names), dtype=bool)
        if missing >= 0:
            valid[missing] = False

        # WA X from the saved float64 audit copy
        Xwa = np.load(os.path.join(WORKSPACE, "work", sample, "base",
                                   "v2_x_float64.npy"))
        old_store = os.path.join(vc.SLICES, sample, "geneXprotein",
                                 "gene_protein_correlations.zarr")
        Xeu = np.asarray(zarr.open_array(os.path.join(old_store, "X"), mode="r")[:],
                         dtype=np.float64)

        for source, X in [("wa_v2", Xwa), ("euclid_production", Xeu)]:
            for t in vc.THRESHOLDS:
                pos = X > (t + vc.EPS)
                neg = X < (-t - vc.EPS)
                nul = ~(pos | neg)
                near = np.abs(np.abs(X) - t) <= vc.EPS
                x_rows.append({
                    "sample": sample,
                    "source": source,
                    "threshold": float(t),
                    "frac_pos_all53": float(pos.mean()),
                    "frac_neg_all53": float(neg.mean()),
                    "frac_null_all53": float(nul.mean()),
                    "frac_pos_valid52": float(pos[:, valid].mean()),
                    "frac_neg_valid52": float(neg[:, valid].mean()),
                    "frac_null_valid52": float(nul[:, valid].mean()),
                    "n_near_boundary_all53": int(near.sum()),
                    "frac_near_boundary_all53": float(near.mean()),
                    "n_near_boundary_valid52": int(near[:, valid].sum()),
                })

        for tkey, ts in tstats["thresholds"].items():
            for pair, counts in ts["label_stats"]["per_pair_counts"].items():
                for c in vc.CLASSES5:
                    pair_rows.append({
                        "sample": sample,
                        "threshold": float(tkey),
                        "pair": pair,
                        "class": c,
                        "count": counts[c],
                        "fraction": counts[c] / float(ts["label_stats"]["n_spots"]),
                    })

        per_sample[sample] = {
            "n_spots": base_stats["n_spots"],
            "n_cells": base_stats["n_cells"],
            "n_zero_cell_spots": base_stats["n_zero_cell_spots"],
            "w_median": base_stats["wasserstein"]["w_median"],
            "pool_size_median": base_stats["pool"]["pool_size_median"],
            "reproduction_checks_vs_v2_acceptance":
                base_stats["reproduction_checks_vs_v2_acceptance"],
            "x_summary": base_stats["x_summary"],
            "vs_production_euclid_x": base_stats["vs_production_euclid_x"],
            "class_stats_t01": base_stats["class_stats_t01"]["counts_all53"],
            "majority_stats_t01": base_stats["majority_stats_t01"],
            "thresholds": {
                k: {
                    "fractions_valid52": v["label_stats"]["fractions_valid52"],
                    "majority_fractions": v["majority_stats"]["fractions"],
                    "store_bytes": v["store_bytes"],
                    "pair_label_agreement_vs_t01": v["pair_label_agreement_vs_t01"],
                    "majority_agreement_vs_t01": v["majority_agreement_vs_t01"],
                } for k, v in tstats["thresholds"].items()},
            "checks": tstats["checks"],
        }

    pd.DataFrame(x_rows).to_csv(
        os.path.join(STATS_DIR, "x_threshold_fractions.csv"), index=False)
    pd.DataFrame(pair_rows).to_csv(
        os.path.join(STATS_DIR, "per_pair_label_fractions.csv"), index=False)

    verdict = verification["verdict"]
    status = {
        "workspace": WORKSPACE,
        "status": "EXPLORATORY",
        "exploratory_label": (
            "EXPLORATORY ONLY - the Plan-A v2 morphology-Wasserstein metric "
            "failed its pre-registered reliability gate; these stores are the "
            "user-requested exploratory variant, not confirmatory output."),
        "reliability_gate": {
            "passed": False,
            "reference_verdict": ref.get("verdict", {}),
            "reference_decision": REF_DECISION,
            "summary": (
                "G1 split-half noise failed in all six sample x window settings "
                "(sqrt(2)-corrected ratio 0.63-0.99 vs target < 0.20); the "
                "distance-rank-matched control matches or beats W on every "
                "downstream metric, so the apparent gain over random neighbours "
                "is spatial proximity, not morphology."),
        },
        "scope": {
            "samples": SAMPLES,
            "stores_per_sample": [
                "gene_protein_correlations_wa_0.1.zarr",
                "gene_protein_correlations_wa_0.3.zarr",
                "gene_protein_correlations_wa_0.5.zarr",
                "gene_protein_correlations_wa_0.7.zarr",
            ],
            "base_store": "work/<sample>/base/gene_protein_correlations.zarr",
            "pilot_store_dir": "pilot/<sample>/geneXprotein_wa/",
            "full_batch_run": False,
            "slices_modified": False,
            "not_done_in_this_step": (
                "No production rename of /path/to/histoviriomics/slices/<sample>/geneXprotein "
                "to geneXprotein_old, no new production geneXprotein folder, no "
                "non-Wasserstein threshold stores, and no full 1,007-sample batch. "
                "Those require a separate production step and, for the Wasserstein "
                "variant, a decision that overrides the failed reliability gate."),
        },
        "threshold_rule": (
            "X cast to float64; r > t+1e-6 -> Positive; r < -t-1e-6 -> "
            "t=0.1 directional subclass (mRNA+ protein- / mRNA- protein+ / "
            "Negative correlation (other)); otherwise Null."),
        "boundary_tolerance": {
            "eps": vc.EPS,
            "reason": (
                "All local Spearman values sit on the 1/120 grid for k=9 and "
                "every threshold 0.1/0.3/0.5/0.7 is an exact grid point; float32 "
                "storage rounds boundary values a few 1e-8 above/below the "
                "threshold, so the 1e-6 tolerance labels them Null consistently."),
            "n_near_boundary_wa_v2": {
                s: {row["threshold"]: row["n_near_boundary_all53"]
                    for row in x_rows if row["sample"] == s and row["source"] == "wa_v2"}
                for s in SAMPLES},
        },
        "schema_verdict": {
            "pass": bool(verdict["schema_pass_all"]),
            "anndata_pass": bool(verdict["anndata_pass_all"]),
            "vitessce_pass": bool(verdict["vitessce_pass_all"]),
            "value_identity_pass": bool(verdict["value_identity_pass_all"]),
            "label_rule_pass": bool(verdict["label_rule_pass_all"]),
            "nodes_compared": 111,
            "only_orig": 0,
            "only_new": 0,
            "structural_differences": 0,
            "allowed_differences": (
                "obsp/connectivities/data and /indices length (and their single "
                "chunk length) differ because the neighbor graph is recomputed "
                "from the Wasserstein-neighbourhood X; all 111 zarr nodes, "
                "dtypes, compressors, filters, attrs, obs/var order match."),
        },
        "per_sample": per_sample,
        "benchmark": {
            "per_sample": bench["per_sample"],
            "cohort_serial_cpu_h": bench["cohort_serial_cpu_h"],
            "cohort_wall_time_8_workers_h": bench["cohort_wall_time_8_workers_h"],
            "disk_model": bench["disk_model"],
            "peak_rss_model": bench["peak_rss_model"],
            "reference_v2_extrapolation": bench["reference_v2_extrapolation"],
        },
        "blockers": [
            "Pre-registered reliability gate G1 failed for v2 morphology-W "
            "(noise ratio 0.63-0.99 vs <0.20); distance-rank-matched control "
            "shows no morphology-specific gain. Do not run the full batch or "
            "treat these stores as confirmatory.",
            "The four threshold stores duplicate X/PCA/UMAP in each zarr; "
            "production disk for four copies is ~15.3 GiB (1007 samples, "
            "2.94M spots), or ~19.2 GiB if the base store is kept as well.",
            "The user-requested production rename / four-threshold rebuild of "
            "the non-Wasserstein geneXprotein stores is not performed here; "
            "this step was scoped to the 2-sample Wasserstein pilot only.",
        ],
    }
    with open(os.path.join(WORKSPACE, "EXPLORATORY_STATUS.json"), "w") as f:
        json.dump(vc.to_py(status), f, indent=1)
    with open(os.path.join(STATS_DIR, "pilot_summary.json"), "w") as f:
        json.dump(vc.to_py({
            "status": status["status"],
            "schema_verdict": status["schema_verdict"],
            "per_sample": per_sample,
            "benchmark": status["benchmark"],
        }), f, indent=1)

    readme = """R1.3 threshold variants - exploratory v2 Wasserstein pilot
=============================================================

STATUS: EXPLORATORY ONLY.  The Plan-A v2 morphology-Wasserstein neighbourhood
failed its pre-registered reliability gate (G1 split-half noise 0.63-0.99 vs
target <0.20; distance-rank-matched control shows no morphology-specific
gain).  See EXPLORATORY_STATUS.json and
/path/to/histoviriomics/analysis/R1.3_sensitivity/wasserstein/v2_DECISION.md.
No full 1,007-sample batch was run and nothing under /path/to/histoviriomics/slices was
modified.

Layout
------
pilot/<sample>/geneXprotein_wa/
    gene_protein_correlations_wa_0.1.zarr
    gene_protein_correlations_wa_0.3.zarr
    gene_protein_correlations_wa_0.5.zarr
    gene_protein_correlations_wa_0.7.zarr
    threshold_stats.json
    EXPLORATORY.txt

work/<sample>/base/gene_protein_correlations.zarr   base store (t=0.1 labels)
work/<sample>/base/run_stats.json
work/<sample>/base/v2_x_float64.npy                 audit copy of local r
work/<sample>/neighbourhood_v2.json

statistics/
    threshold_class_fractions.csv    per class x threshold, all53 / valid52
    majority_fractions.csv           majority_class per spot x threshold
    x_threshold_fractions.csv        X fractions above/below each threshold
    per_pair_label_fractions.csv     per pair x threshold x class
    euclid_vs_wa.csv                 WA vs production Euclidean labels
    schema_diff.json                 embedded in verification.json
    verification.json                schema / AnnData / Vitessce / label checks
    benchmark_extrapolation.json     runtime and disk extrapolation to 1007 samples
    benchmark_stages.csv
    pilot_summary.json

Store definition
----------------
X = local Spearman r (n,53) over the v2 morphology-W neighbourhood: cells
pooled over the spot + 8 nearest Euclidean spots, Area/Perimeter/Eccentricity
standardised (robust median/IQR), W = mean of the three 1-D Wasserstein
distances, 25 Euclidean candidates, k=9 by (W, Euclidean).  PCA/UMAP/neighbors/
clusters are recomputed from this X; all four threshold stores share them and
differ only in the 53 label columns and majority_class.

Label rule (R1.3_threshold_variants/README.md)
----------------------------------------------
X cast to float64; r > t+1e-6 -> Positive correlation;
r < -t-1e-6 -> directional subclass from the t=0.1 labels;
otherwise Null correlation.

Reproduction
------------
PY=/path/to/software/anaconda3/envs/vitessce/bin/python
$PY scripts/build_v2_base.py <sample>
$PY scripts/make_threshold_stores.py <sample>
$PY scripts/verify_stores.py
$PY scripts/benchmark_extrapolate.py
$PY scripts/write_status.py
"""
    with open(os.path.join(WORKSPACE, "README.txt"), "w") as f:
        f.write(readme)

    print(json.dumps(vc.to_py({
        "status": status["status"],
        "schema_verdict": status["schema_verdict"],
        "per_sample_n_spots": {s: per_sample[s]["n_spots"] for s in SAMPLES},
        "benchmark_serial_cpu_h": bench["cohort_serial_cpu_h"],
        "disk_gib": bench["disk_model"],
    }), indent=1))
    print("WROTE", os.path.join(WORKSPACE, "EXPLORATORY_STATUS.json"))


if __name__ == "__main__":
    main()
