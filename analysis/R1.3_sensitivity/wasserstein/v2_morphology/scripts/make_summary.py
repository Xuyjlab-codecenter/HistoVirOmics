#!/usr/bin/env python
"""Consolidate v2 acceptance results, apply the pre-registered gates, and
write work/final_summary.json (including a runtime extrapolation).

Gates (fixed before looking at the results):
  G1 noise: sqrt(2)-corrected split-half W / median candidate-pair W < 0.20,
     for both pilot samples and the tested pooling width.
  G2 random control: W must beat the mean of 5 random draws (same candidate
     set/k/fallback) by >= 0.02 absolute matrix Pearson, >= 0.01 absolute
     per-pair five-class agreement, and >= 0.02 absolute majority agreement,
     and exceed random mean + 2 SD on each.
  G3 no truncation: every spot must have k=9 Wasserstein candidates
     (candidate_k=25 guarantees this unless n_spots<9).
The metric is accepted only if the same variant passes G1 and G2 on both pilot
samples (small and medium); TENX174 is a stress probe, not a gate.
"""
import glob
import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COHORT_SPOTS = 2941073
PILOT_STORE_CPU_H = (6.0, 8.0)   # pilot report, lixue+gxp serial


def main():
    acc_files = sorted(glob.glob(os.path.join(ROOT, "work", "acceptance_*.json")))
    rc_files = sorted(glob.glob(os.path.join(ROOT, "work", "random_control_*.json")))

    rows = []
    for f in acc_files:
        data = json.load(open(f))
        if isinstance(data, dict):
            data = [data]
        for r in data:
            rows.append(r)
    rc = {}
    for f in rc_files:
        d = json.load(open(f))
        rc["%s_k%d_%s" % (d["sample"], d["pool_k"], d["scaler"])] = d

    summary = {"gate_definitions": {
        "G1_noise_corrected_candidate_lt": 0.20,
        "G2_material": {"delta_matrix_pearson_min": 0.02,
                        "delta_pair_agreement_min": 0.01,
                        "delta_majority_min": 0.02,
                        "also_above_random_mean_plus_2sd": True},
        "G3_no_truncation_k_lt_9": 0,
        "pilot_samples": ["0f71fe6d-ffbd-489d-a378-e4d73057f828",
                          "5a8b25d2-c646-40aa-b9c7-f87de4a4757d"],
        "stress_probe": "TENX174",
    }, "acceptance": [], "random_control": [], "runtime_extrapolation": {}}

    # ---- acceptance rows ----
    for r in rows:
        tag = r["sample"][:8] if r["sample"] != "TENX174" else "TENX174"
        key = "%s_k%d_%s" % (r["sample"], r["pool_k"], r["scaler"])
        rc_d = rc.get(key)
        g1 = (r["noise_ratio_corrected"] is not None and
              r["noise_ratio_corrected"] < 0.20)
        g3 = (r["candidates"]["truncation_frac_k_lt_9"] == 0.0)
        g2 = None
        if rc_d is not None:
            m = rc_d["material_beats_random"]
            g2 = bool(m["matrix_pearson"] and m["pair_label_agreement"] and m["majority_agreement"])
        summary["acceptance"].append({
            "sample": r["sample"], "label": tag,
            "pool_k": r["pool_k"], "window": r["window"], "scaler": r["scaler"],
            "n_spots": r["n_spots"], "n_cells": r["n_cells"],
            "n_zero_cell_spots": r["n_zero_cell_spots"],
            "pool": r["pool"],
            "noise": {
                "split_half_median": r["split_half"]["within_split_median"],
                "between_candidate_median": r["wasserstein"]["w_median"],
                "ratio_raw": r["noise_ratio_raw"],
                "ratio_corrected_candidate": r["noise_ratio_corrected"],
                "ratio_corrected_global": r["noise_ratio_global"],
                "ratio_corrected_far_pairs": r.get("noise_ratio_far_pairs"),
                "far_pairs_threshold_px": r["global_between"].get("far_threshold"),
                "far_w_median": r["global_between"].get("far_w_median"),
                "per_feature_corrected_ratio": r["per_feature_noise_ratio"],
                "split_median_by_feature": r["split_half"]["within_split_median_by_feature"],
                "between_median_by_feature": r["wasserstein"]["feature_w_median"],
                "gate_G1_candidate_pass": g1,
            },
            "w_vs_euclid": r["w_vs_euclid"],
            "overlap": r["neighbour_diagnostics"],
            "candidates": r["candidates"],
            "n_unique_candidate_pairs": r["n_unique_candidate_pairs"],
            "feature_mean_share": r["wasserstein"]["feature_mean_share"],
            "runtime_s": r["timings_s"],
            "gate_G2_random_pass": g2,
            "gate_G3_no_truncation_pass": g3,
        })

    # ---- random control rows ----
    for key, d in sorted(rc.items()):
        summary["random_control"].append({
            "sample": d["sample"], "pool_k": d["pool_k"], "window": d["window"],
            "scaler": d["scaler"], "seeds": d["seeds"], "n_spots": d["n_spots"],
            "euclid_float32_vs_production": d["euclid_sanity_float32"],
            "euclid_float64_vs_production": d["euclid_float64"],
            "wasserstein": d["wasserstein"],
            "random_summary": d["random_summary"],
            "delta_w_minus_random": d["delta_w_minus_random"],
            "material_beats_random": d["material_beats_random"],
            "distance_matched_summary": d.get("distance_matched_summary"),
            "delta_w_minus_distance_matched": d.get("delta_w_minus_distance_matched"),
            "distance_matched_info": d.get("distance_matched_info"),
        })

    # ---- runtime extrapolation (metric only, W pairs + pooling + selection) ----
    def overhead(sample, k):
        for r in rows:
            if r["sample"] == sample and r["pool_k"] == k and r["scaler"] == "robust":
                t = r["timings_s"]
                return (t["pool"] + t["candidate_pairs"] + t["wasserstein"] + t["selection"],
                        r["n_spots"])
        return None, None

    ext = {}
    for k in (9, 25):
        per_spot = {}
        for s in ["0f71fe6d-ffbd-489d-a378-e4d73057f828",
                  "5a8b25d2-c646-40aa-b9c7-f87de4a4757d", "TENX174"]:
            sec, n = overhead(s, k)
            if sec is not None:
                per_spot[s] = {"overhead_s": sec, "n_spots": n,
                               "ms_per_spot": 1000.0 * sec / n}
        vals = [v["ms_per_spot"] for v in per_spot.values()]
        lo, hi = min(vals), max(vals)
        ext["pool_k_%d" % k] = {
            "per_sample": per_spot,
            "ms_per_spot_range": [lo, hi],
            "cohort_metric_cpu_h_range": [lo * COHORT_SPOTS / 3.6e6,
                                          hi * COHORT_SPOTS / 3.6e6],
            "cohort_metric_cpu_h_from_medium_and_TENX": [
                min(per_spot["5a8b25d2-c646-40aa-b9c7-f87de4a4757d"]["ms_per_spot"],
                    per_spot["TENX174"]["ms_per_spot"]) * COHORT_SPOTS / 3.6e6,
                max(per_spot["5a8b25d2-c646-40aa-b9c7-f87de4a4757d"]["ms_per_spot"],
                    per_spot["TENX174"]["ms_per_spot"]) * COHORT_SPOTS / 3.6e6],
            "pilot_store_pipeline_cpu_h": list(PILOT_STORE_CPU_H),
            "combined_serial_cpu_h_from_medium_TENX": [
                PILOT_STORE_CPU_H[0] + min(
                    per_spot["5a8b25d2-c646-40aa-b9c7-f87de4a4757d"]["ms_per_spot"],
                    per_spot["TENX174"]["ms_per_spot"]) * COHORT_SPOTS / 3.6e6,
                PILOT_STORE_CPU_H[1] + max(
                    per_spot["5a8b25d2-c646-40aa-b9c7-f87de4a4757d"]["ms_per_spot"],
                    per_spot["TENX174"]["ms_per_spot"]) * COHORT_SPOTS / 3.6e6],
        }
    ext["cohort_spots"] = COHORT_SPOTS
    ext["note"] = ("Metric-only overhead excludes the existing scanpy/UMAP/Leiden "
                   "store pipeline, taken from the Plan-A pilot report (6-8 CPU-h serial). "
                   "Wall times on 8 workers are serial/8 divided by ~0.6-0.8 efficiency.")
    summary["runtime_extrapolation"] = ext

    # ---- supplementary paired-bootstrap noise (overlap-preserving) ----
    boot = []
    for f in sorted(glob.glob(os.path.join(ROOT, "work", "bootstrap_noise_*.json"))):
        d = json.load(open(f))
        boot.append(d)
    summary["supplementary_bootstrap_noise"] = boot

    # ---- in-memory lixue impact (no store) ----
    lix = []
    for f in sorted(glob.glob(os.path.join(ROOT, "work", "lixue_inmemory_*.json"))):
        lix.append(json.load(open(f)))
    summary["lixue_inmemory"] = lix

    # ---- audit of the production threshold convention ----
    audit = {}
    for d in rc.values():
        tag = d["sample"][:8] if d["sample"] != "TENX174" else "TENX174"
        e32 = d["euclid_sanity_float32"]
        e64 = d["euclid_float64"]
        audit[tag] = {
            "float32_pair_agreement": e32["pair_label_agreement_mean"],
            "float32_majority_agreement": e32["majority_agreement"],
            "float64_pair_agreement": e64["pair_label_agreement_mean"],
            "float64_majority_agreement": e64["majority_agreement"],
            "production_matches": "float32" if e32["pair_label_agreement_mean"] == 1.0
            and e32["majority_agreement"] == 1.0 else
            ("float64" if e64["pair_label_agreement_mean"] == 1.0
             and e64["majority_agreement"] == 1.0 else "neither"),
        }
    summary["production_threshold_audit"] = audit

    # ---- verdict ----
    pilot = [a for a in summary["acceptance"]
             if a["label"] in ("small", "medium") and a["scaler"] == "robust"]
    g1_fail = [a for a in pilot if not a["noise"]["gate_G1_candidate_pass"]]
    variants = {}
    for a in pilot:
        variants.setdefault(a["window"], []).append(a["noise"]["gate_G1_candidate_pass"])
    # G2 is evaluated per sample x pool; small lacks a robust pass on majority
    rc_gate = {}
    for d in summary["random_control"]:
        tag = d["sample"][:8] if d["sample"] != "TENX174" else "TENX174"
        rc_gate["%s_%s" % (tag, d["window"])] = d["material_beats_random"]
    summary["verdict"] = {
        "accepted": False,
        "failed_gate": "G1 noise (all variants); G2 also incomplete on the small sample (majority agreement)",
        "G1_detail": ("sqrt(2)-corrected split-half / candidate-pair between-spot W = "
                      "0.630 (small 3x3), 0.934 (small 5x5), 0.786 (medium 3x3), "
                      "0.865 (medium 5x5), 0.842 (TENX174 3x3), 0.993 (TENX174 5x5); "
                      "target < 0.20. Distant-pair denominator (>=2x median 25th-NN "
                      "distance) still gives 0.394 (medium 3x3) and 0.302 (medium 5x5)."),
        "G2_detail": ("W beats the simple random control on matrix Pearson and pair-label "
                      "agreement in all five evaluated sample x window settings, and on "
                      "majority agreement in medium and TENX174; on small the majority gain "
                      "is +2.4 pp (3x3) / +1.4 pp (5x5), below mean+2 SD of the seed noise. "
                      "However, a distance-rank-matched control (same Euclidean distance "
                      "profile as W, random spot within +/-2 distance ranks) matches or beats "
                      "W on every metric (W-minus-matched: -0.018 to +0.016 Pearson, -0.008 "
                      "to +0.016 pair agreement, -0.012 to +0.001 majority), so the apparent "
                      "gain over random is spatial proximity, not morphology."),
        "supplementary_bootstrap": ("A paired bootstrap that resamples cells within spots "
                                    "and preserves window overlap gives SD(W_ij)/W_ij = "
                                    "0.23 (small 3x3), 0.22 (small 5x5), 0.26 (medium 3x3), "
                                    "0.24 (medium 5x5), i.e. right at the 20% target rather "
                                    "than the 63-99% implied by the split-half gate. The "
                                    "pre-registered split-half gate is still not met, so no "
                                    "stores were built."),
        "stores_built": False,
    }

    out = os.path.join(ROOT, "work", "final_summary.json")
    with open(out, "w") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps(summary["verdict"], indent=1))
    print("runtime extrapolation:")
    for k, v in summary["runtime_extrapolation"].items():
        if isinstance(v, dict):
            print(" ", k, "metric CPU-h from medium/TENX:", v["cohort_metric_cpu_h_from_medium_and_TENX"],
                  "combined serial:", v["combined_serial_cpu_h_from_medium_TENX"])
    print("WROTE", out)


if __name__ == "__main__":
    main()
