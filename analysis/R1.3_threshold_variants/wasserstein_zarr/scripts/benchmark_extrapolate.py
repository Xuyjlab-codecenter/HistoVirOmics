#!/usr/bin/env python
"""Benchmark the exploratory v2 geneXprotein_wa pilot and extrapolate to 1007 samples.

Reads the per-sample run_stats.json / threshold_stats.json produced by
build_v2_base.py and make_threshold_stores.py, fits a linear cost model
(t = a + b * n_spots) for each pipeline stage, and reports:

  * measured wall time / peak RSS / disk per sample;
  * serial CPU-hours and 8-worker wall-time estimates for the 1,007-sample cohort
    (2,941,073 spots, from R1.3_sensitivity/r_threshold/results/cohort_summary.csv);
  * disk for the four threshold stores per sample and for the cohort.

Output: statistics/benchmark_stages.csv, statistics/benchmark_extrapolation.json
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v2_common as vc

WORKSPACE = vc.WORKSPACE
STATS_DIR = os.path.join(WORKSPACE, "statistics")
COHORT_SAMPLES = 1007
COHORT_SPOTS = 2941073
MAX_SAMPLE_SPOTS = 38903  # TENX174 stress sample, reference v2 work

SAMPLES = [
    "0f71fe6d-ffbd-489d-a378-e4d73057f828",
    "5a8b25d2-c646-40aa-b9c7-f87de4a4757d",
]

# Stages in the production path (old_store_compare and audit dumps excluded).
PRODUCTION_STAGES = [
    "load_sample", "pool", "candidates", "wasserstein", "selection",
    "read_protein_align", "local_spearman", "labels_t01",
    "scanpy", "segmentations", "zarr_write",
]
THRESHOLD_COPY_STAGE = "thresholds_copy_patch"


def linear_fit(points):
    """Least-squares line through (n, y) points; returns (a, b)."""
    if len(points) < 2:
        return float(points[0][1]), 0.0
    xs = np.array([p[0] for p in points], dtype=np.float64)
    ys = np.array([p[1] for p in points], dtype=np.float64)
    b, a = np.polyfit(xs, ys, 1)
    return float(a), float(b)


def main():
    os.makedirs(STATS_DIR, exist_ok=True)
    rows = []
    per_sample = {}
    stage_points = {s: [] for s in PRODUCTION_STAGES + [THRESHOLD_COPY_STAGE]}
    disk_points = []

    for sample in SAMPLES:
        with open(os.path.join(WORKSPACE, "work", sample, "base", "run_stats.json")) as f:
            rs = json.load(f)
        with open(os.path.join(WORKSPACE, "pilot", sample, "geneXprotein_wa",
                               "threshold_stats.json")) as f:
            ts = json.load(f)
        n = rs["n_spots"]
        timings = rs["timings_s"]
        thr_copy = sum(v for k, v in ts["timings_s"].items()
                       if k.endswith("copy_patch_s"))
        total_copy = sum(ts["timings_s"].values())
        entries = {
            "load_sample": timings["load_sample"],
            "pool": timings["pool"],
            "candidates": timings["candidates"],
            "wasserstein": timings["wasserstein"],
            "selection": timings["selection"],
            "read_protein_align": timings["read_protein_align"],
            "local_spearman": timings["local_spearman"],
            "labels_t01": timings["labels_t01"],
            "scanpy": timings["scanpy"],
            "segmentations": timings["segmentations"],
            "zarr_write": timings["zarr_write"],
            "neighbourhood_diagnostics": timings.get("neighbourhood_total", 0.0),
            "old_store_compare": timings.get("old_store_compare", 0.0),
            THRESHOLD_COPY_STAGE: thr_copy,
            "threshold_build_total": total_copy,
        }
        base_bytes = rs["store_bytes_base"]
        thr_bytes = [v["store_bytes"] for v in ts["thresholds"].values()]
        four_bytes = sum(thr_bytes)
        per_sample[sample] = {
            "n_spots": n,
            "n_cells": rs["n_cells"],
            "timings_s": entries,
            "total_s": rs["total_s"],
            "peak_rss_mb": rs["peak_rss_mb"],
            "base_store_bytes": base_bytes,
            "four_threshold_store_bytes": four_bytes,
            "five_store_bytes": base_bytes + four_bytes,
            "bytes_per_spot_four_stores": four_bytes / float(n),
        }
        for s in PRODUCTION_STAGES:
            stage_points[s].append((n, entries[s]))
        stage_points[THRESHOLD_COPY_STAGE].append((n, entries[THRESHOLD_COPY_STAGE]))
        disk_points.append((n, four_bytes))
        for k, v in entries.items():
            rows.append({"sample": sample, "n_spots": n, "stage": k, "seconds": v})

    # ---- per-stage model ----
    stage_models = {}
    for s, pts in stage_points.items():
        if len(pts) < 2:
            continue
        a, b = linear_fit(pts)
        cohort_s = COHORT_SAMPLES * a + COHORT_SPOTS * b
        stage_models[s] = {
            "intercept_s": a, "per_spot_s": b,
            "measured": [{"n_spots": p[0], "seconds": p[1]} for p in pts],
            "cohort_serial_cpu_h": cohort_s / 3600.0,
        }

    production_stage_total_h = sum(
        m["cohort_serial_cpu_h"] for m in stage_models.values()
        if m is not stage_models.get(THRESHOLD_COPY_STAGE))
    threshold_copy_h = stage_models.get(THRESHOLD_COPY_STAGE, {}).get(
        "cohort_serial_cpu_h", 0.0)
    serial_cpu_h = production_stage_total_h + threshold_copy_h

    # ---- disk model ----
    a_disk, b_disk = linear_fit(disk_points)
    cohort_disk_four = COHORT_SAMPLES * a_disk + COHORT_SPOTS * b_disk
    cohort_disk_five = cohort_disk_four * (5.0 / 4.0)

    # ---- peak RSS ----
    rss_points = [(per_sample[s]["n_spots"], per_sample[s]["peak_rss_mb"])
                  for s in SAMPLES]
    a_rss, b_rss = linear_fit(rss_points)
    rss_at_max = a_rss + b_rss * MAX_SAMPLE_SPOTS

    # ---- reference comparison ----
    ref_path = ("/path/to/histoviriomics/analysis/R1.3_sensitivity/wasserstein/"
                "v2_morphology/work/final_summary.json")
    ref = {}
    if os.path.exists(ref_path):
        with open(ref_path) as f:
            rj = json.load(f)
        ref = rj.get("runtime_extrapolation", {})
        ref["verdict"] = rj.get("verdict", {})

    out = {
        "status": "EXPLORATORY - v2 morphology-W failed the pre-registered reliability gate",
        "cohort": {"n_samples": COHORT_SAMPLES, "n_spots": COHORT_SPOTS,
                   "source": "R1.3_sensitivity/r_threshold/results/cohort_summary.csv"},
        "per_sample": per_sample,
        "stage_models": stage_models,
        "cohort_serial_cpu_h": {
            "production_stages_excluding_threshold_copies": production_stage_total_h,
            "threshold_copy_patch_four_stores": threshold_copy_h,
            "total": serial_cpu_h,
        },
        "cohort_wall_time_8_workers_h": {
            "efficiency_0.6": serial_cpu_h / 8.0 / 0.6,
            "efficiency_0.8": serial_cpu_h / 8.0 / 0.8,
        },
        "disk_model": {
            "intercept_bytes": a_disk,
            "bytes_per_spot_four_stores": b_disk,
            "cohort_four_stores_bytes": cohort_disk_four,
            "cohort_four_stores_gib": cohort_disk_four / (1024.0 ** 3),
            "cohort_five_stores_incl_base_gib": cohort_disk_five / (1024.0 ** 3),
        },
        "peak_rss_model": {
            "intercept_mb": a_rss,
            "mb_per_spot": b_rss,
            "predicted_at_max_sample_%d_spots_mb" % MAX_SAMPLE_SPOTS: rss_at_max,
            "note": "observed peak RSS includes the dense gene matrix (15414 float32/spot)",
        },
        "reference_v2_extrapolation": ref,
    }
    with open(os.path.join(STATS_DIR, "benchmark_extrapolation.json"), "w") as f:
        json.dump(vc.to_py(out), f, indent=1)
    pd.DataFrame(rows).to_csv(
        os.path.join(STATS_DIR, "benchmark_stages.csv"), index=False)
    print(json.dumps(vc.to_py({
        "per_sample": {s: {k: per_sample[s][k] for k in
                           ["n_spots", "total_s", "peak_rss_mb",
                            "base_store_bytes", "four_threshold_store_bytes",
                            "bytes_per_spot_four_stores"]}
                       for s in SAMPLES},
        "stage_models": stage_models,
        "cohort_serial_cpu_h": out["cohort_serial_cpu_h"],
        "cohort_wall_time_8_workers_h": out["cohort_wall_time_8_workers_h"],
        "disk_model": out["disk_model"],
        "peak_rss_model": out["peak_rss_model"],
    }), indent=1))
    print("WROTE", STATS_DIR)


if __name__ == "__main__":
    main()
