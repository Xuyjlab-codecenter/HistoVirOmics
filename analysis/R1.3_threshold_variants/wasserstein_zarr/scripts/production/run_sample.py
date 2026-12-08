#!/usr/bin/env python
"""Run the full EXPLORATORY v2 geneXprotein_wa pipeline for ONE sample.

Steps:
  1. skip if the four-store staging output is already complete (resume);
  2. build / reuse the base store under wasserstein_zarr/work_prod/<sample>/;
  3. copy + patch the four threshold stores into
     /path/to/histoviriomics/slices_wa_staging/<sample>/geneXprotein_wa/ atomically;
  4. write a per-sample run report to reports/production/per_sample/<sample>.json.

Exit code 0 on success/skip, 1 on failure (failure details are still written).

Usage:
  run_sample.py SAMPLE [--force]
"""
import argparse
import json
import os
import resource
import time
import traceback

import prod_common as pc
import v2_common as vc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sample")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    sample = args.sample
    t0 = time.perf_counter()
    pc.ensure_dirs()
    report_path = os.path.join(pc.PER_SAMPLE_REPORTS, sample + ".json")

    if not args.force:
        ok, reason = pc.is_complete(sample)
        if ok:
            report = {
                "sample": sample,
                "status": "skipped",
                "reason": "complete four-store output already present",
                "store_dir": pc.out_dir(sample),
                "n_spots": pc.old_n_spots(sample),
                "store_bytes": pc.four_store_bytes(sample),
                "wall_s": time.perf_counter() - t0,
            }
            pc.atomic_write_json(report_path, report)
            print("[%s] SKIP: %s" % (sample, reason), flush=True)
            return 0

    # Import here so a skipped sample does not pay the scanpy import cost.
    import build_prod_base as bpb
    import make_prod_threshold_stores as mps

    try:
        t_build = time.perf_counter()
        base_ok, base_reason = pc.base_is_valid(sample)
        if args.force or not base_ok:
            if os.path.isdir(pc.base_store(sample)):
                pc.remove_tree(pc.base_store(sample))
            stats = bpb.build(sample)
            base_action = "built"
        else:
            with open(os.path.join(pc.base_dir(sample), "run_stats.json")) as f:
                stats = json.load(f)
            base_action = "reused"
        build_s = time.perf_counter() - t_build

        t_thr = time.perf_counter()
        thr_stats = mps.make_stores(sample, force=args.force)
        threshold_s = time.perf_counter() - t_thr

        ok, reason = pc.is_complete(sample)
        if not ok:
            raise RuntimeError("post-build completeness check failed: %s" % reason)

        report = {
            "sample": sample,
            "status": "ok",
            "base_action": base_action,
            "n_spots": int(stats.get("n_spots", pc.old_n_spots(sample))),
            "n_cells": int(stats.get("n_cells", -1)),
            "n_zero_cell_spots": int(stats.get("n_zero_cell_spots", -1)),
            "reproduction_checks_vs_v2_acceptance": stats.get(
                "reproduction_checks_vs_v2_acceptance", {}),
            "base_store": pc.base_store(sample),
            "base_store_bytes": pc.store_bytes(pc.base_store(sample)),
            "store_dir": pc.out_dir(sample),
            "store_bytes": pc.four_store_bytes(sample),
            "threshold_checks": thr_stats.get("checks", {}),
            "n_clusters": stats.get("n_clusters"),
            "n_hvg": stats.get("n_hvg"),
            "timings_s": {
                "build": build_s,
                "threshold_stores": threshold_s,
                "build_stages": stats.get("timings_s", {}),
                "threshold_stages": thr_stats.get("timings_s", {}),
            },
            "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
            "wall_s": time.perf_counter() - t0,
        }
        pc.atomic_write_json(report_path, report)
        print("[%s] OK n_spots=%d stores=%.1f MB peak=%.0f MB wall=%.1fs"
              % (sample, report["n_spots"], report["store_bytes"] / 1e6,
                 report["peak_rss_mb"], report["wall_s"]), flush=True)
        return 0
    except Exception as e:
        report = {
            "sample": sample,
            "status": "failed",
            "error": "%s: %s" % (type(e).__name__, e),
            "traceback": traceback.format_exc(),
            "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
            "wall_s": time.perf_counter() - t0,
        }
        pc.atomic_write_json(report_path, report)
        print("[%s] FAILED: %s" % (sample, report["error"]), flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
