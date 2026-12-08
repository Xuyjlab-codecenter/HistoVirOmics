#!/usr/bin/env python
"""Collect acceptance JSONs into one CSV and print the key table."""
import glob
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LABELS = {"0f71fe6d": "small", "5a8b25d2": "medium", "TENX174": "stress_TENX174"}


def main(pattern=None):
    files = sorted(glob.glob(os.path.join(ROOT, "work", "acceptance_*.json")))
    rows = []
    for f in files:
        with open(f) as fh:
            data = json.load(fh)
        if isinstance(data, dict):
            data = [data]
        for r in data:
            tag = r["sample"][:8] if r["sample"] != "TENX174" else "TENX174"
            rows.append({
                "sample": r["sample"], "label": LABELS.get(tag, tag),
                "pool_k": r["pool_k"], "window": r["window"], "scaler": r["scaler"],
                "n_spots": r["n_spots"], "n_cells": r["n_cells"],
                "n_zero_cell": r["n_zero_cell_spots"],
                "pool_size_median": r["pool"]["pool_size_median"],
                "pool_expanded": r["pool"]["n_spots_expanded"],
                "noise_corrected_candidate": r["noise_ratio_corrected"],
                "noise_global": r["noise_ratio_global"],
                "noise_far_pairs": r.get("noise_ratio_far_pairs"),
                "far_w_median": r["global_between"].get("far_w_median"),
                "n_far_pairs": r["global_between"].get("n_far_pairs"),
                "split_half_median": r["split_half"]["within_split_median"],
                "w_median_candidate": r["wasserstein"]["w_median"],
                "w_median_global": r["global_between"]["global_w_median"],
                "spearman_w_euclid": r["w_vs_euclid"]["spearman_w_vs_euclid"],
                "pearson_w_euclid": r["w_vs_euclid"]["pearson_w_vs_euclid"],
                "overlap8_mean": r["neighbour_diagnostics"]["overlap_with_euclid8_mean"],
                "overlap8_median": r["neighbour_diagnostics"]["overlap_with_euclid8_median"],
                "selected_rank_mean": r["neighbour_diagnostics"]["selected_euclid_rank_mean"],
                "selected_frac_gt224": r["neighbour_diagnostics"]["selected_frac_gt_224"],
                "trunc_frac_k_lt9": r["candidates"]["truncation_frac_k_lt_9"],
                "boundary_frac_lt25": r["candidates"]["boundary_frac_lt25"],
                "d25_median": r["candidates"]["d25_median"],
                "frac_d25_gt2x_median": r["candidates"]["frac_d25_gt_2x_median"],
                "feature_share_area": r["wasserstein"]["feature_mean_share"]["area"],
                "feature_share_perim": r["wasserstein"]["feature_mean_share"]["perim"],
                "feature_share_ecc": r["wasserstein"]["feature_mean_share"]["ecc"],
                "runtime_total_s": r["timings_s"]["total"],
                "runtime_w_s": r["timings_s"]["wasserstein"],
                "n_pairs": r["n_unique_candidate_pairs"],
                "source": os.path.basename(f),
            })
    df = pd.DataFrame(rows).sort_values(["label", "scaler", "pool_k"])
    out = os.path.join(ROOT, "work", "acceptance_summary.csv")
    df.to_csv(out, index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    cols = ["label", "scaler", "pool_k", "noise_corrected_candidate", "noise_global",
            "noise_far_pairs", "far_w_median", "spearman_w_euclid", "overlap8_mean",
            "selected_rank_mean", "trunc_frac_k_lt9", "boundary_frac_lt25", "runtime_total_s"]
    print(df[cols].to_string(index=False))
    print("WROTE", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
