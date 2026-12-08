#!/usr/bin/env python
"""Collect random-control JSONs into one CSV and print the key table."""
import glob
import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    files = sorted(glob.glob(os.path.join(ROOT, "work", "random_control_*.json")))
    rows = []
    for f in files:
        d = json.load(open(f))
        tag = d["sample"][:8] if d["sample"] != "TENX174" else "TENX174"
        row = {"sample": d["sample"], "label": tag, "pool_k": d["pool_k"],
               "window": d["window"], "scaler": d["scaler"], "n_spots": d["n_spots"],
               "euclid32_pearson": d["euclid_sanity_float32"]["matrix_pearson_vs_orig"],
               "euclid32_pair_agree": d["euclid_sanity_float32"]["pair_label_agreement_mean"],
               "euclid32_majority": d["euclid_sanity_float32"]["majority_agreement"],
               "euclid64_pair_agree": d["euclid_float64"]["pair_label_agreement_mean"],
               "euclid64_majority": d["euclid_float64"]["majority_agreement"]}
        for name, key, pref in [("W", "wasserstein", "w"), ("random", "random_summary", "r")]:
            pass
        w = d["wasserstein"]
        rs = d["random_summary"]
        row.update({
            "w_pearson": w["matrix_pearson_vs_orig"],
            "w_pair_agree": w["pair_label_agreement_mean"],
            "w_majority": w["majority_agreement"],
            "random_pearson_mean": rs["matrix_pearson_vs_orig"]["mean"],
            "random_pearson_sd": rs["matrix_pearson_vs_orig"]["sd"],
            "random_pair_agree_mean": rs["pair_label_agreement_mean"]["mean"],
            "random_pair_agree_sd": rs["pair_label_agreement_mean"]["sd"],
            "random_majority_mean": rs["majority_agreement"]["mean"],
            "random_majority_sd": rs["majority_agreement"]["sd"],
            "delta_pearson": d["delta_w_minus_random"]["matrix_pearson_vs_orig"],
            "delta_pair_agree": d["delta_w_minus_random"]["pair_label_agreement_mean"],
            "delta_majority": d["delta_w_minus_random"]["majority_agreement"],
            "material_pearson": d["material_beats_random"]["matrix_pearson"],
            "material_pair": d["material_beats_random"]["pair_label_agreement"],
            "material_majority": d["material_beats_random"]["majority_agreement"],
            "source": os.path.basename(f),
        })
        if d.get("distance_matched_summary"):
            dm = d["distance_matched_summary"]
            row.update({
                "distmatch_pearson_mean": dm["matrix_pearson_vs_orig"]["mean"],
                "distmatch_pair_agree_mean": dm["pair_label_agreement_mean"]["mean"],
                "distmatch_majority_mean": dm["majority_agreement"]["mean"],
                "delta_pearson_vs_distmatch": d["delta_w_minus_distance_matched"]["matrix_pearson_vs_orig"],
                "delta_pair_vs_distmatch": d["delta_w_minus_distance_matched"]["pair_label_agreement_mean"],
                "delta_majority_vs_distmatch": d["delta_w_minus_distance_matched"]["majority_agreement"],
            })
        rows.append(row)
    df = pd.DataFrame(rows).sort_values(["label", "pool_k", "scaler"])
    out = os.path.join(ROOT, "work", "random_control_summary.csv")
    df.to_csv(out, index=False)
    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 60)
    cols = ["label", "window", "scaler", "w_pearson", "random_pearson_mean", "delta_pearson",
            "distmatch_pearson_mean", "delta_pearson_vs_distmatch",
            "w_pair_agree", "random_pair_agree_mean", "delta_pair_agree",
            "distmatch_pair_agree_mean", "delta_pair_vs_distmatch",
            "w_majority", "random_majority_mean", "delta_majority",
            "distmatch_majority_mean", "delta_majority_vs_distmatch",
            "material_pearson", "material_pair", "material_majority"]
    print(df[cols].to_string(index=False))
    print("WROTE", out)


if __name__ == "__main__":
    main()
