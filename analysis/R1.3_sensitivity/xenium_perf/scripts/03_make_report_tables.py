#!/usr/bin/env python3
"""Build compact markdown tables for REPORT.md from the analysis CSVs."""
import json
import os

import numpy as np
import pandas as pd

OUT = "/path/to/histoviriomics/analysis/R1.3_sensitivity/xenium_perf"
RES = os.path.join(OUT, "results")


def md(df, floatfmt=None):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                if np.isnan(v):
                    vals.append("—")
                elif floatfmt and c in floatfmt:
                    vals.append(floatfmt[c].format(v))
                else:
                    vals.append(f"{v:.4g}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main():
    cont = pd.read_csv(os.path.join(RES, "continuous_concordance_summary.csv"))
    geo = pd.read_csv(os.path.join(RES, "neighbourhood_geometry.csv"))
    agg = pd.read_csv(os.path.join(RES, "performance_grid.csv"))
    met = pd.read_csv(os.path.join(RES, "per_pair_k_t_metrics.csv"))
    contp = pd.read_csv(os.path.join(RES, "continuous_concordance_by_k.csv"))
    perpair = pd.read_csv(os.path.join(RES, "per_pair_best_settings.csv"))
    agree = pd.read_csv(os.path.join(RES, "five_class_agreement_by_k_t.csv"))
    tests = pd.read_csv(os.path.join(RES, "statistical_tests.csv"))
    best = json.load(open(os.path.join(RES, "best_settings.json")))

    out = []
    out.append("## Table 1. Continuous concordance by neighbourhood size\n")
    t1 = cont.merge(geo[["k", "kth_neighbour_distance_um_median"]], on="k")
    t1 = t1[["k", "kth_neighbour_distance_um_median", "n_pairs",
             "spearman_median", "spearman_ci_low", "spearman_ci_high",
             "spearman_mean", "spearman_q25", "spearman_q75",
             "frac_spearman_gt01", "frac_spearman_gt03",
             "spearman_within_bin_median", "wilcoxon_p_vs_k9"]].copy()
    t1.columns = ["k", "k-th NN dist (µm)", "pairs", "median ρ", "95% CI low",
                  "95% CI high", "mean ρ", "Q1", "Q3", "frac ρ>0.1",
                  "frac ρ>0.3", "within-region median ρ", "p vs k=9"]
    out.append(md(t1, {"median ρ": "{:.3f}", "95% CI low": "{:.3f}",
                       "95% CI high": "{:.3f}", "mean ρ": "{:.3f}",
                       "Q1": "{:.3f}", "Q3": "{:.3f}",
                       "frac ρ>0.1": "{:.3f}", "frac ρ>0.3": "{:.3f}",
                       "within-region median ρ": "{:.3f}",
                       "k-th NN dist (µm)": "{:.1f}"}))
    out.append("")

    out.append("## Table 2. Five-class and threshold performance grid\n")
    t2 = agg[["k", "threshold", "n_pairs", "class_accuracy_median",
              "majority_baseline_accuracy_median",
              "accuracy_minus_majority_median", "class_kappa_median",
              "balanced_accuracy_median", "auroc_median",
              "auroc_ci_low", "auroc_ci_high", "auprc_median",
              "n_pairs_auroc_meaningful", "frac_pairs_auroc_gt06",
              "frac_pos_meas_median"]].copy()
    t2.columns = ["k", "t", "pairs", "accuracy", "majority baseline",
                  "Δaccuracy", "κ", "balanced acc.", "AUROC", "AUROC CI low",
                  "AUROC CI high", "AUPRC", "AUROC pairs", "frac AUROC≥0.6",
                  "frac meas-positive"]
    out.append(md(t2, {"t": "{:.2f}", "accuracy": "{:.3f}",
                       "majority baseline": "{:.3f}", "Δaccuracy": "{:+.3f}",
                       "κ": "{:.4f}", "balanced acc.": "{:.4f}",
                       "AUROC": "{:.3f}", "AUROC CI low": "{:.3f}",
                       "AUROC CI high": "{:.3f}", "AUPRC": "{:.3f}",
                       "frac AUROC≥0.6": "{:.2f}",
                       "frac meas-positive": "{:.3f}"}))
    out.append("")

    out.append("## Table 3. Per-pair recovery\n")
    t3 = perpair.copy()
    t3 = t3[["protein", "gene", "spearman_k5", "spearman_k9", "spearman_k15",
             "spearman_k25", "best_k_by_spearman", "kappa_k9_t010",
             "auroc_k9_t010", "best_k_t_by_auroc", "best_auroc"]].copy()
    t3.insert(0, "pair", t3.protein + ":" + t3.gene)
    t3 = t3.drop(columns=["protein", "gene"]).sort_values("spearman_k25",
                                                          ascending=False)
    t3.columns = ["pair", "ρ k=5", "ρ k=9", "ρ k=15", "ρ k=25",
                  "best k (ρ)", "κ k9,t0.1", "AUROC k9,t0.1",
                  "best AUROC setting", "best AUROC"]
    out.append(md(t3, {c: "{:.3f}" for c in
                       ["ρ k=5", "ρ k=9", "ρ k=15", "ρ k=25",
                        "κ k9,t0.1", "AUROC k9,t0.1", "best AUROC"]}))
    out.append("")

    out.append("## Table 4. Five-class agreement at k=9, t=0.10\n")
    t4 = agree[(agree.k == 9) & np.isclose(agree.threshold, 0.10)].copy()
    t4 = t4[["class_label", "measured_fraction", "predicted_fraction",
             "recall", "precision", "f1"]]
    t4.columns = ["class", "measured frac", "predicted frac", "recall",
                  "precision", "F1"]
    out.append(md(t4, {c: "{:.3f}" for c in
                       ["measured frac", "predicted frac", "recall",
                        "precision", "F1"]}))
    out.append("")

    out.append("## Table 5. Key statistical tests\n")
    keep = tests[tests.family.isin([
        "spearman_k", "auroc_t_at_k=9", "auroc_t_at_k=25",
        "kappa_t_at_k=9", "kappa_t_at_k=25"])].copy()
    keep = keep[["family", "test", "stratum", "n_pairs", "p_value",
                 "q_value_bh", "effect_size", "median_diff"]]
    keep.columns = ["family", "test", "stratum", "n", "p", "BH q",
                    "effect", "median diff"]
    out.append(md(keep, {"p": "{:.3g}", "BH q": "{:.3g}",
                         "effect": "{:.3f}", "median diff": "{:+.4f}"}))
    out.append("")

    out.append("## Best-setting summary\n")
    out.append("```json")
    out.append(json.dumps(best, indent=2))
    out.append("```")

    with open(os.path.join(RES, "report_tables.md"), "w") as fh:
        fh.write("\n".join(out) + "\n")
    print("wrote", os.path.join(RES, "report_tables.md"))


if __name__ == "__main__":
    main()
