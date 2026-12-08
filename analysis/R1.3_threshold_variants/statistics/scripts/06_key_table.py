#!/usr/bin/env python
"""Assemble the combined key table for t = 0.1, 0.3, 0.5, 0.7.

Combines the full-cohort medians (n = 1,007 samples) with the matched-Xenium
medians at k = 9 and k = 25 into results/key_table_t.csv (numeric) and
results/key_table_t_formatted.csv (human-readable median [IQR]).
"""
import os

import numpy as np
import pandas as pd

ROOT = "/path/to/histoviriomics/analysis/R1.3_threshold_variants/statistics"
RESULTS = os.path.join(ROOT, "results")

COHORT = [
    ("frac_pos_3c", "cohort_frac_pos_3c"),
    ("frac_neg_3c", "cohort_frac_neg_3c"),
    ("frac_null_3c", "cohort_frac_null_3c"),
    ("frac_pos_5c", "cohort_frac_pos_5c"),
    ("frac_negother_5c", "cohort_frac_negother_5c"),
    ("frac_mrnaP_protN_5c", "cohort_frac_mrnaP_protN_5c"),
    ("frac_mrnaN_protP_5c", "cohort_frac_mrnaN_protP_5c"),
    ("frac_null_5c", "cohort_frac_null_5c"),
    ("majority_change_3c", "cohort_majority_change_3c"),
    ("majority_change_5c", "cohort_majority_change_5c"),
    ("pair_cell_change_3c", "cohort_pair_cell_change_3c"),
    ("mean_pair_agreement_3c", "cohort_mean_pair_agreement_3c"),
    ("n_nonnull_calls_3c", "cohort_n_nonnull_calls_3c"),
    ("frac_nonnull_calls_3c", "cohort_frac_nonnull_calls_3c"),
    ("retention_pos_3c", "cohort_retention_pos_3c"),
    ("retention_neg_3c", "cohort_retention_neg_3c"),
]
XEN = [
    ("accuracy_3c", "xenium_k9_accuracy_3c"),
    ("kappa_3c", "xenium_k9_kappa_3c"),
    ("balanced_accuracy_3c", "xenium_k9_balanced_accuracy_3c"),
    ("auroc", "xenium_k9_auroc"),
    ("accuracy_5c", "xenium_k9_accuracy_5c"),
    ("kappa_5c", "xenium_k9_kappa_5c"),
]
XEN25 = [
    ("accuracy_3c", "xenium_k25_accuracy_3c"),
    ("kappa_3c", "xenium_k25_kappa_3c"),
    ("balanced_accuracy_3c", "xenium_k25_balanced_accuracy_3c"),
    ("auroc", "xenium_k25_auroc"),
]


def main():
    ck = pd.read_csv(os.path.join(RESULTS, "key_table_median_iqr.csv"))
    grid = pd.read_csv(os.path.join(RESULTS, "xenium_performance_grid.csv"))
    cont = pd.read_csv(os.path.join(RESULTS, "xenium_continuous_summary.csv"))

    rows = []
    for _, r in ck.iterrows():
        t = float(r["threshold"])
        d = {"threshold": t, "n_samples_cohort": int(r["n_samples"])}
        for src, dst in COHORT:
            d[f"{dst}_median"] = float(r[f"{src}_median"])
            d[f"{dst}_q25"] = float(r[f"{src}_q25"])
            d[f"{dst}_q75"] = float(r[f"{src}_q75"])
        g9 = grid[(grid.k == 9) & (np.isclose(grid.threshold, t))].iloc[0]
        g25 = grid[(grid.k == 25) & (np.isclose(grid.threshold, t))].iloc[0]
        for src, dst in XEN:
            d[f"{dst}_median"] = float(g9[f"{src}_median"])
            d[f"{dst}_q25"] = float(g9[f"{src}_q25"])
            d[f"{dst}_q75"] = float(g9[f"{src}_q75"])
        d["xenium_k9_majority_label_match_rate"] = float(
            g9["majority_label_match_rate"])
        d["xenium_k9_majority_baseline_accuracy_median"] = float(
            g9["majority_baseline_accuracy_median"])
        d["xenium_k9_accuracy_minus_majority_3c_median"] = float(
            g9["accuracy_minus_majority_3c_median"])
        d["xenium_k9_n_pos_meas_median"] = float(g9["n_pos_meas_median"])
        for src, dst in XEN25:
            d[f"{dst}_median"] = float(g25[f"{src}_median"])
            d[f"{dst}_q25"] = float(g25[f"{src}_q25"])
            d[f"{dst}_q75"] = float(g25[f"{src}_q75"])
        d["xenium_continuous_spearman_k9_median"] = float(
            cont.loc[cont.k == 9, "spearman_median"].iloc[0])
        d["xenium_continuous_spearman_k25_median"] = float(
            cont.loc[cont.k == 25, "spearman_median"].iloc[0])
        rows.append(d)

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RESULTS, "key_table_t.csv"), index=False)

    # human-readable table; units are encoded in the column names
    def fmt_value(dst, med, lo, hi):
        if "n_nonnull" in dst:
            return f"{med:,.0f} [{lo:,.0f}-{hi:,.0f}]"
        if ("kappa" in dst) or ("auroc" in dst):
            return f"{med:.3f} [{lo:.3f}-{hi:.3f}]"
        return f"{100*med:.2f} [{100*lo:.2f}-{100*hi:.2f}]"

    def unit_suffix(dst):
        if "n_nonnull" in dst:
            return "_count"
        if ("kappa" in dst) or ("auroc" in dst):
            return "_raw"
        return "_pct"

    fmt_rows = []
    for _, r in out.iterrows():
        d = {"threshold": r["threshold"]}
        for _, dst in COHORT + XEN + XEN25:
            d[dst + unit_suffix(dst)] = fmt_value(
                dst, r[f"{dst}_median"], r[f"{dst}_q25"], r[f"{dst}_q75"])
        d["xenium_k9_majority_label_match_rate_pct"] = (
            f"{100*r['xenium_k9_majority_label_match_rate']:.1f}")
        d["xenium_k9_majority_baseline_accuracy_pct"] = (
            f"{100*r['xenium_k9_majority_baseline_accuracy_median']:.2f}")
        d["xenium_k9_accuracy_minus_majority_3c_pct"] = (
            f"{100*r['xenium_k9_accuracy_minus_majority_3c_median']:.2f}")
        fmt_rows.append(d)
    pd.DataFrame(fmt_rows).to_csv(
        os.path.join(RESULTS, "key_table_t_formatted.csv"), index=False)
    print("wrote key_table_t.csv", out.shape)


if __name__ == "__main__":
    main()
