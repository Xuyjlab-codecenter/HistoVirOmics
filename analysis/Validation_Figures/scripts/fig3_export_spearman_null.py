#!/usr/bin/env python3
"""Export the n=9 Spearman null / critical-value table used by panel I.

Source: R1.3_sensitivity/r_threshold/results/spearman_pvalue_table_n9.csv and
spearman_critical_values_n9.csv.  Supports the annotation that |r|=0.1 is an
effect-size floor (permutation p=0.81), not a significance threshold.
"""
import os
import pandas as pd

ROOT = "/path/to/histoviriomics/analysis"
RES = os.path.join(ROOT, "R1.3_sensitivity", "r_threshold", "results")
OUT = os.path.join(ROOT, "Validation_Figures", "source_data")

p = pd.read_csv(os.path.join(RES, "spearman_pvalue_table_n9.csv"))
c = pd.read_csv(os.path.join(RES, "spearman_critical_values_n9.csv"))

rows = []
for _, r in p.iterrows():
    rows.append({
        "figure": "F3", "panel": "I", "unit_type": "permutation",
        "unit_id": f"n9_r{r.spearman_r:g}", "unit_label": f"r={r.spearman_r:g}",
        "group": "n9_permutation_null", "x": r.spearman_r, "y": pd.NA,
        "metric": "p_exact_permutation_two_sided", "value": r.p_exact_permutation_two_sided,
        "ci_low": pd.NA, "ci_high": pd.NA, "n": int(r.n),
        "status": "exploratory",
        "source_file": os.path.join(RES, "spearman_pvalue_table_n9.csv"),
        "note": "exact two-sided permutation p over all 9! rank permutations",
        "spearman_r": r.spearman_r,
        "p_asymptotic": r.p_asymptotic_two_sided,
        "n_permutations": r.n_permutations,
        "significant_uncorrected_0.05": r["significant_uncorrected_0.05_exact"],
    })
for _, r in c.iterrows():
    rows.append({
        "figure": "F3", "panel": "I", "unit_type": "critical_value",
        "unit_id": f"n9_critical_{r.label}", "unit_label": r.label,
        "group": "n9_critical_value", "x": pd.NA, "y": pd.NA,
        "metric": "r_critical_exact", "value": r.r_critical_exact,
        "ci_low": pd.NA, "ci_high": pd.NA, "n": 9,
        "status": "exploratory",
        "source_file": os.path.join(RES, "spearman_critical_values_n9.csv"),
        "note": "exact critical |r| for the stated alpha at n=9",
        "alpha": r.alpha, "p_at_critical": r.p_at_critical,
        "r_critical_asymptotic": r.r_critical_asymptotic,
    })
out = pd.DataFrame(rows)
path = os.path.join(OUT, "Fig3_I_spearman_null_n9.csv")
out.to_csv(path, index=False, na_rep="NA")
print(f"{path}: {len(out)} rows")
