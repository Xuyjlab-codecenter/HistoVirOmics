#!/usr/bin/env python
"""Summarise the r-threshold sensitivity metrics and compute p-value equivalents.

Reads results/per_sample_threshold_metrics.csv, results/validation_checks.csv
and results/per_pair_arrays.npz, writes:

  results/summary_by_threshold.csv
  results/summary_by_threshold_size_stratum.csv
  results/per_pair_agreement_summary.csv
  results/per_pair_class_fraction_summary.csv
  results/spearman_pvalue_table_n9.csv
  results/spearman_critical_values_n9.csv
  results/cohort_summary.csv
  results/validation_summary.csv
  results/key_numbers.csv
"""
import os
from itertools import permutations

import numpy as np
import pandas as pd
from scipy import stats

ROOT = "/path/to/histoviriomics/analysis/R1.3_sensitivity/r_threshold"
RESULTS = os.path.join(ROOT, "results")

THRESHOLDS = [0.05, 0.10, 0.15, 0.20, 0.30]
MISSING_PAIR = "PanCK*KRT19"

METRICS = [
    "frac_pos_3c",
    "frac_neg_3c",
    "frac_null_3c",
    "frac_pos_3c_all53",
    "frac_neg_3c_all53",
    "frac_null_3c_all53",
    "frac_pos_5c",
    "frac_negother_5c",
    "frac_mrnaP_protN_5c",
    "frac_mrnaN_protP_5c",
    "frac_null_5c",
    "frac_pos_3c_tol",
    "frac_neg_3c_tol",
    "frac_null_3c_tol",
    "frac_pos_5c_tol",
    "frac_neg_5c_tol",
    "frac_null_5c_tol",
    "majority_change_3c",
    "majority_change_5c",
    "majority_change_5c_vs_stored",
    "majority_change_3c_tol",
    "majority_tie_rate_3c",
    "majority_tie_rate_5c",
    "pair_cell_change_3c",
    "pair_cell_change_3c_tol",
    "mean_pair_agreement_3c",
    "min_pair_agreement_3c",
    "pair_cell_change_5c",
    "pair_cell_change_5c_tol",
    "mean_pair_agreement_5c",
    "min_pair_agreement_5c",
    "retention_pos_3c",
    "retention_neg_3c",
    "retention_null_3c",
    "retention_pos_5c",
    "retention_negother_5c",
    "retention_mrnaP_protN_5c",
    "retention_mrnaN_protP_5c",
    "retention_null_5c",
]

STRATA = [
    (0, 500, "<500"),
    (500, 1000, "500-999"),
    (1000, 2000, "1000-1999"),
    (2000, 5000, "2000-4999"),
    (5000, np.inf, ">=5000"),
]


def add_stratum(n):
    for lo, hi, lab in STRATA:
        if lo <= n < hi:
            return lab
    return STRATA[-1][2]


def summary_block(df, keys):
    rows = []
    for keyvals, g in df.groupby(keys, dropna=False, sort=False):
        if not isinstance(keyvals, tuple):
            keyvals = (keyvals,)
        base = dict(zip(keys, keyvals))
        for metric in METRICS:
            x = g[metric].dropna().astype(float)
            n = len(x)
            if n == 0:
                continue
            q25, med, q75 = np.percentile(x, [25, 50, 75])
            w = g.loc[x.index, "n_spots"].astype(float)
            rows.append(
                {
                    **base,
                    "metric": metric,
                    "n_samples": n,
                    "n_spots_total": int(w.sum()),
                    "median": med,
                    "q25": q25,
                    "q75": q75,
                    "iqr": q75 - q25,
                    "mean": x.mean(),
                    "sd": x.std(ddof=1) if n > 1 else np.nan,
                    "min": x.min(),
                    "max": x.max(),
                    "spot_weighted_mean": float(np.average(x, weights=w)),
                }
            )
    return pd.DataFrame(rows)


def main():
    m = pd.read_csv(os.path.join(RESULTS, "per_sample_threshold_metrics.csv"))
    val = pd.read_csv(os.path.join(RESULTS, "validation_checks.csv"))

    # boundary-convention label (empirical, from validation at t=0.10)
    conv = np.where(val["t01_label_mismatch_cells"] == 0, "float64_exact", "float32_boundary_null")
    val["boundary_convention"] = conv
    val["is_uuid_sample"] = val["sample"].str.match(r"^[0-9a-f]{8}-")
    val.to_csv(os.path.join(RESULTS, "validation_checks.csv"), index=False)

    m["size_stratum"] = m["n_spots"].map(add_stratum)
    m["size_stratum"] = pd.Categorical(
        m["size_stratum"], categories=[s[2] for s in STRATA], ordered=True
    )

    # ---------- cohort summary ----------
    cohort = {
        "n_samples": m["sample"].nunique(),
        "n_spots_total": int(m.groupby("sample")["n_spots"].first().sum()),
        "n_pairs_total": 53,
        "n_pairs_valid": 52,
        "missing_pair": MISSING_PAIR,
        "n_spots_min": int(m.groupby("sample")["n_spots"].first().min()),
        "n_spots_median": float(m.groupby("sample")["n_spots"].first().median()),
        "n_spots_max": int(m.groupby("sample")["n_spots"].first().max()),
        "n_samples_float64_exact_convention": int((val.boundary_convention == "float64_exact").sum()),
        "n_samples_float32_boundary_null_convention": int(
            (val.boundary_convention == "float32_boundary_null").sum()
        ),
        "t01_label_mismatch_cells_total": int(val.t01_label_mismatch_cells.sum()),
        "t01_label_mismatch_cells_max_per_sample": int(val.t01_label_mismatch_cells.max()),
        "t01_label_mismatch_frac_max": float(val.t01_label_mismatch_frac.max()),
        "maj5_baseline_match_frac_median": float(val.maj5_baseline_match_frac.median()),
        "maj5_baseline_match_frac_min": float(val.maj5_baseline_match_frac.min()),
    }
    pd.DataFrame([cohort]).to_csv(os.path.join(RESULTS, "cohort_summary.csv"), index=False)

    # ---------- overall summary by threshold ----------
    summ = summary_block(m, ["threshold"])
    summ.to_csv(os.path.join(RESULTS, "summary_by_threshold.csv"), index=False)

    # ---------- size-stratified summary ----------
    summ_s = summary_block(m, ["threshold", "size_stratum"])
    summ_s.to_csv(os.path.join(RESULTS, "summary_by_threshold_size_stratum.csv"), index=False)

    # ---------- per-pair summaries ----------
    z = np.load(os.path.join(RESULTS, "per_pair_arrays.npz"), allow_pickle=True)
    pairs = z["pairs"].astype(str)
    thresholds = z["thresholds"].astype(float)
    ag3 = z["agreement_3c"]  # (n_samples, n_thr, n_pairs)
    ag5 = z["agreement_5c"]
    fr3 = z["frac_3c"]  # (n_samples, n_thr, n_pairs, 3)
    fr5 = z["frac_5c"]

    is_valid = pairs != MISSING_PAIR

    rows = []
    rows_fr = []
    for ti, t in enumerate(thresholds):
        for j, pair in enumerate(pairs):
            a3 = ag3[:, ti, j].astype(float)
            a5 = ag5[:, ti, j].astype(float)
            a3 = a3[~np.isnan(a3)]
            a5 = a5[~np.isnan(a5)]
            rec = {
                "threshold": t,
                "pair_index": j,
                "pair": pair,
                "is_valid_pair": bool(is_valid[j]),
                "n_samples_3c": len(a3),
                "agreement_3c_median": np.median(a3),
                "agreement_3c_q25": np.percentile(a3, 25),
                "agreement_3c_q75": np.percentile(a3, 75),
                "agreement_3c_iqr": np.percentile(a3, 75) - np.percentile(a3, 25),
                "agreement_3c_mean": a3.mean(),
                "agreement_3c_sd": a3.std(ddof=1),
                "agreement_3c_min": a3.min(),
                "agreement_3c_max": a3.max(),
                "n_samples_5c": len(a5),
                "agreement_5c_median": np.median(a5) if len(a5) else np.nan,
                "agreement_5c_q25": np.percentile(a5, 25) if len(a5) else np.nan,
                "agreement_5c_q75": np.percentile(a5, 75) if len(a5) else np.nan,
                "agreement_5c_iqr": (
                    np.percentile(a5, 75) - np.percentile(a5, 25) if len(a5) else np.nan
                ),
                "agreement_5c_mean": a5.mean() if len(a5) else np.nan,
                "agreement_5c_sd": a5.std(ddof=1) if len(a5) > 1 else np.nan,
                "agreement_5c_min": a5.min() if len(a5) else np.nan,
                "agreement_5c_max": a5.max() if len(a5) else np.nan,
            }
            rows.append(rec)

            fr = {
                "threshold": t,
                "pair_index": j,
                "pair": pair,
                "is_valid_pair": bool(is_valid[j]),
            }
            for k, name in enumerate(["Positive", "Negative", "Null"]):
                vals = fr3[:, ti, j, k].astype(float)
                vals = vals[~np.isnan(vals)]
                fr[f"frac_{name}_3c_median"] = np.median(vals)
                fr[f"frac_{name}_3c_q25"] = np.percentile(vals, 25)
                fr[f"frac_{name}_3c_q75"] = np.percentile(vals, 75)
            for k, name in enumerate(
                ["Positive", "Negative(other)", "mRNA+ protein-", "mRNA- protein+", "Null"]
            ):
                vals = fr5[:, ti, j, k].astype(float)
                vals = vals[~np.isnan(vals)]
                if len(vals):
                    fr[f"frac_{name}_5c_median"] = np.median(vals)
                    fr[f"frac_{name}_5c_q25"] = np.percentile(vals, 25)
                    fr[f"frac_{name}_5c_q75"] = np.percentile(vals, 75)
                else:
                    fr[f"frac_{name}_5c_median"] = np.nan
                    fr[f"frac_{name}_5c_q25"] = np.nan
                    fr[f"frac_{name}_5c_q75"] = np.nan
            rows_fr.append(fr)

    pd.DataFrame(rows).to_csv(
        os.path.join(RESULTS, "per_pair_agreement_summary.csv"), index=False
    )
    pd.DataFrame(rows_fr).to_csv(
        os.path.join(RESULTS, "per_pair_class_fraction_summary.csv"), index=False
    )

    # ---------- Spearman p-value equivalents at n=9 ----------
    n = 9
    rs = np.round(np.arange(0.1, 0.71, 0.1), 10)

    # exact permutation distribution of rho (no ties): rho = 1 - S/120
    perms = np.array(list(permutations(range(1, n + 1))), dtype=np.int16)
    base = np.arange(1, n + 1, dtype=np.int16)
    S = ((perms - base) ** 2).sum(axis=1)
    rho_perm = 1.0 - 6.0 * S / (n * (n * n - 1))
    abs_rho = np.abs(rho_perm)
    n_perm = len(rho_perm)

    rows_p = []
    for r in rs:
        tstat = r * np.sqrt((n - 2) / (1 - r * r))
        p_asym = 2 * stats.t.sf(abs(tstat), df=n - 2)
        p_exact = float((abs_rho >= r - 1e-12).mean())
        rows_p.append(
            {
                "n": n,
                "spearman_r": round(float(r), 2),
                "sum_d_squared_grid": int(round(120 * (1 - r))),
                "t_statistic": tstat,
                "df": n - 2,
                "p_asymptotic_two_sided": p_asym,
                "p_exact_permutation_two_sided": p_exact,
                "n_permutations": n_perm,
                "bonferroni_alpha_53_pairs": 0.05 / 53,
                "significant_uncorrected_0.05_asymptotic": p_asym < 0.05,
                "significant_uncorrected_0.05_exact": p_exact < 0.05,
                "significant_bonferroni_53_exact": p_exact < 0.05 / 53,
            }
        )
    ptab = pd.DataFrame(rows_p)
    ptab.to_csv(os.path.join(RESULTS, "spearman_pvalue_table_n9.csv"), index=False)

    # critical |rho| values
    grid = np.unique(np.round(np.abs(rho_perm), 10))
    grid.sort()

    def exact_p_for(r):
        return float((abs_rho >= r - 1e-12).mean())

    crit = []
    for alpha, label in [(0.05, "uncorrected_0.05"), (0.05 / 53, "bonferroni_53")]:
        # smallest positive grid value with exact p <= alpha
        cand = [g for g in grid if g > 0 and exact_p_for(g) <= alpha]
        crit.append({"alpha": alpha, "label": label, "r_critical_exact": min(cand) if cand else np.nan,
                     "p_at_critical": exact_p_for(min(cand)) if cand else np.nan})
        # asymptotic critical r
        tc = stats.t.ppf(1 - alpha / 2, df=n - 2)
        crit[-1]["r_critical_asymptotic"] = tc / np.sqrt(tc * tc + n - 2)
    pd.DataFrame(crit).to_csv(
        os.path.join(RESULTS, "spearman_critical_values_n9.csv"), index=False
    )

    # ---------- validation summary ----------
    vsum = (
        val.groupby("boundary_convention")
        .agg(
            n_samples=("sample", "size"),
            n_spots=("n_spots", "sum"),
            t01_mismatch_cells=("t01_label_mismatch_cells", "sum"),
            t01_mismatch_frac_median=("t01_label_mismatch_frac", "median"),
            t01_mismatch_frac_max=("t01_label_mismatch_frac", "max"),
            maj5_baseline_match_frac_median=("maj5_baseline_match_frac", "median"),
            maj5_baseline_match_frac_min=("maj5_baseline_match_frac", "min"),
        )
        .reset_index()
    )
    vsum.to_csv(os.path.join(RESULTS, "validation_summary.csv"), index=False)

    # ---------- key numbers for the report ----------
    def med(metric, t):
        s = summ[(summ.metric == metric) & (np.isclose(summ.threshold, t))]
        if not len(s):
            return np.nan, np.nan, np.nan
        r = s.iloc[0]
        return float(r["median"]), float(r["q25"]), float(r["q75"])

    keys = []
    for t in THRESHOLDS:
        row = {"threshold": t}
        for metric in [
            "frac_pos_3c", "frac_neg_3c", "frac_null_3c",
            "frac_pos_5c", "frac_null_5c",
            "majority_change_3c", "majority_change_5c",
            "pair_cell_change_3c", "pair_cell_change_5c",
            "mean_pair_agreement_3c", "mean_pair_agreement_5c",
            "retention_pos_3c", "retention_neg_3c", "retention_null_3c",
        ]:
            medv, q25, q75 = med(metric, t)
            row[metric + "_median"] = medv
            row[metric + "_q25"] = q25
            row[metric + "_q75"] = q75
        keys.append(row)
    pd.DataFrame(keys).to_csv(os.path.join(RESULTS, "key_numbers.csv"), index=False)

    print("summary_by_threshold.csv:", summ.shape)
    print("summary_by_threshold_size_stratum.csv:", summ_s.shape)
    print("per_pair_agreement_summary.csv:", len(rows))
    print("per_pair_class_fraction_summary.csv:", len(rows_fr))
    print("\np-value table:\n", ptab.to_string(index=False))
    print("\ncritical values:\n", pd.DataFrame(crit).to_string(index=False))
    print("\nvalidation summary:\n", vsum.to_string(index=False))


if __name__ == "__main__":
    main()
