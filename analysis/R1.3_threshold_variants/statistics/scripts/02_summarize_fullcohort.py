#!/usr/bin/env python
"""Summarise the full-cohort threshold-variant metrics.

Reads results/per_sample_threshold_metrics.csv, validation_checks.csv and
per_pair_arrays.npz; writes:

  summary_by_threshold.csv          long format: every metric x threshold
  key_table_median_iqr.csv          wide, numeric median/q25/q75 per threshold
  key_table_formatted.csv           wide, "median [q25-q75]" strings
  per_pair_summary_by_threshold.csv per-pair medians across samples
  statistical_tests.csv             paired Wilcoxon vs t=0.10, BH q
  validation_summary.csv            label-convention QC aggregated
  key_numbers.csv                   flat key/value list
"""
import os

import numpy as np
import pandas as pd
from scipy import stats

ROOT = "/path/to/histoviriomics/analysis/R1.3_threshold_variants/statistics"
RESULTS = os.path.join(ROOT, "results")
THRESHOLDS = [0.10, 0.30, 0.50, 0.70]
BASELINE = 0.10
MISSING_PAIR = "PanCK*KRT19"

METRICS = [
    "frac_pos_3c", "frac_neg_3c", "frac_null_3c",
    "frac_pos_3c_all53", "frac_neg_3c_all53", "frac_null_3c_all53",
    "frac_pos_5c", "frac_negother_5c", "frac_mrnaP_protN_5c",
    "frac_mrnaN_protP_5c", "frac_null_5c", "frac_null_5c_all53",
    "n_nonnull_calls_3c", "frac_nonnull_calls_3c",
    "n_pos_calls_3c", "n_neg_calls_3c",
    "n_nonnull_calls_5c", "frac_nonnull_calls_5c",
    "n_nonnull_calls_5c_all53", "n_nonnull_calls_3c_per_pair_median",
    "majority_change_3c", "majority_change_5c",
    "majority_change_5c_vs_stored",
    "majority_tie_rate_3c", "majority_tie_rate_5c", "stored_maj_match_5c",
    "pair_cell_change_3c", "mean_pair_agreement_3c", "min_pair_agreement_3c",
    "pair_cell_change_5c", "mean_pair_agreement_5c", "min_pair_agreement_5c",
    "retention_pos_3c", "retention_neg_3c", "retention_null_3c",
    "retention_pos_5c", "retention_negother_5c", "retention_mrnaP_protN_5c",
    "retention_mrnaN_protP_5c", "retention_null_5c",
    "n_exact_boundary", "n_near_boundary", "n_neg_label_fallback",
]

KEY_METRICS = [
    "frac_pos_3c", "frac_neg_3c", "frac_null_3c",
    "frac_pos_5c", "frac_negother_5c", "frac_mrnaP_protN_5c",
    "frac_mrnaN_protP_5c", "frac_null_5c",
    "majority_change_3c", "majority_change_5c",
    "pair_cell_change_3c", "mean_pair_agreement_3c",
    "pair_cell_change_5c", "mean_pair_agreement_5c",
    "n_nonnull_calls_3c", "frac_nonnull_calls_3c",
    "n_nonnull_calls_5c", "frac_nonnull_calls_5c",
    "retention_pos_3c", "retention_neg_3c", "retention_null_3c",
]


def bh_qvalues(pvals):
    p = np.asarray(pvals, dtype=float)
    q = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return q
    pp = p[ok]
    order = np.argsort(pp)
    ranked = pp[order]
    m = len(ranked)
    qs = ranked * m / (np.arange(m) + 1)
    qs = np.minimum.accumulate(qs[::-1])[::-1]
    qs = np.clip(qs, 0, 1)
    out = np.empty(m)
    out[order] = qs
    q[ok] = out
    return q


def main():
    m = pd.read_csv(os.path.join(RESULTS, "per_sample_threshold_metrics.csv"))
    v = pd.read_csv(os.path.join(RESULTS, "validation_checks.csv"))
    z = np.load(os.path.join(RESULTS, "per_pair_arrays.npz"), allow_pickle=True)

    # ------------------------------------------------ long summary by threshold
    rows = []
    for t, g in m.groupby("threshold", sort=True):
        for metric in METRICS:
            x = g[metric].dropna().astype(float)
            if len(x) == 0:
                continue
            q25, med, q75 = np.percentile(x, [25, 50, 75])
            w = g.loc[x.index, "n_spots"].astype(float)
            rows.append(dict(
                threshold=float(t), metric=metric, n_samples=len(x),
                n_spots_total=int(w.sum()), median=med, q25=q25, q75=q75,
                iqr=q75 - q25, mean=float(x.mean()),
                sd=float(x.std(ddof=1)) if len(x) > 1 else np.nan,
                min=float(x.min()), max=float(x.max()),
                spot_weighted_mean=float(np.average(x, weights=w)),
            ))
    summ = pd.DataFrame(rows)
    summ.to_csv(os.path.join(RESULTS, "summary_by_threshold.csv"), index=False)

    # ------------------------------------------------ paired tests vs baseline
    test_rows = []
    for metric in METRICS:
        piv = m.pivot_table(index="sample", columns="threshold", values=metric)
        if BASELINE not in piv.columns:
            continue
        base = piv[BASELINE]
        for t in THRESHOLDS:
            if t == BASELINE or t not in piv.columns:
                continue
            pair = piv[[BASELINE, t]].dropna()
            if len(pair) < 10:
                continue
            diff = pair[t] - pair[BASELINE]
            if np.allclose(diff, 0):
                p = 1.0
                stat = 0.0
            else:
                try:
                    res = stats.wilcoxon(pair[t], pair[BASELINE],
                                         zero_method="wilcox")
                    stat, p = float(res.statistic), float(res.pvalue)
                except Exception:
                    stat, p = np.nan, np.nan
            test_rows.append(dict(
                metric=metric, threshold=float(t),
                comparison=f"t={t:g} vs t={BASELINE:g}", n_pairs=len(pair),
                median_diff=float(np.median(diff)),
                q25_diff=float(np.quantile(diff, 0.25)),
                q75_diff=float(np.quantile(diff, 0.75)),
                wilcoxon_stat=stat, p_value=p,
            ))
    tests = pd.DataFrame(test_rows)
    tests["q_bh"] = bh_qvalues(tests["p_value"].to_numpy())
    tests.to_csv(os.path.join(RESULTS, "statistical_tests.csv"), index=False)

    # ---------------------------------------------------------- key wide table
    key_rows = []
    for t, g in m.groupby("threshold", sort=True):
        row = {"threshold": float(t),
               "n_samples": int(g["sample"].nunique()),
               "n_spots_total": int(g.n_spots.sum())}
        for metric in KEY_METRICS:
            x = g[metric].dropna().astype(float)
            row[f"{metric}_median"] = float(np.median(x)) if len(x) else np.nan
            row[f"{metric}_q25"] = float(np.quantile(x, .25)) if len(x) else np.nan
            row[f"{metric}_q75"] = float(np.quantile(x, .75)) if len(x) else np.nan
        key_rows.append(row)
    key = pd.DataFrame(key_rows)
    key.to_csv(os.path.join(RESULTS, "key_table_median_iqr.csv"), index=False)

    fmt_rows = []
    for _, r in key.iterrows():
        fr = {"threshold": r["threshold"], "n_samples": int(r["n_samples"])}
        for metric in KEY_METRICS:
            med = r[f"{metric}_median"]
            lo = r[f"{metric}_q25"]
            hi = r[f"{metric}_q75"]
            if metric.startswith("n_"):
                fr[metric] = f"{med:,.0f} [{lo:,.0f}-{hi:,.0f}]"
            else:
                fr[metric] = f"{100*med:.2f} [{100*lo:.2f}-{100*hi:.2f}]"
        fmt_rows.append(fr)
    pd.DataFrame(fmt_rows).to_csv(
        os.path.join(RESULTS, "key_table_formatted.csv"), index=False)

    # ------------------------------------------------- per-pair summary table
    samples = z["samples"].astype(str)
    pairs = z["pairs"].astype(str)
    thresholds = z["thresholds"].astype(float)
    ag3, ag5 = z["agreement_3c"], z["agreement_5c"]
    nn3, nn5 = z["nonnull_3c"], z["nonnull_5c"]
    fr3, fr5 = z["frac_3c"], z["frac_5c"]
    pair_rows = []
    for ti, t in enumerate(thresholds):
        for j, pair in enumerate(pairs):
            pair_rows.append(dict(
                threshold=float(t), pair=pair,
                is_valid_pair=bool(pair != MISSING_PAIR),
                agreement_3c_median=float(np.median(ag3[:, ti, j])),
                agreement_3c_q25=float(np.quantile(ag3[:, ti, j], .25)),
                agreement_3c_q75=float(np.quantile(ag3[:, ti, j], .75)),
                agreement_5c_median=float(np.median(ag5[:, ti, j])),
                agreement_5c_q25=float(np.quantile(ag5[:, ti, j], .25)),
                agreement_5c_q75=float(np.quantile(ag5[:, ti, j], .75)),
                nonnull_frac_3c_median=float(np.median(nn3[:, ti, j])),
                nonnull_frac_5c_median=float(np.median(nn5[:, ti, j])),
                frac_pos_3c_median=float(np.median(fr3[:, ti, j, 0])),
                frac_neg_3c_median=float(np.median(fr3[:, ti, j, 1])),
                frac_null_3c_median=float(np.median(fr3[:, ti, j, 2])),
                frac_pos_5c_median=float(np.median(fr5[:, ti, j, 0])),
                frac_negother_5c_median=float(np.median(fr5[:, ti, j, 1])),
                frac_null_5c_median=float(np.median(fr5[:, ti, j, 2])),
                frac_mrnaP_protN_5c_median=float(np.median(fr5[:, ti, j, 3])),
                frac_mrnaN_protP_5c_median=float(np.median(fr5[:, ti, j, 4])),
            ))
    pd.DataFrame(pair_rows).to_csv(
        os.path.join(RESULTS, "per_pair_summary_by_threshold.csv"), index=False)

    # -------------------------------------------------------- validation summary
    vr = []
    for metric in ["exact_mismatch_vs_stored_cells", "exact_mismatch_vs_stored_frac",
                   "tol_mismatch_vs_stored_cells", "tol_mismatch_vs_stored_frac",
                   "exact_mismatch_3c_vs_stored_cells",
                   "tol_mismatch_3c_vs_stored_cells",
                   "n_neg_label_fallback_t01", "maj5_baseline_match_frac",
                   "maj5_baseline_tie_rate", "maj3_baseline_tie_rate",
                   "n_near_boundary_t01", "n_near_boundary_t03",
                   "n_near_boundary_t05", "n_near_boundary_t07"]:
        x = v[metric].dropna().astype(float)
        vr.append(dict(metric=metric, n_samples=len(x),
                       sum=float(x.sum()), median=float(np.median(x)),
                       mean=float(x.mean()), q25=float(np.quantile(x, .25)),
                       q75=float(np.quantile(x, .75)),
                       min=float(x.min()), max=float(x.max()),
                       n_samples_gt0=int((x > 0).sum())))
    pd.DataFrame(vr).to_csv(os.path.join(RESULTS, "validation_summary.csv"),
                            index=False)

    # -------------------------------------------------------------- key numbers
    kn = []

    def add(key, value):
        kn.append(dict(key=key, value=value))

    add("n_samples", int(v.shape[0]))
    add("n_spots_total", int(v.n_spots.sum()))
    add("n_pairs_total", int(m.n_pairs_total.iloc[0]))
    add("n_pairs_valid", int(m.n_pairs_valid.iloc[0]))
    add("missing_pair", MISSING_PAIR)
    add("missing_pair_all_zero_samples", int(v.krt19_all_zero.sum()))
    add("missing_pair_all_null_samples", int(v.krt19_all_null.sum()))
    add("n_samples_exact_boundary_mismatch_vs_stored",
        int((v.exact_mismatch_vs_stored_cells > 0).sum()))
    add("n_samples_tol_boundary_mismatch_vs_stored",
        int((v.tol_mismatch_vs_stored_cells > 0).sum()))
    add("median_tol_mismatch_frac_vs_stored",
        float(v.tol_mismatch_vs_stored_frac.median()))
    add("median_exact_mismatch_frac_vs_stored",
        float(v.exact_mismatch_vs_stored_frac.median()))
    add("label_rule",
        "float64; r>t+1e-6 Positive; r<-t-1e-6 negative subclass from "
        "materialised t=0.1 labels; else Null")
    for _, r in key.iterrows():
        t = r["threshold"]
        for metric in KEY_METRICS:
            add(f"t{t:g}_{metric}_median", float(r[f"{metric}_median"]))
            add(f"t{t:g}_{metric}_q25", float(r[f"{metric}_q25"]))
            add(f"t{t:g}_{metric}_q75", float(r[f"{metric}_q75"]))
    pd.DataFrame(kn).to_csv(os.path.join(RESULTS, "key_numbers.csv"), index=False)

    print("wrote summary_by_threshold.csv", summ.shape)
    print("wrote key_table_median_iqr.csv", key.shape)
    print("wrote per_pair_summary_by_threshold.csv")
    print("wrote statistical_tests.csv", tests.shape)
    print("wrote validation_summary.csv and key_numbers.csv")


if __name__ == "__main__":
    main()
