#!/usr/bin/env python
"""Summarise the full-cohort WA threshold-variant metrics (EXPLORATORY).

Reads results/per_sample_threshold_metrics.csv, validation_checks.csv,
per_pair_arrays.npz, majority_transitions.npz and writes:

  summary_by_threshold.csv                long: every metric x threshold
  key_table_median_iqr.csv                wide numeric median/q25/q75
  key_table_formatted.csv                 wide "median [q25-q75]" strings
  per_pair_summary_by_threshold.csv       per-pair medians across samples
  statistical_tests.csv                   paired Wilcoxon vs t=0.10, BH q
  validation_summary.csv                  store/label QC aggregated
  majority_class_distribution_by_threshold.csv
  majority_class_retention_by_threshold.csv
  majority_transition_{3c,5c}_t*.csv      pooled transition matrices
  wa_vs_nonwa_paired.csv                  secondary pairing with Euclidean
  coverage.csv                            cohort coverage/QC headline
  key_numbers.csv                         flat key/value list
"""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

ROOT = "/path/to/histoviriomics/analysis/R1.3_threshold_variants/statistics_wa"
RESULTS = os.path.join(ROOT, "results")
NONWA = ("/path/to/histoviriomics/analysis/R1.3_threshold_variants/"
         "statistics/results")
THRESHOLDS = [0.10, 0.30, 0.50, 0.70]
BASELINE = 0.10
MISSING_PAIR = "PanCK*KRT19"
CLASSES5 = ["Positive", "Negative (other)", "Null",
            "mRNA+ protein-", "mRNA- protein+"]
CLASSES3 = ["Positive", "Negative", "Null"]
MAP5TO3 = [0, 1, 2, 1, 1]

METRICS = [
    "frac_pos_3c", "frac_neg_3c", "frac_null_3c",
    "frac_pos_3c_all53", "frac_neg_3c_all53", "frac_null_3c_all53",
    "frac_pos_5c", "frac_negother_5c", "frac_mrnaP_protN_5c",
    "frac_mrnaN_protP_5c", "frac_null_5c", "frac_null_5c_all53",
    "n_nonnull_calls_3c", "frac_nonnull_calls_3c",
    "n_pos_calls_3c", "n_neg_calls_3c",
    "n_nonnull_calls_5c", "frac_nonnull_calls_5c",
    "n_nonnull_calls_5c_all53", "n_nonnull_calls_3c_per_pair_median",
    "maj_frac_pos_5c", "maj_frac_negother_5c", "maj_frac_null_5c",
    "maj_frac_mrnaP_protN_5c", "maj_frac_mrnaN_protP_5c",
    "maj_frac_pos_3c", "maj_frac_neg_3c", "maj_frac_null_3c",
    "majority_change_3c", "majority_change_5c",
    "majority_change_5c_recomputed",
    "majority_tie_rate_3c", "majority_tie_rate_5c", "stored_maj_match_5c",
    "pair_cell_change_3c", "mean_pair_agreement_3c", "min_pair_agreement_3c",
    "pair_cell_change_5c", "mean_pair_agreement_5c", "min_pair_agreement_5c",
    "retention_pos_3c", "retention_neg_3c", "retention_null_3c",
    "retention_pos_5c", "retention_negother_5c", "retention_mrnaP_protN_5c",
    "retention_mrnaN_protP_5c", "retention_null_5c",
    "n_exact_boundary", "n_near_boundary", "n_neg_label_fallback",
    "n_label_mismatch_vs_stored",
]

KEY_METRICS = [
    "frac_pos_3c", "frac_neg_3c", "frac_null_3c",
    "frac_pos_5c", "frac_negother_5c", "frac_mrnaP_protN_5c",
    "frac_mrnaN_protP_5c", "frac_null_5c",
    "maj_frac_pos_5c", "maj_frac_negother_5c", "maj_frac_null_5c",
    "maj_frac_mrnaP_protN_5c", "maj_frac_mrnaN_protP_5c",
    "maj_frac_pos_3c", "maj_frac_neg_3c", "maj_frac_null_3c",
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
    z = np.load(os.path.join(RESULTS, "per_pair_arrays.npz"),
                allow_pickle=True)
    tr = np.load(os.path.join(RESULTS, "majority_transitions.npz"),
                 allow_pickle=True)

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
    if len(tests) == 0:
        tests = pd.DataFrame(columns=[
            "metric", "threshold", "comparison", "n_pairs", "median_diff",
            "q25_diff", "q75_diff", "wilcoxon_stat", "p_value"])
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
    val_metrics = [c for c in v.columns
                   if c.startswith(("n_label_mismatch", "n_neg_label_fallback",
                                    "maj5_match", "maj5_tie_rate",
                                    "maj3_tie_rate", "n_exact_boundary",
                                    "n_near_boundary"))]
    for metric in val_metrics:
        x = pd.to_numeric(v[metric], errors="coerce").dropna()
        vr.append(dict(metric=metric, n_samples=int(len(x)),
                       sum=float(x.sum()), median=float(np.median(x)),
                       mean=float(x.mean()), q25=float(np.quantile(x, .25)),
                       q75=float(np.quantile(x, .75)),
                       min=float(x.min()), max=float(x.max()),
                       n_samples_gt0=int((x > 0).sum())))
    vr.append(dict(metric="samples_with_identical_X_across_thresholds",
                   n_samples=int(len(v)), sum=float(v.x_identical_across_thresholds.sum()),
                   median=float(v.x_identical_across_thresholds.mean()),
                   mean=float(v.x_identical_across_thresholds.mean()),
                   q25=np.nan, q75=np.nan, min=np.nan, max=np.nan,
                   n_samples_gt0=int(v.x_identical_across_thresholds.sum())))
    pd.DataFrame(vr).to_csv(os.path.join(RESULTS, "validation_summary.csv"),
                            index=False)

    # ------------------------------------- majority_class distribution table
    mc_rows = []
    for t, g in m.groupby("threshold", sort=True):
        for scheme, cols, names in (
                ("5c", ["maj_frac_pos_5c", "maj_frac_negother_5c",
                        "maj_frac_null_5c", "maj_frac_mrnaP_protN_5c",
                        "maj_frac_mrnaN_protP_5c"], CLASSES5),
                ("3c_collapsed", ["maj_frac_pos_3c", "maj_frac_neg_3c",
                                  "maj_frac_null_3c"], CLASSES3)):
            pooled_den = float(g.n_spots.sum())
            for col, name in zip(cols, names):
                x = g[col].dropna().astype(float)
                mc_rows.append(dict(
                    threshold=float(t), scheme=scheme, majority_class=name,
                    n_samples=int(g["sample"].nunique()),
                    pooled_fraction=float((x * g.loc[x.index, "n_spots"]).sum()
                                          / pooled_den),
                    sample_median_fraction=float(np.median(x)),
                    sample_q25_fraction=float(np.quantile(x, .25)),
                    sample_q75_fraction=float(np.quantile(x, .75)),
                    sample_min_fraction=float(x.min()),
                    sample_max_fraction=float(x.max()),
                ))
    pd.DataFrame(mc_rows).to_csv(
        os.path.join(RESULTS, "majority_class_distribution_by_threshold.csv"),
        index=False)

    # -------------------------------- majority transition matrices / retention
    trans3 = tr["trans_3c"].sum(axis=0)   # (4,3,3) pooled over samples
    trans5 = tr["trans_5c"].sum(axis=0)
    ret_rows = []
    for ti, t in enumerate(thresholds):
        for scheme, mat, names in (("3c", trans3[ti], CLASSES3),
                                   ("5c", trans5[ti], CLASSES5)):
            tot = mat.sum(axis=1)
            for bi, bname in enumerate(names):
                ret_rows.append(dict(
                    threshold=float(t), scheme=scheme,
                    baseline_majority_class=bname,
                    n_baseline_spots=int(tot[bi]),
                    n_retained=int(mat[bi, bi]),
                    retention_fraction=(float(mat[bi, bi] / tot[bi])
                                        if tot[bi] else np.nan),
                ))
            df = pd.DataFrame(mat, index=[f"from_{x}" for x in names],
                              columns=[f"to_{x}" for x in names])
            df.loc["row_total"] = mat.sum(axis=1)
            df.to_csv(os.path.join(
                RESULTS, f"majority_transition_{scheme}_t{int(t*100):03d}.csv"))
    pd.DataFrame(ret_rows).to_csv(
        os.path.join(RESULTS, "majority_class_retention_by_threshold.csv"),
        index=False)

    # ------------------------------------- secondary WA vs Euclidean pairing
    nw_path = os.path.join(NONWA, "per_sample_threshold_metrics.csv")
    cmp_rows = []
    if os.path.exists(nw_path):
        nw = pd.read_csv(nw_path)
        comp_metrics = [
            "frac_pos_3c", "frac_neg_3c", "frac_null_3c",
            "frac_pos_5c", "frac_negother_5c", "frac_null_5c",
            "frac_nonnull_calls_3c", "n_nonnull_calls_3c",
            "majority_change_3c", "majority_change_5c",
            "pair_cell_change_3c", "pair_cell_change_5c",
            "mean_pair_agreement_3c", "mean_pair_agreement_5c",
        ]
        for metric in comp_metrics:
            for t in THRESHOLDS:
                a = m[(m.threshold == t)][["sample", metric]]
                b = nw[(nw.threshold == t)][["sample", metric]]
                pair = a.merge(b, on="sample", suffixes=("_wa", "_nonwa"))
                pair = pair.dropna()
                diff = pair[f"{metric}_wa"] - pair[f"{metric}_nonwa"]
                if len(pair) < 10:
                    p = np.nan
                elif np.allclose(diff, 0):
                    p = 1.0
                else:
                    try:
                        p = float(stats.wilcoxon(
                            pair[f"{metric}_wa"],
                            pair[f"{metric}_nonwa"],
                            zero_method="wilcox").pvalue)
                    except Exception:
                        p = np.nan
                cmp_rows.append(dict(
                    metric=metric, threshold=float(t), n_pairs=len(pair),
                    wa_median=float(np.median(pair[f"{metric}_wa"])),
                    nonwa_median=float(np.median(pair[f"{metric}_nonwa"])),
                    median_diff=float(np.median(diff)),
                    q25_diff=float(np.quantile(diff, .25)),
                    q75_diff=float(np.quantile(diff, .75)),
                    p_value=p,
                ))
        cmp = pd.DataFrame(cmp_rows)
        cmp["q_bh"] = bh_qvalues(cmp.p_value.to_numpy())
        cmp.to_csv(os.path.join(RESULTS, "wa_vs_nonwa_paired.csv"), index=False)

    # -------------------------------------------------------------- coverage
    nw_manifest = os.path.join(NONWA, "cohort_manifest.csv")
    same_samples = np.nan
    same_spots = np.nan
    if os.path.exists(nw_manifest):
        nw_man = pd.read_csv(nw_manifest)
        nw_man["sample"] = nw_man["sample"].astype(str)
        wa_man = pd.read_csv(os.path.join(RESULTS, "cohort_manifest.csv"))
        wa_man["sample"] = wa_man["sample"].astype(str)
        same_samples = bool(set(nw_man["sample"]) == set(wa_man["sample"]))
        # non-WA manifest has sample only; spot counts are in its metrics table
        nw_spots = pd.read_csv(
            os.path.join(NONWA, "per_sample_threshold_metrics.csv")
        )[["sample", "n_spots"]].drop_duplicates()
        nw_spots["sample"] = nw_spots["sample"].astype(str)
        merged = nw_spots.merge(wa_man[["sample", "n_spots"]], on="sample",
                                suffixes=("_nonwa", "_wa"))
        same_spots = bool((merged.n_spots_nonwa == merged.n_spots_wa).all()) \
            if len(merged) == len(wa_man) else False
    cov_rows = [
        ("cohort", "n_samples_with_all_four_wa_stores", int(v.shape[0])),
        ("cohort", "n_samples_expected", 1007),
        ("cohort", "n_spots_total", int(v.n_spots.sum())),
        ("cohort", "n_pairs_total", int(m.n_pairs_total.iloc[0])),
        ("cohort", "n_pairs_valid", int(m.n_pairs_valid.iloc[0])),
        ("cohort", "missing_pair", MISSING_PAIR),
        ("cohort", "missing_pair_all_zero_samples", int(v.krt19_all_zero.sum())),
        ("cohort", "missing_pair_all_null_samples", int(v.krt19_all_null.sum())),
        ("cohort", "sample_set_matches_nonwa_manifest", same_samples),
        ("cohort", "per_sample_spot_counts_match_nonwa", same_spots),
        ("qc", "samples_identical_X_across_thresholds",
         int(v.x_identical_across_thresholds.sum())),
        ("qc", "max_X_absdiff_across_thresholds",
         float(v.x_max_absdiff.max())),
        ("qc", "total_label_mismatches_vs_stored",
         int(sum(v[c].sum() for c in v.columns
                 if c.startswith("n_label_mismatch_t")))),
        ("qc", "total_neg_label_fallbacks",
         int(sum(v[c].sum() for c in v.columns
                 if c.startswith("n_neg_label_fallback")))),
        ("qc", "min_maj5_match_vs_recomputed",
         float(min(v[c].min() for c in v.columns
                   if c.startswith("maj5_match")))),
        ("status", "exploratory_only", True),
        ("status", "reliability_gate_passed", False),
        ("status", "g1_split_half_noise_corrected_range", "0.63-0.99"),
        ("status", "g1_target", "<0.20"),
    ]
    pd.DataFrame(cov_rows, columns=["section", "metric", "value"]).to_csv(
        os.path.join(RESULTS, "coverage.csv"), index=False)

    status = {
        "dataset": "geneXprotein_wa four-threshold statistics (v2 morphology-W)",
        "status": "EXPLORATORY",
        "not_confirmatory": True,
        "exploratory_label": (
            "EXPLORATORY ONLY - the Plan-A v2 morphology-Wasserstein metric "
            "failed its pre-registered reliability gate G1 (split-half noise "
            "0.63-0.99 vs target <0.20; distance-rank-matched control matches "
            "or beats W). These threshold statistics must not be presented as "
            "confirmatory output."),
        "reliability_gate": {
            "passed": False,
            "g1_split_half_noise_corrected_range": "0.63-0.99",
            "g1_target": "<0.20",
            "reference_decision": (
                "/path/to/histoviriomics/analysis/R1.3_sensitivity/wasserstein/"
                "v2_DECISION.md"),
        },
        "inputs": (
            "/path/to/histoviriomics/slices_wa_staging/<sample>/geneXprotein_wa/"
            "gene_protein_correlations_wa_{0.1,0.3,0.5,0.7}.zarr"),
        "n_samples": int(v.shape[0]),
        "n_spots_total": int(v.n_spots.sum()),
        "thresholds": [0.1, 0.3, 0.5, 0.7],
        "label_rule": (
            "float64; r>t+1e-6 Positive; r<-t-1e-6 t=0.1 directional "
            "subclass; else Null"),
        "xenium_evaluated": False,
        "xenium_skip_reason": (
            "The matched-Xenium performance pipeline does not consume the "
            "Visium geneXprotein stores; it recomputes predicted/measured "
            "local r inside Xenium kNN neighbourhoods from R1.1 Xenium "
            "inputs. There is no geneXprotein_wa map at Xenium spots, so a "
            "WA threshold Xenium grid cannot be produced by reusing these "
            "stores."),
        "outputs_root": ROOT,
    }
    with open(os.path.join(ROOT, "EXPLORATORY_STATUS.json"), "w") as fh:
        json.dump(status, fh, indent=1)

    # -------------------------------------------------------------- key numbers
    kn = []

    def add(key, value):
        kn.append(dict(key=key, value=value))

    add("status", "EXPLORATORY ONLY - v2 morphology-W failed pre-registered G1")
    add("n_samples", int(v.shape[0]))
    add("n_spots_total", int(v.n_spots.sum()))
    add("n_pairs_total", int(m.n_pairs_total.iloc[0]))
    add("n_pairs_valid", int(m.n_pairs_valid.iloc[0]))
    add("missing_pair", MISSING_PAIR)
    add("label_rule",
        "float64; r>t+1e-6 Positive; r<-t-1e-6 t=0.1 directional subclass; "
        "else Null")
    add("labels_taken_from_stores", True)
    add("label_mismatch_total_vs_recomputed",
        int(sum(v[c].sum() for c in v.columns
                if c.startswith("n_label_mismatch_t"))))
    add("samples_identical_X_across_thresholds",
        int(v.x_identical_across_thresholds.sum()))
    for _, r in key.iterrows():
        t = r["threshold"]
        for metric in KEY_METRICS:
            add(f"t{t:g}_{metric}_median", float(r[f"{metric}_median"]))
            add(f"t{t:g}_{metric}_q25", float(r[f"{metric}_q25"]))
            add(f"t{t:g}_{metric}_q75", float(r[f"{metric}_q75"]))
    for _, r in pd.DataFrame(ret_rows).iterrows():
        if r["scheme"] == "5c":
            add(f"t{r['threshold']:g}_maj5_retention_{r['baseline_majority_class']}",
                float(r["retention_fraction"]))
    pd.DataFrame(kn).to_csv(os.path.join(RESULTS, "key_numbers.csv"), index=False)

    print("wrote summary_by_threshold.csv", summ.shape)
    print("wrote key_table_median_iqr.csv", key.shape)
    print("wrote per_pair_summary_by_threshold.csv")
    print("wrote statistical_tests.csv", tests.shape)
    print("wrote validation_summary.csv, coverage.csv, key_numbers.csv")
    print("wrote majority distribution/retention/transition tables")
    if cmp_rows:
        print("wrote wa_vs_nonwa_paired.csv")


if __name__ == "__main__":
    main()
