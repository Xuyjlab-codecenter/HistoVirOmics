#!/usr/bin/env python3
"""Build REPORT.md for the locked A4 protein-panel Cox analysis.

Reads the analysis tables written by panel_cox_analysis.R and emits a
self-contained Markdown report.  No analysis is re-run here.
"""
import json
import math
import os
import pandas as pd

PP = "/path/to/histoviriomics/analysis/R2.5_validation/protein_panel"
RES = os.path.join(PP, "panel_cox_results.csv")
CI = os.path.join(PP, "panel_cindex.csv")
DIAG = os.path.join(PP, "panel_model_diagnostics.csv")
TV = os.path.join(PP, "panel_timevarying.csv")
COV = os.path.join(PP, "panel_cindex_covariate_only.csv")
META = os.path.join(PP, "panel_run_metadata.json")
OUT = os.path.join(PP, "REPORT.md")

PANELS = [
    ("PH1_immune_hot", "PH1 immune-hot", "HR<1"),
    ("PH2_immune_suppressive", "PH2 immune-suppressive", "HR>1"),
    ("PH3_checkpoint", "PH3 checkpoint", "HR>1"),
    ("PH4_stromal", "PH4 stromal", "HR>1"),
    ("PH5_epithelial", "PH5 epithelial", "HR>1"),
    ("PH6_proliferation", "PH6 proliferation", "HR>1"),
]
PANEL_NAME = {k: v for k, v, _ in PANELS}
PANEL_DIR = {k: d for k, _, d in PANELS}
PANEL_ORDER = [k for k, _, _ in PANELS]


def isna(x):
    try:
        return x is None or (isinstance(x, float) and math.isnan(x))
    except Exception:
        return False


def f3(x):
    if isna(x):
        return "NA"
    return f"{x:.3f}"


def f2(x):
    if isna(x):
        return "NA"
    return f"{x:.2f}"


def fp(x):
    if isna(x):
        return "NA"
    if x < 0.001:
        return "<0.001"
    return f"{x:.3f}"


def fq(x):
    if isna(x):
        return "NA"
    return f"{x:.3f}"


def hrs(x):
    return f"{f3(x.hr)} ({f3(x.ci_low)}-{f3(x.ci_high)})"


def hrp(x):
    return f"{f3(x.hr)}; p={fp(x.p)}"


def cidx(x):
    if x is None or isna(x.cindex):
        return "NA"
    bl = getattr(x, "boot_low", None)
    bh = getattr(x, "boot_high", None)
    if bl is not None and bh is not None and not isna(bl) and not isna(bh):
        return f"{f3(x.cindex)} ({f3(bl)}-{f3(bh)})"
    return f"{f3(x.cindex)}"


def get_row(df, **kwargs):
    q = df
    for k, v in kwargs.items():
        if k == "threshold":
            q = q[q[k].apply(lambda z: (not isna(z)) and abs(z - v) < 1e-9)]
        else:
            q = q[q[k] == v]
    if len(q) == 0:
        return None
    return q.iloc[0]


def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def main():
    res = pd.read_csv(RES)
    ci = pd.read_csv(CI)
    diag = pd.read_csv(DIAG)
    tv = pd.read_csv(TV) if os.path.exists(TV) else pd.DataFrame()
    cov = pd.read_csv(COV) if os.path.exists(COV) else pd.DataFrame()
    meta = {}
    if os.path.exists(META):
        with open(META, encoding="utf-8") as f:
            meta = json.load(f)

    prim = res[(res["model"] == "adjusted") &
               (res["analysis_type"].isin(["primary_weighted",
                                           "sensitivity_weighted_0.5"]))].copy()
    prim["panel"] = pd.Categorical(prim["panel"], categories=PANEL_ORDER, ordered=True)
    prim = prim.sort_values(["threshold", "panel"])

    # Primary estimate rows and C-index rows.
    def prim_ci(p, t, model):
        aid = "primary_0.7" if abs(t - 0.7) < 1e-9 else "primary_0.5"
        if model == "score_only":
            aid += "_score_only"
        q = ci[(ci["analysis_id"] == aid) & (ci["panel"] == p)]
        return q.iloc[0] if len(q) else None

    def cov_c(p, t):
        if len(cov) == 0:
            return None
        q = cov[(cov["panel"] == p) &
                (cov["threshold"].apply(lambda z: (not isna(z)) and abs(z - t) < 1e-9))]
        return q.iloc[0] if len(q) else None

    lines = []
    A = lines.append

    A("# R2.5 SAP Amendment A4 - compartment-specific ROSIE protein panel Cox analysis")
    A("")
    A("**Date:** 2026-11-20  ")
    A("**Status:** Secondary analysis under the locked SAP A4. Not confirmatory; "
      "cannot rescue, replace, or re-label the negative primary S0/S1/S2 result.  ")
    A("**Cohort:** 200-case TCGA-BRCA case-cohort (145 events, 55 censored; "
      "Prentice weights 1 and 892/55 = 16.218...).  ")
    A("**Panels:** PH1-PH6, thresholds 0.7 (primary) and 0.5 (sensitivity).  ")
    A("**Outputs:** `panel_cox_results.csv`, `panel_cindex.csv`, "
      "`panel_cindex_covariate_only.csv`, `panel_model_diagnostics.csv`, `panel_timevarying.csv`, "
      "`panel_forest.pdf`, `panel_forest.png`, `panel_run_metadata.json`.")
    A("")

    A("## 1. Summary")
    A("")
    A("- Twelve primary adjusted Prentice-weighted Cox models were fitted (six panels x two thresholds). "
      "All six panels and both thresholds are reported, regardless of significance.")
    A("- **No panel was direction-consistent and BH-significant at either threshold.** "
      "The smallest primary BH q was 0.118 (PH5 epithelial at 0.5); all other primary q values were 0.151-0.999.")
    A("- **PH5 epithelial** was the only panel with a direction-consistent, nominally significant "
      "association at both thresholds: HR per 1 SD 1.120 (95% CI 1.001-1.254), p=0.048, BH q=0.290 at 0.7; "
      "HR 1.276 (1.040-1.565), p=0.020, BH q=0.118 at 0.5. The unweighted Cox sensitivity was null "
      "(HR 1.031, p=0.562 at 0.7; HR 1.127, p=0.120 at 0.5), and the 0.7 complete-case estimate was p=0.056. "
      "This is a fragile, hypothesis-generating nominal association, not a validated panel result.")
    A("- The immune-region panels **PH1 immune-hot, PH2 immune-suppressive, and PH3 checkpoint** were null at 0.7 "
      "(HR 0.724, 1.000, and 0.990; all 95% CIs included 1). At 0.5, PH2 and PH3 were direction-consistent "
      "but not nominally significant (HR 1.259, p=0.058; HR 1.265, p=0.075).")
    A("- **PH4 stromal** was null at both thresholds (HR 1.197, p=0.304 at 0.7; HR 0.853, p=0.417 at 0.5). "
      "**PH6 proliferation** was null at both thresholds (HR 1.111, p=0.152; HR 0.831, p=0.228).")
    A("- **No direction-inconsistent result** was observed: no panel had an opposite-direction 95% CI excluding 1 "
      "at either threshold. Results with HR on the opposite side of 1 but CIs including 1 are reported as "
      "\"no evidence of association\", not as direction-inconsistent.")
    A("- The **partial RPPA positive control** was direction-consistent (higher immune-hot score -> better OS): "
      "adjusted HR per 1 SD 0.755 (0.611-0.934), p=0.0096, C=0.788 in 843 RPPA-evaluable eligible cases. "
      "It is a partial control only: it uses three measured channels (CD45, Granzyme-B, PDL1), covers 81% of the "
      "eligible cohort, and has quasi-separated sex (9 males, all censored).")
    A("")

    A("## 2. Data and score build (outcome-blinded)")
    A("")
    A("The score build was completed before any OS column was read. This analysis read the locked score files "
      "and `stats/input_200.csv` only; no ROSIE or Loki output was modified. The locked SAP and registry "
      "SHA256 values recorded in `panel_run_metadata.json` match `analysis_provenance_panel.json`.")
    A("")
    A("- 200/200 cases and slides; selected components 1/2/3/4 = 172/21/5/2.")
    A("- 22/22 panel channels present under exact ROSIE names; no missing channels; no channel dropped for "
      "zero variance or non-finite values.")
    A("- ROSIE patches: 42,834,309 (median 203,202/slide); Loki spots: 62,059,179 (median 280,532/slide). "
      "Nearest-Loki distance: pooled median 11.75 um (p95 16.75); per-slide median 11.42 um. "
      "12,399 exact ties were resolved by lexicographically smallest spot ID; no distance cutoff was applied.")
    A("- Per patient and panel/threshold, the channel value is the median ROSIE patch value over the selected "
      "patches (nearest same-component Loki spot above the compartment threshold). Channels are z-scored across "
      "the evaluable patients; the panel score is the unweighted mean of channel z-scores. The primary HR uses "
      "the Prentice-weighted SD, `SD_w`; `score_z = Z / SD_w`.")
    A("")
    A("### Evaluable cases and events")
    A("")
    rows = []
    for t in (0.7, 0.5):
        for p in PANEL_ORDER:
            r = get_row(prim, panel=p, threshold=t)
            if r is None:
                continue
            rows.append([PANEL_NAME[p], f"{t:.1f}", int(r.n), int(r.events),
                         int(r.censored), f3(r.sd_used)])
    A(table(["Panel", "Threshold", "n evaluable", "Events", "Censored", "SD_w"], rows))
    A("")
    A("All non-estimable cases were non-estimable because they had fewer than 30 selected patches "
      "(in fact zero selected patches): 47 cases for the immunity-selected panels (PH1-PH3), 8 for PH4, "
      "and 2 for PH5-PH6 at 0.7. The 47 excluded immunity cases include 34 of the 145 events, so the 0.7 "
      "immunity analyses use 111/145 events. No case was excluded for missing/non-finite channels or "
      "zero-variance channels.")
    A("")

    A("## 3. Methods")
    A("")
    A("**Primary model (per panel and threshold).** "
      "`Surv(os_time_days, os_event) ~ score_z + age + sex + stage + chemotherapy`, "
      "Prentice-weighted Cox with Efron ties. Weights are 1 for events and the exact fraction 892/55 for censored "
      "subcohort cases. `score_z = Z / SD_w`, where `SD_w = sqrt(sum_i w_i (Z_i - Zbar_w)^2 / sum_i w_i)` is the "
      "Prentice-weighted sample SD in the evaluable cases. HR is per 1 Prentice-weighted SD. "
      "Covariates are coded as in A1: age continuous centred at the cohort median; sex Female (reference) / Male; "
      "stage I (reference) / II / III / IV / Missing; chemotherapy No (reference) / Yes / Missing. "
      "The primary SE is the subject-level robust sandwich SE with `cluster = case_submitter_id`, the same "
      "implementation used in the primary S0/S1/S2 case-cohort analysis. This is a subject-level sandwich "
      "approximation, not a full finite-subcohort Barlow/Self estimator.")
    A("")
    A("**Unweighted sensitivity.** The same `score_z` and covariates, unweighted Cox, model-based SE. "
      "The 200-case cohort is event-enriched (145/200 events, 72.5%) relative to the eligible cohort "
      "(145/1,037, 14.0%), so the unweighted estimate is a design-effect sensitivity, not a valid cohort HR.")
    A("")
    A("**Weighted C-index.** Weighted Harrell C using the Prentice weights, for the adjusted model and the "
      "score-only model. Patient-level bootstrap 95% CIs use 1,000 resamples, stratified by event status, "
      "seed 20261120. The C-index is secondary and was not used to select a panel.")
    A("")
    A("**Multiplicity.** Two pre-specified BH families, one per threshold: the six adjusted Prentice-weighted "
      "p-values at 0.7 and the six at 0.5. BH q <= 0.05 is the significance criterion. The unweighted and other "
      "sensitivity analyses are not part of either primary family; any q values shown for them are descriptive "
      "and non-confirmatory.")
    A("")
    A("**Direction.** PH1 expected HR < 1 (higher immune-hot score -> better OS); PH2-PH6 expected HR > 1 "
      "(higher score -> worse OS). PH3 checkpoint direction is pre-specified but biologically uncertain. "
      "An opposite-direction result with a 95% CI excluding 1 is labelled direction-inconsistent, not success. "
      "If the CI includes 1, the result is reported as no evidence of association.")
    A("")
    A("**Additional pre-specified SAP A4 sensitivities.** S-A4.3 unweighted-SD scaling; S-A4.4 Prentice-weighted "
      "per-channel z-score construction; S-A4.5 evaluable-subcohort weights (censored weight 892/n_censored_evaluable); "
      "S-A4.6 complete-case covariates (stage Missing excluded). S-A4.7 time-varying score was run where the "
      "score Schoenfeld test had p < 0.10. All are descriptive and cannot replace the primary analysis.")
    A("")

    for t, label in ((0.7, "Primary threshold 0.7"), (0.5, "Sensitivity threshold 0.5")):
        sec = 4 if t == 0.7 else 5
        A(f"## {sec}. {'Primary' if t == 0.7 else 'Sensitivity'} results ({t:.1f})")
        A("")
        rows = []
        for p in PANEL_ORDER:
            r = get_row(prim, panel=p, threshold=t)
            ca = prim_ci(p, t, "adjusted")
            cs = prim_ci(p, t, "score_only")
            rows.append([
                PANEL_NAME[p], f"{int(r.n)} ({int(r.events)})",
                hrs(r), fp(r.p), fq(r.q_bh), r.direction_status,
                cidx(ca), cidx(cs),
            ])
        A(table(["Panel", "n (events)", "HR per 1 SD (95% CI)", "p", "BH q",
                 "Direction status", "C adjusted (95% CI)", "C score-only (95% CI)"], rows))
        A("")
        if t == 0.7:
            A("At 0.7 the immunity-selected panels (PH1-PH3) have n=153 because 47 cases had zero selected "
              "patches at immunity > 0.7; PH4 has n=192; PH5-PH6 have n=198. The primary family BH q values are "
              "0.290-0.999; none meets q <= 0.05. PH5 epithelial is the only nominally significant panel, and its "
              "95% CI lower bound is 1.001.")
        else:
            A("At 0.5 all six panels are evaluable in 200/200 cases. PH2, PH3, and PH5 have direction-consistent "
              "point estimates with 95% CIs that include or just exclude 1; only PH5 reaches nominal significance "
              "(p=0.020). The primary family BH q values are 0.118-0.840; none meets q <= 0.05.")
        A("")

    A("## 6. Direction check")
    A("")
    di_rows = []
    for t in (0.7, 0.5):
        for p in PANEL_ORDER:
            r = get_row(prim, panel=p, threshold=t)
            di_rows.append([PANEL_NAME[p], f"{t:.1f}", PANEL_DIR[p], hrs(r), fp(r.p),
                            "yes" if bool(r.direction_consistent) else "no",
                            "yes" if bool(r.direction_inconsistent) else "no",
                            r.direction_status])
    A(table(["Panel", "Threshold", "Expected", "HR (95% CI)", "p", "Point estimate in expected direction",
             "Direction-inconsistent (opposite CI excludes 1)", "Status"], di_rows))
    A("")
    A("- PH1 immune-hot: expected HR<1. Observed HR 0.724 at 0.7 (95% CI 0.348-1.504) and 0.967 at 0.5 "
      "(0.695-1.344). Both CIs include 1: no evidence of the expected protective association.")
    A("- PH2-PH6: expected HR>1. PH5 epithelial is the only nominally significant direction-consistent result. "
      "PH4 at 0.5 (HR 0.853) and PH6 at 0.5 (HR 0.831) have point estimates below 1, but their CIs include 1, "
      "so they are reported as no evidence, not direction-inconsistent.")
    A("- No panel at either threshold had an opposite-direction 95% CI excluding 1.")
    A("")

    A("## 7. Unweighted Cox sensitivity")
    A("")
    unw = res[(res["analysis_type"] == "unweighted_cox") & (res["model"] == "adjusted")].copy()
    unw["panel"] = pd.Categorical(unw["panel"], categories=PANEL_ORDER, ordered=True)
    unw["thr_order"] = unw["threshold"].apply(lambda z: 0 if abs(z - 0.7) < 1e-9 else 1)
    unw = unw.sort_values(["thr_order", "panel"])
    rows = []
    for _, r in unw.iterrows():
        rows.append([PANEL_NAME[r.panel], f"{r.threshold:.1f}", int(r.n), int(r.events),
                     hrs(r), fp(r.p), r.direction_status])
    A(table(["Panel", "Threshold", "n", "Events", "HR per 1 SD (95% CI)", "p", "Direction status"], rows))
    A("")
    A("The unweighted estimates are attenuated relative to the Prentice-weighted primary estimates, "
      "especially for PH1 and PH5. For PH5 epithelial, the unweighted HR was 1.031 (p=0.562) at 0.7 and "
      "1.127 (p=0.120) at 0.5. The weighted nominal signal therefore depends on restoring the cohort "
      "censoring balance; it is not reproduced by the unweighted analysis of the event-enriched 200 cases.")
    A("")
    # Unadjusted Prentice-weighted (score only) secondary estimates, shown for transparency.
    uw = res[(res["analysis_type"] == "unadjusted_weighted")].copy()
    uw["panel"] = pd.Categorical(uw["panel"], categories=PANEL_ORDER, ordered=True)
    uw["thr_order"] = uw["threshold"].apply(lambda z: 0 if abs(z - 0.7) < 1e-9 else 1)
    uw = uw.sort_values(["thr_order", "panel"])
    rows = []
    for _, r in uw.iterrows():
        rows.append([PANEL_NAME[r.panel], f"{r.threshold:.1f}", hrs(r), fp(r.p)])
    A("**Unadjusted Prentice-weighted models (score only, secondary; not used for inference).** "
      "These omit age, sex, stage, and chemotherapy and are reported only because the SAP lists the "
      "unadjusted weighted model as a secondary estimate.")
    A("")
    A(table(["Panel", "Threshold", "HR per 1 SD (95% CI)", "p"], rows))
    A("")
    A("The most notable unadjusted weighted estimates were PH5 at 0.5 (HR 1.442, 95% CI 1.171-1.777, "
      "p<0.001), PH5 at 0.7 (HR 1.158, 1.021-1.314, p=0.022), and PH6 at 0.7 (HR 1.167, 1.017-1.339, "
      "p=0.028). These unadjusted estimates are not the primary result; the adjusted models above are.")
    A("")

    A("## 8. Additional pre-specified SAP A4 sensitivities")
    A("")
    for t in (0.7, 0.5):
        A(f"### Threshold {t:.1f}")
        A("")
        rows = []
        for p in PANEL_ORDER:
            cells = [PANEL_NAME[p]]
            for at in ("sd_scaling_unweighted", "weighted_z_score",
                       "evaluable_subcohort_weights", "complete_case"):
                r = get_row(res, analysis_type=at, panel=p, threshold=t)
                if r is None:
                    cells.append("NA")
                else:
                    cells.append(f"{hrp(r)}")
            rows.append(cells)
        A(table(["Panel", "S-A4.3 unweighted SD", "S-A4.4 weighted z",
                 "S-A4.5 evaluable-subcohort weights", "S-A4.6 complete-case"], rows))
        A("")
    A("These analyses are descriptive and non-confirmatory. The PH5 epithelial point estimate is stable in "
      "S-A4.3, S-A4.4, S-A4.5, and S-A4.6 at 0.5 (HR 1.239-1.292), but at 0.7 the complete-case estimate is "
      "p=0.056 and the unweighted estimate is null. At 0.5, S-A4.4 also gives nominal direction-consistent "
      "estimates for PH2 (HR 1.227, p=0.028) and PH3 (HR 1.260, p=0.047); their descriptive BH q values are "
      "0.084 and 0.094, respectively. None of the sensitivity families was used to select a panel.")
    A("")

    A("## 9. Weighted C-index")
    A("")
    rows = []
    deltas = []
    cov_vals = []
    for t in (0.7, 0.5):
        for p in PANEL_ORDER:
            ca = prim_ci(p, t, "adjusted")
            cs = prim_ci(p, t, "score_only")
            cc = cov_c(p, t)
            cov_str = cidx(cc) if cc is not None else "NA"
            if cc is not None and ca is not None and not isna(cc.cindex):
                delta = ca.cindex - cc.cindex
                delta_str = f"{delta:+.3f}"
                deltas.append(delta)
                cov_vals.append(cc.cindex)
            else:
                delta_str = "NA"
            rows.append([PANEL_NAME[p], f"{t:.1f}",
                         cidx(ca), cidx(cs), cov_str, delta_str,
                         f"{int(ca.boot_n)}" if ca is not None else "0"])
    A(table(["Panel", "Threshold", "C adjusted (95% CI)", "C score-only (95% CI)",
             "C covariates only", "Delta C (adjusted - covariates)",
             "Bootstrap n (adjusted)"], rows))
    A("")
    if deltas:
        A(f"The adjusted C-index is 0.737-0.768 across panels and thresholds, while the score-only C-index is "
          f"0.429-0.613. The covariate-only C-index is {min(cov_vals):.3f}-{max(cov_vals):.3f}; adding the "
          f"panel score changed C by {min(deltas):+.3f} to {max(deltas):+.3f}. The adjusted C-index is "
          f"therefore predominantly covariate discrimination (age, stage, chemotherapy), not panel "
          f"discrimination. The panel scores alone discriminate poorly. The C-index is secondary and cannot "
          f"replace the HR or be used to select a favourable panel.")
    else:
        A("The adjusted C-index is 0.737-0.768 across panels and thresholds, while the score-only C-index is "
          "0.429-0.613. The adjusted C-index is predominantly covariate discrimination (age, stage, "
          "chemotherapy), not panel discrimination. The panel scores alone discriminate poorly. The C-index is "
          "secondary and cannot replace the HR or be used to select a favourable panel.")
    A("")

    A("## 10. Partial RPPA positive control")
    A("")
    rppa = res[res["analysis_type"] == "rppa_positive_control"].copy()
    rows = []
    for _, r in rppa.iterrows():
        q = ci[ci["analysis_id"] == r.analysis_id]
        c = q.iloc[0] if len(q) else None
        rows.append([r.analysis_label.replace("RPPA partial positive control: ", "")
                     .replace("RPPA sensitivity: ", "Sensitivity: ")
                     .replace("RPPA 3-channel complete: ", "3-channel complete: ")
                     .replace("RPPA in the 200-case cohort: ", "200-case subset: "),
                     f"{int(r.n)} ({int(r.events)})", hrs(r), fp(r.p), cidx(c)])
    A(table(["Model", "n (events)", "HR per 1 SD (95% CI)", "p", "C (95% CI)"], rows))
    A("")
    A("- The score is the mean z of the three available core immune-hot channels (CD45, Granzyme-B, PDL1) "
      "across the 843 RPPA-evaluable eligible cases. PDL1 is available in all 843; CD45 and Granzyme-B in 825. "
      "The 18 legacy-set cases have a PDL1-only score; the 3-channel complete analysis (n=825) is the cleaner "
      "sensitivity.")
    A("- **Direction-consistent:** higher RPPA immune-hot score is associated with better OS. The adjusted "
      "full-cohort HR is 0.755 (0.611-0.934), p=0.0096, C=0.788. The unadjusted HR is 0.716 (0.589-0.869), "
      "p<0.001, C=0.583.")
    A("- **Sex quasi-separation:** 9 males in the RPPA cohort, all censored; the sex coefficient diverges "
      "(coefficient -15.9, model-based SE 2072). The sex-omitted sensitivity gives HR 0.751 (0.607-0.929), "
      "p=0.0084, C=0.785, so the score association is not driven by sex. The 3-channel complete estimate is "
      "HR 0.749 (0.604-0.928), p=0.0081, C=0.787.")
    A("- **Partial control only:** RPPA has no spatial resolution; CD8, CD68, CD163, PD1 (usable), LAG3, TIGIT, "
      "VISTA, Ki67, PanCK, EpCAM, Vimentin, and aSMA are absent; Collagen IV is absent (only collagen VI is "
      "measured). Granzyme-B is discordant with CD45 (r=-0.21) and PDL1 (r=-0.09) in the RPPA QC, so the "
      "three-channel mean is not a clean cytotoxic score. The score is therefore not the ROSIE PH1 panel and "
      "cannot validate it. The 200-case subset gives HR 0.852 (0.672-1.080), p=0.186, C=0.655; that subset is "
      "event-enriched, so the unweighted estimate is descriptive only.")
    A("")

    A("## 11. Model diagnostics")
    A("")
    if len(diag) > 0:
        rows = []
        for t in (0.7, 0.5):
            for p in PANEL_ORDER:
                s = diag[(diag["panel"] == p) & (diag["term"] == "score_z") &
                         (diag["threshold"].apply(lambda z: abs(z - t) < 1e-9))]
                g = diag[(diag["panel"] == p) & (diag["term"] == "GLOBAL") &
                         (diag["threshold"].apply(lambda z: abs(z - t) < 1e-9))]
                if len(s) and len(g):
                    rows.append([PANEL_NAME[p], f"{t:.1f}", fp(s.iloc[0].p), fp(g.iloc[0].p),
                                 f2(s.iloc[0].max_abs_coef),
                                 "yes" if bool(s.iloc[0].converged) else "no"])
        A(table(["Panel", "Threshold", "Score PH p", "Global PH p", "Max abs coefficient", "Converged"], rows))
        A("")
    A("The global proportional-hazards tests are frequently significant; the score-specific PH p values were "
      "all >= 0.0493, so the evidence of non-proportionality is not in the panel score. Only PH4 stromal at "
      "0.5 fell below 0.05 (p=0.0493). Time-varying score diagnostics "
      "for the flagged models (PH4 at 0.7 and 0.5, PH6 at 0.5) gave interaction p values of 0.331, 0.093, and "
      "0.084, respectively; there is no strong evidence that the score effect changes over time. ")
    A("")
    A("The 200-case cohort contains a single male case. "
      "The pre-specified sex term is therefore unstable (sex HR approximately 17-73 depending on the panel and "
      "threshold). The primary robust SE accounts for this observation but is wide in some panels, notably PH1 "
      "at 0.7 (robust SE 0.373 vs model-based SE 0.180). The sex term was retained because it is pre-specified; "
      "no post hoc removal was performed for the panel analyses.")
    A("")

    A("## 12. Interpretation")
    A("")
    A("1. **Primary conclusion.** No PH1-PH6 panel was direction-consistent and BH-significant at either the "
      "0.7 primary threshold or the 0.5 sensitivity threshold. The locked A4 analysis does not identify a "
      "compartment-specific ROSIE protein panel that is associated with OS after multiplicity control.")
    A("2. **PH5 epithelial.** The only nominally significant, direction-consistent result (HR>1 at both "
      "thresholds) is fragile: BH q=0.290 at 0.7 and 0.118 at 0.5; the unweighted Cox sensitivity is null; "
      "the 0.7 complete-case estimate is p=0.056; and the 0.7 95% CI lower bound is 1.001. It should be "
      "described as a hypothesis-generating nominal association, not a validated prognostic panel.")
    A("3. **Immune-region panels.** PH1 immune-hot, PH2 immune-suppressive, and PH3 checkpoint were null at 0.7. "
      "The immune-hot direction was as expected (HR<1) but the CI included 1 (0.348-1.504), so there is no "
      "evidence of the expected protective association in this case-cohort. The 0.7 immunity-selected set "
      "excludes 47 cases with zero selected patches, which limits power; the 0.5 analysis uses all 200 cases "
      "but is a compartment-purity sensitivity, not the primary.")
    A("4. **Stromal and proliferation panels.** PH4 stromal and PH6 proliferation were null at both thresholds. "
      "The 0.5 point estimates for PH4 and PH6 are below 1 (opposite the expected direction) but their CIs "
      "include 1, so they are not direction-inconsistent by the pre-specified rule.")
    A("5. **Partial RPPA control.** The measured-protein positive control is direction-consistent (HR<1) and "
      "nominally significant in the full RPPA cohort, but it is a three-channel partial score with 81% coverage "
      "and quasi-separated sex. It supports the plausibility of an immune-hot protective signal in bulk protein "
      "data; it does not validate the ROSIE PH1 panel, which is null in the primary analysis.")
    A("6. **Secondary status.** A4 is a secondary panel analysis. Even a direction-consistent, BH-significant "
      "result would not be confirmatory and could not overturn the negative primary S0/S1/S2 result. No wording "
      "such as \"validated\", \"confirmatory\", or \"clinical utility\" is warranted.")
    A("")

    A("## 13. Caveats and limitations")
    A("")
    A("- **Event-enriched case-cohort.** The 200 cases contain 145 events (72.5%) versus 14.0% in the eligible "
      "cohort. The Prentice weights and robust SE are essential; the unweighted estimates are design-effect "
      "sensitivities only.")
    A("- **Variance approximation.** The primary SE is a subject-level sandwich approximation, not a full "
      "finite-subcohort Barlow/Self estimator; it is the same implementation used in the primary S0/S1/S2 "
      "analysis.")
    A("- **Sparse sex.** One male in the 200-case cohort; the sex coefficient is unstable and the robust SE is "
      "wide in some panels. This affects precision, not the pre-specified covariate set.")
    A("- **Reduced 0.7 immunity sample.** PH1-PH3 at 0.7 have n=153 (47 cases with zero selected patches). "
      "Power is limited and the 0.7 immune estimates are imprecise.")
    A("- **Correlated panels.** PH1-PH3 share the immunity patch set; PH5-PH6 share the tumour patch set. "
      "BH across six tests does not fully account for dependence. No orthogonalisation was performed.")
    A("- **Threshold grid.** Only 0.7 (primary) and 0.5 (sensitivity) were run. No 0.8/0.9, no threshold search, "
      "no subgroups, no cutpoints, no alternative endpoints.")
    A("- **RPPA partial control.** Three channels only; 81% coverage; 18 legacy PDL1-only cases; 9 males all "
      "censored (sex quasi-separation); no spatial resolution; missing CD8/CD68/CD163/PD1/LAG3/TIGIT/VISTA/Ki67/"
      "PanCK/EpCAM/Vimentin/aSMA and Collagen IV. It cannot substitute for the ROSIE panel.")
    A("- **Multiple sensitivities.** S-A4.3-S-A4.6 are descriptive and non-confirmatory. No sensitivity analysis "
      "can replace the primary result or be used to select a favourable panel.")
    A("")

    A("## 14. Reproducibility")
    A("")
    A(f"- Analysis script: `{meta.get('analysis_script', os.path.join(PP, 'scripts/panel_cox_analysis.R'))}`")
    A(f"- {meta.get('r_version', 'NA')}; survival {meta.get('survival_version', 'NA')}; "
      f"ggplot2 {meta.get('ggplot2_version', 'NA')}.")
    A(f"- Prentice censored weight: {meta.get('weight_censored', 892/55):.12f} (exact 892/55).")
    A(f"- Bootstrap: {meta.get('bootstrap_B', 'NA')} resamples, seed {meta.get('seed', 'NA')}, "
      "stratified by event status.")
    A("- Input SHA256 values are recorded in `panel_run_metadata.json`. No input file was modified.")
    A("")
    A("---")
    A("")
    A("*Generated by `scripts/make_panel_report.py` from the analysis tables. "
      "All six panels and both thresholds are reported; no result is hidden because it is null or "
      "direction-inconsistent.*")

    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("Wrote", OUT)


if __name__ == "__main__":
    main()
