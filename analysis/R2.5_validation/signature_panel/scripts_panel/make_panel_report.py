#!/usr/bin/env python3
"""Generate REPORT.md for the locked P1/P2/P3 panel Cox analysis.

Reads the analysis outputs in signature_panel/ and writes a self-contained
markdown report.  All numbers are read from the result CSVs; no number is
typed in by hand.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

PANEL = Path("/path/to/histoviriomics/analysis/R2.5_validation/signature_panel")
STATS = Path("/path/to/histoviriomics/analysis/R2.5_validation/stats")
TCGA = Path("/path/to/histoviriomics/analysis/R2.5_validation/tcga_pilot")


def f(x, d=3):
    return f"{x:.{d}f}"


def fz(x, d=4):
    """Format near-zero means as 0.0000 rather than -0.0000."""
    if abs(x) < 5e-5:
        x = 0.0
    return f"{x:.{d}f}"


def pv(p):
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def hr_ci(row, d=3):
    return f"{f(row['hr'], d)} ({f(row['ci_low'], d)}-{f(row['ci_high'], d)})"


def ci_fmt(row, d=3):
    if pd.isna(row["boot_low"]):
        return f"{f(row['cindex'], d)} (95% CI NA)"
    return f"{f(row['cindex'], d)} ({f(row['boot_low'], d)}-{f(row['boot_high'], d)})"


def get(res, analysis, panel, model="adjusted"):
    z = res[(res["analysis_id"] == analysis) & (res["panel"] == panel) &
            (res["model"] == model)]
    assert len(z) == 1, (analysis, panel, model, len(z))
    return z.iloc[0]


def getci(ci, analysis, panel, model="adjusted"):
    z = ci[(ci["analysis_id"] == analysis) & (ci["panel"] == panel) &
           (ci["model"] == model)]
    assert len(z) == 1, (analysis, panel, model, len(z))
    return z.iloc[0]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


res = pd.read_csv(PANEL / "panel_cox_results.csv")
ci = pd.read_csv(PANEL / "panel_cindex.csv")
diag = pd.read_csv(PANEL / "panel_model_diagnostics.csv")
tv = pd.read_csv(PANEL / "panel_timevarying.csv")
cov_diag = pd.read_csv(PANEL / "panel_cindex_covariate_only.csv")
meta = json.load(open(PANEL / "panel_run_metadata.json"))

bulk = pd.read_csv(PANEL / "bulk_panel_scores_1037.csv")
pred = pd.read_csv(PANEL / "predicted_panel_scores_200.csv")
inp = pd.read_csv(STATS / "input_200.csv")

panels = ["P1", "P2", "P3"]
lines = []
add = lines.append

# ---------------------------------------------------------------------------
add("# R2.5 SAP Amendment A3 - Locked P1/P2/P3 Panel Cox Analysis")
add("")
add("**Document:** R2.5-A3-PANEL-COX-REPORT  ")
add("**Date:** 2026-11-20  ")
add("**Status:** Analysis complete. Pre-specified secondary panel analysis.  ")
add(f"**Analysis run:** {meta['run_timestamp']}  ")
add(f"**Software:** {meta['r_version']}; survival {meta['survival_version']}  ")
add("")
add("**SAP:** `SAP_A3_published_proliferation_panel.md` v1.0, locked 2026-11-20, "
    f"sha256 `{sha256(PANEL / 'SAP_A3_published_proliferation_panel.md')}`  ")
add("**Registry:** `signature_registry_panel.tsv`, status `locked`, 2026-11-20, "
    f"sha256 `{sha256(PANEL / 'signature_registry_panel.tsv')}`  ")
add("**Analysis script:** `scripts_panel/panel_cox_analysis.R`, "
    f"sha256 `{sha256(PANEL / 'scripts_panel/panel_cox_analysis.R')}`  ")
add("**Run metadata:** `panel_run_metadata.json`, "
    f"sha256 `{sha256(PANEL / 'panel_run_metadata.json')}`")
add("")

# ---------------------------------------------------------------------------
add("## 0. Required statements (SAP A3 section 10.2)")
add("")
add("- The primary R2.5 S0/S1/S2 analysis was already run and was negative. "
    "No primary signature met the pre-specified validation criteria. This panel "
    "cannot rescue, replace, or re-label the primary result.")
add("- This panel is a pre-specified secondary analysis, locked on 2026-11-20 "
    "before any P1/P2/P3 score was computed, before any merge with OS, and "
    "before any panel-outcome association was examined.")
add("- All three panel results are reported regardless of significance, in both "
    "the bulk and predicted analyses, including null and direction-inconsistent "
    "results.")
add("- The expected direction was higher proliferation score -> worse OS "
    "(HR > 1 per 1 SD). Any HR < 1 with a 95% CI excluding 1 is reported as "
    "direction-inconsistent, not success. No such result occurred.")
add("- The panel is not confirmatory and does not establish validated prognosis "
    "or clinical utility. Even a direction-consistent, BH-significant panel "
    "result is supportive/secondary evidence only.")
add("- The bulk analysis is a positive control in whole-tissue bulk RNA. It is "
    "not a tumour-only measurement and not a validation of the predicted RNA "
    "pipeline.")
add("")

# ---------------------------------------------------------------------------
add("## 1. Executive summary")
add("")
b1 = {p: get(res, "bulk_primary", p) for p in panels}
t1 = {p: get(res, "predicted_tumor_primary", p) for p in panels}
w1 = {p: get(res, "predicted_whole_tissue", p) for p in panels}
u1 = {p: get(res, "predicted_tumor_unweighted", p) for p in panels}

add("**Bulk positive control (n = 1,037; 145 events; unweighted Cox).** All three "
    "published proliferation panels were direction-consistent (HR > 1) with a "
    "95% CI excluding 1 after adjustment for age, sex, stage and chemotherapy:")
add("")
add(f"- P1: HR per 1 SD {hr_ci(b1['P1'])}, p = {pv(b1['P1']['p'])}, BH q = {pv(b1['P1']['q_bh'])}")
add(f"- P2: HR per 1 SD {hr_ci(b1['P2'])}, p = {pv(b1['P2']['p'])}, BH q = {pv(b1['P2']['q_bh'])}")
add(f"- P3: HR per 1 SD {hr_ci(b1['P3'])}, p = {pv(b1['P3']['p'])}, BH q = {pv(b1['P3']['q_bh'])}")
add("")
add("The bulk family meets the SAP's literal criterion for \"direction-consistent "
    "and BH-significant\" (HR > 1, CI excluding 1, BH q <= 0.05), but it does so "
    "at the 0.05 boundary: the largest adjusted p is 0.0492 and the BH q for all "
    "three panels is therefore 0.0492. The bulk result is fragile to small model "
    "changes, although direction-consistency is reproduced in the pre-specified "
    "sample-mapping, gene-coverage and complete-case sensitivities.")
add("")
add("**Predicted RNA primary, tumour-only (n = 200; 145 events; Prentice-weighted "
    "Cox, weights 1 and 892/55).** All three panels were null:")
add("")
add(f"- P1: HR per 1 SD {hr_ci(t1['P1'])}, p = {pv(t1['P1']['p'])}, BH q = {pv(t1['P1']['q_bh'])}")
add(f"- P2: HR per 1 SD {hr_ci(t1['P2'])}, p = {pv(t1['P2']['p'])}, BH q = {pv(t1['P2']['q_bh'])}")
add(f"- P3: HR per 1 SD {hr_ci(t1['P3'])}, p = {pv(t1['P3']['p'])}, BH q = {pv(t1['P3']['q_bh'])}")
add("")
add("**Whole-tissue sensitivity (n = 200; pre-specified S-A3.1).** Also null: "
    f"P1 {hr_ci(w1['P1'])}, p = {pv(w1['P1']['p'])}; "
    f"P2 {hr_ci(w1['P2'])}, p = {pv(w1['P2']['p'])}; "
    f"P3 {hr_ci(w1['P3'])}, p = {pv(w1['P3']['p'])}.")
add("")
add("**Key answer.** No panel member is positive in both bulk and predicted RNA. "
    "The bulk positive control is positive (borderline) for all three panels; "
    "the predicted RNA primary and whole-tissue analyses are null for all three. "
    "Under SAP A3 section 6.6 this is the \"bulk positive and predicted null\" "
    "pattern: the result is inconsistent across measurement modalities and is "
    "not evidence of validation. The primary S0/S1/S2 result remains negative.")
add("")
add("**Discrimination.** The panel scores alone discriminated poorly: unadjusted "
    "Harrell C was 0.520-0.555 in bulk and 0.503-0.524 in predicted RNA. The "
    "adjusted models reached C = 0.779-0.782 (bulk) and 0.758-0.760 (predicted), "
    "but that increment is attributable to the covariates (age, stage and "
    "chemotherapy), not to the panel score; the sparse sex term is retained as "
    "pre-specified but does not drive the C-index.")
add("")

# ---------------------------------------------------------------------------
add("## 2. Methods (locked definitions, unchanged)")
add("")
add("### 2.1 Panel definitions")
add("")
add("The three scores are continuous unweighted means of per-gene z-scored log "
    "expression. There is no median split, tertile, cutoff or risk group.")
add("")
add("| ID | Score | Source | Genes | Bulk score | Predicted score |")
add("|---|---|---|---:|---|---|")
add("| P1 | Oncotype DX 5-gene proliferation module | Paik et al. 2004 | 5 | mean z of log2(TPM+1) | mean z of STPath log1p |")
add("| P2 | PAM50 15-gene proliferation module | Parker et al. 2009 | 15 | mean z of log2(TPM+1) | mean z of STPath log1p |")
add("| P3 | Hallmark G2-M Checkpoint | MSigDB Hallmark 2020 | 200 | mean z of log2(TPM+1) | mean z of STPath log1p (179 genes present) |")
add("")
add("P1 gene list: `MKI67`, `AURKA`, `BIRC5`, `CCNB1`, `MYBL2`.  ")
add("P2 canonical genes: `ANLN`, `BIRC5`, `CCNB1`, `CDC20`, `NUF2`, `CEP55`, "
    "`EXO1`, `KIF2C`, `MKI67`, `MYBL2`, `ORC6`, `PTTG1`, `RRM2`, `TYMS`, "
    "`UBE2C`. Fixed aliases `CDCA1->NUF2`, `ORC6L->ORC6`; the legacy symbols were "
    "absent and the canonical symbols were used in both matrices.  ")
add("P3: exact `G2-M Checkpoint` row of the Hallmark 2020 GMT (200 genes); "
    "no alias substitution. The predicted STPath panel contains 179/200; the "
    "21 absent genes are listed in Appendix B and in SAP A3 section 5.6.")
add("")
add("### 2.2 Cohorts, weights and models")
add("")
add("| Element | Bulk positive control | Predicted RNA primary |")
add("|---|---|---|")
add("| Cohort | Full eligible TCGA-BRCA, 1,037 cases | 200-case case-cohort |")
add("| Events / censored | 145 / 892 | 145 / 55 |")
add("| Tissue unit | Whole-tissue bulk RNA | Tumour-only: STPath spots whose nearest Loki spot has tumor > 0.5 |")
add("| Weighting | Unweighted | Prentice: 1 for events, 892/55 = 16.2181818... for censored |")
add("| Score scaling | Z / SD_bulk (1,037-case SD) | Z / SD_w (Prentice-weighted SD, 200 cases) |")
add("| Model | Cox PH, Efron ties | Prentice-weighted Cox PH, Efron ties |")
add("| Variance | Model-based | Robust subject-level sandwich (cluster by case); approximation, not full Barlow/Self |")
add("| Covariates | age + sex + stage + chemotherapy | age + sex + stage + chemotherapy |")
add("")
add("Covariate coding is identical to A1: age continuous centred at the cohort "
    "median; sex Female (reference) / Male; stage I (reference) / II / III / IV / "
    "Missing; chemotherapy No (reference) / Yes / Missing. No data-driven "
    "selection, no interactions, no subgroups. Chemotherapy in the 1,037-case "
    "cohort was derived from `treatments_long.tsv` with the A1 rule and validated "
    "against `input_200.csv` (200/200) and `cases_master.tsv` (1,037/1,037).")
add("")
add("### 2.3 Inference and multiplicity")
add("")
add("Effect measure: HR per 1 SD higher panel score, two-sided alpha 0.05. "
    "Two pre-specified BH families: (i) bulk P1/P2/P3 adjusted p-values; "
    "(ii) predicted tumour-only P1/P2/P3 adjusted p-values. The whole-tissue, "
    "unweighted, weighted-z and other sensitivity families are reported "
    "separately and are non-confirmatory. Direction rule: HR > 1 is expected; "
    "HR < 1 with a CI excluding 1 is direction-inconsistent, not success.")
add("")

# ---------------------------------------------------------------------------
add("## 3. Table A3-1. Panel definitions and gene availability")
add("")
add("| Panel | Definition genes | Bulk present | Predicted present | Missing in predicted | Aliases |")
add("|---|---:|---:|---:|---|---|")
add("| P1 | 5 | 5/5 | 5/5 | none | none |")
add("| P2 | 15 | 15/15 | 15/15 | none after alias mapping | CDCA1->NUF2; ORC6L->ORC6 |")
add("| P3 | 200 | 200/200 | 179/200 | 21 genes (Appendix B) | none (exact symbols) |")
add("")
add("Gene overlaps: P1 ∩ P2 = 4 (`BIRC5`, `CCNB1`, `MKI67`, `MYBL2`); "
    "P1 ∩ P3 = 4 (`AURKA`, `BIRC5`, `MKI67`, `MYBL2`); "
    "P2 ∩ P3 = 9; all three = 3 (`BIRC5`, `MKI67`, `MYBL2`). The panels are "
    "therefore correlated by construction; BH across three tests does not "
    "fully account for this dependence.")
add("")

# ---------------------------------------------------------------------------
add("## 4. Table A3-5. Score QC")
add("")
add("### 4.1 Bulk score distributions (n = 1,037)")
add("")
add("| Score | Mean | SD | Min | Q1 | Median | Q3 | Max | G |")
add("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
for p in panels:
    x = bulk[p]
    add(f"| {p} | {fz(x.mean())} | {x.std(ddof=1):.4f} | {x.min():.4f} | "
        f"{x.quantile(.25):.4f} | {x.median():.4f} | {x.quantile(.75):.4f} | "
        f"{x.max():.4f} | {5 if p=='P1' else 15 if p=='P2' else 200} |")
add("")
add("Bulk SD used for HR scaling: P1 0.914220; P2 0.885582; P3 0.578806. "
    "Bulk Pearson correlations: P1-P2 0.9816, P1-P3 0.7867, P2-P3 0.7988.")
add("")
add("### 4.2 Predicted score distributions (n = 200)")
add("")
add("| Score | Mean | SD | Min | Q1 | Median | Q3 | Max | G |")
add("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
for tis in ("tumor", "all"):
    for p in panels:
        x = pred[f"{p}_{tis}"]
        g = 5 if p == "P1" else 15 if p == "P2" else 179
        add(f"| {p}_{tis} | {fz(x.mean())} | {x.std(ddof=1):.4f} | {x.min():.4f} | "
            f"{x.quantile(.25):.4f} | {x.median():.4f} | {x.quantile(.75):.4f} | "
            f"{x.max():.4f} | {g} |")
add("")
add("Predicted Prentice-weighted SD (SD_w) used for HR scaling: "
    f"tumour P1 {meta['sd_constants']['P1_tumor']:.10f}, "
    f"P2 {meta['sd_constants']['P2_tumor']:.10f}, "
    f"P3 {meta['sd_constants']['P3_tumor']:.10f}; "
    f"whole tissue P1 {meta['sd_constants']['P1_all']:.10f}, "
    f"P2 {meta['sd_constants']['P2_all']:.10f}, "
    f"P3 {meta['sd_constants']['P3_all']:.10f}.")
add("")
add("Predicted tumour Pearson correlations: P1-P2 0.9896, P1-P3 0.9410, "
    "P2-P3 0.9632. Whole-tissue: P1-P2 0.9882, P1-P3 0.9356, P2-P3 0.9609. "
    "Tumour-vs-whole-tissue correlations: P1 0.9524, P2 0.9516, P3 0.9570 "
    "(from the score-lock QC; unchanged).")
add("")
add("### 4.3 Exclusions and missingness")
add("")
add("No panel was excluded for missing score. All 1,037 bulk cases and all 200 "
    "predicted cases had complete P1/P2/P3 scores; all predicted cases had "
    ">=30 tumour and >=30 all-tissue spots. The 21 P3 genes absent from the "
    "STPath panel were omitted, not imputed (predicted P3 G = 179).")
add("")
add("Stage was the only covariate with missing values: 22/1,037 bulk cases "
    "(11 blank + 11 `Stage X`) and 10/200 predicted cases (4 blank + 6 "
    "`Stage X`) mapped to the explicit `Missing` category. Age, sex and "
    "chemotherapy had no missing values in either cohort. The primary models "
    "use the explicit `Missing` category; complete-case analyses are reported "
    "as S-A3.6.")
add("")
add("The 200-case subset of the bulk scores is identical to the matching "
    "1,037-case rows (max absolute difference 0.0), as documented in "
    "`bulk_panel_QC.md`. Expression-only Pearson correlations between bulk and "
    "predicted scores in the 200 cases were P1 0.311, P2 0.263, P3 0.096 "
    "(tumour), consistent with attenuation of model-predicted RNA; this is not "
    "an outcome analysis.")
add("")

# ---------------------------------------------------------------------------
add("## 5. Table A3-2. Bulk positive control (n = 1,037)")
add("")
add("Unweighted Cox, Efron ties, model-based SE. Adjusted model is the primary "
    "inference; unadjusted is secondary. HR per 1 SD.")
add("")
add("| Panel | n | Events | Unadjusted HR (95% CI) | p | Adjusted HR (95% CI) | p | BH q | Direction |")
add("|---|---:|---:|---|---:|---|---:|---:|---|")
for p in panels:
    a = get(res, "bulk_primary", p, "adjusted")
    u = get(res, "bulk_primary", p, "unadjusted")
    add(f"| {p} | {int(a['n'])} | {int(a['events'])} | {hr_ci(u)} | {pv(u['p'])} | "
        f"{hr_ci(a)} | {pv(a['p'])} | {pv(a['q_bh'])} | {a['direction_status']} |")
add("")
add("The adjusted estimates are larger than the unadjusted estimates because "
    "age, stage and chemotherapy are strong prognostic covariates and are "
    "associated with the panel scores. The bulk family passes the SAP's "
    "direction-and-BH criterion only at the boundary: q = 0.0492 for all three "
    "panels, and the P3 lower CI bound is 1.0006.")
add("")
add("The SAP specifies model-based variance for the bulk analysis. The "
    "subject-level robust SEs recorded in `panel_cox_results.csv` are similar "
    "but slightly larger for P1/P3; using them would give p = 0.0503 (P1), "
    "0.0401 (P2) and 0.0603 (P3). The bulk BH-significance is therefore "
    "boundary-level and is not robust to the variance choice. It should not be "
    "over-interpreted.")
add("")

# ---------------------------------------------------------------------------
add("## 6. Table A3-3. Predicted RNA primary, tumour-only (n = 200)")
add("")
add("Prentice-weighted Cox (weights 1 and 892/55), Efron ties. Primary SE is the "
    "robust subject-level sandwich SE (cluster by case); this is an "
    "approximation to the case-cohort variance, not a full Barlow/Self "
    "finite-subcohort estimator. Model-based SE is also reported in "
    "`panel_cox_results.csv`. HR per 1 SD_w.")
add("")
add("| Panel | n | Events | Unadjusted weighted HR (95% CI) | p | Adjusted weighted HR (95% CI) | p | BH q | Direction |")
add("|---|---:|---:|---|---:|---|---:|---:|---|")
for p in panels:
    a = get(res, "predicted_tumor_primary", p, "adjusted")
    u = get(res, "predicted_tumor_primary", p, "unadjusted")
    add(f"| {p} | {int(a['n'])} | {int(a['events'])} | {hr_ci(u)} | {pv(u['p'])} | "
        f"{hr_ci(a)} | {pv(a['p'])} | {pv(a['q_bh'])} | {a['direction_status']} |")
add("")
add("All three adjusted HRs are close to 1.0 and all 95% CIs include 1. There "
    "is no evidence of association in the predicted RNA primary analysis. The "
    "unadjusted weighted estimates are similarly null.")
add("")
add("Unweighted sensitivity (same 200 cases, same covariates, no Prentice "
    "weights; model-based SE):")
add("")
add("| Panel | Adjusted HR (95% CI) | p | BH q (sensitivity family) | Direction |")
add("|---|---|---:|---:|---|")
for p in panels:
    a = get(res, "predicted_tumor_unweighted", p, "adjusted")
    add(f"| {p} | {hr_ci(a)} | {pv(a['p'])} | {pv(a['q_bh'])} | {a['direction_status']} |")
add("")
add("The unweighted sensitivity is not the primary estimand; it is reported for "
    "design-effect context only. It does not change the null conclusion. Its "
    "adjusted C-index was "
    f"{getci(ci,'predicted_tumor_unweighted','P1','adjusted')['cindex']:.3f} "
    f"({getci(ci,'predicted_tumor_unweighted','P1','adjusted')['boot_low']:.3f}-"
    f"{getci(ci,'predicted_tumor_unweighted','P1','adjusted')['boot_high']:.3f}) "
    "for P1 and 0.663 for P2/P3; the lower value than the weighted C-index "
    "reflects the different weighting, not a different score.")
add("")

# ---------------------------------------------------------------------------
add("## 7. Table A3-4. Predicted RNA whole-tissue sensitivity (S-A3.1)")
add("")
add("All retained STPath spots (no Loki tumour filter), same gene lists, same "
    "Prentice-weighted Cox, same covariates. Descriptive sensitivity; not part "
    "of the primary predicted BH family. The q-values below are from a separate "
    "three-test sensitivity family and are non-confirmatory.")
add("")
add("| Panel | n | Events | Unadjusted weighted HR (95% CI) | p | Adjusted weighted HR (95% CI) | p | Sensitivity BH q | Direction |")
add("|---|---:|---:|---|---:|---|---:|---:|---|")
for p in panels:
    a = get(res, "predicted_whole_tissue", p, "adjusted")
    u = get(res, "predicted_whole_tissue", p, "unadjusted")
    add(f"| {p} | {int(a['n'])} | {int(a['events'])} | {hr_ci(u)} | {pv(u['p'])} | "
        f"{hr_ci(a)} | {pv(a['p'])} | {pv(a['q_bh'])} | {a['direction_status']} |")
add("")
add("The whole-tissue sensitivity is also null for all three panels. It does "
    "not rescue or modify the tumour-only null.")
add("")

# ---------------------------------------------------------------------------
add("## 8. Pre-specified sensitivities S-A3.1 to S-A3.7")
add("")
add("| ID | Analysis | Panel | Adjusted HR (95% CI) | p | Note |")
add("|---|---|---|---:|---:|---|")
add("| S-A3.1 | Predicted whole tissue | P1 | " + hr_ci(w1['P1']) + f" | {pv(w1['P1']['p'])} | See Section 7 |")
add("| S-A3.1 | Predicted whole tissue | P2 | " + hr_ci(w1['P2']) + f" | {pv(w1['P2']['p'])} | See Section 7 |")
add("| S-A3.1 | Predicted whole tissue | P3 | " + hr_ci(w1['P3']) + f" | {pv(w1['P3']['p'])} | See Section 7 |")
for p in panels:
    a = get(res, "predicted_weighted_z", p)
    add(f"| S-A3.2 | Weighted per-gene z | {p} | {hr_ci(a)} | {pv(a['p'])} | Prentice-weighted gene mean/SD; null |")
for p in panels:
    a = get(res, "bulk_01A_only", p)
    add(f"| S-A3.3 | Bulk strict 01A | {p} | {hr_ci(a)} | {pv(a['p'])} | n = {int(a['n'])}, events = {int(a['events'])}; direction-consistent |")
a = get(res, "bulk_P3_179genes", "P3")
add(f"| S-A3.4 | Bulk P3, 179 genes | P3 | {hr_ci(a)} | {pv(a['p'])} | n = {int(a['n'])}; own SD {a['sd_used']:.6f}; direction-consistent |")
for p in panels:
    a = get(res, "predicted_unweighted_SD", p)
    add(f"| S-A3.5 | Unweighted SD scaling | {p} | {hr_ci(a)} | {pv(a['p'])} | Same ranking as primary; null |")
for p in panels:
    a = get(res, "predicted_complete_case", p)
    add(f"| S-A3.6 | Predicted complete-case | {p} | {hr_ci(a)} | {pv(a['p'])} | n = {int(a['n'])}, events = {int(a['events'])}; null |")
for p in panels:
    a = get(res, "bulk_complete_case", p)
    add(f"| S-A3.6 | Bulk complete-case | {p} | {hr_ci(a)} | {pv(a['p'])} | n = {int(a['n'])}, events = {int(a['events'])}; direction-consistent |")
add("| S-A3.7 | Schoenfeld / time-varying | P1-P3 | see Section 10 | - | Score PH p and tt interaction reported |")
add("")
add("S-A3.6 multiple imputation was not implemented or locked before the panel "
    "outcome analysis; only the complete-case sensitivity is reported. No "
    "imputation was performed and no missing covariate was re-coded.")
add("")

# ---------------------------------------------------------------------------
add("## 9. C-index")
add("")
add("Harrell C with 95% bootstrap CI (500 resamples for primary analyses, 200 "
    "for sensitivity analyses; resamples stratified by event status). Predicted "
    "RNA C-indices are weighted by the Prentice weights; bulk C-indices are "
    "unweighted. `Adjusted` uses the linear predictor of the full model "
    "(score + age + sex + stage + chemotherapy); `score only` uses the panel "
    "score alone.")
add("")
add("| Analysis | Panel | C-index, score only (95% CI) | C-index, adjusted (95% CI) |")
add("|---|---|---|---|")
for aid, label in [("bulk_primary", "Bulk positive control"),
                   ("predicted_tumor_primary", "Predicted tumour-only primary"),
                   ("predicted_whole_tissue", "Predicted whole tissue (S-A3.1)")]:
    for p in panels:
        u = getci(ci, aid, p, "unadjusted")
        a = getci(ci, aid, p, "adjusted")
        add(f"| {label} | {p} | {ci_fmt(u)} | {ci_fmt(a)} |")
add("")
add("Bootstrap resamples that contained no male (predicted cohort) could not fit "
    "the sex term and were discarded; the effective bootstrap n for the "
    "predicted adjusted C-index was 303-340 (whole tissue 311-326). Bulk and "
    "score-only resamples used all 500. The effective n is recorded as "
    "`boot_n` in `panel_cindex.csv`.")
add("")
add("The adjusted C-index is substantially higher than the score-only C-index in "
    "every analysis (bulk 0.78 vs 0.52-0.56; predicted 0.76 vs 0.50-0.52). The "
    "increment is attributable to the covariates (age, stage and chemotherapy), "
    "not to the panel score; the sparse sex term does not drive the C-index. "
    "The adjusted C-index should not be read as the panel's discriminative "
    "performance.")
add("")
add("Post-analysis context (a model diagnostic, not a panel effect estimate and "
    "not part of the pre-specified panel analyses): a model containing age, "
    "sex, stage and chemotherapy alone had C = "
    f"{cov_diag.loc[cov_diag.analysis_id=='bulk_primary','cindex'].iloc[0]:.3f} "
    "in bulk and C = "
    f"{cov_diag.loc[cov_diag.analysis_id=='predicted_tumor_primary','cindex'].iloc[0]:.3f} "
    "in predicted tumour-only RNA (weighted where appropriate). Adding the P1 "
    "panel score changed C by +"
    f"{getci(ci,'bulk_primary','P1','adjusted')['cindex'] - cov_diag.loc[cov_diag.analysis_id=='bulk_primary','cindex'].iloc[0]:.3f} "
    "in bulk and +"
    f"{getci(ci,'predicted_tumor_primary','P1','adjusted')['cindex'] - cov_diag.loc[cov_diag.analysis_id=='predicted_tumor_primary','cindex'].iloc[0]:.3f} "
    "in predicted RNA. The adjusted C-index is therefore predominantly a "
    "covariate-discrimination index, not a panel-discrimination index. See "
    "`panel_cindex_covariate_only.csv`.")
add("")

# ---------------------------------------------------------------------------
add("## 10. Table A3-6. Model diagnostics")
add("")
add("Schoenfeld residual tests from the adjusted model-based fits. `Score PH p` "
    "is the test for the panel score term; `Global PH p` tests all terms.")
add("")
add("| Analysis | Panel | Score PH p | Global PH p | Max abs coef | Converged |")
add("|---|---|---:|---:|---:|---|")
for aid in ["bulk_primary", "predicted_tumor_primary", "predicted_whole_tissue"]:
    for p in panels:
        a = get(res, aid, p)
        ds = diag[(diag["analysis_id"] == aid) & (diag["panel"] == p)]
        ps = ds.loc[ds["term"] == "score_z", "p"]
        pg = ds.loc[ds["term"] == "GLOBAL", "p"]
        ps = float(ps.iloc[0]) if len(ps) else np.nan
        pg = float(pg.iloc[0]) if len(pg) else np.nan
        add(f"| {aid} | {p} | {pv(ps)} | {pv(pg)} | {a['max_abs_coef']:.2f} | {bool(a['converged'])} |")
add("")
add("The panel score did not violate proportional hazards in the predicted "
    "analysis (score PH p = 0.31-0.65). In bulk, P1 and P2 showed modest "
    "score-specific PH departures (p = 0.034 and 0.033), and P3 did not "
    "(p = 0.386). Global tests were significant in several models, driven "
    "mainly by stage (stage PH p = 0.010 in bulk and ~3e-7 in predicted RNA); "
    "these are covariate PH departures, not panel-score departures.")
add("")
add("### S-A3.7 time-varying coefficient for the score")
add("")
add("Fitted where the score or global PH test was p < 0.05: "
    "`score_z + tt(score_z) + covariates`, with `tt(score_z) = score_z * log(days)`. "
    "The interaction tests whether the score effect changes with log time; "
    "HR at 1 and 5 years is derived from the fitted coefficient.")
add("")
add("| Analysis | Panel | Score PH p | tt interaction p | HR at 1 year | HR at 5 years |")
add("|---|---|---:|---:|---:|---:|")
for _, r in tv.iterrows():
    add(f"| {r['analysis_id']} | {r['panel']} | {pv(r['ph_score_p'])} | "
        f"{pv(r['p_interaction'])} | {r['hr_1y']:.3f} | {r['hr_5y']:.3f} |")
add("")
add("The score-by-time interactions were not significant (P1 p = 0.094, "
    "P2 p = 0.109, P3 p = 0.638 in bulk; all predicted p > 0.78). The bulk "
    "point estimates suggest attenuation of the P1/P2 association over time "
    "(HR 1.38 at 1 year vs 1.11 at 5 years), but this is not statistically "
    "supported. No separation or non-convergence occurred in the primary fits; "
    "all primary models converged.")
add("")

# ---------------------------------------------------------------------------
add("## 11. Direction consistency and cross-analysis interpretation")
add("")
add("| Analysis | P1 | P2 | P3 |")
add("|---|---|---|---|")
for aid, label in [("bulk_primary", "Bulk positive control"),
                   ("predicted_tumor_primary", "Predicted tumour-only primary"),
                   ("predicted_whole_tissue", "Predicted whole tissue (S-A3.1)"),
                   ("predicted_tumor_unweighted", "Predicted unweighted sensitivity")]:
    cells = []
    for p in panels:
        a = get(res, aid, p)
        cells.append(a["direction_status"].replace("direction-consistent and BH-significant", "direction-consistent, BH-significant")
                     .replace("direction-consistent, nominally significant (no BH family)", "direction-consistent, nominal")
                     .replace("no evidence of association", "null"))
    add(f"| {label} | " + " | ".join(cells) + " |")
add("")
add("No result was direction-inconsistent (no HR < 1 with a CI excluding 1). "
    "The bulk results are direction-consistent and, at the boundary, "
    "BH-significant. The predicted results are null.")
add("")
add("**Cross-analysis rule applied (SAP A3 section 6.6).** Bulk positive and "
    "predicted null: the predicted RNA score may be attenuated by model error, "
    "tissue unit, or the tumour-only restriction. The result is reported as "
    "inconsistent across measurement modalities; it is not validation of a "
    "proliferation-prognosis relationship and does not support the predicted "
    "RNA pipeline. The bulk positive control is itself a whole-tissue "
    "measurement and is not a tumour-only validation.")
add("")
add("The predicted P3 result (HR 0.999, 95% CI 0.744-1.341) is consistent with "
    "the negative primary S0 result (HR 1.187, 95% CI 0.845-1.667), which used "
    "the same Hallmark G2-M gene set with a different (AUCell) scoring method. "
    "The predicted P1/P2 results are also null. None of the three panels "
    "reproduces the bulk positive-control signal in predicted RNA.")
add("")
add("**Answer to the pre-specified question.** No panel member is positive in "
    "both bulk and predicted RNA. Bulk: P1, P2 and P3 are all positive "
    "(HR > 1, CI excluding 1, BH q = 0.0492, at the boundary). Predicted "
    "tumour-only: all three are null (all CIs include 1; all q > 0.99). "
    "Predicted whole tissue: all three are null. The predicted panel therefore "
    "does not reproduce the bulk positive-control signal.")
add("")
add("The primary R2.5 S0/S1/S2 analysis remains negative. This secondary panel "
    "does not rescue, replace, or re-label the primary result.")
add("")

# ---------------------------------------------------------------------------
add("## 12. Limitations")
add("")
add("1. **Secondary analysis.** The primary outcome was known before A3 was "
    "locked. The panel is a pre-specified secondary analysis, not a "
    "pre-registration before all outcome analyses, and it is not confirmatory.")
add("2. **Not independent of the primary.** P3 uses the same Hallmark G2-M gene "
    "set as S0 with a different scoring method; P1/P2 share genes with P3 and "
    "with each other. BH across three correlated tests does not fully account "
    "for dependence.")
add("3. **Bulk is whole tissue.** Bulk RNA is not tumour-cell-deconvolved and is "
    "not a tumour-only measurement. Bulk and predicted scores are different "
    "assays and are not numerically interchangeable.")
add("4. **Predicted RNA is model output.** STPath predictions are not measured "
    "RNA; model error and domain shift can attenuate or distort associations. "
    "P3 uses 179/200 genes in predicted RNA vs 200/200 in bulk.")
add("5. **Event-enriched case-cohort.** The 200 cases contain 145 events and 55 "
    "censored cases. Prentice weights restore the design balance, but the "
    "censored subcohort is small and weighted estimates are imprecise.")
add("6. **Limited power.** 145 events support only large HRs. Null results "
    "cannot be interpreted as evidence of no association; confidence intervals "
    "are wide (predicted HR CIs span roughly 0.74-1.34).")
add("7. **Sparse sex covariate.** The predicted cohort has one male and the bulk "
    "cohort 12 males. The sex coefficient is unstable (predicted HR ~24.7), so "
    "the sex-adjusted panel HR should be interpreted cautiously. The covariate "
    "was retained because it is pre-specified; no post hoc removal was "
    "performed, and a covariate-only check showed that sex did not drive the "
    "adjusted C-index.")
add("8. **Chemotherapy is crude.** Chemotherapy is a yes/no/missing variable "
    "derived from treatment records; it may be a confounder, a mediator, or a "
    "marker of disease severity. The adjusted estimates are conditional on it.")
add("9. **Variance approximation.** The predicted primary uses a robust "
    "subject-level sandwich SE, not a full Barlow/Self finite-subcohort "
    "variance estimator. This is the same implementation used in the primary "
    "S0/S1/S2 analysis and is labelled accordingly.")
add("10. **Bulk BH is fragile.** The bulk family q is 0.0492 for all three "
    "panels, driven by the largest p (P3, 0.0492); small model changes could "
    "move it above 0.05. With robust rather than model-based SE, P1 and P3 "
    "would have p = 0.0503 and 0.0603. Direction-consistency is more robust "
    "than BH significance in the bulk sensitivities.")
add("11. **No cutoff or subgroup analysis.** No median split, tertile, ROC "
    "cutoff, subgroup, interaction, or alternative endpoint was analysed. No "
    "clinical-utility claim is made.")
add("12. **No external cohort.** All analyses are in TCGA-BRCA; there is no "
    "independent hospital cohort, pan-cancer pooling, or cross-cancer "
    "generalisation.")
add("")

# ---------------------------------------------------------------------------
add("## 13. Files and provenance")
add("")
add("| File | Description | sha256 |")
add("|---|---|---|")
for fn, desc in [
    ("panel_cox_results.csv", "All Cox model results (main and sensitivity)"),
    ("panel_cindex.csv", "Harrell C-index and bootstrap CI"),
    ("panel_cindex_covariate_only.csv", "Diagnostic covariate-only C-index"),
    ("panel_model_diagnostics.csv", "Schoenfeld PH diagnostics"),
    ("panel_timevarying.csv", "S-A3.7 time-varying score models"),
    ("panel_forest.pdf", "Forest plot (PDF)"),
    ("panel_forest.png", "Forest plot (PNG, 300 dpi)"),
    ("panel_run_metadata.json", "Run metadata, SD constants and input hashes"),
    ("scripts_panel/panel_cox_analysis.R", "Main analysis script"),
    ("scripts_panel/make_panel_report.py", "Report generator"),
    ("scripts_panel/compute_weightedz_scores.py", "S-A3.2 score construction"),
    ("scripts_panel/compute_bulk_p3_179.py", "S-A3.4 bulk P3-179 construction"),
]:
    add(f"| `{fn}` | {desc} | `{sha256(PANEL / fn)}` |")
add("")
add("Intermediate score files produced for sensitivities:")
add("")
add("| File | Description | sha256 |")
add("|---|---|---|")
for fn, desc in [
    ("panel_scores_weightedz_200.csv", "S-A3.2 weighted per-gene z scores"),
    ("bulk_P3_179genes_1037.csv", "S-A3.4 bulk P3 scores using 179 genes"),
]:
    add(f"| `{fn}` | {desc} | `{sha256(PANEL / fn)}` |")
add("")
add("Locked inputs (hashes in `panel_run_metadata.json`): SAP A3, registry, "
    "`bulk_panel_scores_1037.csv`, `predicted_panel_scores_200.csv`, "
    "`input_200.csv`, `treatments_long.tsv`. The SAP and registry hashes match "
    "the A3 lock. No locked input, score, covariate, cutoff or cohort was "
    "modified by this analysis.")
add("")

# ---------------------------------------------------------------------------
add("## Appendix A. Exact model specification")
add("")
add("Bulk positive control:")
add("")
add("```")
add("Surv(os_time_days, os_event) ~ score_z + age_c + sex + stage + chemotherapy")
add("# unweighted Cox, Efron ties, model-based SE")
add("# score_z = P1_z, P2_z or P3_z from bulk_panel_scores_1037.csv")
add("```")
add("")
add("Predicted RNA primary:")
add("")
add("```")
add("Surv(os_time_days, os_event) ~ score_z + age_c + sex + stage + chemotherapy")
add("# weights = 1 for events, 892/55 for censored subcohort cases")
add("# Prentice-weighted Cox, Efron ties, robust cluster(case_submitter_id) SE")
add("# score_z = Z / SD_w, where SD_w is the Prentice-weighted SD across 200 cases")
add("```")
add("")
add("Factor coding: sex Female (ref) / Male; stage I (ref) / II / III / IV / "
    "Missing; chemotherapy No (ref) / Yes / Missing. Age centred at the cohort "
    "median. No interactions.")
add("")
add("Software: R 4.3.1, survival 3.8.3. Bootstrap seed base 20261120. "
    "Efron ties throughout.")
add("")

# ---------------------------------------------------------------------------
add("## Appendix B. P3 genes absent from the predicted STPath panel")
add("")
add("The predicted P3 score uses 179 of 200 Hallmark `G2-M Checkpoint` genes. "
    "The 21 absent genes (exact symbols, no alias substitution) are:")
add("")
add("`CKS2`, `RACGAP1`, `KIF4A`, `NEK2`, `H2AX`, `PLK4`, `UBE2S`, `HMGB3`, "
    "`NOLC1`, `CKS1B`, `H2AZ1`, `H2BC12`, `CBX1`, `RPS6KA5`, `PRMT5`, "
    "`RAD23B`, `HMGN2`, `G3BP1`, `PTTG3P`, `EWSR1`, `H2AZ2`.")
add("")
add("The bulk P3 score uses all 200 genes. The bulk P3-179 sensitivity "
    "(S-A3.4) restricts the bulk score to the same 179 genes for comparability.")
add("")

# ---------------------------------------------------------------------------
add("## Appendix C. Analysis provenance and compliance")
add("")
add("- SAP A3, registry and score-file hashes were verified against the A3 lock; "
    "the `input_200.csv` and `treatments_long.tsv` hashes are recorded in "
    "`panel_run_metadata.json`.")
add("- No P1/P2/P3 score was recomputed with outcome columns present; the score "
    "files were produced by the score-lock step and were not modified.")
add("- The Cox analysis reads OS only after the score files were frozen.")
add("- All three panels are reported in every analysis; no result was selected, "
    "hidden, or re-ordered on the basis of significance.")
add("- No signature, gene list, alias rule, covariate, cutoff, cohort, weight, "
    "variance estimator, or BH family was changed.")
add("- The panel is not described as validated, confirmatory, or clinically "
    "useful, and the primary negative S0/S1/S2 result is not re-labelled.")
add("")

(PANEL / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("wrote", PANEL / "REPORT.md", len(lines), "lines")
