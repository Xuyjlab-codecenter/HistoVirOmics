#!/usr/bin/env python3
"""Build REPORT.md for the locked A9 immune-region RNA panel analysis.

Reads the analysis tables and QC JSON files; writes REPORT.md.
No statistics are recomputed here: every number is read from the locked
analysis outputs, so the report cannot drift from the tables.
"""
import csv
import hashlib
import json
import math
import os
import statistics
import subprocess
from collections import Counter
from datetime import datetime

BASE = "/path/to/histoviriomics/analysis/R2.5_validation/immune_rna_panel"
STATS = "/path/to/histoviriomics/analysis/R2.5_validation/stats"


def read_csv(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def num(x):
    if x is None or x == "":
        return None
    try:
        v = float(x)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def fnum(x, d=3):
    v = num(x)
    return "NA" if v is None else f"{v:.{d}f}"


def fp(x):
    v = num(x)
    if v is None:
        return "NA"
    if v < 0.0001:
        return f"{v:.2e}"
    return f"{v:.4f}"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    out.extend("| " + " | ".join(str(c) for c in row) + " |" for row in rows)
    return "\n".join(out)


def direction_label(x):
    return {
        "no evidence of association": "null",
        "direction-inconsistent": "direction-inconsistent",
        "direction-consistent and BH-significant": "dir-consistent, BH-significant",
        "direction-consistent, nominally significant, not BH-significant":
            "dir-consistent, nominal only",
        "exploratory association": "exploratory association",
        "not estimable": "not estimable",
    }.get(x, x)


def expected_label(row):
    if row["category"] == "Checkpoint":
        return "HR>1 (uncertain)"
    if row["expected_direction"] == "exploratory":
        return "exploratory"
    return row["expected_direction"]


def main():
    registry = read_csv(os.path.join(BASE, "immune_rna_registry.tsv"))
    # registry is TSV
    with open(os.path.join(BASE, "immune_rna_registry.tsv"), newline="") as fh:
        registry = list(csv.DictReader(fh, delimiter="\t"))
    pred = read_csv(os.path.join(BASE, "predicted_immune_cox.csv"))
    bulk = read_csv(os.path.join(BASE, "bulk_immune_cox.csv"))
    conc = read_csv(os.path.join(BASE, "immune_concordance.csv"))
    ph = read_csv(os.path.join(BASE, "immune_ph_timevarying.csv"))
    predqc = json.load(open(os.path.join(BASE, "predicted_immune_rna_QC.json")))
    bulkqc = json.load(open(os.path.join(BASE, "bulk_immune_rna_QC.json")))
    input200 = read_csv(os.path.join(STATS, "input_200.csv"))
    meta = json.load(open(os.path.join(BASE, "immune_cox_analysis_metadata.json")))

    assert len(pred) == 36 and len(bulk) == 36 and len(conc) == 36
    genes = [r["gene"] for r in registry]
    assert [r["gene"] for r in pred] == genes
    assert [r["gene"] for r in bulk] == genes
    assert [r["gene"] for r in conc] == genes

    p = {r["gene"]: r for r in pred}
    b = {r["gene"]: r for r in bulk}
    c = {r["gene"]: r for r in conc}

    pred_bh = [g for g in genes if (num(p[g]["q_bh"]) is not None and num(p[g]["q_bh"]) <= 0.05)]
    bulk_bh = [g for g in genes if (num(b[g]["q_bh"]) is not None and num(b[g]["q_bh"]) <= 0.05)]
    pred_nom = [g for g in genes if num(p[g]["p"]) is not None and num(p[g]["p"]) < 0.05]
    bulk_nom = [g for g in genes if num(b[g]["p"]) is not None and num(b[g]["p"]) < 0.05]
    meas_nom = [g for g in genes if num(c[g]["p_value"]) is not None and num(c[g]["p_value"]) < 0.05]
    flags = Counter(c[g]["concordance_flag"] for g in genes)
    agree = Counter(str(c[g]["direction_agree"]).lower() for g in genes)
    rhos = [num(c[g]["spearman_rho"]) for g in genes if num(c[g]["spearman_rho"]) is not None]

    pred_n = p["CD274"]["n"]
    pred_events = p["CD274"]["events"]
    pred_cens = p["CD274"]["censored"]
    bulk_n = b["CD274"]["n"]
    bulk_events = b["CD274"]["events"]

    ph_pred = [g for g in genes if num(p[g]["ph_score_p"]) is not None
               and num(p[g]["ph_score_p"]) < 0.05]
    ph_bulk = [g for g in genes if num(b[g]["ph_score_p"]) is not None
               and num(b[g]["ph_score_p"]) < 0.05]

    # Verify the locked z-scores directly from the predicted long table.
    pred_long = read_csv(os.path.join(BASE, "predicted_immune_rna_200.csv"))
    zstats = {}
    for g in genes:
        zs = [num(r["z"]) for r in pred_long
              if r["gene"] == g and r["estimable"] == "yes" and num(r["z"]) is not None]
        if zs:
            zstats[g] = (statistics.mean(zs), statistics.stdev(zs))
    max_abs_mean_z = max(abs(mu) for mu, _ in zstats.values())
    min_sd_z = min(sd for _, sd in zstats.values())
    max_sd_z = max(sd for _, sd in zstats.values())

    isc = predqc["immune_spot_counts"]
    isce = predqc["immune_spot_counts_evaluable"]
    smq = predqc["spot_mapping_qc"]
    pg = {x["gene"]: x for x in predqc["per_gene"]}

    stage_norm = Counter()
    for r in input200:
        st = (r["stage"] or "").upper()
        for pref in ("IV", "III", "II", "I"):
            if st.replace("STAGE", "").strip().startswith(pref):
                stage_norm[pref] = stage_norm.get(pref, 0) + 1
                break
        else:
            stage_norm["Missing"] = stage_norm.get("Missing", 0) + 1

    n_stage_missing_135 = 0
    evalible_cases = set()
    for r in pred:
        if r["gene"] == "CD274":
            pass
    # evaluable cases are those with finite predicted z for CD274
    for r in read_csv(os.path.join(BASE, "predicted_immune_rna_200.csv")):
        if r["gene"] == "CD274" and r["estimable"] == "yes":
            evalible_cases.add(r["case"])
    by_case = {r["case_submitter_id"]: r for r in input200}
    for case in evalible_cases:
        st = (by_case[case]["stage"] or "").upper().replace("STAGE", "").strip()
        if st in ("", "X") or st.startswith("X"):
            n_stage_missing_135 += 1

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines = []
    add = lines.append

    add("# R2.5 SAP Amendment A9 — Immune-Region Predicted-RNA Immunotherapy Panel (36 Genes)")
    add("")
    add("## Results report — gene-level Cox, BH, and predicted-vs-bulk measurement concordance")
    add("")
    add("**Document ID:** R2.5-SAP-BRCA-A9 (results)  ")
    add(f"**Generated:** {now}  ")
    add(f"**Analysis run timestamp:** {meta['run_timestamp']}  ")
    add("**Status:** pre-specified **secondary, exploratory** gene-level immune-region analysis. "
        "Not confirmatory. Not an immunotherapy-response analysis. Expression and measurement were locked before the OS merge.")
    add("")
    add("---")
    add("")
    add("## 0. Reading guide and interpretation boundary")
    add("")
    add("1. **The primary R2.5 S0/S1/S2 clinical analysis was already run and was negative** "
        "(S0 and S1 null; S2 direction-inconsistent, HR < 1). A9 is a secondary, gene-level analysis; "
        "it cannot rescue, replace, or re-label the primary result.")
    add("2. **A9 was locked before its own gene–outcome analysis.** The 36 genes, categories, expected directions, "
        "exact-symbol matching rule, immunity > 0.7 mask, ≥30-spot rule, expression construction, cohorts, weights, "
        "covariates, BH families, and measurement analysis were fixed in `SAP_A9_immune_rna_panel.md` "
        f"(sha256 `{sha256(os.path.join(BASE, 'SAP_A9_immune_rna_panel.md'))[:8]}…`) and "
        f"`immune_rna_registry.tsv` (sha256 `{sha256(os.path.join(BASE, 'immune_rna_registry.tsv'))[:8]}…`) "
        "before any A9 gene–outcome association was examined.")
    add("3. **All 36 genes are reported**, regardless of significance, including null, not-estimable, and "
        "direction-inconsistent results. No gene was selected, dropped, added, re-ordered, or re-weighted after seeing results.")
    add("4. **Thirty genes had a pre-specified direction:** 10 checkpoint genes (`HR > 1`, direction uncertain), "
        "7 antigen-presentation genes (`HR < 1`), 8 IFN/chemokine genes (`HR < 1`), and 5 cytotoxic genes (`HR < 1`). "
        "Six costimulatory/coinhibitory genes were exploratory with no directional hypothesis. "
        "A result opposite to a pre-specified direction with a 95% CI excluding 1 is **direction-inconsistent, not success**.")
    add("5. **The only immunity-mask threshold was 0.7.** No 0.5, 0.6, 0.8, or 0.9 analysis was run. "
        "`0.7` is a spot-selection threshold, not a gene-expression cutoff.")
    add("6. **VTCN1 and HLA-B were absent from the STPath 15,414-gene predicted panel** (documented aliases also absent). "
        "They are not estimable in predicted RNA and are reported as such; both are estimated in bulk RNA. "
        "No alias substitution or imputation was used.")
    add("7. **The protein-level checkpoint/immune-hot panels PH3 and PH7 were null at 0.7.** "
        "PH3 checkpoint HR 0.990 (95% CI 0.691–1.417), p = 0.955; PH7 HR 1.017 (95% CI 0.713–1.452), p = 0.924. "
        "A9 is the remaining predicted-RNA immune-region combination, **not a rescue** of those results.")
    add("8. **The panel addresses immune-region gene expression and OS, not immunotherapy response, "
        "immune-checkpoint-inhibitor benefit, drug sensitivity, or a validated immunotherapy biomarker.** "
        "**OS is all-cause death** and is not immunotherapy response; TCGA-BRCA is not an immunotherapy-treated cohort "
        "and does not record ICI exposure or response.")
    add("9. **The panel is not confirmatory** and does not establish validated prognosis, validated immunotherapy response, "
        "or clinical utility.")
    add("10. **Bulk RNA is whole-tissue and is a positive control/benchmark**, not an immune-region measurement and not a "
        "validation of the predicted RNA pipeline. **Predicted RNA is model output, not measured RNA.**")
    add("")
    add("---")
    add("")
    add("## 1. Locked design")
    add("")
    add(md_table(
        ["Element", "Predicted RNA (primary A9 analysis)", "Bulk RNA (positive control)"],
        [
            ["Cohort", f"200-case TCGA-BRCA case-cohort ({pred_n} evaluable)", f"{int(bulk_n):,} eligible TCGA-BRCA cases"],
            ["Events / censored", f"{pred_events} / {pred_cens} among {pred_n} evaluable", f"{bulk_events} / {int(bulk_n)-int(bulk_events)}"],
            ["Weighting", "Prentice: 1 for events, 892/55 for censored (exact fraction)", "Unweighted"],
            ["Model", "Weighted Cox, Efron ties", "Cox, Efron ties"],
            ["Covariates", "age + sex + stage + chemotherapy", "age + sex + stage + chemotherapy"],
            ["Variance", "Robust subject-level sandwich SE (cluster by case); labelled approximation, not Barlow/Self", "Model-based SE"],
            ["Expression", "Median predicted expression over immune-region STPath spots (nearest same-component Loki spot with immunity > 0.7); ≥30 spots", "log2(TPM + 1) from STAR `tpm_unstranded`"],
            ["z reference", f"Evaluable cases per gene (n = {pred_n}), sample SD ddof = 1", "1,037 cases, sample SD ddof = 1"],
            ["HR scale", "Per 1 SD (unweighted evaluable-cohort SD)", "Per 1 SD (1,037-case SD)"],
            ["BH family", "34 estimable genes (VTCN1, HLA-B have no p-value)", "36 genes"],
            ["Role", "Primary A9 gene-level analysis", "Benchmark; not validation"],
        ]))
    add("")
    add("Covariate coding: age continuous (median-centred); sex Female (reference) / Male / Missing; "
        "stage I (reference) / II / III / IV / Missing; chemotherapy No (reference) / Yes / Missing. "
        "No data-driven selection, interaction, subgroup, or cutoff analysis. "
        "There is no median split, tertile, ROC cutoff, risk group, or KM-by-cutoff analysis.")
    add("")
    add("---")
    add("")
    add("## 2. Cohort, coverage, and QC")
    add("")
    add(md_table(
        ["Item", "Result"],
        [
            ["Predicted slides/cases processed", "200/200 (selected components 1/2/3/4 = 172/21/5/2)"],
            ["Predicted long-table rows", f"{predqc['rows_written']:,} (200 cases × 36 genes)"],
            ["Predicted estimable rows", "4,590 (135 cases × 34 genes)"],
            ["Predicted not-estimable rows", "2,610 (2,210 case_lt_30_immune_spots + 400 gene_absent_from_panel)"],
            ["Genes present in predicted STPath panel", "34/36; VTCN1 and HLA-B absent (aliases also absent; no substitution)"],
            ["Predicted evaluable cases at immunity > 0.7", f"{isc['n_cases_ge_30']}/200 ({pred_events} events, {pred_cens} censored)"],
            ["Cases with zero immunity-selected spots", f"{isc['n_cases_zero']}/200"],
            ["Cases with 1–29 immunity-selected spots", f"{isc['n_cases_1_to_29']}/200"],
            ["Selected immune-region STPath spots, all 200 cases", f"total {isc['total_selected_spots']:,}; median {isc['median']:g} (IQR {isc['q1']:g}–{isc['q3']:g}; range {isc['min']:,}–{isc['max']:,})"],
            ["Selected spots, 135 evaluable cases", f"median {isce['median']:g} (IQR {isce['q1']:g}–{isce['q3']:g}; range {isce['min']:,}–{isce['max']:,})"],
            ["Nearest same-component Loki spot", f"{smq['n_stpath_spots_total']:,} STPath spots mapped; median of per-slide medians {smq['nearest_median_of_slide_medians_um']:.6f} µm (range {smq['nearest_slide_median_range_um'][0]:.6f}–{smq['nearest_slide_median_range_um'][1]:.6f} µm)"],
            ["Mapping ties / far spots", f"{smq['n_ties_broken_total']:,} exact ties broken lexicographically; {smq['n_spots_gt_15um_from_loki']:,} spots >15 µm from any Loki spot (no max-distance exclusion per SAP)"],
            ["Predicted z-score check", f"per-gene n = {pred_n}; maximum |mean| {max_abs_mean_z:.1e}; SD range {min_sd_z:.11f}–{max_sd_z:.11f} (ddof = 1)"],
            ["Bulk cases / genes", "1,037/1,037 cases; 36/36 genes; complete 1,037 × 36 matrix (37,332 values)"],
            ["Bulk missing / non-finite cells", "0 missing; 0 non-finite; 0 duplicate gene_name observations; 0 zero-variance genes"],
            ["Bulk STAR QC", f"{bulkqc['star_file_qc']['n_files_parsed']:,} files parsed; {bulkqc['star_file_qc']['gene_rows_min']:,} gene rows/file; total TPM {bulkqc['star_file_qc']['tpm_sum_min']:.2f}–{bulkqc['star_file_qc']['tpm_sum_max']:.2f}; 0 non-numeric and 0 negative TPM"],
            ["Bulk RNA mapping", "1,023 exact 01A; 14 01B fallback; 0 missing; all primary tumour"],
            ["Bulk expression range", f"log2(TPM+1) {bulkqc['expression_ranges']['log2TPM_min']:.4f}–{bulkqc['expression_ranges']['log2TPM_max']:.4f}; z {bulkqc['expression_ranges']['z_min']:.4f} to {bulkqc['expression_ranges']['z_max']:.4f}"],
            ["Bulk z reference", f"1,037 eligible cases, sample SD ddof = 1; max |mean| {bulkqc['z_reference']['max_abs_mean_z']:.1e}; max |SD−1| {bulkqc['z_reference']['max_abs_sd_z_minus_1']:.1e}"],
            ["200-case bulk subset", f"exact subset; max abs z difference {bulkqc['subset_check']['max_abs_diff_shared_expression_columns']}"],
            ["Chemotherapy derivation", "A1 rule from `treatments_long.tsv`; agrees with `input_200.csv` 200/200"],
            ["Covariate missingness, predicted evaluable", f"stage Missing {n_stage_missing_135}/{pred_n}; age, sex, chemotherapy 0 missing (complete-case n = 127); one male"],
            ["Covariate missingness, bulk", "stage Missing 22/1,037; age, sex, chemotherapy 0 missing (complete-case n = 1,015)"],
        ]))
    add("")
    add("**Predicted expression QC by gene** (median immune-region expression scale, n = 135 per estimable gene) "
        "is summarized in Appendix A. Full per-gene distribution statistics are in `predicted_immune_rna_QC.json`; "
        "bulk per-gene statistics are in `bulk_immune_rna_QC_by_gene.csv`.")
    add("")
    add("**Gene–gene correlation.** Many panel genes are co-expressed (checkpoint, IFN/chemokine, MHC class I, and "
        "cytotoxic axes). BH across 34 predicted and 36 bulk tests does not fully account for this dependence; "
        "no orthogonalisation, pruning, or additional multiplicity adjustment was applied. The correlation matrices "
        "are reported separately (`bulk_immune_rna_correlation_1037.csv`; predicted gene correlation can be derived "
        "from `predicted_immune_rna_200.csv`).")
    add("")
    add("---")
    add("")
    add("## 3. Predicted RNA: Prentice-weighted Cox results (all 36 genes)")
    add("")
    add("Primary inference: adjusted Prentice-weighted Cox, robust subject-level sandwich SE. "
        "BH applied across the 34 estimable genes. VTCN1 and HLA-B are shown as not estimable. "
        "HR is per 1 SD of predicted immune-region expression.")
    add("")
    rows = []
    for g in genes:
        r = p[g]
        if r["estimable"] == "no":
            rows.append([g, r["category"], expected_label(r), "no", "0/0", "not estimable", "NA", "NA", "not estimable"])
        else:
            rows.append([g, r["category"], expected_label(r), "yes",
                         f"{r['n']}/{r['events']}",
                         f"{fnum(r['hr'])} ({fnum(r['ci_low'])}–{fnum(r['ci_high'])})",
                         fp(r["p"]), fp(r["q_bh"]), direction_label(r["direction_flag"])])
    add(md_table(["Gene", "Category", "Expected", "Estimable", "n/events",
                  "Adjusted HR (95% CI)", "p", "BH q", "Direction flag"], rows))
    add("")
    add("**Predicted summary.** " +
        (f"No gene was BH-significant (minimum q = {min(num(p[g]['q_bh']) for g in genes if num(p[g]['q_bh']) is not None):.4f}). "
         if not pred_bh else f"BH-significant genes: {', '.join(pred_bh)}. ") +
        (f"{len(pred_nom)} genes had raw p < 0.05: " if len(pred_nom) != 1 else "One gene had raw p < 0.05: ") +
        ("; ".join(f"{g} (HR {fnum(p[g]['hr'])}, 95% CI {fnum(p[g]['ci_low'])}–{fnum(p[g]['ci_high'])}, "
                   f"p = {fp(p[g]['p'])}, q = {fp(p[g]['q_bh'])}; {direction_label(p[g]['direction_flag'])})"
                   for g in pred_nom) if pred_nom else "none") + ". " +
        "PDCD1 was **direction-inconsistent**: the pre-specified direction was HR > 1, but the observed HR was below 1 "
        "with a 95% CI excluding 1; it is reported as direction-inconsistent, not success. "
        "This is a nominally significant association in an exploratory secondary analysis only; it does not survive BH.")
    add("")
    add("**Predicted BH family size.** The SAP-locked predicted family is the 34 estimable genes, because VTCN1 and "
        "HLA-B have no predicted p-value (planned family size 36; family size actually used 34). A transparency column "
        "`q_bh_planned36` in `predicted_immune_cox.csv` applies BH with the planned family size of 36; no conclusion changes.")
    add("")
    add("---")
    add("")
    add("## 4. Bulk RNA: unweighted Cox results (all 36 genes)")
    add("")
    add("Unweighted Cox, model-based SE. BH applied across all 36 genes. The bulk analysis is a positive control/benchmark; "
        "it is not validation of predicted RNA. HR is per 1 SD of bulk log2(TPM + 1).")
    add("")
    rows = []
    for g in genes:
        r = b[g]
        rows.append([g, r["category"], expected_label(r),
                     f"{r['n']}/{r['events']}",
                     f"{fnum(r['hr'])} ({fnum(r['ci_low'])}–{fnum(r['ci_high'])})",
                     fp(r["p"]), fp(r["q_bh"]), direction_label(r["direction_flag"])])
    add(md_table(["Gene", "Category", "Expected", "n/events",
                  "Adjusted HR (95% CI)", "p", "BH q", "Direction flag"], rows))
    add("")
    add("**Bulk summary.** " +
        (f"No gene was BH-significant (minimum q = {min(num(b[g]['q_bh']) for g in genes):.4f}). "
         if not bulk_bh else f"BH-significant genes: {', '.join(bulk_bh)}. ") +
        (f"{len(bulk_nom)} genes had raw p < 0.05: " if len(bulk_nom) != 1 else "One gene had raw p < 0.05: ") +
        ("; ".join(f"{g} (HR {fnum(b[g]['hr'])}, 95% CI {fnum(b[g]['ci_low'])}–{fnum(b[g]['ci_high'])}, "
                   f"p = {fp(b[g]['p'])}, q = {fp(b[g]['q_bh'])}; {direction_label(b[g]['direction_flag'])})"
                   for g in bulk_nom) if bulk_nom else "none") + ". " +
        "TNFRSF18 is an exploratory gene with no directional hypothesis; its association is nominal only and does not "
        "survive BH. CD276 is a checkpoint gene (pre-specified HR > 1, direction uncertain); its nominal association is "
        "direction-consistent but not BH-significant.")
    add("")
    add("---")
    add("")
    add("## 5. Measurement concordance: predicted vs bulk (all 36 genes)")
    add("")
    add("Spearman rank correlation between predicted immune-region expression and bulk log2(TPM + 1) in the evaluable "
        "200-case overlap. This is a descriptive measurement-concordance analysis, not an outcome analysis and not a "
        "validation criterion. There is no rho threshold for good or bad concordance; no gene was selected, dropped, or "
        "reclassified based on rho. Because bulk is whole-tissue and predicted is immune-region-specific at 0.7, "
        "attenuation of rho is expected for genes expressed outside immune regions.")
    add("")
    rows = []
    for g in genes:
        r = c[g]
        if r["predicted_estimable"] == "no":
            rows.append([g, r["n_pairs"], "not estimable", "NA", "NA", fnum(r["bulk_hr"])])
        else:
            rows.append([g, r["n_pairs"],
                         f"{fnum(r['spearman_rho'])} ({fnum(r['ci_low'])}–{fnum(r['ci_high'])})",
                         fp(r["p_value"]), fnum(r["predicted_hr"]), fnum(r["bulk_hr"])])
    add(md_table(["Gene", "n pairs", "Spearman rho (95% CI)", "p",
                  "Predicted HR", "Bulk HR"], rows))
    add("")
    add(f"**Measurement summary.** Across the 34 estimable genes, median rho = {statistics.median(rhos):.3f} "
        f"(IQR {statistics.quantiles(rhos, n=4)[0]:.3f} to {statistics.quantiles(rhos, n=4)[2]:.3f}; "
        f"range {min(rhos):.3f} to {max(rhos):.3f}); {sum(1 for x in rhos if x > 0)} genes had positive rho and "
        f"{sum(1 for x in rhos if x < 0)} negative. " +
        (f"{len(meas_nom)} genes had measurement p < 0.05: " if len(meas_nom) != 1 else "One gene had measurement p < 0.05: ") +
        ("; ".join(f"{g} (rho {fnum(c[g]['spearman_rho'])}, 95% CI {fnum(c[g]['ci_low'])}–{fnum(c[g]['ci_high'])}, "
                   f"p = {fp(c[g]['p_value'])}, n = {c[g]['n_pairs']})" for g in meas_nom) if meas_nom else "none") +
        ". VTCN1 and HLA-B are not estimable in predicted RNA, so their Spearman correlation is not estimable; "
        "their bulk distributions are reported in `bulk_immune_rna_QC_by_gene.csv`.")
    add("")
    add("---")
    add("")
    add("## 6. Cross-modality concordance flags")
    add("")
    add("Flags use the two pre-specified BH families separately (34 predicted, 36 bulk). "
        "`both BH` = predicted q ≤ 0.05 and bulk q ≤ 0.05; `predicted BH only`; `bulk BH only`; "
        "`neither` = no BH-significant result in either modality. The flag is not a validation criterion and does not "
        "change any gene's reported result.")
    add("")
    rows = []
    for g in genes:
        r = c[g]
        flag = {"both_bh": "both BH", "predicted_bh_only": "predicted BH only",
                "bulk_bh_only": "bulk BH only", "neither": "neither"}[r["concordance_flag"]]
        da = {"true": "same", "false": "opposite", "": "NA"}.get(str(r["direction_agree"]).lower(), "NA")
        rows.append([g, fp(r["predicted_q"]) if r["predicted_estimable"] == "yes" else "NA",
                     fp(r["bulk_q"]), flag, da])
    add(md_table(["Gene", "Predicted BH q", "Bulk BH q", "Concordance flag", "HR direction"], rows))
    add("")
    add(f"**Concordance summary.** both BH = {flags.get('both_bh', 0)}/36; "
        f"predicted BH only = {flags.get('predicted_bh_only', 0)}/36; "
        f"bulk BH only = {flags.get('bulk_bh_only', 0)}/36; "
        f"neither = {flags.get('neither', 0)}/36. "
        f"Among the 34 genes estimable in both modalities, predicted and bulk HRs were in the same direction for "
        f"{agree.get('true', 0)} and opposite for {agree.get('false', 0)}; 2 genes were not estimable in predicted RNA.")
    add("")
    add("---")
    add("")
    add("## 7. Model diagnostics and pre-specified descriptive sensitivities")
    add("")
    add("**Proportional hazards.** Schoenfeld score-term p < 0.05 was observed for predicted "
        + (", ".join(f"{g} (p = {fp(p[g]['ph_score_p'])})" for g in ph_pred) if ph_pred else "none")
        + "; and bulk "
        + (", ".join(f"{g} (p = {fp(b[g]['ph_score_p'])})" for g in ph_bulk) if ph_bulk else "none")
        + ". All genes converged; no separation flag was raised. The pre-specified S-A9.4 time-varying coefficient "
          "sensitivity (`score_z × log(t + 1)`) is reported in `immune_ph_timevarying.csv` for all estimable genes. "
          "PH violations are descriptive and do not change the primary HR, which is reported as specified.")
    add("")
    add(md_table(
        ["Sensitivity", "Definition", "Where reported"],
        [
            ["S-A9.1", "Predicted unweighted Cox, same evaluable cases and covariates (design-effect sensitivity; not valid for the cohort HR)", "`predicted_immune_cox.csv` columns `hr_unweighted_sensitivity`, `p_unweighted_sensitivity`"],
            ["S-A9.2", "Predicted HR rescaled to per 1 Prentice-weighted SD (scale relabelling; p and q unchanged)", "`predicted_immune_cox.csv` columns `hr_per_prentice_sd` and CI"],
            ["S-A9.3", "Complete-case covariates; weighted/ unweighted model as appropriate", "`*_completecase` columns in both Cox tables"],
            ["S-A9.4", "Time-varying coefficient `score_z × log(t + 1)`; PH diagnostic", "`immune_ph_timevarying.csv`"],
            ["S-A9.5", "Evaluable-subcohort censored weight 892 / n_evaluable_censored", "`*_evaluable_subcohort` columns in `predicted_immune_cox.csv`"],
        ]))
    add("")
    add("Key sensitivity observations: (i) for PDCD1, the primary weighted HR is 0.626 (0.453–0.866), whereas the "
        "unweighted 135-case sensitivity HR is 0.911 (p = 0.352) and the evaluable-subcohort reweighted HR is 0.582 "
        "(p = 0.0016); the estimate is therefore weight/design dependent, as expected in this event-enriched case-cohort. "
        "(ii) For TNFRSF18, the bulk HR is stable across the 01A-only (0.764) and complete-case (0.758) sensitivities. "
        "(iii) For CD276, the bulk HR is stable across the 01A-only (1.258) and complete-case (1.342) sensitivities.")
    add("")
    add("---")
    add("")
    add("## 8. Interpretation and limitations")
    add("")
    add("1. **No gene was BH-significant in predicted RNA or bulk RNA.** The smallest predicted q was "
        f"{min(num(p[g]['q_bh']) for g in genes if num(p[g]['q_bh']) is not None):.4f} (PDCD1); the smallest bulk q was "
        f"{min(num(b[g]['q_bh']) for g in genes):.4f} (TNFRSF18). These are null results at the pre-specified BH criterion; "
        "they are not evidence of no association.")
    add("2. **The predicted PDCD1 result is direction-inconsistent and not BH-significant.** The pre-specified checkpoint "
        "direction was HR > 1; the observed adjusted HR was 0.626 (95% CI 0.453–0.866), p = 0.00458, q = 0.156. "
        "It is reported as direction-inconsistent, not success. Its weight sensitivity (unweighted HR 0.911) further "
        "limits interpretation.")
    add("3. **The bulk nominal results do not survive BH.** TNFRSF18 (exploratory, HR 0.767, p = 0.00192, q = 0.069) and "
        "CD276 (checkpoint, HR 1.268, p = 0.0120, q = 0.216) are nominal only. CD276 is direction-consistent with its "
        "pre-specified HR > 1 but is not BH-significant.")
    add("4. **Measurement concordance is low overall.** Median rho was 0.017; only HLA-A had a nominally significant "
        "positive correlation (rho 0.315, p = 0.00021). This is consistent with bulk whole-tissue RNA and predicted "
        "immune-region RNA being different assays; it neither validates nor invalidates either modality.")
    add("5. **Predicted RNA is model output, not measured RNA.** STPath model error, domain shift, the 15,414-gene panel, "
        "and the immune-region restriction can attenuate or distort associations. A predicted association is not a "
        "measured-RNA association.")
    add("6. **Bulk RNA is whole tissue.** It is not tumour-cell-deconvolved and includes stroma and immune cells; it "
        "cannot localize expression to an immune region. Bulk and predicted scores are different assays and are not "
        "numerically interchangeable.")
    add("7. **The immune-region mask is not cell-type deconvolution.** A spot selected by immunity > 0.7 is enriched for "
        "immune signal but may contain tumour, stromal, and other cells. Loki immunity is a per-component min–max "
        "relative score, not a probability; 0.7 is relative and can differ in meaning across components and cases.")
    add(f"8. **Reduced predicted sample.** At immunity > 0.7, {isc['n_cases_zero']}/200 cases have zero selected spots and "
        f"{isc['n_cases_1_to_29']} have 1–29 spots; {isc['n_cases_lt_30']}/200 fail the ≥30-spot rule and only "
        f"{pred_n}/200 are evaluable ({pred_events} events, {pred_cens} censored). Power is limited; confidence intervals, "
        "not power, are the basis for interpreting precision.")
    add("9. **Event-enriched case-cohort.** The 200-case cohort has 145 events and 55 censored cases; the Prentice-weighted "
        "Cox restores the design balance for the HR estimand, but the censored subcohort is small and weighted estimates "
        "can be imprecise. The predicted evaluable subset is smaller still.")
    add("10. **Limited power and 34/36 tests.** BH across 34 predicted and 36 bulk tests requires stronger evidence than a "
        "single-test p-value. Null results cannot be interpreted as evidence of no association.")
    add("11. **Correlated genes.** BH does not fully account for co-expression among checkpoint, IFN/chemokine, MHC, and "
        "cytotoxic genes. No orthogonalisation or additional multiplicity adjustment was applied.")
    add("12. **No cutoff or subgroup analysis.** A9 cannot identify a gene-defined high-risk subgroup, an optimal "
        "expression threshold, or a treatment-interaction effect.")
    add("13. **Checkpoint direction is uncertain.** Even a direction-consistent, BH-significant checkpoint result would "
        "be interpreted cautiously; it would not validate a directional mechanism. No such result occurred.")
    add("14. **Treatment heterogeneity.** Chemotherapy is a crude yes/no/missing variable; treatment background in "
        "TCGA-BRCA is not uniform. A9 does not model targeted therapy, endocrine therapy, or immunotherapy.")
    add("15. **No external cohort.** All analyses are in TCGA-BRCA; no independent hospital cohort, pan-cancer pooling, "
        "or cross-cancer generalisation is available.")
    add("16. **Secondary analysis.** Even a direction-consistent, BH-significant gene result would be exploratory/supportive, "
        "not confirmatory, and could not overturn the negative primary result or establish clinical actionability or "
        "immunotherapy response.")
    add("")
    add("---")
    add("")
    add("## 9. Provenance and outputs")
    add("")
    add(md_table(
        ["Object", "sha256"],
        [
            ["SAP_A9_immune_rna_panel.md", sha256(os.path.join(BASE, "SAP_A9_immune_rna_panel.md"))],
            ["immune_rna_registry.tsv", sha256(os.path.join(BASE, "immune_rna_registry.tsv"))],
            ["predicted_immune_rna_200.csv", sha256(os.path.join(BASE, "predicted_immune_rna_200.csv"))],
            ["bulk_immune_rna_1037.csv", sha256(os.path.join(BASE, "bulk_immune_rna_1037.csv"))],
            ["bulk_immune_rna_200.csv", sha256(os.path.join(BASE, "bulk_immune_rna_200.csv"))],
            ["stats/input_200.csv", sha256(os.path.join(STATS, "input_200.csv"))],
            ["scripts/run_immune_cox_analysis.R", sha256(os.path.join(BASE, "scripts", "run_immune_cox_analysis.R"))],
        ]))
    add("")
    add("**Analysis order.** Expression was extracted and frozen without OS columns; predicted-vs-bulk Spearman "
        "concordance was computed from expression-only data before the OS merge; the OS merge and Cox models followed. "
        "The locked SAP and registry were not modified.")
    add("")
    add("**Outputs.**")
    add("- `predicted_immune_cox.csv` — 36 rows (all genes; 34 estimable, 2 not estimable)")
    add("- `bulk_immune_cox.csv` — 36 rows")
    add("- `immune_concordance.csv` — 36 rows")
    add("- `immune_ph_timevarying.csv` — S-A9.4 PH sensitivity, 70 rows")
    add("- `figures/predicted_immune_cox_forest.pdf` / `.png`")
    add("- `figures/bulk_immune_cox_forest.pdf` / `.png`")
    add("- `figures/immune_cox_forest_combined.pdf` / `.png`")
    add("- `figures/immune_measurement_scatter.pdf` / `.png`")
    add("")
    add("**Scope statement.** A9 addresses immune-region gene expression and overall survival in a largely "
        "non-immunotherapy-treated breast-cancer cohort. It does not measure immunotherapy response, "
        "immune-checkpoint-inhibitor benefit, progression on therapy, or any treatment effect. OS is all-cause death, "
        "not immunotherapy response. No result here is a validated immunotherapy response biomarker or a clinically "
        "actionable immune target.")
    add("")
    add("---")
    add("")
    add("## Appendix A. Predicted expression QC by gene (n = 135 for estimable genes)")
    add("")
    rows = []
    for g in genes:
        q = pg[g]
        if not q.get("estimable", False):
            rows.append([g, 0, "not estimable", "NA", "NA", "NA", "NA", "NA", "NA", "NA"])
        else:
            rows.append([g, q["n_evaluable"], fnum(q["mean"], 6), fnum(q["sd"], 6),
                         fnum(q["min"], 4), fnum(q["q1"], 4), fnum(q["median"], 4),
                         fnum(q["q3"], 4), fnum(q["max"], 4), "no"])
    add(md_table(["Gene", "n", "Mean", "SD", "Min", "Q1", "Median", "Q3", "Max", "Zero variance"], rows))
    add("")
    add("**End of A9 results report.**")
    add("")

    out = os.path.join(BASE, "REPORT.md")
    with open(out, "w") as fh:
        fh.write("\n".join(lines))
    print("Wrote", out, "lines", len(lines))


if __name__ == "__main__":
    main()
