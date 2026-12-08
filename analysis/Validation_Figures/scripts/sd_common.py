#!/usr/bin/env python3
"""Shared helpers for building the three-figure source-data CSVs.

Reads existing result tables only; never modifies them.
"""
import csv
import math
import os

import numpy as np

ROOT = "/path/to/histoviriomics/analysis"
VF = os.path.join(ROOT, "Validation_Figures")
OUT = os.path.join(VF, "source_data")
SUP = os.path.join(OUT, "supplementary")

# ---------------------------------------------------------------- source paths
P = {
    # Figure 1 / RNA
    "gene_metrics": os.path.join(ROOT, "R1.1_Xenium_validation/results/per_gene_rna_metrics.csv"),
    "rna_null": os.path.join(ROOT, "R1.1_Xenium_validation/results/rna_permutation_null.csv"),
    "rna_emp_p": os.path.join(ROOT, "R1.1_Xenium_validation/results/rna_per_gene_empirical_p.csv"),
    "rna_group": os.path.join(ROOT, "R1.1_Xenium_validation/results/rna_group_summary.csv"),
    "rna_npz": os.path.join(ROOT, "R1.1_Xenium_validation/results/rna_plot_arrays.npz"),
    "regional": os.path.join(ROOT, "R1.1_Xenium_validation/results/regional_five_metrics.csv"),
    "atera_multi": os.path.join(ROOT, "Atera_validation/results/atera_multi_sample_summary.csv"),
    "atera_breast": os.path.join(ROOT, "Atera_validation/results/atera_per_gene_rna_metrics.csv"),
    "atera_cervical": os.path.join(ROOT, "Atera_validation/results/WTA_Preview_FFPE_Cervical_Cancer_per_gene_rna_metrics.csv"),
    "atera_crc": os.path.join(ROOT, "Atera_validation/results/Atera_CRC_per_gene_rna_metrics.csv"),
    "rna_de_metrics": os.path.join(ROOT, "R2.5_validation/de_concordance/rna_de_metrics.csv"),
    "rna_de_full": os.path.join(ROOT, "R2.5_validation/de_concordance/rna_de_full.csv"),
    "rna_de_top": os.path.join(ROOT, "R2.5_validation/de_concordance/rna_de_top_genes.csv"),
    "path_breast": os.path.join(ROOT, "R1.8_uncertainty/atera_pathway_fullmap/per_pathway_metrics_WTA_Preview_FFPE_Breast_Cancer.csv"),
    "path_cervical": os.path.join(ROOT, "R1.8_uncertainty/atera_pathway_fullmap/per_pathway_metrics_WTA_Preview_FFPE_Cervical_Cancer.csv"),
    "path_crc": os.path.join(ROOT, "R1.8_uncertainty/atera_pathway_fullmap/per_pathway_metrics_Atera_CRC.csv"),
    "path_summary": os.path.join(ROOT, "R1.8_uncertainty/atera_pathway_fullmap/summary.json"),
    "target_conc": os.path.join(ROOT, "R2.5_validation/drug_targets/target_concordance.csv"),
    "target_pred": os.path.join(ROOT, "R2.5_validation/drug_targets/predicted_target_cox.csv"),
    "target_bulk": os.path.join(ROOT, "R2.5_validation/drug_targets/bulk_target_cox.csv"),
    "target_cindex": os.path.join(ROOT, "R2.5_validation/drug_targets/target_cindex.csv"),
    # Figure 2 / protein
    "protein_metrics": os.path.join(ROOT, "R1.1_Xenium_validation/results/per_protein_metrics_official.csv"),
    "protein_morph": os.path.join(ROOT, "R1.1_Xenium_validation/results/per_protein_metrics_morphology.csv"),
    "protein_npz": os.path.join(ROOT, "R1.1_Xenium_validation/results/protein_plot_arrays.npz"),
    "protein_de_metrics": os.path.join(ROOT, "R2.5_validation/de_concordance/protein_de_metrics.csv"),
    "protein_de_full": os.path.join(ROOT, "R2.5_validation/de_concordance/protein_de_full.csv"),
    "protein_de_channels": os.path.join(ROOT, "R2.5_validation/de_concordance/protein_de_channels.csv"),
    "pp_cox": os.path.join(ROOT, "R2.5_validation/protein_panel/panel_cox_results.csv"),
    "pp_cindex": os.path.join(ROOT, "R2.5_validation/protein_panel/panel_cindex.csv"),
    "pp_cindex_cov": os.path.join(ROOT, "R2.5_validation/protein_panel/panel_cindex_covariate_only.csv"),
    "per_channel": os.path.join(ROOT, "R2.5_validation/protein_panel/per_channel/per_channel_results.csv"),
    "remaining": os.path.join(ROOT, "R2.5_validation/protein_panel/per_channel_remaining/remaining_results.csv"),
    "ph7_cox": os.path.join(ROOT, "R2.5_validation/protein_panel/PH7/ph7_cox_results.csv"),
    "ph7_cindex": os.path.join(ROOT, "R2.5_validation/protein_panel/PH7/ph7_cindex.csv"),
    "ph7_rppa": os.path.join(ROOT, "R2.5_validation/protein_panel/PH7/ph7_rppa_comparison.csv"),
    "ph7_scores": os.path.join(ROOT, "R2.5_validation/protein_panel/PH7/ph7_scores.csv"),
    "ph7_context": os.path.join(ROOT, "R2.5_validation/protein_panel/PH7/ph7_rppa_positive_control_context.csv"),
    "rppa_case": os.path.join(ROOT, "R2.5_validation/protein_panel/rppa_immune_score.csv"),
    # Figure 3 / coupling + clinical + sensitivity
    "coup_pair": os.path.join(ROOT, "R1.1_Xenium_validation/results/coupling_per_pair.csv"),
    "coup_random": os.path.join(ROOT, "R1.1_Xenium_validation/results/coupling_random_control.csv"),
    "coup_global": os.path.join(ROOT, "R1.1_Xenium_validation/results/coupling_global_correlations.csv"),
    "coup_regional": os.path.join(ROOT, "R1.1_Xenium_validation/results/coupling_global_region_correlations.csv"),
    "coup_diag": os.path.join(ROOT, "R1.1_Xenium_validation/results/coupling_diagnostics.csv"),
    "coup_null": os.path.join(ROOT, "R1.1_Xenium_validation/results/coupling_null.csv"),
    "coup_region": os.path.join(ROOT, "R1.1_Xenium_validation/results/coupling_region_concordance.csv"),
    "prop_summary": os.path.join(ROOT, "R1.8_uncertainty/propagation_fullmap/propagation_summary.json"),
    "atten_breast": os.path.join(ROOT, "R1.8_uncertainty/propagation_fullmap/pathway_correlation_attenuation_WTA_Preview_FFPE_Breast_Cancer.csv"),
    "atten_cervical": os.path.join(ROOT, "R1.8_uncertainty/propagation_fullmap/pathway_correlation_attenuation_WTA_Preview_FFPE_Cervical_Cancer.csv"),
    "atten_crc": os.path.join(ROOT, "R1.8_uncertainty/propagation_fullmap/pathway_correlation_attenuation_Atera_CRC.csv"),
    "model_results": os.path.join(ROOT, "R2.5_validation/stats/results_200/model_results.csv"),
    "bulk_control": os.path.join(ROOT, "R2.5_validation/spot_set_comparison/bulk_positive_control.csv"),
    "cox_sensitivity": os.path.join(ROOT, "R2.5_validation/spot_set_comparison/cox_sensitivity.csv"),
    "sig_panel": os.path.join(ROOT, "R2.5_validation/signature_panel/panel_cox_results.csv"),
    "imm_pred": os.path.join(ROOT, "R2.5_validation/immune_rna_panel/predicted_immune_cox.csv"),
    "imm_bulk": os.path.join(ROOT, "R2.5_validation/immune_rna_panel/bulk_immune_cox.csv"),
    "thr_summary": os.path.join(ROOT, "R1.3_sensitivity/r_threshold/results/summary_by_threshold.csv"),
    "thr_pair_agree": os.path.join(ROOT, "R1.3_sensitivity/r_threshold/results/per_pair_agreement_summary.csv"),
    "thr_pair_class": os.path.join(ROOT, "R1.3_sensitivity/r_threshold/results/per_pair_class_fraction_summary.csv"),
    "k_agg": os.path.join(ROOT, "R1.3_sensitivity/k_sweep/results/aggregate_by_k.csv"),
    "k_key": os.path.join(ROOT, "R1.3_sensitivity/k_sweep/results/aggregate_key_table.csv"),
    "k_major": os.path.join(ROOT, "R1.3_sensitivity/k_sweep/results/majority_transition_by_k.csv"),
    "xen_cont": os.path.join(ROOT, "R1.3_sensitivity/xenium_perf/results/continuous_concordance_summary.csv"),
    "xen_grid": os.path.join(ROOT, "R1.3_sensitivity/xenium_perf/results/performance_grid.csv"),
    "xen_five": os.path.join(ROOT, "R1.3_sensitivity/xenium_perf/results/five_class_agreement_by_k_t.csv"),
    "density": os.path.join(ROOT, "R1.3_sensitivity/cell_density/density_quartile_summary.csv"),
    "wasserstein": os.path.join(ROOT, "R1.3_sensitivity/wasserstein_coupling/wasserstein_coupling_xenium_summary.csv"),
}

BASE = ["figure", "panel", "unit_type", "unit_id", "unit_label", "group", "x", "y",
        "metric", "value", "ci_low", "ci_high", "n", "status", "source_file", "note"]


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def fnum(v):
    try:
        x = float(v)
        if math.isnan(x) or math.isinf(x):
            return None
        return x
    except (TypeError, ValueError):
        return None


def med(vals):
    vals = [float(v) for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not vals:
        return None
    vals = sorted(vals)
    n = len(vals)
    if n % 2:
        return vals[n // 2]
    return 0.5 * (vals[n // 2 - 1] + vals[n // 2])


def fmt(v):
    if v is None:
        return "NA"
    if isinstance(v, (bool, np.bool_)):
        return "TRUE" if bool(v) else "FALSE"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        x = float(v)
        if math.isnan(x) or math.isinf(x):
            return "NA"
        return repr(x)
    s = str(v).strip()
    if s == "" or s.lower() in ("nan", "none", "null"):
        return "NA"
    return s


def R(**kw):
    d = {k: "NA" for k in BASE}
    d.update(kw)
    return d


def write_csv(path, rows, extra_order=()):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    keys = list(BASE)
    for k in extra_order:
        if k not in keys:
            keys.append(k)
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: fmt(r.get(k)) for k in keys})
    print("wrote", path, len(rows), "rows", len(keys), "cols")


def write_generic(path, rows, keys):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: fmt(r.get(k)) for k in keys})
    print("wrote", path, len(rows), "rows", len(keys), "cols")


def rankdata(a):
    a = np.asarray(a, dtype=float)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=float)
    ranks[order] = np.arange(1, len(a) + 1)
    sa = a[order]
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sa[j + 1] == sa[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    return ranks


def spearman(a, b):
    ra = rankdata(a)
    rb = rankdata(b)
    return float(np.corrcoef(ra, rb)[0, 1])


def pearson(a, b):
    return float(np.corrcoef(np.asarray(a, float), np.asarray(b, float))[0, 1])


def bin_centres(which="rna"):
    z = np.load(P["rna_npz"], allow_pickle=True)
    xy = z["xy"]
    bins = z["bins"]
    return {int(b): (float(xy[bins == b, 0].mean()), float(xy[bins == b, 1].mean()))
            for b in np.unique(bins)}
