#!/usr/bin/env python3
"""Refresh pathway source tables after the 80-pathway production-dictionary run.

Only the pathway-dependent source CSVs are rewritten:
  Fig1_F_pathway_metrics.csv
  Fig1_F_pathway_validation_summary.csv
  Fig3_F_pathway_uncertainty.csv
  FigS6_attenuation_pairs_*.csv (via build_supplementary, optional)

The other Fig1/Fig3 source CSVs are untouched.  Figure renderers are rerun
separately.
"""
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sd_common
from sd_common import OUT, R, write_csv

ROOT = "/path/to/histoviriomics/analysis"
FULL = os.path.join(ROOT, "R1.8_uncertainty/atera_pathway_fullmap")
PROP = os.path.join(ROOT, "R1.8_uncertainty/propagation_fullmap")

CANCERS = {
    "Breast": ("WTA_Preview_FFPE_Breast_Cancer",
               os.path.join(FULL, "per_pathway_metrics_WTA_Preview_FFPE_Breast_Cancer.csv")),
    "Cervical": ("WTA_Preview_FFPE_Cervical_Cancer",
                 os.path.join(FULL, "per_pathway_metrics_WTA_Preview_FFPE_Cervical_Cancer.csv")),
    "CRC": ("Atera_CRC", os.path.join(FULL, "per_pathway_metrics_Atera_CRC.csv")),
}

# ---------------------------------------------------------------- Fig1 F
rows = []
for cancer, (_, path) in CANCERS.items():
    p = pd.read_csv(path)
    p.insert(0, "figure", "F1")
    p.insert(1, "panel", "F")
    p.insert(2, "unit_type", "cancer_pathway")
    p.insert(3, "unit_id", cancer + "|" + p.pathway)
    p.insert(4, "unit_label", p.pathway)
    p.insert(5, "group", cancer)
    p.insert(6, "n", p.n_spots)
    p.insert(7, "status", "exploratory")
    p.insert(8, "source_file", path)
    p.insert(9, "note",
             "AUCell top 5% of shared genes, equal weights; spot-level "
             "Spearman; one sample per cancer; cancers not pooled; BH not applied")
    keep = ["figure", "panel", "unit_type", "unit_id", "unit_label", "group",
            "n", "status", "source_file", "note", "sample", "pathway",
            "n_overlap_genes", "n_spots", "measurable", "spearman",
            "spearman_ci_lo", "spearman_ci_hi", "pearson", "icc_2_1",
            "calib_slope", "resid_sd_raw", "resid_sd_calib",
            "mean_diff_pred_minus_meas", "rmse_raw"]
    rows.append(p[keep])
f = pd.concat(rows, ignore_index=True)
assert len(f) == 240, len(f)
write_csv(os.path.join(OUT, "Fig1_F_pathway_metrics.csv"), f.to_dict("records"))

# ---------------------------------------------------------------- Fig1 F summary
ps = json.load(open(os.path.join(FULL, "summary.json")))
srows = []
for cancer, (key, _) in CANCERS.items():
    s = ps["samples"][key]
    srows.append({
        "figure": "F1", "panel": "F", "unit_type": "pathway_summary",
        "unit_id": cancer, "unit_label": cancer, "group": cancer,
        "n": s["n_pathways_measurable"], "status": "exploratory",
        "source_file": os.path.join(FULL, "summary.json"),
        "note": "cancer-level summary; cancers not pooled",
        "cancer": cancer, "n_pathways_evaluable": s["n_pathways_evaluable"],
        "n_pathways_measurable": s["n_pathways_measurable"],
        "spearman_median": s["spearman"]["median"],
        "spearman_q25": s["spearman"]["q25"],
        "spearman_q75": s["spearman"]["q75"],
        "frac_ci_lo_gt_0": s["frac_ci_lo_gt_0"],
        "pseudobulk_spearman": s["pseudobulk_pathway_spearman"],
        "pseudobulk_pearson": s["pseudobulk_pathway_pearson"],
        "calib_slope_median": s["calib_slope"]["median"],
        "resid_sd_over_measured_sd":
            ps["error_model"][key]["median_resid_sd_over_measured_sd"]})
write_csv(os.path.join(OUT, "Fig1_F_pathway_validation_summary.csv"), srows)

# ---------------------------------------------------------------- Fig3 F
# Point sd_common at the new run, then reuse the canonical builder.
sd_common.P["path_summary"] = os.path.join(FULL, "summary.json")
sd_common.P["prop_summary"] = os.path.join(PROP, "propagation_summary.json")
sd_common.P["atten_breast"] = os.path.join(
    PROP, "pathway_correlation_attenuation_WTA_Preview_FFPE_Breast_Cancer.csv")
sd_common.P["atten_cervical"] = os.path.join(
    PROP, "pathway_correlation_attenuation_WTA_Preview_FFPE_Cervical_Cancer.csv")
sd_common.P["atten_crc"] = os.path.join(
    PROP, "pathway_correlation_attenuation_Atera_CRC.csv")

import build_fig3  # noqa: E402  (import after patching P)

build_fig3.fig3_f()
print("refreshed Fig1_F_* and Fig3_F_* source tables")
