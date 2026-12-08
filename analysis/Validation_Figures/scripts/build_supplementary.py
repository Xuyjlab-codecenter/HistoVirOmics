#!/usr/bin/env python3
"""Export full (untruncated) supplementary tables for the three figures."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sd_common import OUT, P, SUP, read, write_generic

FIG = "Supplementary"


def export(src, name, fig, panel, status, extra=None):
    rr = read(src)
    extra = extra or {}
    keys = ["figure", "panel", "status", "source_file"] + list(extra.keys()) + list(rr[0].keys())
    rows = []
    for r in rr:
        row = {"figure": fig, "panel": panel, "status": status, "source_file": src}
        row.update(extra)
        row.update(r)
        rows.append(row)
    write_generic(os.path.join(SUP, name), rows, keys)


def stack(items, name, fig, panel, status, label_col):
    rows = []
    keys = ["figure", "panel", "status", "source_file", label_col]
    for label, src in items:
        rr = read(src)
        for k in rr[0].keys():
            if k not in keys:
                keys.append(k)
        for r in rr:
            row = {"figure": fig, "panel": panel, "status": status,
                   "source_file": src, label_col: label}
            row.update(r)
            rows.append(row)
    write_generic(os.path.join(SUP, name), rows, keys)


if __name__ == "__main__":
    # S1: permutation null
    export(P["rna_null"], "FigS1_RNA_permutation_null_full.csv", "S1", "S1", "validated")
    export(P["rna_emp_p"], "FigS1_RNA_per_gene_empirical_p_full.csv", "S1", "S1", "validated")

    # S2: cross-sample per-gene Atera tables
    export(P["atera_breast"], "FigS2_Atera_breast_per_gene.csv", "S2", "S2", "exploratory")
    export(P["atera_cervical"], "FigS2_Atera_cervical_per_gene.csv", "S2", "S2", "exploratory")
    export(P["atera_crc"], "FigS2_Atera_CRC_per_gene.csv", "S2", "S2", "exploratory")
    export(P["atera_multi"], "FigS2_Atera_multi_sample_summary.csv", "S2", "S2", "exploratory")

    # S3: full pathway table
    stack([("Breast", P["path_breast"]), ("Cervical", P["path_cervical"]),
           ("CRC", P["path_crc"])],
          "FigS3_pathway_per_pathway_full.csv", "S3", "S3", "exploratory", "cancer")

    # S4: protein metrics official + morphology
    stack([("official", P["protein_metrics"]), ("morphology", P["protein_morph"])],
          "FigS4_protein_per_channel_official_and_morphology.csv", "S4", "S4",
          "validated", "metric_set")

    # S5: protein clinical full tables
    export(P["pp_cox"], "FigS5_protein_panel_cox_all_analyses.csv", "S5", "S5", "not_supported")
    stack([("panel_cindex", P["pp_cindex"]),
           ("panel_cindex_covariate_only", P["pp_cindex_cov"])],
          "FigS5_protein_panel_cindex_all.csv", "S5", "S5", "not_supported", "table")
    export(P["per_channel"], "FigS5_per_channel_cox_full.csv", "S5", "S5", "exploratory")
    export(P["remaining"], "FigS5_remaining_channels_cox_full.csv", "S5", "S5", "exploratory")
    export(P["ph7_cox"], "FigS5_PH7_cox_all.csv", "S5", "S5", "not_supported")

    # S5 extra: per-case PH7 vs RPPA scatter (panel H inset)
    scores = read(P["ph7_scores"])
    rppa = {r["case_submitter_id"]: r for r in read(P["rppa_case"])}
    rows = []
    for s in scores:
        rr = rppa.get(s["case"], {})
        rz = rr.get("rppa_immune_hot_score_z", "NA")
        in_comp = (s["estimable"] == "TRUE" and rz not in ("", "NA", None))
        rows.append({
            "figure": "S5", "panel": "S5", "status": "not_supported",
            "source_file": P["ph7_scores"] + ";" + P["rppa_case"],
            "threshold": s["threshold"], "case": s["case"],
            "component": s["component"], "n_patches": s["n_patches"],
            "ph7": s["PH7"], "ph7_estimable": s["estimable"],
            "rppa_z": rz,
            "rppa_3ch_z": rr.get("rppa_immune_hot_score_3ch_z", "NA"),
            "in_rppa": ("TRUE" if rr else "FALSE"),
            "in_comparison": ("TRUE" if in_comp else "FALSE"),
            "note": "descriptive per-case scatter; PH7 is null; RPPA is a partial control only",
        })
    write_generic(
        os.path.join(SUP, "FigS5_PH7_RPPA_scatter_pairs.csv"), rows,
        ["figure", "panel", "status", "source_file", "threshold", "case",
         "component", "n_patches", "ph7", "ph7_estimable", "rppa_z",
         "rppa_3ch_z", "in_rppa", "in_comparison", "note"])

    # S6: pathway uncertainty
    export(P["atten_breast"], "FigS6_attenuation_pairs_breast.csv", "S6", "S6", "exploratory", {"cancer": "Breast"})
    export(P["atten_cervical"], "FigS6_attenuation_pairs_cervical.csv", "S6", "S6", "exploratory", {"cancer": "Cervical"})
    export(P["atten_crc"], "FigS6_attenuation_pairs_CRC.csv", "S6", "S6", "exploratory", {"cancer": "CRC"})
    stack([("Breast", os.path.join("/path/to/histoviriomics/analysis/R1.8_uncertainty/propagation_fullmap",
                                   "pathway_score_ci_WTA_Preview_FFPE_Breast_Cancer.csv")),
           ("Cervical", os.path.join("/path/to/histoviriomics/analysis/R1.8_uncertainty/propagation_fullmap",
                                     "pathway_score_ci_WTA_Preview_FFPE_Cervical_Cancer.csv")),
           ("CRC", os.path.join("/path/to/histoviriomics/analysis/R1.8_uncertainty/propagation_fullmap",
                                "pathway_score_ci_Atera_CRC.csv"))],
          "FigS6_pathway_score_ci_full.csv", "S6", "S6", "exploratory", "cancer")

    # S7: threshold / neighbourhood sensitivity
    export(P["thr_summary"], "FigS7_threshold_summary_by_threshold_full.csv", "S7", "S7", "exploratory")
    export(P["thr_pair_agree"], "FigS7_threshold_per_pair_agreement_full.csv", "S7", "S7", "exploratory")
    export(P["thr_pair_class"], "FigS7_threshold_per_pair_class_fraction_full.csv", "S7", "S7", "exploratory")
    export(P["k_agg"], "FigS7_k_sweep_aggregate_by_k_full.csv", "S7", "S7", "exploratory")
    export(P["k_key"], "FigS7_k_sweep_key_table_full.csv", "S7", "S7", "exploratory")
    export(P["k_major"], "FigS7_k_sweep_majority_transition_full.csv", "S7", "S7", "exploratory")
    export(P["xen_cont"], "FigS7_xenium_continuous_concordance_full.csv", "S7", "S7", "exploratory")
    export(P["xen_grid"], "FigS7_xenium_performance_grid_full.csv", "S7", "S7", "exploratory")
    export(P["xen_five"], "FigS7_xenium_five_class_agreement_full.csv", "S7", "S7", "exploratory")
    export(P["density"], "FigS7_cell_density_quartile_full.csv", "S7", "S7", "exploratory")
    export(P["wasserstein"], "FigS7_wasserstein_pilot_full.csv", "S7", "S7", "exploratory")

    # S8: clinical full tables
    export(P["model_results"], "FigS8_primary_clinical_models_full.csv", "S8", "S8", "not_supported")
    export(P["sig_panel"], "FigS8_signature_panel_cox_full.csv", "S8", "S8", "exploratory")
    stack([("predicted", P["imm_pred"]), ("bulk", P["imm_bulk"])],
          "FigS8_immune_rna_cox_full.csv", "S8", "S8", "not_supported", "modality")
    stack([("predicted", P["target_pred"]), ("bulk", P["target_bulk"])],
          "FigS8_drug_target_cox_full.csv", "S8", "S8", "not_supported", "modality")
    export(P["target_conc"], "FigS8_target_concordance_full.csv", "S8", "S8", "not_supported")
    export(P["target_cindex"], "FigS8_target_cindex_full.csv", "S8", "S8", "exploratory")
    export(P["cox_sensitivity"], "FigS8_spot_set_cox_sensitivity_full.csv", "S8", "S8", "exploratory")
    export(P["rppa_case"], "FigS8_rppa_immune_score_per_case.csv", "S8", "S8", "exploratory")

    # S9: coupling full tables
    export(P["coup_pair"], "FigS9_coupling_per_pair_full.csv", "S9", "S9", "not_supported")
    export(P["coup_random"], "FigS9_coupling_random_control_full.csv", "S9", "S9", "validated")
    stack([("global", P["coup_global"]), ("regional", P["coup_regional"])],
          "FigS9_coupling_global_region_full.csv", "S9", "S9", "exploratory", "level")
    export(P["coup_diag"], "FigS9_coupling_diagnostics_full.csv", "S9", "S9", "exploratory")
    export(P["coup_null"], "FigS9_coupling_null_full.csv", "S9", "S9", "exploratory")
    export(P["coup_region"], "FigS9_coupling_region_concordance_full.csv", "S9", "S9", "exploratory")

    # S10: DE full tables
    export(P["rna_de_full"], "FigS10_RNA_DE_full.csv", "S10", "S10", "validated")
    export(P["protein_de_full"], "FigS10_protein_DE_full.csv", "S10", "S10", "exploratory")
    export(P["rna_de_top"], "FigS10_RNA_DE_top_genes.csv", "S10", "S10", "validated")
    export(P["protein_de_channels"], "FigS10_protein_DE_channels.csv", "S10", "S10", "exploratory")

    # S11: full per-unit metric tables
    export(P["gene_metrics"], "FigS11_RNA_per_gene_full.csv", "S11", "S11", "validated")
    export(P["protein_metrics"], "FigS11_protein_per_channel_full.csv", "S11", "S11", "validated")
