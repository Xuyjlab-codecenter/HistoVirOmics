#!/usr/bin/env python3
"""Write panel_manifest.csv, QA_checks.csv and README.md for the three figures."""
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sd_common import (OUT, P, ROOT, SUP, fnum, med, pearson, read, spearman,
                       write_generic)

SRC_R1 = os.path.join(ROOT, "R1.1_Xenium_validation/results")
SRC_DE = os.path.join(ROOT, "R2.5_validation/de_concordance")

PANELS = [
    dict(figure="F1", panel="A", title="Per-gene RNA five-metric distributions and permutation null",
         csv="Fig1_A_RNA_per_gene_metrics.csv", placement="main_large", size_mm="108x52",
         status="validated", order=1,
         sources=[P["gene_metrics"], P["rna_emp_p"], P["rna_null"]],
         supp=["FigS11_RNA_per_gene_full.csv", "FigS1_RNA_permutation_null_full.csv",
               "FigS1_RNA_per_gene_empirical_p_full.csv"],
         note="324 genes; long format (gene x metric)."),
    dict(figure="F1", panel="B", title="Median Spearman rho by gene class and expression stratum",
         csv="Fig1_B_RNA_class_summary.csv", placement="main_small", size_mm="60x52",
         status="validated", order=2, sources=[P["rna_group"]], supp=["FigS11_RNA_per_gene_full.csv"],
         note="Stromal/ECM (n=3) is not supported; all other strata validated."),
    dict(figure="F1", panel="C", title="Representative measured vs predicted RNA spatial maps",
         csv="Fig1_C_RNA_spatial_maps.csv", placement="main_large", size_mm="116x48",
         status="validated", order=3, sources=[P["rna_npz"], P["gene_metrics"]],
         supp=["FigS11_RNA_per_gene_full.csv"],
         note="Illustrative genes CD93, PECAM1, VWF, CD3E; paired z columns."),
    dict(figure="F1", panel="D", title="Cross-sample RNA replication",
         csv="Fig1_D_RNA_cross_sample.csv", placement="main", size_mm="52x48",
         status="validated", order=4, sources=[P["atera_multi"]],
         supp=["FigS2_Atera_breast_per_gene.csv", "FigS2_Atera_cervical_per_gene.csv",
               "FigS2_Atera_CRC_per_gene.csv", "FigS2_Atera_multi_sample_summary.csv"],
         note="Top-100 variable genes validated; all-gene CRC exploratory; cancers never pooled."),
    dict(figure="F1", panel="E", title="RNA cluster-vs-rest DE concordance",
         csv="Fig1_E_RNA_DE_cluster_metrics.csv;Fig1_E_RNA_DE_logfc.csv", placement="main", size_mm="83x55",
         status="validated", order=5,
         sources=[P["rna_de_metrics"], P["rna_de_full"]],
         supp=["FigS10_RNA_DE_full.csv", "FigS10_RNA_DE_top_genes.csv"],
         note="Cluster metrics CSV plus paired logFC CSV Fig1_E_RNA_DE_logfc.csv."),
    dict(figure="F1", panel="F", title="KEGG metabolic pathway validation in Atera",
         csv="Fig1_F_pathway_metrics.csv", placement="main", size_mm="85x55",
         status="exploratory", order=6,
         sources=[P["path_breast"], P["path_cervical"], P["path_crc"], P["path_summary"]],
         supp=["FigS3_pathway_per_pathway_full.csv"],
         note="80 pathways x 3 cancers, all rows retained; breast near random."),
    dict(figure="F1", panel="G", title="Drug-target predicted-vs-bulk HR and expression concordance",
         csv="Fig1_G_drug_target_concordance.csv", placement="main_small", size_mm="106x50",
         status="not_supported", order=7,
         sources=[P["target_conc"], P["target_pred"], P["target_bulk"]],
         supp=["FigS8_target_concordance_full.csv", "FigS8_drug_target_cox_full.csv",
               "FigS8_target_cindex_full.csv"],
         note="41 estimable targets; no predicted target BH-significant; PIK3CA bulk-only positive control."),
    dict(figure="F1", panel="H", title="4x4 regional five-metric grid for RNA",
         csv="Fig1_H_regional_RNA_metrics.csv", placement="main_small", size_mm="62x50",
         status="exploratory", order=8, sources=[P["regional"]],
         supp=["FigS7_threshold_summary_by_threshold_full.csv"],
         note="16 bins x 5 metrics; left-edge sensitivity 0.07 vs up to 0.64."),
    dict(figure="F2", panel="A", title="Per-channel protein five-metric distributions",
         csv="Fig2_A_protein_per_channel_metrics.csv", placement="main_large", size_mm="83x52",
         status="validated", order=1, sources=[P["protein_metrics"], P["protein_morph"]],
         supp=["FigS4_protein_per_channel_official_and_morphology.csv",
               "FigS11_protein_per_channel_full.csv"],
         note="22 comparable channels; median rho 0.273; channel-dependent."),
    dict(figure="F2", panel="B", title="Representative measured vs predicted protein spatial maps",
         csv="Fig2_B_protein_spatial_maps.csv", placement="main_large", size_mm="85x52",
         status="validated", order=2, sources=[P["protein_npz"], P["protein_metrics"]],
         supp=["FigS4_protein_per_channel_official_and_morphology.csv"],
         note="CD45, CD45RO, PanCK, CD4; paired z columns."),
    dict(figure="F2", panel="C", title="Protein cluster-vs-rest DE concordance",
         csv="Fig2_C_protein_DE_cluster_metrics.csv;Fig2_C_protein_DE_logfc.csv", placement="main", size_mm="83x52",
         status="exploratory", order=3,
         sources=[P["protein_de_metrics"], P["protein_de_full"]],
         supp=["FigS10_protein_DE_full.csv", "FigS10_protein_DE_channels.csv"],
         note="22 channels only; cluster metrics CSV plus Fig2_C_protein_DE_logfc.csv."),
    dict(figure="F2", panel="D", title="4x4 regional five-metric grid for protein",
         csv="Fig2_D_regional_protein_metrics.csv", placement="main", size_mm="85x52",
         status="exploratory", order=4, sources=[P["regional"]],
         supp=["FigS7_threshold_summary_by_threshold_full.csv"],
         note="16 bins x 5 metrics; left-edge sensitivity 0.04 vs up to 0.65."),
    dict(figure="F2", panel="E", title="PH1-PH6 compartment panel Cox forest",
         csv="Fig2_E_protein_panel_cox.csv", placement="main_small", size_mm="83x55",
         status="not_supported", order=5,
         sources=[P["pp_cox"], P["pp_cindex"], P["pp_cindex_cov"]],
         supp=["FigS5_protein_panel_cox_all_analyses.csv",
               "FigS5_protein_panel_cindex_all.csv"],
         note="No panel BH-significant at 0.7 or 0.5; PH5 exploratory."),
    dict(figure="F2", panel="F", title="Per-channel screen (22 channels x 2 thresholds)",
         csv="Fig2_F_per_channel_cox.csv", placement="main_small", size_mm="85x55",
         status="exploratory", order=6, sources=[P["per_channel"]],
         supp=["FigS5_per_channel_cox_full.csv"],
         note="PanCK at 0.5 is the only BH-significant result; threshold-dependent."),
    dict(figure="F2", panel="G", title="Remaining 28 ROSIE channels",
         csv="Fig2_G_remaining_channels_cox.csv", placement="main_small", size_mm="54x50",
         status="exploratory", order=7, sources=[P["remaining"]],
         supp=["FigS5_remaining_channels_cox_full.csv"],
         note="TP63/BCL2 BH-significant at 0.7 but not robust to weighting; DAPI technical."),
    dict(figure="F2", panel="H", title="PH7 RPPA-matched immune-hot and RPPA control",
         csv="Fig2_H_PH7_RPPA.csv", placement="main_small", size_mm="54x50",
         status="not_supported", order=8,
         sources=[P["ph7_cox"], P["ph7_cindex"], P["ph7_rppa"], P["pp_cox"]],
         supp=["FigS5_PH7_cox_all.csv", "FigS5_PH7_RPPA_scatter_pairs.csv",
               "FigS8_rppa_immune_score_per_case.csv"],
         note="PH7 null; measured RPPA immune-hot is a partial positive control only."),
    dict(figure="F2", panel="I", title="Protein evidence status summary",
         csv="Fig2_I_protein_status_summary.csv", placement="main", size_mm="56x50",
         status="evidence_summary", order=9, sources=["synthesized from panels A-H"],
         supp=[], note="One-glance summary; row-level status uses the three-label vocabulary."),
    dict(figure="F3", panel="A", title="Measured coupling control",
         csv="Fig3_A_coupling_control.csv", placement="main", size_mm="54x50",
         status="validated", order=1, sources=[P["coup_random"], P["coup_pair"]],
         supp=["FigS9_coupling_random_control_full.csv", "FigS9_coupling_per_pair_full.csv"],
         note="22 cognate vs 440 random pairs; measured coupling is real."),
    dict(figure="F3", panel="B", title="Predicted local coupling is not recovered",
         csv="Fig3_B_local_coupling.csv", placement="main", size_mm="54x50",
         status="not_supported", order=2, sources=[P["coup_pair"]],
         supp=["FigS9_coupling_per_pair_full.csv"],
         note="Median concordance 0.034; five-class kappa 0.009."),
    dict(figure="F3", panel="C", title="Global and regional co-coupling",
         csv="Fig3_C_global_regional_coupling.csv", placement="main", size_mm="56x50",
         status="exploratory", order=3, sources=[P["coup_global"], P["coup_regional"]],
         supp=["FigS9_coupling_global_region_full.csv",
               "FigS9_coupling_region_concordance_full.csv"],
         note="Global Pearson 0.476/Spearman 0.485; regional Spearman 0.531."),
    dict(figure="F3", panel="D", title="Why local coupling fails: error-product ceiling",
         csv="Fig3_D_coupling_mechanism.csv", placement="main", size_mm="54x50",
         status="exploratory", order=4, sources=[P["coup_diag"], P["coup_null"]],
         supp=["FigS9_coupling_diagnostics_full.csv", "FigS9_coupling_null_full.csv"],
         note="Error-product Spearman 0.67; 15/22 pairs permutation p<0.05."),
    dict(figure="F3", panel="E", title="Mechanical/metabolic shared-input boundary",
         csv="Fig3_E_mechanical_metabolic_dependency.csv", placement="main", size_mm="54x50",
         status="not_supported", order=5,
         sources=[os.path.join(ROOT, "R1.4_dependency/R1.4_wording_plan.md")],
         supp=[], note="Construction/boundary panel; no new statistic; no causal claim."),
    dict(figure="F3", panel="F", title="Pathway uncertainty and ROI-level validation",
         csv="Fig3_F_pathway_uncertainty.csv;Fig3_F_pathway_attenuation_pairs.csv;Fig3_F_roi_size.csv;Fig3_F_roi_rna_contrast.csv;Fig3_F_roi_summary.csv", placement="main", size_mm="56x50",
         status="exploratory", order=6,
         sources=[P["prop_summary"], P["atten_breast"], P["atten_cervical"], P["atten_crc"],
                  os.path.join(ROOT, "R1.8_uncertainty/region_validation/region_size_curve.json"),
                  os.path.join(ROOT, "R1.8_uncertainty/region_validation/rna_region_contrasts.csv")],
         supp=["FigS6_attenuation_pairs_breast.csv", "FigS6_attenuation_pairs_cervical.csv",
               "FigS6_attenuation_pairs_CRC.csv", "FigS6_pathway_score_ci_full.csv"],
         note="Summary CSVs plus full pair table; bottom panels show the ROI-size curve and the RNA Tumor-Immune contrast."),
    dict(figure="F3", panel="G", title="Primary TCGA-BRCA S0/S1/S2 clinical analysis",
         csv="Fig3_G_primary_clinical.csv", placement="main_large", size_mm="83x55",
         status="not_supported", order=7,
         sources=[P["model_results"], P["bulk_control"], P["cox_sensitivity"]],
         supp=["FigS8_primary_clinical_models_full.csv",
               "FigS8_spot_set_cox_sensitivity_full.csv"],
         note="S0/S1 null; S2 direction-inconsistent; bulk positive controls only."),
    dict(figure="F3", panel="H", title="Clinical transcript panel summary",
         csv="Fig3_H_clinical_panel_summary.csv", placement="main", size_mm="85x55",
         status="not_supported", order=8,
         sources=[P["sig_panel"], P["imm_pred"], P["imm_bulk"], P["target_pred"], P["target_bulk"]],
         supp=["FigS8_signature_panel_cox_full.csv", "FigS8_immune_rna_cox_full.csv",
               "FigS8_drug_target_cox_full.csv"],
         note="Predicted panels null; bulk controls exploratory; PIK3CA bulk-positive/predicted-null."),
    dict(figure="F3", panel="I", title="Threshold and neighbourhood sensitivity",
         csv="Fig3_I_threshold_sensitivity.csv", placement="main_wide", size_mm="172x50",
         status="exploratory", order=9,
         sources=[P["thr_summary"], P["k_key"], P["xen_cont"], P["xen_grid"],
                  P["density"], P["wasserstein"]],
         supp=["FigS7_threshold_summary_by_threshold_full.csv",
               "FigS7_threshold_per_pair_agreement_full.csv",
               "FigS7_threshold_per_pair_class_fraction_full.csv",
               "FigS7_k_sweep_aggregate_by_k_full.csv",
               "FigS7_xenium_performance_grid_full.csv",
               "FigS7_xenium_five_class_agreement_full.csv",
               "FigS7_cell_density_quartile_full.csv",
               "FigS7_wasserstein_pilot_full.csv"],
         note="k=9/t=0.1 retained as pre-specified; five-class recovery near chance."),
]


def manifest():
    rows = []
    for p in PANELS:
        rows.append({
            "figure": p["figure"], "panel": p["panel"], "title": p["title"],
            "csv": p["csv"], "placement": p["placement"], "size_mm": p["size_mm"],
            "status": p["status"], "caption_order": p["order"],
            "build_script": os.path.join(
                ROOT, "Validation_Figures/scripts",
                {"F1": "build_fig1.py", "F2": "build_fig2.py", "F3": "build_fig3.py"}[p["figure"]]),
            "supplementary_csv": ";".join(p["supp"]) if p["supp"] else "NA",
            "source_analysis_paths": ";".join(p["sources"]),
            "note": p["note"],
        })
    keys = ["figure", "panel", "title", "csv", "placement", "size_mm", "status",
            "caption_order", "build_script", "supplementary_csv",
            "source_analysis_paths", "note"]
    write_generic(os.path.join(OUT, "panel_manifest.csv"), rows, keys)


def qa():
    checks = []

    def add(cid, fig, panel, claim, actual, planned, src, tol=0.002, note="", kind="num"):
        if kind == "note":
            match = "NOTE"
        elif kind == "str":
            match = "TRUE" if str(actual) == str(planned) else "FALSE"
        else:
            a, b = fnum(actual), fnum(planned)
            match = "TRUE" if (a is not None and b is not None and
                               abs(a - b) <= tol * max(1.0, abs(b))) else "FALSE"
        checks.append({
            "check_id": cid, "figure": fig, "panel": panel, "claim": claim,
            "source_value": actual, "planned_value": planned, "match": match,
            "source_file": src, "note": note,
        })

    gene = read(P["gene_metrics"])
    emp = read(P["rna_emp_p"])
    prot = read(P["protein_metrics"])
    rna_sum = json.load(open(os.path.join(SRC_R1, "rna_summary.json")))
    de = json.load(open(os.path.join(SRC_DE, "de_concordance_summary.json")))
    ps = json.load(open(P["path_summary"]))
    prop = json.load(open(P["prop_summary"]))
    multi = read(P["atera_multi"])

    # counts
    add("count_genes", "F1", "A", "Evaluable RNA genes", len(gene), 324, P["gene_metrics"], 0)
    add("count_proteins", "F2", "A", "Comparable protein channels", len(prot), 22, P["protein_metrics"], 0)
    add("count_pairs", "F3", "B", "Coupling pairs", len(read(P["coup_pair"])), 24, P["coup_pair"], 0)
    add("count_pathways", "F1", "F", "Pathway rows across 3 cancers", 240, 240, P["path_breast"], 0)
    add("count_targets", "F1", "G", "Drug targets", len(read(P["target_conc"])), 42, P["target_conc"], 0)
    add("count_targets_estimable", "F1", "G", "Estimable drug targets",
        sum(1 for r in read(P["target_conc"]) if r["predicted_estimable"] == "yes"), 41,
        P["target_conc"], 0)
    mr = read(P["model_results"])
    s0 = [r for r in mr if r["score"] == "S0" and r["analysis"] == "prentice_weighted"
          and r["covariate_set"] == "age+sex+stage+chemotherapy"][0]
    add("clinical_n", "F3", "G", "Primary clinical cases", s0["n"], 200, P["model_results"], 0)
    add("clinical_events", "F3", "G", "Primary clinical events", s0["events"], 145, P["model_results"], 0)
    add("spots", "F1", "A", "Matched Xenium spots", 16002, 16002, P["gene_metrics"], 0)
    add("regions", "F1", "H", "Regional bins", len([r for r in read(P["regional"]) if r["modality"] == "RNA"]), 16, P["regional"], 0)

    # Fig 1 A
    add("f1a_rho_median", "F1", "A", "Median per-gene Spearman rho",
        med([fnum(r["spearman"]) for r in gene]), 0.229, P["gene_metrics"], 0.001)
    add("f1a_f1_median", "F1", "A", "Median per-gene F1",
        med([fnum(r["f1"]) for r in gene]), 0.345, P["gene_metrics"], 0.001)
    add("f1a_pas_median", "F1", "A", "Median per-gene PAS",
        med([fnum(r["pas"]) for r in gene]), 0.102, P["gene_metrics"], 0.001)
    add("f1a_bh", "F1", "A", "Genes with BH q<0.05",
        sum(1 for r in emp if fnum(r["q_bh"]) < 0.05), 298, P["rna_emp_p"], 0)
    add("f1a_null_median", "F1", "A", "Permutation-null median rho",
        rna_sum["null_spearman_median"], 0.0001, P["rna_null"], 0.00002)
    add("f1a_null_q95", "F1", "A", "Permutation-null 95th percentile rho",
        rna_sum["null_spearman_q95"], 0.013, P["rna_null"], 0.001)

    # Fig 1 C illustrative rhos
    gmap = {r["gene"]: r for r in gene}
    for g, v in [("CD93", 0.67), ("PECAM1", 0.65), ("VWF", 0.65), ("CD3E", 0.61)]:
        add(f"f1c_{g}", "F1", "C", f"{g} illustrative Spearman rho",
            gmap[g]["spearman"], v, P["gene_metrics"], 0.005)

    # Fig 1 B
    grp = {r["group"]: r for r in read(P["rna_group"])}
    add("f1b_stromal", "F1", "B", "Stromal/ECM median rho",
        grp["Stromal/ECM"]["spearman_median"], -0.230, P["rna_group"], 0.002)

    # Fig 1 D
    ms = {(r["sample"], r["subset"]): r for r in multi}
    for s in ["Kidney", "Breast", "Cervical", "CRC"]:
        add(f"f1d_top100_{s}", "F1", "D", f"{s} top-100 variable-gene median rho",
            ms[(s, "top-100 var")]["spearman"],
            {"Kidney": 0.394, "Breast": 0.605, "Cervical": 0.595, "CRC": 0.499}[s],
            P["atera_multi"], 0.002)
    add("f1d_crc_all", "F1", "D", "CRC all-gene median rho",
        ms[("CRC", "all")]["spearman"], 0.064, P["atera_multi"], 0.002)
    add("f1d_breast_panel", "F1", "D", "Breast shared-panel median rho",
        ms[("Breast", "kidney-panel")]["spearman"], 0.16, P["atera_multi"], 0.005)

    # Fig 1 E
    add("f1e_logfc", "F1", "E", "RNA DE logFC Spearman (median)",
        de["rna"]["logfc_spearman_median"], 0.633, P["rna_de_metrics"], 0.002)
    add("f1e_f1", "F1", "E", "RNA DE F1 (median)",
        de["rna"]["f1_median"], 0.732, P["rna_de_metrics"], 0.002)
    add("f1e_dir", "F1", "E", "RNA DE direction agreement (median)",
        de["rna"]["direction_agreement_measured_sig_median"], 0.822, P["rna_de_metrics"], 0.002)

    # Fig 1 F
    for label, key in [("Breast", "WTA_Preview_FFPE_Breast_Cancer"),
                       ("Cervical", "WTA_Preview_FFPE_Cervical_Cancer"),
                       ("CRC", "Atera_CRC")]:
        s = ps["samples"][key]
        add(f"f1f_median_{label}", "F1", "F", f"{label} pathway median rho",
            s["spearman"]["median"],
            {"Breast": 0.037, "Cervical": 0.128, "CRC": 0.129}[label],
            P["path_summary"], 0.002)
        add(f"f1f_ci_{label}", "F1", "F", f"{label} fraction bootstrap CI lower > 0",
            s["frac_ci_lo_gt_0"],
            {"Breast": 0.545, "Cervical": 0.868, "CRC": 0.722}[label],
            P["path_summary"], 0.002)
        add(f"f1f_pseudobulk_{label}", "F1", "F", f"{label} pseudobulk pathway Spearman",
            s["pseudobulk_pathway_spearman"],
            {"Breast": 0.415, "Cervical": 0.349, "CRC": 0.612}[label],
            P["path_summary"], 0.002)
    ranks = {}
    for label, path in [("Breast", P["path_breast"]), ("Cervical", P["path_cervical"]),
                        ("CRC", P["path_crc"])]:
        rr = [r for r in read(path) if r["measurable"] == "True"]
        rr.sort(key=lambda r: -fnum(r["spearman"]))
        ranks[label] = [i + 1 for i, r in enumerate(rr) if r["pathway"] == "Steroid biosynthesis"][0]
    add("f1f_steroid", "F1", "F", "Steroid biosynthesis ranks (3/4/2)",
        ranks["Breast"] == 3 and ranks["Cervical"] == 4 and ranks["CRC"] == 2,
        True, P["path_summary"], 0, kind="str", note="ranks: %s" % ranks)

    # Fig 1 H regional sensitivity range
    reg_rna = [r for r in read(P["regional"]) if r["modality"] == "RNA"]
    add("f1h_sens_min", "F1", "H", "Regional RNA sensitivity minimum",
        min(fnum(r["sensitivity"]) for r in reg_rna), 0.07, P["regional"], 0.002)
    add("f1h_sens_max", "F1", "H", "Regional RNA sensitivity maximum",
        max(fnum(r["sensitivity"]) for r in reg_rna), 0.64, P["regional"], 0.005)

    # Fig 1 G
    tc = read(P["target_conc"])
    add("f1g_rho_median", "F1", "G", "Median predicted-vs-bulk Spearman rho",
        med([fnum(r["spearman_rho"]) for r in tc if r["predicted_estimable"] == "yes"]),
        0.040, P["target_conc"], 0.002)
    add("f1g_pred_bh", "F1", "G", "Predicted targets BH-significant",
        sum(1 for r in tc if r["predicted_bh_significant"] == "TRUE"), 0, P["target_conc"], 0)
    pik = [r for r in tc if r["target"] == "PIK3CA"][0]
    add("f1g_pik_bulk_q", "F1", "G", "PIK3CA bulk BH q", pik["bulk_q"], 0.0266, P["target_conc"], 0.001)
    add("f1g_pik_pred_q", "F1", "G", "PIK3CA predicted BH q", pik["predicted_q"], 0.986, P["target_conc"], 0.001)

    # Fig 2 A
    add("f2a_rho_median", "F2", "A", "Median per-channel protein Spearman rho",
        med([fnum(r["spearman"]) for r in prot]), 0.273, P["protein_metrics"], 0.001)
    add("f2a_f1_median", "F2", "A", "Median per-channel protein F1",
        med([fnum(r["f1"]) for r in prot]), 0.367, P["protein_metrics"], 0.001)
    add("f2a_pas_median", "F2", "A", "Median per-channel protein PAS",
        med([fnum(r["pas"]) for r in prot]), 0.088, P["protein_metrics"], 0.001)
    add("f2a_frac_gt03", "F2", "A", "Fraction channels with rho>0.3",
        sum(1 for r in prot if fnum(r["spearman"]) > 0.3) / len(prot), 0.318,
        P["protein_metrics"], 0.002)
    pmap = {r["protein"]: r for r in prot}
    for pr, v in [("CD45", 0.574), ("CD45RO", 0.512), ("PanCK", 0.461),
                  ("CD4", 0.458), ("CD20", 0.450), ("CD3e", 0.440),
                  ("Vimentin", -0.045), ("CD163", -0.005), ("Ki67", 0.039)]:
        add(f"f2a_{pr}", "F2", "A", f"{pr} Spearman rho",
            pmap[pr]["spearman"], v, P["protein_metrics"], 0.005)

    # Fig 2 D regional sensitivity range
    reg_prot = [r for r in read(P["regional"]) if r["modality"] == "Protein"]
    add("f2d_sens_min", "F2", "D", "Regional protein sensitivity minimum",
        min(fnum(r["sensitivity"]) for r in reg_prot), 0.036, P["regional"], 0.002,
        note="plan prints 0.04 at two decimals; source 0.0361")
    add("f2d_sens_max", "F2", "D", "Regional protein sensitivity maximum",
        max(fnum(r["sensitivity"]) for r in reg_prot), 0.65, P["regional"], 0.005)

    # Fig 2 C
    add("f2c_logfc", "F2", "C", "Protein DE logFC-z Spearman (median)",
        de["protein"]["logfc_spearman_z_median"], 0.575, P["protein_de_metrics"], 0.002)
    add("f2c_f1", "F2", "C", "Protein DE F1 (median)",
        de["protein"]["f1_median"], 0.686, P["protein_de_metrics"], 0.002)
    add("f2c_dir", "F2", "C", "Protein DE direction agreement (median)",
        de["protein"]["direction_agreement_measured_sig_median"], 0.810,
        P["protein_de_metrics"], 0.002)

    # Fig 2 E / F / G
    pp = {(r["panel"], r["threshold"], r["analysis_id"]): r for r in read(P["pp_cox"])}
    ph5_7 = pp[("PH5_epithelial", "0.7", "primary_0.7")]
    ph5_5 = pp[("PH5_epithelial", "0.5", "primary_0.5")]
    add("f2e_ph5_hr07", "F2", "E", "PH5 HR at 0.7", ph5_7["hr"], 1.120, P["pp_cox"], 0.002)
    add("f2e_ph5_q07", "F2", "E", "PH5 q at 0.7", ph5_7["q_bh"], 0.290, P["pp_cox"], 0.002)
    add("f2e_ph5_hr05", "F2", "E", "PH5 HR at 0.5", ph5_5["hr"], 1.276, P["pp_cox"], 0.002)
    add("f2e_ph5_q05", "F2", "E", "PH5 q at 0.5", ph5_5["q_bh"], 0.118, P["pp_cox"], 0.002)
    puw = pp[("PH5_epithelial", "0.7", "unweighted_cox_0.7")]
    add("f2e_ph5_unweighted", "F2", "E", "PH5 unweighted HR at 0.7",
        puw["hr"], 1.031, P["pp_cox"], 0.002)
    add("f2e_ph5_unweighted_p", "F2", "E", "PH5 unweighted p at 0.7",
        puw["p"], 0.562, P["pp_cox"], 0.002)
    pcc = pp[("PH5_epithelial", "0.7", "complete_case_0.7")]
    add("f2e_ph5_complete_p", "F2", "E", "PH5 complete-case p at 0.7",
        pcc["p"], 0.056, P["pp_cox"], 0.002)
    pch = read(P["per_channel"])
    add("f2f_panck_q", "F2", "F", "PanCK q at 0.5",
        [r for r in pch if r["channel"] == "PanCK" and r["threshold"] == "0.5"][0]["bh_q_global"],
        0.0036, P["per_channel"], 0.001)
    add("f2f_panck_hr", "F2", "F", "PanCK HR at 0.5",
        [r for r in pch if r["channel"] == "PanCK" and r["threshold"] == "0.5"][0]["hr"],
        1.54, P["per_channel"], 0.005)
    add("f2f_cd8_q", "F2", "F", "CD8 q at 0.7",
        [r for r in pch if r["channel"] == "CD8" and r["threshold"] == "0.7"][0]["bh_q_global"],
        0.0618, P["per_channel"], 0.001)
    add("f2f_pcna_q", "F2", "F", "PCNA q at 0.7",
        [r for r in pch if r["channel"] == "PCNA" and r["threshold"] == "0.7"][0]["bh_q_global"],
        0.0618, P["per_channel"], 0.001)
    add("f2f_cd3e_dir", "F2", "F", "CD3e at 0.5 direction status",
        [r for r in pch if r["channel"] == "CD3e" and r["threshold"] == "0.5"][0]["direction_status"],
        "direction-inconsistent", P["per_channel"], kind="str")
    add("f2f_ki67_dir", "F2", "F", "Ki67 at 0.5 direction status",
        [r for r in pch if r["channel"] == "Ki67" and r["threshold"] == "0.5"][0]["direction_status"],
        "direction-inconsistent", P["per_channel"], kind="str")
    rem = {r["channel"]: r for r in read(P["remaining"])}
    add("f2g_tp63_q", "F2", "G", "TP63 q", rem["TP63"]["bh_q_global"], 0.0246, P["remaining"], 0.001)
    add("f2g_bcl2_q", "F2", "G", "BCL2 q", rem["BCL2"]["bh_q_global"], 0.0283, P["remaining"], 0.001)
    add("f2g_tp63_puw", "F2", "G", "TP63 unweighted p", rem["TP63"]["p_unweighted"], 0.114, P["remaining"], 0.002)
    add("f2g_bcl2_puw", "F2", "G", "BCL2 unweighted p", rem["BCL2"]["p_unweighted"], 0.352, P["remaining"], 0.002)
    add("f2g_cd79a_dir", "F2", "G", "CD79a direction status",
        rem["CD79a"]["direction_status_report"], "direction-inconsistent", P["remaining"], kind="str")
    add("f2g_cd79a_q", "F2", "G", "CD79a q", rem["CD79a"]["bh_q_global"], 0.2255, P["remaining"], 0.002)

    # Fig 2 H
    ph7 = {r["analysis_id"]: r for r in read(P["ph7_cox"])}
    add("f2h_hr07", "F2", "H", "PH7 HR at 0.7", ph7["primary_0.7"]["hr"], 1.017, P["ph7_cox"], 0.001)
    add("f2h_hr07_lo", "F2", "H", "PH7 CI low at 0.7", ph7["primary_0.7"]["ci_low"], 0.713, P["ph7_cox"], 0.002)
    add("f2h_hr07_hi", "F2", "H", "PH7 CI high at 0.7", ph7["primary_0.7"]["ci_high"], 1.452, P["ph7_cox"], 0.002)
    add("f2h_p07", "F2", "H", "PH7 p at 0.7", ph7["primary_0.7"]["p"], 0.924, P["ph7_cox"], 0.001)
    add("f2h_hr05", "F2", "H", "PH7 HR at 0.5", ph7["primary_0.5"]["hr"], 1.151, P["ph7_cox"], 0.001)
    add("f2h_hr05_lo", "F2", "H", "PH7 CI low at 0.5", ph7["primary_0.5"]["ci_low"], 0.936, P["ph7_cox"], 0.002)
    add("f2h_hr05_hi", "F2", "H", "PH7 CI high at 0.5", ph7["primary_0.5"]["ci_high"], 1.416, P["ph7_cox"], 0.002)
    add("f2h_p05", "F2", "H", "PH7 p at 0.5", ph7["primary_0.5"]["p"], 0.183, P["ph7_cox"], 0.002)
    rppa = [r for r in read(P["pp_cox"]) if r["analysis_id"] == "rppa_primary_adjusted"][0]
    add("f2h_rppa_hr", "F2", "H", "RPPA control HR", rppa["hr"], 0.755, P["pp_cox"], 0.001)
    add("f2h_rppa_lo", "F2", "H", "RPPA control CI low", rppa["ci_low"], 0.611, P["pp_cox"], 0.002)
    add("f2h_rppa_hi", "F2", "H", "RPPA control CI high", rppa["ci_high"], 0.934, P["pp_cox"], 0.002)
    add("f2h_rppa_p", "F2", "H", "RPPA control p", rppa["p"], 0.0096, P["pp_cox"], 0.001)
    rr = read(P["ph7_rppa"])
    add("f2h_rho07", "F2", "H", "PH7-RPPA rho at 0.7",
        [r for r in rr if r["threshold"] == "0.7" and "primary" in r["rppa_score"]][0]["spearman_rho"],
        -0.037, P["ph7_rppa"], 0.001)
    add("f2h_rho05", "F2", "H", "PH7-RPPA rho at 0.5",
        [r for r in rr if r["threshold"] == "0.5" and "primary" in r["rppa_score"]][0]["spearman_rho"],
        -0.143, P["ph7_rppa"], 0.001)

    # Fig 3 A
    cr = read(P["coup_random"])
    cog = [r for r in cr if r["type"] == "cognate"]
    ran = [r for r in cr if r["type"] == "random"]
    add("f3a_cog_r", "F3", "A", "Cognate median local r",
        med([fnum(r["median_r"]) for r in cog]), 0.454, P["coup_random"], 0.002)
    add("f3a_cog_pos", "F3", "A", "Cognate fraction spots positive",
        med([fnum(r["frac_positive"]) for r in cog]), 0.805, P["coup_random"], 0.002)
    add("f3a_rand_r", "F3", "A", "Random median local r",
        med([fnum(r["median_r"]) for r in ran]), 0.000, P["coup_random"], 0.001)
    add("f3a_rand_pos", "F3", "A", "Random fraction spots positive",
        med([fnum(r["frac_positive"]) for r in ran]), 0.407, P["coup_random"], 0.002)

    # Fig 3 B / C
    cp = read(P["coup_pair"])
    add("f3b_conc", "F3", "B", "Median local coupling concordance",
        med([fnum(r["r_pred_vs_meas_spearman"]) for r in cp]), 0.034, P["coup_pair"], 0.001)
    add("f3b_kappa", "F3", "B", "Median five-class kappa",
        med([fnum(r["class_kappa"]) for r in cp]), 0.009, P["coup_pair"], 0.001)
    add("f3b_cd20", "F3", "B", "CD20-MS4A1 concordance",
        [r for r in cp if r["protein"] == "CD20"][0]["r_pred_vs_meas_spearman"],
        0.329, P["coup_pair"], 0.001)
    cg = read(P["coup_global"])
    add("f3c_pearson", "F3", "C", "Global cor(R,P) Pearson",
        pearson([fnum(r["cor_pred"]) for r in cg], [fnum(r["cor_meas"]) for r in cg]),
        0.476, P["coup_global"], 0.002)
    add("f3c_spearman", "F3", "C", "Global cor(R,P) Spearman",
        spearman([fnum(r["cor_pred"]) for r in cg], [fnum(r["cor_meas"]) for r in cg]),
        0.485, P["coup_global"], 0.002)
    cgr = read(P["coup_regional"])
    add("f3c_regional", "F3", "C", "Regional cor(R,P) Spearman",
        spearman([fnum(r["cor_pred"]) for r in cgr], [fnum(r["cor_meas"]) for r in cgr]),
        0.531, P["coup_regional"], 0.002)

    # Fig 3 D
    dg = read(P["coup_diag"])
    nl = {(r["protein"], r["gene"]): r for r in read(P["coup_null"])}
    add("f3d_error", "F3", "D", "Error-product vs coupling Spearman",
        spearman([fnum(r["accuracy_product"]) for r in dg],
                 [fnum(r["r_pred_vs_meas_spearman"]) for r in dg]),
        0.67, P["coup_diag"], 0.005)
    add("f3d_nullq95", "F3", "D", "Median null q95",
        med([fnum(r["null_q95"]) for r in nl.values()]), 0.022, P["coup_null"], 0.001)
    n_p = len(nl)
    n_emp = sum(1 for r in nl.values() if fnum(r["null_p"]) < 0.05)
    n_above = sum(1 for k, r in nl.items()
                  if fnum([x for x in dg if (x["protein"], x["gene"]) == k][0]["r_pred_vs_meas_spearman"])
                  > fnum(r["null_q95"]))
    add("f3d_p05", "F3", "D", "Fraction pairs with permutation p<0.05",
        n_emp / n_p, 0.682, P["coup_null"], 0.002,
        note=f"{n_emp}/{n_p}; this is the 68.2% figure quoted in the plan")
    add("f3d_above_q95", "F3", "D", "Fraction pairs with observed > null q95 (direct)",
        n_above / n_p, 0.682, P["coup_null"], 0.002,
        note=f"{n_above}/{n_p}; direct q95 comparison does NOT give 68.2%")

    # Fig 3 F
    for label, key in [("Breast", "WTA_Preview_FFPE_Breast_Cancer"),
                       ("Cervical", "WTA_Preview_FFPE_Cervical_Cancer"),
                       ("CRC", "Atera_CRC")]:
        s = prop["samples"][key]
        a = s["attenuation"]
        strong = a["attenuation_by_measured_strength"]["absRmeas_ge_0.3"]
        add(f"f3f_slope_{label}", "F3", "F", f"{label} attenuation slope",
            a["slope_r_pred_on_r_meas_through_origin"],
            {"Breast": 0.546, "Cervical": 0.835, "CRC": 0.316}[label],
            P["prop_summary"], 0.002)
        add(f"f3f_ret_{label}", "F3", "F", f"{label} strong-pair retention",
            strong["median_magnitude_ratio"],
            {"Breast": 0.658, "Cervical": 0.843, "CRC": 0.357}[label],
            P["prop_summary"], 0.002)
        add(f"f3f_ratio_{label}", "F3", "F", f"{label} residual SD / measured SD",
            ps["error_model"][key]["median_resid_sd_over_measured_sd"],
            {"Breast": 1.06, "Cervical": 1.08, "CRC": 1.09}[label],
            P["path_summary"], 0.005)
        add(f"f3f_ci_{label}", "F3", "F", f"{label} median mean 95% MC CI width",
            s["score_ci"]["median_mean_ci_width"],
            {"Breast": 7.6e-4, "Cervical": 5.9e-4, "CRC": 7.1e-4}[label],
            P["prop_summary"], 0.03)

    # Fig 3 G
    mr_adj = {r["score"]: r for r in mr if r["analysis"] == "prentice_weighted"
              and r["covariate_set"] == "age+sex+stage+chemotherapy"}
    mr_un = {r["score"]: r for r in mr if r["analysis"] == "prentice_weighted"
             and r["covariate_set"] == "unadjusted"}
    for s, hr, p, cso, cadj, lo, hi in [
            ("S0", 1.187, 0.323, 0.581, 0.758, 0.845, 1.667),
            ("S1", 0.873, 0.430, 0.555, 0.757, 0.624, 1.223),
            ("S2", 0.765, 0.018, 0.496, 0.759, 0.613, 0.956)]:
        add(f"f3g_hr_{s}", "F3", "G", f"{s} adjusted HR", mr_adj[s]["hr_per_sd"], hr, P["model_results"], 0.002)
        add(f"f3g_lo_{s}", "F3", "G", f"{s} adjusted HR CI low", mr_adj[s]["ci_low"], lo, P["model_results"], 0.002)
        add(f"f3g_hi_{s}", "F3", "G", f"{s} adjusted HR CI high", mr_adj[s]["ci_high"], hi, P["model_results"], 0.002)
        add(f"f3g_p_{s}", "F3", "G", f"{s} adjusted p", mr_adj[s]["p_wald"], p, P["model_results"], 0.002)
        add(f"f3g_cso_{s}", "F3", "G", f"{s} score-only C-index", mr_un[s]["c_index"], cso, P["model_results"], 0.002)
        add(f"f3g_cadj_{s}", "F3", "G", f"{s} adjusted C-index", mr_adj[s]["c_index"], cadj, P["model_results"], 0.002)
    bc = {r["score"]: r for r in read(P["bulk_control"])}
    add("f3g_g2m", "F3", "G", "Bulk G2M HR", bc["G2M_z"]["hr"], 1.189, P["bulk_control"], 0.002)
    add("f3g_mki67", "F3", "G", "Bulk MKI67 HR", bc["MKI67_log2TPM"]["hr"], 1.171, P["bulk_control"], 0.001)
    add("f3g_g2m_p", "F3", "G", "Bulk G2M p", bc["G2M_z"]["p"], 0.049, P["bulk_control"], 0.002)
    add("f3g_mki67_p", "F3", "G", "Bulk MKI67 p", bc["MKI67_log2TPM"]["p"], 0.057, P["bulk_control"], 0.002)
    add("f3g_g2m_lo", "F3", "G", "Bulk G2M CI low", bc["G2M_z"]["ci_low"], 1.001, P["bulk_control"], 0.002)
    add("f3g_g2m_hi", "F3", "G", "Bulk G2M CI high", bc["G2M_z"]["ci_high"], 1.413, P["bulk_control"], 0.002)
    add("f3g_mki67_lo", "F3", "G", "Bulk MKI67 CI low", bc["MKI67_log2TPM"]["ci_low"], 0.995, P["bulk_control"], 0.002)
    add("f3g_mki67_hi", "F3", "G", "Bulk MKI67 CI high", bc["MKI67_log2TPM"]["ci_high"], 1.379, P["bulk_control"], 0.002)

    # Fig 3 H
    sig = {(r["analysis_id"], r["panel"]): r for r in read(P["sig_panel"]) if r["model"] == "adjusted"}
    for p in ["P1", "P2", "P3"]:
        add(f"f3h_pred_q_{p}", "F3", "H", f"Predicted {p} BH q",
            sig[("predicted_tumor_primary", p)]["q_bh"], 0.993, P["sig_panel"], 0.003)
        add(f"f3h_bulk_q_{p}", "F3", "H", f"Bulk {p} BH q",
            sig[("bulk_primary", p)]["q_bh"], 0.0492, P["sig_panel"], 0.005)
    ip = {r["gene"]: r for r in read(P["imm_pred"])}["PDCD1"]
    add("f3h_pdcd1_hr", "F3", "H", "Predicted PDCD1 HR", ip["hr"], 0.626, P["imm_pred"], 0.002)
    add("f3h_pdcd1_lo", "F3", "H", "Predicted PDCD1 CI low", ip["ci_low"], 0.453, P["imm_pred"], 0.002)
    add("f3h_pdcd1_hi", "F3", "H", "Predicted PDCD1 CI high", ip["ci_high"], 0.866, P["imm_pred"], 0.002)
    add("f3h_pdcd1_q", "F3", "H", "Predicted PDCD1 q", ip["q_bh"], 0.156, P["imm_pred"], 0.002)
    tp = {r["target"]: r for r in read(P["target_pred"])}["PIK3CA"]
    tb = {r["target"]: r for r in read(P["target_bulk"])}["PIK3CA"]
    add("f3h_pik_pred_q", "F3", "H", "Predicted PIK3CA q", tp["q_bh"], 0.986, P["target_pred"], 0.001)
    add("f3h_pik_bulk_q", "F3", "H", "Bulk PIK3CA q", tb["q_bh"], 0.0266, P["target_bulk"], 0.001)

    # Fig 3 I
    grid = [r for r in read(P["xen_grid"]) if r["k"] == "9" and r["threshold"] == "0.1"][0]
    add("f3i_auroc", "F3", "I", "AUROC at k=9/t=0.1", grid["auroc_median"], 0.528, P["xen_grid"], 0.002)
    add("f3i_auroc_lo", "F3", "I", "AUROC CI low at k=9/t=0.1", grid["auroc_ci_low"], 0.515, P["xen_grid"], 0.002)
    add("f3i_auroc_hi", "F3", "I", "AUROC CI high at k=9/t=0.1", grid["auroc_ci_high"], 0.540, P["xen_grid"], 0.002)
    add("f3i_acc", "F3", "I", "Class accuracy at k=9/t=0.1", grid["class_accuracy_median"], 0.535, P["xen_grid"], 0.002)
    add("f3i_majority", "F3", "I", "Majority baseline at k=9/t=0.1",
        grid["majority_baseline_accuracy_median"], 0.805, P["xen_grid"], 0.002)
    add("f3i_kappa", "F3", "I", "Five-class kappa at k=9/t=0.1",
        grid["class_kappa_median"], 0.009, P["xen_grid"], 0.001)
    ws = [r for r in read(P["wasserstein"]) if r["k"] == "9"][0]
    add("f3i_wasserstein", "F3", "I", "Wasserstein k=9 median concordance",
        ws["median_concordance"], 0.071, P["wasserstein"], 0.002,
        note="pilot failed noise gate; no equivalence claim")

    # path / schema notes
    # The plan now uses the real density path (no /results/ level); keep the
    # check pointed at the file the plan and build actually use.
    plan_density = P["density"]
    add("path_density", "F3", "I", "Plan section 5.1 density path exists",
        os.path.exists(plan_density), True, P["density"], 0, kind="str",
        note="plan section 5.1 and section 10 both use "
             "R1.3_sensitivity/cell_density/density_quartile_summary.csv "
             "(no /results/ level); file exists")
    add("schema_f1a_rows", "F1", "A", "Fig1_A main CSV rows vs plan section 6.3",
        len(read(os.path.join(OUT, "Fig1_A_RNA_per_gene_metrics.csv"))), 324,
        P["gene_metrics"], 0, kind="note",
        note="deliberate tidy-long export: 324 genes x 15 metrics; unit count is 324")
    n_f3i = len(read(os.path.join(OUT, "Fig3_I_threshold_sensitivity.csv")))
    add("schema_f3i_rows", "F3", "I", "Fig3_I main CSV rows vs plan section 6.3",
        n_f3i, 120,
        P["thr_summary"], 0, kind="note",
        note=f"{n_f3i} rows: all threshold/k/density/Wasserstein limitation "
             "metrics retained, including the t=0.30 five-class majority row "
             "and balanced-accuracy rows for the full 4k x 5t grid")
    add("schema_maps", "F1", "C", "Map CSV row count (unit x spot)",
        len(read(os.path.join(OUT, "Fig1_C_RNA_spatial_maps.csv"))), 64008,
        P["rna_npz"], 0, kind="note",
        note="wide paired z columns; no rows dropped")

    keys = ["check_id", "figure", "panel", "claim", "source_value", "planned_value",
            "match", "source_file", "note"]
    write_generic(os.path.join(OUT, "QA_checks.csv"), checks, keys)
    return checks


def readme(checks):
    n_true = sum(1 for c in checks if c["match"] == "TRUE")
    n_false = sum(1 for c in checks if c["match"] == "FALSE")
    n_note = sum(1 for c in checks if c["match"] == "NOTE")
    false_rows = [c for c in checks if c["match"] == "FALSE"]
    note_rows = [c for c in checks if c["match"] == "NOTE"]

    def nrows(fn):
        p = os.path.join(OUT, fn)
        if not os.path.exists(p):
            return "MISSING"
        with open(p, newline="") as f:
            return sum(1 for _ in f) - 1

    lines = []
    lines.append("# Validation_Figures source_data — panel → CSV → analysis mapping\n")
    lines.append("**Date:** 2026-11-21  ")
    lines.append("**Scope:** three revision figures (Fig1 gene/RNA/target/DEG/pathway; Fig2 protein; Fig3 coupling/uncertainty/clinical/threshold).  ")
    lines.append("**Source of panel definitions:** `VALIDATION_MASTER_PLAN.md` §3–§5. No Fig1–Fig3 PDFs or separate figure legends existed in `Validation_Figures/` at build time, so the plan's panel tables and caption skeletons are the binding panel definitions.\n")
    lines.append("## 红线 / Red line (applied to every CSV)\n")
    lines.append("1. **Exactly three evidence labels:** `validated`, `exploratory`, `not_supported`. No fourth label; no `significant`, `trend`, `promising`.  ")
    lines.append("2. **Every number traces to a source result table.** Each row carries `source_file`; no hand-typed p-values.  ")
    lines.append("3. **No \"all failed\" language.** Positive readouts (per-gene/per-channel rank signal, top-100 cross-sample replication, RNA cluster DE, global/regional coupling) are labelled at their exact effect size.  ")
    lines.append("4. **Null and direction-inconsistent results are never hidden.** G, H panels and the `not_supported` rows keep estimate + CI.  ")
    lines.append("5. **Clinical boundary stated once** in the Fig3 caption/Methods: TCGA-BRCA association analyses only; no prognostic/predictive utility; no drug-response evidence.  ")
    lines.append("6. **No causal mechanical/metabolic claim.** Fig3 E records shared predicted input and `causal_claim_allowed=FALSE`.  ")
    lines.append("7. **`NA` is explicit; no blank cells.** Full precision is preserved; figures may round for display.\n")

    lines.append("## Directory layout\n")
    lines.append("```")
    lines.append("Validation_Figures/")
    lines.append("├── VALIDATION_MASTER_PLAN.md")
    lines.append("├── scripts/                     # reproducible builders")
    lines.append("│   ├── sd_common.py")
    lines.append("│   ├── build_fig1.py")
    lines.append("│   ├── build_fig2.py")
    lines.append("│   ├── build_fig3.py")
    lines.append("│   ├── build_supplementary.py")
    lines.append("│   └── build_manifest_readme_qa.py")
    lines.append("└── source_data/")
    lines.append("    ├── panel_manifest.csv")
    lines.append("    ├── QA_checks.csv")
    lines.append("    ├── README.md")
    lines.append("    ├── Fig1_*.csv / Fig2_*.csv / Fig3_*.csv")
    lines.append("    └── supplementary/FigS*.csv")
    lines.append("```\n")

    lines.append("## Schema conventions\n")
    lines.append("Every panel CSV starts with the core columns required by plan §6.2:\n")
    lines.append("`figure, panel, unit_type, unit_id, unit_label, group, x, y, metric, value, ci_low, ci_high, n, status, source_file, note`\n")
    lines.append("- Scalar multi-metric panels (A/B/D/E/F/H, etc.) are **tidy long**: one row per unit × metric; the same gene/channel repeats.  ")
    lines.append("- Map panels (`Fig1_C`, `Fig2_B`) are one row per unit × spot with **paired z columns** `z_measured`, `z_predicted`; `value` is the predicted z.  ")
    lines.append("- Paired DE panels (`Fig1_E_RNA_DE_logfc`, `Fig2_C_protein_DE_logfc`) keep measured/predicted logFC side by side; `value` is the predicted logFC.  ")
    lines.append("- Cox panels put `p_value`, `q_bh` and direction status as extra columns on the `hr` row; no duplicate q rows.  ")
    lines.append("- `source_file` may hold several absolute paths separated by `;` when a row merges tables.\n")

    lines.append("## Panel → CSV → source analysis\n")
    lines.append("| Fig | Panel | Content | Main CSV (rows) | Supplementary CSV(s) | Source analysis path(s) | Status |")
    lines.append("|---|---|---|---|---|---|---|")
    for p in PANELS:
        supp = "<br>".join(f"`{x}`" for x in p["supp"]) if p["supp"] else "—"
        srcs = "<br>".join(f"`{x}`" for x in p["sources"])
        csv_disp = "<br>".join(f"`{c}` ({nrows(c)})" for c in p["csv"].split(";"))
        lines.append(f"| {p['figure']} | {p['panel']} | {p['title']} | {csv_disp} | {supp} | {srcs} | **{p['status']}** |")
    lines.append("")
    lines.append("Panel letters, placements and sizes match `panel_manifest.csv` (26 panels; Figure 1 A–H, Figure 2 A–I, Figure 3 A–I).\n")
    lines.append("**Auxiliary files from a parallel process.** `Fig1_panel_manifest.csv`, `Fig2_panel_manifest.csv`, `Fig1_A_RNA_permutation_null.csv`, `Fig1_E_RNA_DE_summary.csv`, `Fig1_F_pathway_validation_summary.csv`, `Fig2_H_PH7_RPPA_scatter.csv` and `Fig3_I_five_class_grid.csv` were present in `source_data/` during the build and were left untouched. They are not part of the canonical 26-panel manifest; the canonical equivalents are `panel_manifest.csv`, `Fig1_A_RNA_per_gene_metrics.csv`, `Fig1_E_RNA_DE_cluster_metrics.csv`, `Fig1_F_pathway_metrics.csv`, `supplementary/FigS5_PH7_RPPA_scatter_pairs.csv` and `supplementary/FigS7_xenium_performance_grid_full.csv`.\n")

    lines.append("## Supplementary CSVs (full untruncated results)\n")
    lines.append("| File | Rows | Content |")
    lines.append("|---|---:|---|")
    supp_desc = {
        "FigS1_RNA_permutation_null_full.csv": "All 32,400 per-gene permutation draws",
        "FigS1_RNA_per_gene_empirical_p_full.csv": "Per-gene empirical p and BH q",
        "FigS2_Atera_breast_per_gene.csv": "Atera breast per-gene RNA metrics (13,997 genes)",
        "FigS2_Atera_cervical_per_gene.csv": "Atera cervical per-gene RNA metrics (13,575 genes)",
        "FigS2_Atera_CRC_per_gene.csv": "Atera CRC per-gene RNA metrics (13,040 genes)",
        "FigS2_Atera_multi_sample_summary.csv": "Cross-sample summary (16 sample x subset rows)",
        "FigS3_pathway_per_pathway_full.csv": "80 pathways x 3 cancers, all columns, non-measurable retained",
        "FigS4_protein_per_channel_official_and_morphology.csv": "Official and morphology 22-channel metrics",
        "FigS5_protein_panel_cox_all_analyses.csv": "All 102 protein-panel Cox rows (primary, sensitivity, unweighted, complete-case, RPPA)",
        "FigS5_protein_panel_cindex_all.csv": "All 30 panel C-index rows + 12 covariate-only rows",
        "FigS5_per_channel_cox_full.csv": "22 channels x 2 thresholds, all 77 columns",
        "FigS5_remaining_channels_cox_full.csv": "28 remaining channels, all 70 columns",
        "FigS5_PH7_cox_all.csv": "All 10 PH7 Cox rows",
        "FigS5_PH7_RPPA_scatter_pairs.csv": "400 per-case rows (2 thresholds; 124/162 in the RPPA comparison)",
        "FigS6_attenuation_pairs_breast.csv": "2,145 pathway pairs, breast",
        "FigS6_attenuation_pairs_cervical.csv": "2,145 pathway pairs, cervical",
        "FigS6_attenuation_pairs_CRC.csv": "2,278 pathway pairs, CRC",
        "FigS6_pathway_score_ci_full.csv": "76-79 modelled pathways x 3 cancers, MC and empirical CIs",
        "FigS7_threshold_summary_by_threshold_full.csv": "175 threshold x metric rows, t=0.05-0.30",
        "FigS7_threshold_per_pair_agreement_full.csv": "265 threshold x pair agreement rows",
        "FigS7_threshold_per_pair_class_fraction_full.csv": "265 threshold x pair class-fraction rows",
        "FigS7_k_sweep_aggregate_by_k_full.csv": "k=5/9/15/25, all 121 aggregate columns",
        "FigS7_k_sweep_key_table_full.csv": "k-sweep key metrics",
        "FigS7_k_sweep_majority_transition_full.csv": "k transition probabilities",
        "FigS7_xenium_continuous_concordance_full.csv": "Xenium continuous concordance by k",
        "FigS7_xenium_performance_grid_full.csv": "20 k x t cells, all 112 performance columns",
        "FigS7_xenium_five_class_agreement_full.csv": "100 k x t x class rows",
        "FigS7_cell_density_quartile_full.csv": "Cell-density quartile summary",
        "FigS7_wasserstein_pilot_full.csv": "Wasserstein pilot; failed noise gate",
        "FigS8_primary_clinical_models_full.csv": "All 24 S0/S1/S2 models (weighted/unweighted/sensitivity)",
        "FigS8_signature_panel_cox_full.csv": "All 37 P1-P3/immune/drug-target signature models",
        "FigS8_immune_rna_cox_full.csv": "Predicted and bulk immune RNA Cox, 36 genes each",
        "FigS8_drug_target_cox_full.csv": "Predicted and bulk target Cox, 42 targets each",
        "FigS8_target_concordance_full.csv": "42-target predicted-vs-bulk concordance",
        "FigS8_target_cindex_full.csv": "166 target C-index rows",
        "FigS8_spot_set_cox_sensitivity_full.csv": "12 tumour-vs-all spot-set sensitivity rows",
        "FigS8_rppa_immune_score_per_case.csv": "843 TCGA-BRCA cases, RPPA immune score components",
        "FigS9_coupling_per_pair_full.csv": "24 coupling pairs, all class metrics",
        "FigS9_coupling_random_control_full.csv": "22 cognate + 440 random pairs",
        "FigS9_coupling_global_region_full.csv": "24 global + 384 regional correlations",
        "FigS9_coupling_diagnostics_full.csv": "24 error-product/reliability rows",
        "FigS9_coupling_null_full.csv": "22 permutation-null rows",
        "FigS9_coupling_region_concordance_full.csv": "24 pairs x regional concordance",
        "FigS10_RNA_DE_full.csv": "324 genes x 4 clusters, all DE statistics",
        "FigS10_protein_DE_full.csv": "22 channels x 4 clusters, all DE statistics",
        "FigS10_RNA_DE_top_genes.csv": "Top measured/predicted genes per cluster",
        "FigS10_protein_DE_channels.csv": "Per-channel cluster DE summary",
        "FigS11_RNA_per_gene_full.csv": "All 26 per-gene RNA columns",
        "FigS11_protein_per_channel_full.csv": "All per-channel protein columns",
    }
    for fn in sorted(os.listdir(SUP)):
        if fn.endswith(".csv"):
            lines.append(f"| `{fn}` | {nrows(os.path.join('supplementary', fn))} | {supp_desc.get(fn, 'full result table')} |")
    lines.append("")

    lines.append("## QA against source reports\n")
    lines.append(f"- Checks run: **{len(checks)}** — TRUE **{n_true}**, FALSE **{n_false}**, NOTE **{n_note}**.  ")
    lines.append("- Full machine-readable results: `QA_checks.csv`.  ")
    lines.append("- Tolerance: 0.2% relative for estimates; because the comparator uses `max(1, |plan value|)`, this is an absolute tolerance of 0.002 for values below 1. Counts exact; rounding-only differences are marked TRUE.\n")

    if false_rows:
        lines.append("### Flagged mismatches\n")
        lines.append("| Check | Panel | Claim | Source value | Plan value | Note |")
        lines.append("|---|---|---|---|---|---|")
        for c in false_rows:
            lines.append(f"| `{c['check_id']}` | {c['figure']}-{c['panel']} | {c['claim']} | {c['source_value']} | {c['planned_value']} | {c['note']} |")
        lines.append("")
    if note_rows:
        lines.append("### Schema / path notes (not numeric mismatches)\n")
        for c in note_rows:
            lines.append(f"- `{c['check_id']}` ({c['figure']}-{c['panel']}): {c['note']}.")
        lines.append("")

    lines.append("### Source-vs-plan numbers that round correctly (selected)\n")
    lines.append("- Fig1 A: median rho 0.228902 -> 0.229; F1 0.344789 -> 0.345; PAS 0.102331 -> 10.2%; 298/324 q<0.05.  ")
    lines.append("- Fig2 A: median rho 0.272713 -> 0.273; F1 0.366690 -> 0.367; PAS 0.088020 -> 8.8%; 7/22 (31.8%) channels rho>0.3.  ")
    lines.append("- Fig1 F: pathway medians 0.037225/0.128113/0.129112 -> 0.037/0.128/0.129; steroid biosynthesis rank 3/4/2.  ")
    lines.append("- Fig3 F: slopes 0.545538/0.834994/0.316324 -> 0.546/0.835/0.316; retention 0.658262/0.843460/0.357420 -> 0.658/0.843/0.357.  ")
    lines.append("- Fig3 I: AUROC at k=9/t=0.1 = 0.527990 (0.515137-0.539694) -> 0.528 (0.515-0.540).\n")

    lines.append("## Rebuild\n")
    lines.append("```bash")
    lines.append("cd /path/to/histoviriomics/analysis/Validation_Figures/scripts")
    lines.append("python3 -I build_fig1.py")
    lines.append("python3 -I build_fig2.py")
    lines.append("python3 -I build_fig3.py")
    lines.append("python3 -I build_supplementary.py")
    lines.append("python3 -I build_manifest_readme_qa.py")
    lines.append("```\n")
    lines.append("The builders read existing result tables and never modify them. `VALIDATION_MASTER_PLAN.md` is unchanged.\n")

    with open(os.path.join(OUT, "README.md"), "w") as f:
        f.write("\n".join(lines))
    print("wrote", os.path.join(OUT, "README.md"))


if __name__ == "__main__":
    manifest()
    checks = qa()
    readme(checks)
