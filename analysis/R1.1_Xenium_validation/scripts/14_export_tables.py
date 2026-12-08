#!/usr/bin/env python3
"""Assemble the R1.1 supplementary tables (CSV + one Excel workbook)."""
import json
import os
import numpy as np
import pandas as pd

ROOT = "/path/to/histoviriomics/analysis/R1.1_Xenium_validation"
RES = os.path.join(ROOT, "results")

rna = pd.read_csv(os.path.join(RES, "per_gene_rna_metrics.csv"))
prot = pd.read_csv(os.path.join(RES, "per_protein_metrics_official.csv"))
coup = pd.read_csv(os.path.join(RES, "coupling_per_pair.csv"))
coupb = pd.read_csv(os.path.join(RES, "coupling_per_pair_binary.csv"))
diag = pd.read_csv(os.path.join(RES, "coupling_diagnostics.csv"))
rc = pd.read_csv(os.path.join(RES, "coupling_random_control.csv"))
reg5 = pd.read_csv(os.path.join(RES, "regional_five_metrics.csv"))
rna_s = json.load(open(os.path.join(RES, "rna_summary.json")))
prot_s = json.load(open(os.path.join(RES, "protein_summary.json")))["official"]
coup_s = json.load(open(os.path.join(RES, "coupling_summary.json")))
coupb_s = json.load(open(os.path.join(RES, "coupling_binary_summary.json")))

# merge coupling continuous + binary
coup_all = coup.merge(coupb, on=["protein", "gene"], suffixes=("", "_binary"))
coup_all.to_csv(os.path.join(RES, "Table_S3_coupling_per_pair.csv"), index=False)
rna.to_csv(os.path.join(RES, "Table_S1_RNA_per_gene.csv"), index=False)
prot.to_csv(os.path.join(RES, "Table_S2_protein_per_channel.csv"), index=False)
diag.to_csv(os.path.join(RES, "Table_S5_coupling_diagnostics.csv"), index=False)
rc.to_csv(os.path.join(RES, "Table_S6_coupling_random_control.csv"), index=False)

rows = [
    dict(modality="RNA", n_units=int(len(rna)),
         unit="genes", accuracy=rna_s["accuracy_median"],
         sensitivity=rna_s["sensitivity_median"],
         specificity=rna_s["specificity_median"], f1=rna_s["f1_median"],
         auroc=rna_s["auroc_median"], pas=rna_s["pas_median"],
         notes="top-quartile expression; 16,002 spots"),
    dict(modality="Virtual protein", n_units=int(len(prot)),
         unit="channels", accuracy=prot_s["accuracy_median"],
         sensitivity=prot_s["sensitivity_median"],
         specificity=prot_s["specificity_median"], f1=prot_s["f1_median"],
         auroc=prot_s["auroc_median"], pas=prot_s["pas_median"],
         notes="top-quartile expression; 16,002 spots"),
    dict(modality="RNA-protein coupling", n_units=int(len(coupb)),
         unit="pairs", accuracy=coupb_s["median_accuracy"],
         sensitivity=coupb_s["median_sensitivity"],
         specificity=coupb_s["median_specificity"], f1=coupb_s["median_f1"],
         auroc=coupb_s["median_auroc"], pas=coupb_s["median_pas"],
         notes=("positive coupling = local r > 0.1; coupling concordance "
                f"median {coup_s['coupling_spearman_median']:.3f}; "
                f"kappa {coup_s['class_kappa_median']:.3f}")),
]
summ = pd.DataFrame(rows)
summ.to_csv(os.path.join(RES, "Table_S4_modality_summary.csv"), index=False)

readme = pd.DataFrame({
    "item": [
        "Sample", "Raw data", "Alignment", "RNA prediction", "Protein prediction",
        "Measured RNA", "Measured protein", "Metric definitions",
        "PAS definition", "Permutation null", "Coupling definition",
        "Coupling binary metrics", "Regional five metrics", "Files"],
    "description": [
        "10x Xenium Human Kidney FFPE Protein; 465,534 cells; 405 RNA targets; 27 protein targets",
        "Official outs.zip, 36,149,509,228 bytes; integrity verified",
        "ROSIE virtual DAPI to measured DAPI, SIFT affine, 152 inliers; 16,002 spots inside ROI",
        "STPath, 20,006 spots x 15,414 genes",
        "ROSIE, 50 channels at the same spots, 112x112 px square mean",
        "Official cell_feature_matrix Gene Expression features; pseudospot logCPM",
        "Official Protein Expression features, mean per spot",
        "Pearson/Spearman; accuracy/sensitivity/specificity/precision/F1/AUROC/AUPRC at top quartile; detection metrics",
        "Fraction of spots with |z_pred - z_meas| > 2 after per-unit standardisation; rank-PAS as secondary",
        "100 permutations per gene for correlation, 20 for classification; BH-FDR",
        "Local Spearman across spot + 8 nearest valid spots; five categories at |r|=0.1",
        "Positive coupling defined as local r > 0.1; accuracy/sensitivity/specificity/F1/AUROC/PAS across spots",
        "Same five metrics per 4x4 spatial bin, using global thresholds; medians across genes/channels",
        "Table_S1 RNA, S2 protein, S3 coupling, S4 summary, S5 diagnostics, S6 random control; Regional_five_metrics sheet",
    ],
})

# selected examples shown in the composite figure
sel_rna = rna[rna.gene.isin(["CD93", "PECAM1", "VWF", "CD3E"])].copy()
sel_rna.insert(0, "modality", "RNA")
sel_rna.insert(1, "unit", sel_rna["gene"])
sel_prot = prot[prot.protein.isin(["CD45", "CD45RO", "PanCK", "CD4"])].copy()
sel_prot.insert(0, "modality", "Protein")
sel_prot.insert(1, "unit", sel_prot["protein"])
sel_coup = coup_all[coup_all.apply(lambda r: (r.protein, r.gene) in
    [("CD20", "MS4A1"), ("CD45", "PTPRC"), ("CD45RO", "PTPRC"),
     ("CD31", "PECAM1")], axis=1)].copy()
sel_coup.insert(0, "modality", "Coupling")
sel_coup.insert(1, "unit", sel_coup["protein"] + "-" + sel_coup["gene"])
cols = ["modality", "unit", "accuracy", "sensitivity", "specificity",
        "f1", "auroc", "pas", "spearman", "r_pred_vs_meas_spearman"]
sel = pd.concat([sel_rna.reindex(columns=cols),
                 sel_prot.reindex(columns=cols),
                 sel_coup.reindex(columns=cols)], ignore_index=True)
sel.to_csv(os.path.join(RES, "Table_S7_selected_examples.csv"), index=False)

xl = os.path.join(RES, "R1.1_tables.xlsx")
with pd.ExcelWriter(xl, engine="openpyxl") as w:
    readme.to_excel(w, sheet_name="README", index=False)
    summ.to_excel(w, sheet_name="Modality_summary", index=False)
    sel.to_excel(w, sheet_name="Selected_examples", index=False)
    rna.to_excel(w, sheet_name="RNA_per_gene", index=False)
    prot.to_excel(w, sheet_name="Protein_per_channel", index=False)
    coup_all.to_excel(w, sheet_name="Coupling_per_pair", index=False)
    diag.to_excel(w, sheet_name="Coupling_diagnostics", index=False)
    rc.to_excel(w, sheet_name="Random_control", index=False)
    reg5.to_excel(w, sheet_name="Regional_five_metrics", index=False)
print("wrote", xl)
print(summ.round(3).to_string(index=False))
