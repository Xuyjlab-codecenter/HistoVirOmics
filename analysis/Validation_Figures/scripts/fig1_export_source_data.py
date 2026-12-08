#!/usr/bin/env python3
"""Export Figure 1 (gene/RNA validation) source tables.

Reads only existing frozen result tables and writes tidy per-panel CSVs to
/path/to/histoviriomics/analysis/Validation_Figures/source_data/Fig1_*.csv.
No result table is modified. No number is invented: every value comes from an
existing file; derived columns (gene class, expression stratum, map z-scores)
are deterministic functions of those files.
"""
import json
import os

import numpy as np
import pandas as pd

ROOT = "/path/to/histoviriomics/analysis"
OUT = os.path.join(ROOT, "Validation_Figures", "source_data")
os.makedirs(OUT, exist_ok=True)

R11 = os.path.join(ROOT, "R1.1_Xenium_validation", "results")
ATERA = os.path.join(ROOT, "Atera_validation", "results")
DEC = os.path.join(ROOT, "R2.5_validation", "de_concordance")
PATH = os.path.join(ROOT, "R1.8_uncertainty", "atera_pathway")
DT = os.path.join(ROOT, "R2.5_validation", "drug_targets")

SRC_GENE = os.path.join(R11, "per_gene_rna_metrics.csv")
SRC_P = os.path.join(R11, "rna_per_gene_empirical_p.csv")
SRC_NULL = os.path.join(R11, "rna_permutation_null.csv")
SRC_GROUP = os.path.join(R11, "rna_group_summary.csv")
SRC_NPZ = os.path.join(R11, "rna_plot_arrays.npz")
SRC_REG = os.path.join(R11, "regional_five_metrics.csv")
SRC_ATERA = os.path.join(ATERA, "atera_multi_sample_summary.csv")
SRC_DE_M = os.path.join(DEC, "rna_de_metrics.csv")
SRC_DE_F = os.path.join(DEC, "rna_de_full.csv")
SRC_DE_S = os.path.join(DEC, "de_concordance_summary.json")
SRC_PATH = {
    "Breast": os.path.join(PATH, "per_pathway_metrics_WTA_Preview_FFPE_Breast_Cancer.csv"),
    "Cervical": os.path.join(PATH, "per_pathway_metrics_WTA_Preview_FFPE_Cervical_Cancer.csv"),
    "CRC": os.path.join(PATH, "per_pathway_metrics_Atera_CRC.csv"),
}
SRC_PATH_SUM = os.path.join(PATH, "summary.json")
SRC_CONC = os.path.join(DT, "target_concordance.csv")

# Gene classes are the pre-specified lists used for R1.1 (scripts/06_figure_rna.py,
# scripts/07_stats_tables.py), restricted to genes present in the 324-gene panel.
VASCULAR = ["PECAM1", "VWF", "CD93", "CLEC14A", "ADGRL4", "PDGFRB", "THBS2"]
IMMUNE = ["PTPRC", "CD3E", "CD3D", "CD2", "CD8A", "CD4", "MS4A1", "CD79A",
          "CD68", "CD163", "CD14", "ITGAX", "GZMB", "PDCD1", "CD274",
          "LAG3", "VSIR", "HLA-DRA", "HLA-DRB1", "CD38", "CD40", "ICOS",
          "TIGIT", "FOXP3"]
STROMAL = ["VIM", "VCAN", "CAV1", "COL4A1", "COL4A2", "COL1A1", "COL1A2",
           "FN1", "SPARC", "LGALS3"]


def write(df, name):
    path = os.path.join(OUT, name)
    df.to_csv(path, index=False, na_rep="NA")
    print(f"wrote {path}  rows={len(df)}  cols={len(df.columns)}")


# ---------------------------------------------------------------- panel A
gene = pd.read_csv(SRC_GENE)
pemp = pd.read_csv(SRC_P)
assert len(gene) == 324 and gene.gene.nunique() == 324
assert set(gene.gene) == set(pemp.gene)

panel = gene.merge(pemp[["gene", "p_emp", "q_bh", "null_median", "null_q95"]],
                   on="gene", how="left", validate="one_to_one")

present = set(panel.gene)
cls = {}
for g in VASCULAR:
    if g in present:
        cls[g] = "Vascular"
for g in IMMUNE:
    if g in present:
        cls[g] = "Immune"
for g in STROMAL:
    if g in present:
        cls[g] = "Stromal-ECM"
panel["gene_class"] = panel.gene.map(cls).fillna("Other")

# expression strata: top/bottom 50 by measured mean logCPM
rank = panel.measured_mean_logcpm.rank(method="first", ascending=False)
panel["expression_stratum"] = np.where(rank <= 50, "Top-50",
                                       np.where(rank > 324 - 50, "Bottom-50",
                                                "Middle"))

# verify against the frozen group summary before writing
gs = pd.read_csv(SRC_GROUP)
gmap = {"All evaluable genes": panel.spearman.median(),
        "Top 50 by measured expression":
            panel.loc[panel.expression_stratum == "Top-50", "spearman"].median(),
        "Bottom 50 by measured expression":
            panel.loc[panel.expression_stratum == "Bottom-50", "spearman"].median(),
        "Vascular": panel.loc[panel.gene_class == "Vascular", "spearman"].median(),
        "Immune": panel.loc[panel.gene_class == "Immune", "spearman"].median(),
        "Stromal/ECM": panel.loc[panel.gene_class == "Stromal-ECM", "spearman"].median(),
        "Other genes": panel.loc[panel.gene_class == "Other", "spearman"].median()}
for _, r in gs.iterrows():
    assert abs(gmap[r.group] - r.spearman_median) < 1e-12, (r.group, gmap[r.group], r.spearman_median)
counts = panel.gene_class.value_counts()
assert counts["Vascular"] == 7 and counts["Immune"] == 21 and counts["Stromal-ECM"] == 3
assert (panel.q_bh < 0.05).sum() == 298

metric_cols = ["gene", "n_spots", "measured_detection_frac",
               "measured_mean_logcpm", "spearman", "pearson",
               "spearman_mean_agg", "rmse_z", "mae_z", "pas", "rank_pas",
               "accuracy", "sensitivity", "specificity", "precision", "f1",
               "auroc", "auprc", "det_accuracy", "det_sensitivity",
               "det_specificity", "det_precision", "det_f1", "det_auroc",
               "det_auprc", "det_frac_measured", "p_emp", "q_bh",
               "null_median", "null_q95"]
a = panel[metric_cols].copy()
a.insert(0, "figure", "F1")
a.insert(1, "panel", "A")
a.insert(2, "unit_type", "gene")
a.insert(3, "unit_id", a.gene)
a.insert(4, "unit_label", a.gene)
a.insert(5, "group", panel.gene_class.values)
a.insert(6, "gene_class", panel.gene_class.values)
a.insert(7, "expression_stratum", panel.expression_stratum.values)
a.insert(8, "n", 16002)
a.insert(9, "status", "validated")
a.insert(10, "source_file", f"{SRC_GENE}; {SRC_P}")
a.insert(11, "note",
         "top-quartile classification against measured top quartile; "
         "PAS = fraction of spots with |z_pred-z_meas|>2 after per-gene "
         "standardisation; q_bh = BH over 324 genes x 100 permutations")
write(a, "Fig1_A_RNA_per_gene_metrics.csv")

# supporting permutation null (for the panel A inset)
null = pd.read_csv(SRC_NULL)
n = pd.DataFrame({
    "figure": "F1", "panel": "A", "unit_type": "gene_permutation",
    "unit_id": null.gene + "|perm" + null.perm.astype(str),
    "unit_label": null.gene, "group": null.gene, "perm": null.perm,
    "n": 1, "status": "validated", "source_file": SRC_NULL,
    "note": "label-permutation null for per-gene Spearman rho; 100 permutations per gene",
    "spearman": null.spearman})
write(n, "Fig1_A_RNA_permutation_null.csv")

# ---------------------------------------------------------------- panel B
b = gs.copy().rename(columns={"group": "group_label"})
ren = {"All evaluable genes": "All", "Top 50 by measured expression": "Top-50",
       "Bottom 50 by measured expression": "Bottom-50",
       "Vascular": "Vascular", "Immune": "Immune",
       "Stromal/ECM": "Stromal-ECM", "Other genes": "Other"}
b.insert(0, "figure", "F1")
b.insert(1, "panel", "B")
b.insert(2, "unit_type", "gene_class")
b.insert(3, "unit_id", b.group_label.map(ren))
b.insert(4, "unit_label", b.group_label)
b.insert(5, "group", b.group_label.map(ren))
b.insert(6, "n", b.n_genes)
b.insert(7, "status", np.where(b.group_label == "Stromal/ECM", "not_supported", "validated"))
b.insert(8, "source_file", SRC_GROUP)
notes = []
for g in b.group_label:
    if g == "Stromal/ECM":
        notes.append("n=3 (VIM, VCAN, CAV1); median rho is negative; "
                     "stromal/ECM readout is not supported")
    elif g == "All evaluable genes":
        notes.append("all 324 evaluable genes")
    elif g.startswith("Top 50"):
        notes.append("top 50 by measured mean logCPM")
    elif g.startswith("Bottom 50"):
        notes.append("bottom 50 by measured mean logCPM")
    else:
        notes.append("pre-specified class list from R1.1; measured-reference Spearman")
notes = [x + "; q25/q75 from per-gene values in Fig1_A" for x in notes]
b.insert(9, "note", notes)
# q25/q75 are deterministic quantiles of the per-gene Spearman values in Fig1_A
q25, q75 = [], []
for g in b.group_label:
    if g == "All evaluable genes":
        vals = panel.spearman
    elif g.startswith("Top 50"):
        vals = panel.loc[panel.expression_stratum == "Top-50", "spearman"]
    elif g.startswith("Bottom 50"):
        vals = panel.loc[panel.expression_stratum == "Bottom-50", "spearman"]
    elif g == "Stromal/ECM":
        vals = panel.loc[panel.gene_class == "Stromal-ECM", "spearman"]
    elif g == "Other genes":
        vals = panel.loc[panel.gene_class == "Other", "spearman"]
    else:
        vals = panel.loc[panel.gene_class == g, "spearman"]
    q25.append(float(vals.quantile(0.25)))
    q75.append(float(vals.quantile(0.75)))
b["spearman_q25"] = q25
b["spearman_q75"] = q75
b = b[["figure", "panel", "unit_type", "unit_id", "unit_label", "group",
       "n", "status", "source_file", "note", "n_genes", "spearman_median",
       "spearman_q25", "spearman_q75", "pearson_median", "auroc_median",
       "f1_median", "accuracy_median", "sensitivity_median",
       "specificity_median", "pas_median", "det_auroc_median",
       "det_f1_median"]]
write(b, "Fig1_B_RNA_class_summary.csv")

# ---------------------------------------------------------------- panel C
arr = np.load(SRC_NPZ, allow_pickle=True)
xy = arr["xy"]
genes = arr["genes"].astype(str)
y_true, y_pred = arr["y_true"], arr["y_pred"]
example_genes = ["CD93", "PECAM1", "VWF", "CD3E"]
rows = []
for g in example_genes:
    j = int(np.where(genes == g)[0][0])
    vals_t = y_true[:, j].astype(float)
    vals_p = y_pred[:, j].astype(float)
    zt = (vals_t - vals_t.mean()) / (vals_t.std() + 1e-12)
    zp = (vals_p - vals_p.mean()) / (vals_p.std() + 1e-12)
    rows.append(pd.DataFrame({
        "figure": "F1", "panel": "C", "unit_type": "gene_spot",
        "unit_id": g, "unit_label": g, "group": cls.get(g, "Other"),
        "x": xy[:, 0], "y": xy[:, 1], "z_measured": zt, "z_predicted": zp,
        "n": 16002, "status": "validated", "source_file": SRC_NPZ,
        "note": "per-spot z-score; fixed colour limits -2 to +2"}))
c = pd.concat(rows, ignore_index=True)
assert len(c) == 64008
write(c, "Fig1_C_RNA_spatial_maps.csv")

# ---------------------------------------------------------------- panel D
at = pd.read_csv(SRC_ATERA)
order = {"Kidney": 0, "Breast": 1, "Cervical": 2, "CRC": 3}
at["_o"] = at["sample"].map(order)
at = at.sort_values(["_o", "subset"]).drop(columns="_o")
stat = []
note = []
for _, r in at.iterrows():
    if r.subset == "top-100 var":
        stat.append("validated")
        note.append("top-100 variable genes; positive cross-sample result")
    elif r["sample"] == "Kidney":
        stat.append("validated")
        note.append("Xenium kidney, same 324-gene panel")
    elif r.subset == "kidney-panel":
        stat.append("exploratory")
        note.append("shared kidney panel (~300 genes); Atera RNA only; one sample per cancer")
    elif r.subset == "all":
        stat.append("exploratory")
        note.append("all predicted genes; Atera RNA only; not the shared panel")
    else:
        stat.append("exploratory")
        note.append("top-500 variable genes; Atera RNA only; one sample per cancer")
at.insert(0, "figure", "F1")
at.insert(1, "panel", "D")
at.insert(2, "unit_type", "sample_subset")
at.insert(3, "unit_id", at["sample"] + "|" + at.subset)
at.insert(4, "unit_label", at["sample"] + " " + at.subset)
at.insert(5, "group", at["sample"])
at.insert(6, "n", at.n_genes)
at.insert(7, "status", stat)
at.insert(8, "source_file", SRC_ATERA)
at.insert(9, "note", note)
d = at[["figure", "panel", "unit_type", "unit_id", "unit_label", "group",
        "n", "status", "source_file", "note", "sample", "subset", "n_genes",
        "spearman", "accuracy", "sensitivity", "specificity", "f1", "pas",
        "auroc"]]
assert len(d) == 16
write(d, "Fig1_D_RNA_cross_sample.csv")

# ---------------------------------------------------------------- panel E
dem = pd.read_csv(SRC_DE_M)
de = dem.copy()
de.insert(0, "figure", "F1")
de.insert(1, "panel", "E")
de.insert(2, "unit_type", "cluster")
de.insert(3, "unit_id", de.cluster.astype(str))
de.insert(4, "unit_label", "Cluster " + de.cluster.astype(str))
de.insert(5, "group", "cluster")
de.insert(6, "n", de.n_spots)
de.insert(7, "status", "validated")
de.insert(8, "source_file", SRC_DE_M)
de.insert(9, "note",
          "Wilcoxon cluster-vs-rest; BH q<0.05 and |logFC|>0.25; "
          "direction agreement among measured-significant genes")
write(de, "Fig1_E_RNA_DE_cluster_metrics.csv")

with open(SRC_DE_S) as fh:
    des = json.load(fh)
r = des["rna"]
e_sum = pd.DataFrame([{
    "figure": "F1", "panel": "E", "unit_type": "de_summary", "unit_id": "overall",
    "unit_label": "All 4 clusters", "group": "overall", "n": 1296,
    "status": "validated", "source_file": SRC_DE_S,
    "note": "median across 4 clusters; direction agreement among measured-significant genes",
    "logfc_spearman_median": r["logfc_spearman_median"],
    "logfc_pearson_median": r["logfc_pearson_median"],
    "sign_agreement_median": r["sign_agreement_median"],
    "direction_agreement_measured_sig_median": r["direction_agreement_measured_sig_median"],
    "jaccard_median": r["jaccard_median"],
    "precision_median": r["precision_median"],
    "recall_median": r["recall_median"],
    "f1_median": r["f1_median"]}])
write(e_sum, "Fig1_E_RNA_DE_summary.csv")

defull = pd.read_csv(SRC_DE_F)
ef = defull.copy()
ef.insert(0, "figure", "F1")
ef.insert(1, "panel", "E")
ef.insert(2, "unit_type", "cluster_gene")
ef.insert(3, "unit_id", ef.cluster.astype(str) + "|" + ef.gene)
ef.insert(4, "unit_label", ef.gene)
ef.insert(5, "group", "cluster_" + ef.cluster.astype(str))
ef.insert(6, "n", 1)
ef.insert(7, "status", "validated")
ef.insert(8, "source_file", SRC_DE_F)
ef.insert(9, "note",
          "measured vs predicted cluster-vs-rest logFC; q from Wilcoxon BH")
ef = ef[["figure", "panel", "unit_type", "unit_id", "unit_label", "group",
         "cluster", "gene", "n", "status", "source_file", "note",
         "measured_logFC", "predicted_logFC", "measured_q", "predicted_q",
         "measured_sig", "predicted_sig", "both_sig", "sign_concordant"]]
assert len(ef) == 1296
write(ef, "Fig1_E_RNA_DE_logfc.csv")

# ---------------------------------------------------------------- panel F
frows = []
for cancer, path in SRC_PATH.items():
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
              "AUCell top 5% of shared genes, equal weights; spot-level Spearman; "
              "one sample per cancer; cancers not pooled; BH not applied")
    keep = ["figure", "panel", "unit_type", "unit_id", "unit_label", "group",
            "n", "status", "source_file", "note", "sample", "pathway",
            "n_overlap_genes", "n_spots", "measurable", "spearman",
            "spearman_ci_lo", "spearman_ci_hi", "pearson", "icc_2_1",
            "calib_slope", "resid_sd_raw", "resid_sd_calib",
            "mean_diff_pred_minus_meas", "rmse_raw"]
    frows.append(p[keep])
f = pd.concat(frows, ignore_index=True)
assert len(f) == 207
write(f, "Fig1_F_pathway_metrics.csv")

with open(SRC_PATH_SUM) as fh:
    ps = json.load(fh)
srows = []
for cancer, key in (("Breast", "WTA_Preview_FFPE_Breast_Cancer"),
                    ("Cervical", "WTA_Preview_FFPE_Cervical_Cancer"),
                    ("CRC", "Atera_CRC")):
    s = ps["samples"][key]
    srows.append({
        "figure": "F1", "panel": "F", "unit_type": "pathway_summary",
        "unit_id": cancer, "unit_label": cancer, "group": cancer,
        "n": s["n_pathways_measurable"], "status": "exploratory",
        "source_file": SRC_PATH_SUM,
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
        "resid_sd_over_measured_sd": ps["error_model"][key]["median_resid_sd_over_measured_sd"]})
write(pd.DataFrame(srows), "Fig1_F_pathway_validation_summary.csv")

# ---------------------------------------------------------------- panel G
g = pd.read_csv(SRC_CONC)
status = np.where(g.target == "PIK3CA", "exploratory", "not_supported")
notes = []
for _, r in g.iterrows():
    if r.target == "PIK3CA":
        notes.append("bulk positive control only: bulk q=0.0266, predicted q=0.9857; "
                     "not cross-modality replication")
    elif r.predicted_estimable != "yes":
        notes.append("not estimable in the predicted cohort")
    else:
        notes.append("predicted target ranking not supported; "
                     "BH family = 41 predicted targets")
g.insert(0, "figure", "F1")
g.insert(1, "panel", "G")
g.insert(2, "unit_type", "target")
g.insert(3, "unit_id", g.target)
g.insert(4, "unit_label", g.target)
g.insert(5, "group", g.category)
g.insert(6, "n", g.n_predicted)
g.insert(7, "status", status)
g.insert(8, "source_file", SRC_CONC)
g.insert(9, "note", notes)
assert len(g) == 42
write(g, "Fig1_G_drug_target_concordance.csv")

# ---------------------------------------------------------------- panel H
reg = pd.read_csv(SRC_REG)
reg = reg[reg.modality == "RNA"].copy()
long = reg.melt(id_vars=["bin", "y_region", "x_region", "n_spots", "n_units"],
                value_vars=["accuracy", "sensitivity", "specificity", "f1", "pas"],
                var_name="metric", value_name="value")
long.insert(0, "figure", "F1")
long.insert(1, "panel", "H")
long.insert(2, "unit_type", "region_metric")
long.insert(3, "unit_id", "y" + long.y_region.astype(str) + "_x" + long.x_region.astype(str) + "|" + long.metric)
long.insert(4, "unit_label", "y" + long.y_region.astype(str) + "x" + long.x_region.astype(str) + " " + long.metric)
long.insert(5, "group", long.metric)
long.insert(6, "x", long.x_region)
long.insert(7, "y", long.y_region)
long.insert(8, "n", long.n_spots)
long.insert(9, "status", "exploratory")
long.insert(10, "source_file", SRC_REG)
long.insert(11, "note",
            "4x4 equal-area bin; global thresholds fixed; median across 324 genes")
long = long[["figure", "panel", "unit_type", "unit_id", "unit_label", "group",
             "x", "y", "metric", "value", "n", "status", "source_file", "note"]]
assert len(long) == 80
write(long, "Fig1_H_regional_RNA_metrics.csv")

# ---------------------------------------------------------------- manifest
manifest = pd.DataFrame([
    ("F1", "A", "Per-gene RNA accuracy and permutation null", "Fig1_A_RNA_per_gene_metrics.csv; Fig1_A_RNA_permutation_null.csv", "main", "108x52", "validated", 1),
    ("F1", "B", "Median rho by gene class and expression stratum", "Fig1_B_RNA_class_summary.csv", "main", "60x52", "validated", 2),
    ("F1", "C", "Representative measured vs predicted RNA maps", "Fig1_C_RNA_spatial_maps.csv", "main", "116x48", "validated", 3),
    ("F1", "D", "Cross-sample RNA replication", "Fig1_D_RNA_cross_sample.csv", "main", "52x48", "validated", 4),
    ("F1", "E", "RNA cluster differential expression", "Fig1_E_RNA_DE_cluster_metrics.csv; Fig1_E_RNA_DE_summary.csv; Fig1_E_RNA_DE_logfc.csv", "main", "83x55", "validated", 5),
    ("F1", "F", "KEGG metabolic pathway validation", "Fig1_F_pathway_metrics.csv; Fig1_F_pathway_validation_summary.csv", "main", "85x55", "exploratory", 6),
    ("F1", "G", "Drug-target predicted vs bulk concordance", "Fig1_G_drug_target_concordance.csv", "main", "106x50", "not_supported", 7),
    ("F1", "H", "4x4 regional five-metric grid", "Fig1_H_regional_RNA_metrics.csv", "main", "62x50", "exploratory", 8),
], columns=["figure", "panel", "title", "csv", "placement", "size_mm", "status", "caption_order"])
write(manifest, "Fig1_panel_manifest.csv")

print("\nAll Figure 1 source tables written.")
print("Key checks: genes=%d, BH<0.05=%d, maps=%d, DE rows=%d, pathways=%d, targets=%d, regions=%d"
      % (len(a), int((a.q_bh < 0.05).sum()), len(c), len(ef), len(f), len(g), len(long)))
