#!/usr/bin/env python3
"""R1.1 step 7: per-gene empirical P values / FDR and summary tables."""
import os
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

ROOT = "/path/to/histoviriomics/analysis/R1.1_Xenium_validation"
RES = os.path.join(ROOT, "results")

d = pd.read_csv(os.path.join(RES, "per_gene_rna_metrics.csv"))
null = pd.read_csv(os.path.join(RES, "rna_permutation_null.csv"))
rows = []
for g, sub in null.groupby("gene"):
    obs = d.loc[d.gene == g, "spearman"]
    if obs.empty:
        continue
    obs = float(obs.iloc[0])
    vals = sub.spearman.dropna().values
    p = (1 + np.sum(vals >= obs)) / (1 + len(vals))
    rows.append(dict(gene=g, spearman_obs=obs, null_median=float(np.median(vals)),
                     null_q95=float(np.quantile(vals, 0.95)), p_emp=p))
p = pd.DataFrame(rows)
p["q_bh"] = false_discovery_control(p.p_emp, method="bh")
p = p.sort_values("p_emp")
p.to_csv(os.path.join(RES, "rna_per_gene_empirical_p.csv"), index=False)
print("genes tested", len(p), "p<0.05", int((p.p_emp < 0.05).sum()),
      "q<0.05", int((p.q_bh < 0.05).sum()))

# summary table by group
cls = {
    "Vascular": ["PECAM1", "VWF", "CD93", "CLEC14A", "ADGRL4", "PDGFRB", "THBS2"],
    "Immune": ["PTPRC", "CD3E", "CD3D", "CD2", "CD8A", "CD4", "MS4A1", "CD79A",
               "CD68", "CD163", "CD14", "ITGAX", "GZMB", "PDCD1", "CD274",
               "LAG3", "VSIR", "HLA-DRA", "HLA-DRB1", "CD38", "CD40", "ICOS",
               "TIGIT", "FOXP3"],
    "Stromal/ECM": ["VIM", "VCAN", "CAV1", "COL4A1", "COL4A2", "COL1A1",
                    "COL1A2", "FN1", "SPARC", "LGALS3"],
}
out = []
def add(name, sub):
    out.append(dict(group=name, n_genes=len(sub),
                    spearman_median=float(sub.spearman.median()),
                    pearson_median=float(sub.pearson.median()),
                    auroc_median=float(sub.auroc.median()),
                    f1_median=float(sub.f1.median()),
                    accuracy_median=float(sub.accuracy.median()),
                    sensitivity_median=float(sub.sensitivity.median()),
                    specificity_median=float(sub.specificity.median()),
                    pas_median=float(sub.pas.median()),
                    det_auroc_median=float(sub.det_auroc.median()),
                    det_f1_median=float(sub.det_f1.median())))
add("All evaluable genes", d)
add("Top 50 by measured expression", d.nlargest(50, "measured_mean_logcpm"))
add("Bottom 50 by measured expression", d.nsmallest(50, "measured_mean_logcpm"))
for k, v in cls.items():
    add(k, d[d.gene.isin(v)])
add("Other genes", d[~d.gene.isin(sum(cls.values(), []))])
pd.DataFrame(out).to_csv(os.path.join(RES, "rna_group_summary.csv"), index=False)
print(pd.DataFrame(out).round(3).to_string(index=False))

# top/bottom tables
cols = ["gene", "measured_mean_logcpm", "spearman", "pearson", "auroc", "f1",
        "accuracy", "sensitivity", "specificity", "pas", "det_auroc"]
d.nlargest(25, "spearman")[cols].to_csv(os.path.join(RES, "rna_top25_genes.csv"), index=False)
d.nsmallest(25, "spearman")[cols].to_csv(os.path.join(RES, "rna_bottom25_genes.csv"), index=False)
print("saved tables")
