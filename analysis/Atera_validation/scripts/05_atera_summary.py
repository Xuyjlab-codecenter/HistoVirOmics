#!/usr/bin/env python3
"""Build the cross-sample summary table: kidney Xenium vs Atera breast."""
import os
import numpy as np
import pandas as pd

ROOT = "/path/to/histoviriomics/analysis"
K = os.path.join(ROOT, "R1.1_Xenium_validation", "results")
A = os.path.join(ROOT, "Atera_validation", "results")

kr = pd.read_csv(os.path.join(K, "per_gene_rna_metrics.csv"))
ar = pd.read_csv(os.path.join(A, "atera_per_gene_rna_metrics.csv"))
kz = np.load(os.path.join(K, "rna_plot_arrays.npz"), allow_pickle=True)
az = np.load(os.path.join(A, "atera_plot_arrays.npz"), allow_pickle=True)
kg, ag = kz["genes"].astype(str), az["genes"].astype(str)
kvar, avar = kz["y_true"].var(0), az["y_true"].var(0)

def top_set(genes, var, n):
    return set(genes[np.argsort(-var)[:n]])

rows = []
def add(name, d, note=""):
    rows.append(dict(
        dataset=name, n_genes=len(d),
        spearman=d.spearman.median(), pearson=d.pearson.median(),
        accuracy=d.accuracy.median(), sensitivity=d.sensitivity.median(),
        specificity=d.specificity.median(), f1=d.f1.median(),
        auroc=d.auroc.median(), pas=d.pas.median(), note=note))

add("Kidney Xenium all", kr,
    "kidney 405-gene panel, 16,002 pseudospots")
add("Kidney Xenium top-50 var", kr[kr.gene.isin(top_set(kg, kvar, 50))])
add("Atera WTA all", ar, "13,997 evaluable genes, 8,657 spots")
add("Atera WTA kidney-panel", ar[ar.gene.isin(set(kr.gene))],
    "genes shared with kidney evaluable set")
add("Atera WTA top-100 var", ar[ar.gene.isin(top_set(ag, avar, 100))])
add("Atera WTA top-500 var", ar[ar.gene.isin(top_set(ag, avar, 500))])

out = pd.DataFrame(rows)
out.to_csv(os.path.join(A, "atera_vs_kidney_summary.csv"), index=False)
print(out.round(3).to_string(index=False))
