#!/usr/bin/env python3
"""Validate analysis outputs and print the per-cancer key results."""
import os
import sys
import numpy as np
import pandas as pd

OUT = "/path/to/histoviriomics/analysis/R1.10_pancancer/analysis"
CANCER = ["BRCA", "COAD", "KIRC", "LGG", "LUAD", "SKCM", "STAD", "UCEC"]
CLASS = ["Epithelial", "Immune", "Vascular", "Stromal", "Proliferation", "Other"]

expected = {
    "rna_patient_profile_correlations.csv": (80, 9),
    "rna_gene_correlations.csv": (122184, 9),
    "rna_class_summary.csv": (80, 9),
    "protein_patient_profile_correlations.csv": (80, 10),
    "protein_channel_correlations.csv": (88, 6),
}
ok = True
for fn, shape in expected.items():
    p = os.path.join(OUT, fn)
    if not os.path.exists(p):
        print("MISSING", fn); ok = False; continue
    d = pd.read_csv(p)
    print(fn, d.shape, "expected", shape, "OK" if d.shape == shape else "MISMATCH")
    if d.shape != shape:
        ok = False

rp = pd.read_csv(os.path.join(OUT, "rna_patient_profile_correlations.csv"))
pp = pd.read_csv(os.path.join(OUT, "protein_patient_profile_correlations.csv"))
rg = pd.read_csv(os.path.join(OUT, "rna_gene_correlations.csv"))
rs = pd.read_csv(os.path.join(OUT, "rna_class_summary.csv"))
pc = pd.read_csv(os.path.join(OUT, "protein_channel_correlations.csv"))

print("\n=== RNA patient profile: per cancer ===")
for c in CANCER:
    d = rp[rp.cancer_type == c].spearman_rho.dropna()
    print(f"{c}: n={len(d)} median={d.median():.4f} "
          f"IQR={d.quantile(.25):.4f}-{d.quantile(.75):.4f} "
          f"range={d.min():.4f}-{d.max():.4f}")

print("\n=== Protein patient profile: per cancer ===")
for c in CANCER:
    d = pp[pp.cancer_type == c].spearman_rho.dropna()
    d7 = pp[pp.cancer_type == c].spearman_rho_complete7.dropna()
    print(f"{c}: n={len(d)} median={d.median():.4f} "
          f"IQR={d.quantile(.25):.4f}-{d.quantile(.75):.4f} "
          f"| 7ch median={d7.median():.4f}")

print("\n=== RNA per-gene median rho by class x cancer ===")
m = rs[rs.summary_type == "gene_class"].pivot(
    index="group", columns="cancer_type", values="median_rho").reindex(
    index=CLASS, columns=CANCER)
print(m.round(4).to_string())

print("\n=== RNA per-gene median rho by quartile x cancer ===")
mq = rs[rs.summary_type == "expression_quartile"].pivot(
    index="group", columns="cancer_type", values="median_rho").reindex(
    index=["Q1", "Q2", "Q3", "Q4"], columns=CANCER)
print(mq.round(4).to_string())

print("\n=== RNA class strongest/weakest per cancer (Other excluded) ===")
for c in CANCER:
    s = m[c].drop(index="Other").dropna()
    print(f"{c}: strongest {s.idxmax()} ({s.max():.4f}); "
          f"weakest {s.idxmin()} ({s.min():.4f})")

print("\n=== Protein channel rho x cancer ===")
pm = pc.pivot(index="channel", columns="cancer_type", values="spearman_rho")
pn = pc.pivot(index="channel", columns="cancer_type", values="n_patients")
pm = pm.reindex(columns=CANCER); pn = pn.reindex(columns=CANCER)
print(pm.round(3).to_string())

print("\n=== Protein channel strongest/weakest per cancer (n>=5) ===")
for c in CANCER:
    s = pm[c][pn[c] >= 5].dropna()
    print(f"{c}: strongest {s.idxmax()} ({s.max():.3f}); "
          f"weakest {s.idxmin()} ({s.min():.3f})")

print("\n=== Channel median across the 8 cancer-specific rho values ===")
om = pc[~pc.low_n].groupby("channel").spearman_rho.agg(["median", "count", "min", "max"])
print(om.sort_values("median", ascending=False).round(3).to_string())

print("\n=== Data checks ===")
print("rna gene finite rho:", rg.spearman_rho.notna().sum(), "/", len(rg))
print("rna gene median rho:", rg.spearman_rho.median())
print("rna patient rho NaN:", rp.spearman_rho.isna().sum())
print("protein patient rho NaN:", pp.spearman_rho.isna().sum())
print("protein channel low_n rows:", pc.low_n.sum())
print("analysis_summary.json exists:", os.path.exists(os.path.join(OUT, "analysis_summary.json")))
figs = [f for f in os.listdir(OUT) if f.endswith((".png", ".pdf"))]
print("figures:", len(figs), sorted(figs))
print("\nVALIDATION", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
