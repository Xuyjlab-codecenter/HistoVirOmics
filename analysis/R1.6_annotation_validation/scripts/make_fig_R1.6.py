#!/usr/bin/env python3
"""R1.6 figure: Loki automated annotation vs the official 10x pathology annotation.

Compact layout: one tall spatial panel + four metric panels.
"""
import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.gridspec as gridspec
from PIL import Image

matplotlib.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 7, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
})

ROOT = "/path/to/histoviriomics/analysis/R1.6_annotation_validation"
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
SRC = os.path.join(FIG, "source_data")
os.makedirs(SRC, exist_ok=True); os.makedirs(FIG, exist_ok=True)

HE_TIF = "/path/to/models/cz_test1/slice/Xenium_V1_Human_Kidney_FFPE_Protein_updated_he_image.tif"
GEOJSON = os.path.join(ROOT, "data/kidney_10x_annotation.geojson")
PATCH = os.path.join(RES, "patch_level_annotations.csv")
W, H = 12048, 30340

# ---------------------------------------------------------------- image
Image.MAX_IMAGE_PIXELS = None
he = Image.open(HE_TIF).convert("RGB")
tw = 1000
he_small = he.resize((tw, int(H * tw / W)))

# ---------------------------------------------------------------- polygons
g = json.load(open(GEOJSON))
DISPLAY_MAP = {
    "Tumor": "Tumor", "Necrosis": None,
    "Immune cells": "Immune", "Immune infiltration": "Immune",
    "Hemorrhage": "Vessels", "Adipose tissue": "Adipose",
    "Blood vessels": "Vessels",
}
CLASS_COLOR = {
    "Tumor": "#C00000", "Immune": "#6A3D9A",
    "Adipose": "#E6AB02", "Vessels": "#2E7D32",
}
CLASS_LABEL = {"Tumor": "Tumor", "Immune": "Immune",
               "Adipose": "Adipose tissue", "Vessels": "Vessels"}
polys = []
for f in g["features"]:
    props = f["properties"]
    name = props.get("classification", {}).get("name", props.get("name"))
    geom = f["geometry"]
    rings = geom["coordinates"] if geom["type"] == "Polygon" else [p for mp in geom["coordinates"] for p in mp]
    for ring in rings:
        polys.append((name, np.array(ring, dtype=float) * 0.5))

# ---------------------------------------------------------------- data
d = pd.read_csv(PATCH)
tumor = d["loki_tumor"].to_numpy()
x = d["X"].to_numpy(); y = d["Y"].to_numpy()
hi = tumor >= np.percentile(tumor, 70)

# ---------------------------------------------------------------- figure
fig = plt.figure(figsize=(180 / 25.4, 170 / 25.4))
gs = gridspec.GridSpec(1, 2, figure=fig, left=0.035, right=0.985, top=0.97, bottom=0.06,
                       width_ratios=[1.0, 1.62], wspace=0.10)

# ---------------- A: spatial overlay
axA = fig.add_subplot(gs[0, 0])
axA.imshow(he_small, extent=[0, W, H, 0], aspect="equal")
for name, pts in polys:
    disp = DISPLAY_MAP.get(name, name)
    if disp is None:
        continue
    axA.plot(np.r_[pts[:, 0], pts[0, 0]], np.r_[pts[:, 1], pts[0, 1]],
             color=CLASS_COLOR.get(disp, "white"), lw=0.9)
axA.scatter(x[hi], y[hi], s=0.05, color="black", alpha=0.55, linewidths=0, rasterized=True,
            label="Loki tumour score\n>70th percentile")
handles = [Line2D([0], [0], color=CLASS_COLOR[k], lw=1.3, label=CLASS_LABEL[k])
           for k in ["Tumor", "Immune", "Adipose", "Vessels"]]
handles.append(Line2D([0], [0], marker="o", color="none", markerfacecolor="black",
                      markersize=3, label="Loki tumour score\n>70th percentile"))
axA.legend(handles=handles, loc="upper left", fontsize=4.2, frameon=True, framealpha=0.88,
           borderpad=0.3, handlelength=0.9, labelspacing=0.22, ncol=1)
axA.set_xlim(0, W); axA.set_ylim(H, 0); axA.axis("off")
axA.set_title("10x pathology annotation and Loki high-tumour patches", fontsize=6.6, pad=3)
axA.text(0.01, 0.99, "A", transform=axA.transAxes, fontsize=9, fontweight="bold", va="top")

# ---------------- right 2x2 grid
sub = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=gs[0, 1],
                                       width_ratios=[1, 1], height_ratios=[1, 1],
                                       wspace=0.42, hspace=0.38)

# B: binary metrics
axB = fig.add_subplot(sub[0, 0])
metrics = [("Accuracy", 0.457), ("Sensitivity", 0.392), ("Specificity", 0.741),
           ("F1", 0.540), ("Cohen's $\\kappa$", 0.069), ("AUROC", 0.516)]
names = [m[0] for m in metrics]; vals = [m[1] for m in metrics]
axB.barh(range(len(vals)), vals, color=["#4C78A8" if v >= 0.5 else "#B2182B" for v in vals],
         height=0.60)
axB.set_yticks(range(len(vals))); axB.set_yticklabels(names, fontsize=5.0)
axB.invert_yaxis(); axB.set_xlim(0, 1); axB.axvline(0.5, color="#999999", lw=0.5, ls="--")
for i, v in enumerate(vals):
    axB.text(v + 0.02, i, f"{v:.3f}", va="center", fontsize=4.6)
axB.set_xlabel("value", fontsize=5.6); axB.tick_params(axis="x", labelsize=4.7)
axB.set_title("Tumour vs non-tumour", fontsize=6.2, pad=3)
axB.text(0.98, 0.02, "TP 21,999\nFN 34,095\nTN 9,502\nFP 3,327", transform=axB.transAxes,
         fontsize=4.0, va="bottom", ha="right", color="#333333")
axB.text(0.02, 1.03, "B", transform=axB.transAxes, fontsize=9, fontweight="bold", va="bottom")

# C: 3-class confusion
axC = fig.add_subplot(sub[0, 1])
cm3 = np.array([[21836, 32514, 1401], [2381, 4866, 1179], [946, 561, 2896]])
cm3n = cm3 / cm3.sum(axis=1, keepdims=True)
axC.imshow(cm3n, cmap="Blues", vmin=0, vmax=1, aspect="auto")
labels3 = ["Tumor", "Immune", "Stroma"]
axC.set_xticks(range(3)); axC.set_xticklabels(labels3, fontsize=5.4)
axC.set_yticks(range(3)); axC.set_yticklabels(labels3, fontsize=5.4)
axC.set_xlabel("Loki", fontsize=5.8); axC.set_ylabel("Pathology", fontsize=5.8)
for i in range(3):
    for j in range(3):
        axC.text(j, i, f"{cm3[i,j]:,}\n({cm3n[i,j]*100:.0f}%)", ha="center", va="center",
                 fontsize=4.4, color="white" if cm3n[i, j] > 0.55 else "black")
axC.set_title("Three-class comparison", fontsize=6.2, pad=2)
axC.text(0.02, 1.03, "C", transform=axC.transAxes, fontsize=9, fontweight="bold", va="bottom")

# D: AUROC
axD = fig.add_subplot(sub[1, 0])
auroc = [0.516, 0.626, 0.876]
axD.barh(range(3), auroc, color=["#B2182B", "#E6AB02", "#2E7D32"], height=0.55)
axD.set_yticks(range(3)); axD.set_yticklabels(labels3, fontsize=5.6)
axD.invert_yaxis(); axD.set_xlim(0.4, 1.0); axD.axvline(0.5, color="#999999", lw=0.5, ls="--")
for i, v in enumerate(auroc):
    axD.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=4.9)
axD.set_xlabel("one-vs-rest AUROC", fontsize=5.6); axD.tick_params(axis="x", labelsize=4.8)
axD.set_title("Discrimination by class", fontsize=6.2, pad=2)
axD.text(0.02, 1.03, "D", transform=axD.transAxes, fontsize=9, fontweight="bold", va="bottom")

# E: marker set
axE = fig.add_subplot(sub[1, 1]); axE.axis("off")
axE.set_title("Predefined tumour marker set", fontsize=6.2, pad=2)
axE.text(0.02, 1.03, "E", transform=axE.transAxes, fontsize=9, fontweight="bold", va="bottom")
present = "EPCAM, EGFR, KRT18, KRT8"
absent = "TP53, KRAS, DEFA5, DEFA6,\nCEACAM5, CEA, KRT19, CDH17,\nCK20, MYO6, TP53BP2, PLA2G2A,\nCLDN7, TJP1, PKP3, DSP"
rcc = "CA9, PAX8, VHL, HIF1A, NDUFA4L2"
axE.text(0.0, 0.86, "Present in kidney panel (4/20)", fontsize=5.2, fontweight="bold", color="#2E7D32")
axE.text(0.0, 0.76, present + "\n(generic epithelial/tubular; not tumour-specific)", fontsize=4.5, va="top")
axE.text(0.0, 0.55, "Absent from kidney panel (16/20)", fontsize=5.2, fontweight="bold", color="#B2182B")
axE.text(0.0, 0.45, absent, fontsize=4.3, va="top")
axE.text(0.0, 0.20, "RCC markers not included", fontsize=5.2, fontweight="bold", color="#1F4E9C")
axE.text(0.0, 0.10, rcc, fontsize=4.6, va="top")

fig.savefig(os.path.join(FIG, "R1.6_annotation_agreement.pdf"), dpi=300)
fig.savefig(os.path.join(FIG, "R1.6_annotation_agreement.png"), dpi=600)

# ---------------------------------------------------------------- source data
pd.DataFrame({"metric": names, "value": vals}).to_csv(
    os.path.join(SRC, "FigR1.6_panelB_binary_metrics.csv"), index=False)
cm = np.array([[9502, 3327], [34095, 21999]])
pd.DataFrame(cm, index=["path_Non-tumor", "path_Tumor"],
             columns=["loki_Non-tumor", "loki_Tumor"]).to_csv(
    os.path.join(SRC, "FigR1.6_panelB_binary_confusion.csv"))
pd.DataFrame(cm3, index=["path_Tumor", "path_Immune", "path_Stroma"],
             columns=["loki_Tumor", "loki_Immune", "loki_Stroma"]).to_csv(
    os.path.join(SRC, "FigR1.6_panelC_3class_confusion.csv"))
pd.DataFrame({"class": labels3, "auroc": auroc}).to_csv(
    os.path.join(SRC, "FigR1.6_panelD_auroc.csv"), index=False)
pd.DataFrame({
    "marker": ["TP53", "EPCAM", "KRAS", "EGFR", "DEFA5", "DEFA6", "CEACAM5", "CEA",
               "KRT18", "KRT8", "KRT19", "CDH17", "CK20", "MYO6", "TP53BP2", "PLA2G2A",
               "CLDN7", "TJP1", "PKP3", "DSP"],
    "in_kidney_panel": [0, 1, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
}).to_csv(os.path.join(SRC, "FigR1.6_panelE_marker_set.csv"), index=False)

print("written", os.path.join(FIG, "R1.6_annotation_agreement.pdf"))
