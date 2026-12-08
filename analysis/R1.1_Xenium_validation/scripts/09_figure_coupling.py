#!/usr/bin/env python3
"""R1.1 figure: predicted vs measured RNA-protein coupling."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

ROOT = "/path/to/histoviriomics/analysis/R1.1_Xenium_validation"
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
d = pd.read_csv(os.path.join(RES, "coupling_per_pair.csv"))
z = np.load(os.path.join(RES, "coupling_CD45_PTPRC.npz"), allow_pickle=True)
xy = pd.read_csv(os.path.join(ROOT, "data", "spots_mapped.csv"))
zz = np.load(os.path.join(ROOT, "data", "measured_pseudospot_rna.npz"), allow_pickle=True)
valid = (zz["n_cells"] >= 5) & xy.inside_measured_bbox.to_numpy()
xyv = xy.loc[valid, ["x_um", "y_um"]].to_numpy()

plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6})
fig = plt.figure(figsize=(8.2, 7.6), dpi=300)
gs = GridSpec(3, 4, figure=fig, hspace=0.65, wspace=0.5)

# A: per-pair concordance
ax = fig.add_subplot(gs[0, 0:2])
d2 = d.sort_values("r_pred_vs_meas_spearman")
ax.barh(range(len(d2)), d2.r_pred_vs_meas_spearman, color="#4393C3", height=0.7)
ax.set_yticks(range(len(d2)))
ax.set_yticklabels([f"{p}:{g}" for p, g in zip(d2.protein, d2.gene)], fontsize=5)
ax.axvline(0, color="k", lw=0.5)
ax.set_xlabel("Spearman $\\rho$ (predicted vs measured local coupling)")
ax.set_title("Coupling concordance per pair", fontsize=9, loc="left")

# B: scatter local r for CD45:PTPRC
ax = fig.add_subplot(gs[0, 2])
ax.hexbin(z["r_pred"], z["r_meas"], gridsize=35, cmap="viridis", mincnt=1)
ax.set_xlabel("predicted local r"); ax.set_ylabel("measured local r")
ax.set_title("CD45–PTPRC", fontsize=9, loc="left")
ax.axhline(0, color="k", lw=0.4); ax.axvline(0, color="k", lw=0.4)

# C: confusion matrix pooled
labels = ["Positive correlation", "mRNA+ protein-", "mRNA- protein+",
          "Negative correlation (other)", "Null correlation"]
short = ["Pos", "mRNA+ P-", "mRNA- P+", "Neg other", "Null"]
M = np.zeros((5, 5), int)
for f in os.listdir(RES):
    if f.startswith("coupling_") and f.endswith(".npz"):
        zz = np.load(os.path.join(RES, f), allow_pickle=True)
        for a, b in zip(zz["lab_meas"], zz["lab_pred"]):
            M[labels.index(str(a)), labels.index(str(b))] += 1
ax = fig.add_subplot(gs[0, 3])
im = ax.imshow(M / M.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(5)); ax.set_xticklabels(short, rotation=45, fontsize=5)
ax.set_yticks(range(5)); ax.set_yticklabels(short, fontsize=5)
ax.set_xlabel("predicted"); ax.set_ylabel("measured")
ax.set_title("Category confusion", fontsize=9, loc="left")

# D: spatial category maps CD45:PTPRC
for col, (lab, title) in enumerate([(z["lab_meas"], "measured"), (z["lab_pred"], "predicted")]):
    ax = fig.add_subplot(gs[1, col])
    colors = {"Positive correlation": "#D73027", "mRNA+ protein-": "#FC8D59",
              "mRNA- protein+": "#91BFDB", "Negative correlation (other)": "#4575B4",
              "Null correlation": "#DDDDDD"}
    for k, c in colors.items():
        sel = np.array([str(x) == k for x in lab])
        ax.scatter(xyv[sel, 0], xyv[sel, 1], s=0.40, c=c, marker="s", linewidths=0, label=k if col == 0 else None,
                   rasterized=True, edgecolors="none")
    ax.set_aspect("equal"); ax.invert_yaxis(); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"CD45–PTPRC {title}", fontsize=8)
    if col == 0:
        ax.legend(frameon=False, fontsize=4, markerscale=4, loc="upper right")

# E: category proportions
ax = fig.add_subplot(gs[1, 2])
props = d[["frac_positive_meas", "frac_null_meas"]].mean()
ax.bar(["positive", "null"], props.values, color=["#D73027", "#DDDDDD"])
ax.set_ylabel("mean fraction of spots")
ax.set_title("Measured categories", fontsize=9, loc="left")

# F: kappa / F1 summary
ax = fig.add_subplot(gs[1, 3])
ax.hist(d.class_kappa, bins=15, color="#8073AC")
ax.axvline(d.class_kappa.median(), color="k", ls="--")
ax.set_xlabel("Cohen's kappa"); ax.set_ylabel("Pairs")
ax.set_title(f"Median {d.class_kappa.median():.2f}", fontsize=9, loc="left")

# G: summary text metrics
ax = fig.add_subplot(gs[2, :])
ax.axis("off")
txt = (f"Pairs: {len(d)}   spots: {int(d.n_spots.iloc[0])}\n"
       f"median Spearman(pred r, meas r) = {d.r_pred_vs_meas_spearman.median():.3f}\n"
       f"median Pearson = {d.r_pred_vs_meas_pearson.median():.3f}\n"
       f"median class accuracy = {d.class_accuracy.median():.3f}; "
       f"median kappa = {d.class_kappa.median():.3f}\n"
       f"pairs with rho > 0.3: {(d.r_pred_vs_meas_spearman>0.3).mean()*100:.0f}%")
ax.text(0.01, 0.95, txt, va="top", family="monospace", fontsize=8)

fig.savefig(os.path.join(FIG, "R1.1_coupling_validation.png"), bbox_inches="tight")
fig.savefig(os.path.join(FIG, "R1.1_coupling_validation.pdf"), bbox_inches="tight")
print("saved")
