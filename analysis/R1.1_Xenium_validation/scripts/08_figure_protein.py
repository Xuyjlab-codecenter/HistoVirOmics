#!/usr/bin/env python3
"""R1.1 figure: quantitative virtual-protein validation."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

ROOT = "/path/to/histoviriomics/analysis/R1.1_Xenium_validation"
DATA = os.path.join(ROOT, "data")
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")

d = pd.read_csv(os.path.join(RES, "per_protein_metrics_official.csv"))
dm = pd.read_csv(os.path.join(RES, "per_protein_metrics_morphology.csv"))
arr = np.load(os.path.join(RES, "protein_plot_arrays.npz"), allow_pickle=True)
yp = arr["yp"]; yt = arr["yt"]; xy = arr["xy"]; names = arr["names"].astype(str)
idx = {n: i for i, n in enumerate(names)}

plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6})
fig = plt.figure(figsize=(8.2, 8.8), dpi=300)
gs = GridSpec(3, 4, figure=fig, hspace=0.6, wspace=0.45)

# A: per-protein Spearman bars
ax = fig.add_subplot(gs[0, 0:2])
d2 = d.sort_values("spearman")
colors = ["#D6604D" if v > 0.3 else "#4393C3" if v > 0 else "#BDBDBD"
          for v in d2.spearman]
ax.barh(range(len(d2)), d2.spearman, color=colors, height=0.7)
ax.set_yticks(range(len(d2))); ax.set_yticklabels(d2.protein, fontsize=6)
ax.axvline(0, color="k", lw=0.5)
ax.set_xlabel("Spearman $\\rho$ (predicted vs measured)")
ax.set_title("Per-protein agreement", fontsize=9, loc="left")

# B: metric summary
ax = fig.add_subplot(gs[0, 2])
metrics = ["accuracy", "sensitivity", "specificity", "f1", "auroc", "pas"]
labels = ["Acc", "Sens", "Spec", "F1", "AUROC", "PAS"]
vals = [d[m].median() for m in metrics]
ax.bar(range(len(vals)), vals, color="#8073AC", alpha=0.85)
ax.set_xticks(range(len(vals))); ax.set_xticklabels(labels, rotation=45, fontsize=6)
ax.set_ylim(0, 1)
ax.set_title("Median metrics", fontsize=9, loc="left")

# C: PAS distribution
ax = fig.add_subplot(gs[0, 3])
ax.hist(d.pas * 100, bins=15, color="#F4A582")
ax.axvline(d.pas.median() * 100, color="#B2182B", ls="--")
ax.set_xlabel("PAS (%)"); ax.set_ylabel("Proteins")
ax.set_title(f"Median {d.pas.median()*100:.1f}%", fontsize=9, loc="left")

# D: scatters for representative proteins
sel = ["CD45", "CD31", "PanCK", "Vimentin"]
for k, pr in enumerate(sel):
    if pr not in idx:
        continue
    ax = fig.add_subplot(gs[1, k])
    j = idx[pr]
    a = yt[:, j]; b = yp[:, j]
    za = (a - a.mean()) / (a.std() + 1e-9)
    zb = (b - b.mean()) / (b.std() + 1e-9)
    ax.hexbin(za, zb, gridsize=35, cmap="viridis", mincnt=1)
    rho = d.loc[d.protein == pr, "spearman"].iloc[0]
    ax.set_title(f"{pr}  ($\\rho$={rho:.2f})", fontsize=8)
    ax.set_xlabel("measured (z)"); ax.set_ylabel("predicted (z)")

# E: spatial maps CD45 and PanCK
for row, pr in enumerate(["CD45", "PanCK"]):
    if pr not in idx:
        continue
    j = idx[pr]
    for col, (mat, lab) in enumerate([(yt, "measured"), (yp, "predicted")]):
        ax = fig.add_subplot(gs[2, row * 2 + col])
        v = mat[:, j]
        z = (v - v.mean()) / (v.std() + 1e-9)
        sc = ax.scatter(xy[:, 0], xy[:, 1], c=z, s=1.2, cmap="magma",
                        vmin=-2, vmax=2, rasterized=True)
        ax.set_aspect("equal"); ax.invert_yaxis()
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{pr} {lab}", fontsize=8)
        if row == 1 and col == 1:
            cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.02)
            cb.ax.tick_params(labelsize=6)

# F: official vs morphology sensitivity
ax = fig.add_subplot(gs[2, 3])
common = set(d.protein) & set(dm.protein)
xs = [dm.loc[dm.protein == p, "spearman"].iloc[0] for p in common]
ys = [d.loc[d.protein == p, "spearman"].iloc[0] for p in common]
ax.scatter(xs, ys, s=20, c="#2166AC")
ax.plot([-0.2, 0.9], [-0.2, 0.9], "k--", lw=0.5)
ax.set_xlabel("morphology extraction $\\rho$")
ax.set_ylabel("official matrix $\\rho$")
ax.set_title("Sensitivity", fontsize=9, loc="left")

fig.savefig(os.path.join(FIG, "R1.1_protein_validation.png"), bbox_inches="tight")
fig.savefig(os.path.join(FIG, "R1.1_protein_validation.pdf"), bbox_inches="tight")
print("saved")
