#!/usr/bin/env python3
"""Compare kidney Xenium and Atera breast RNA validation (clean layout)."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

ROOT = "/path/to/histoviriomics/analysis"
K = os.path.join(ROOT, "R1.1_Xenium_validation", "results")
A = os.path.join(ROOT, "Atera_validation", "results")
FIG = os.path.join(ROOT, "Atera_validation", "figures")

kr = pd.read_csv(os.path.join(K, "per_gene_rna_metrics.csv"))
ar = pd.read_csv(os.path.join(A, "atera_per_gene_rna_metrics.csv"))
kz = np.load(os.path.join(K, "rna_plot_arrays.npz"), allow_pickle=True)
az = np.load(os.path.join(A, "atera_plot_arrays.npz"), allow_pickle=True)
kg = kz["genes"].astype(str); ag = az["genes"].astype(str)

def top_var(genearr, ytrue, n):
    idx = np.argsort(-ytrue.var(0))[:n]
    return set(genearr[idx])

k_top50 = top_var(kg, kz["y_true"], min(50, len(kg)))
a_top500 = top_var(ag, az["y_true"], min(500, len(ag)))
a_top100 = top_var(ag, az["y_true"], min(100, len(ag)))

groups = {
    "Kidney\nall\n(324)": kr.spearman.values,
    "Kidney\ntop-50\nvar": kr[kr.gene.isin(k_top50)].spearman.values,
    "Atera\nall\n(13,997)": ar.spearman.values,
    "Atera\ntop-500\nvar": ar[ar.gene.isin(a_top500)].spearman.values,
}

plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False})
fig = plt.figure(figsize=(11.2, 7.4), dpi=300)
gs = GridSpec(2, 3, figure=fig, hspace=0.34, wspace=0.32,
              height_ratios=[1.0, 1.05])

# A distributions
ax = fig.add_subplot(gs[0, 0])
bp = ax.boxplot(list(groups.values()), tick_labels=list(groups.keys()),
                patch_artist=True, showfliers=False, widths=0.62)
for p, c in zip(bp["boxes"], ["#C0392B", "#E8A08A", "#2874A6", "#8FC1DE"]):
    p.set_facecolor(c); p.set_alpha(0.85); p.set_edgecolor("k"); p.set_linewidth(0.5)
for i, v in enumerate(groups.values()):
    ax.scatter(np.random.default_rng(i).normal(i + 1, 0.07, len(v)), v,
               s=2.5, c="k", alpha=0.18, linewidths=0)
ax.axhline(0, color="k", lw=0.4)
ax.set_ylim(-0.62, 0.92)
ax.set_ylabel("Spearman $\\rho$ (per gene)")
ax.set_title("A  RNA agreement per gene", fontsize=9, loc="left", fontweight="bold")
ax.tick_params(axis="x", labelsize=6.5)
for i, v in enumerate(groups.values()):
    ax.text(i + 1, 0.87, f"{np.median(v):.2f}", ha="center", fontsize=6.5,
            fontweight="bold")

# B five metrics: four classification metrics + PAS strip
subB = gs[0, 1].subgridspec(2, 1, height_ratios=[3.0, 1.0], hspace=0.62)
ax = fig.add_subplot(subB[0, 0])
metrics = ["accuracy", "sensitivity", "specificity", "f1"]
mlabels = ["Acc", "Sen", "Spe", "F1"]
sets = [
    ("Kidney all", kr, "#C0392B"),
    ("Kidney top-50", kr[kr.gene.isin(k_top50)], "#E8A08A"),
    ("Atera all", ar, "#2874A6"),
    ("Atera top-500", ar[ar.gene.isin(a_top500)], "#8FC1DE"),
]
x = np.arange(len(metrics)); w = 0.2
for k, (name, d, c) in enumerate(sets):
    ax.bar(x + (k - 1.5) * w, [d[m].median() for m in metrics], w, label=name,
           color=c, edgecolor="k", linewidth=0.3)
ax.set_xticks(x); ax.set_xticklabels(mlabels)
ax.set_ylim(0, 1.0)
ax.set_ylabel("median")
ax.set_title("B  Five-metric readout", fontsize=9, loc="left", fontweight="bold")
ax.legend(frameon=False, fontsize=5.5, loc="upper right", ncol=2,
          handlelength=0.9, columnspacing=0.8, borderaxespad=0.15)

axp = fig.add_subplot(subB[1, 0])
pas = [d.pas.median() * 100 for _, d, _ in sets]
bars = axp.bar(range(len(pas)), pas, color=[c for _, _, c in sets],
               edgecolor="k", linewidth=0.3, width=0.62)
axp.set_xticks([]); axp.set_ylim(0, 13)
axp.set_ylabel("PAS (%)", fontsize=6)
axp.tick_params(labelsize=5.5)
for i, v in enumerate(pas):
    axp.text(i, v + 0.4, f"{v:.1f}", ha="center", fontsize=5.5)

# C example scatters (two stacked mini-axes)
sub = gs[0, 2].subgridspec(2, 1, hspace=0.45)
for row, g in enumerate(["STARD10", "ERBB3"]):
    axc = fig.add_subplot(sub[row, 0])
    idx = int(np.where(ag == g)[0][0])
    a = az["y_true"][:, idx]; b = az["y_pred"][:, idx]
    za = (a - a.mean()) / (a.std() + 1e-9)
    zb = (b - b.mean()) / (b.std() + 1e-9)
    axc.hexbin(za, zb, gridsize=45, cmap="viridis", mincnt=1, linewidths=0)
    axc.set_xlim(-2.5, 2.5); axc.set_ylim(-2.5, 2.5)
    rr = ar[ar.gene == g].spearman.iloc[0]
    axc.text(0.03, 0.92, f"{g}  $\\rho$={rr:.2f}", transform=axc.transAxes,
             fontsize=6.5, va="top", fontweight="bold")
    axc.set_xlabel("measured (z)", fontsize=6, labelpad=1)
    axc.set_ylabel("predicted (z)", fontsize=6, labelpad=1)
    axc.tick_params(labelsize=5.5)
    if row == 0:
        axc.set_title("C  Atera example genes", fontsize=9, loc="left",
                      fontweight="bold")

# D/E spatial maps STARD10
idx = int(np.where(ag == "STARD10")[0][0])
for k, (mat, lab) in enumerate([(az["y_true"], "measured"), (az["y_pred"], "predicted")]):
    axs = fig.add_subplot(gs[1, k])
    v = mat[:, idx]; z = (v - v.mean()) / (v.std() + 1e-9)
    sc = axs.scatter(az["xy"][:, 0], az["xy"][:, 1], c=z, s=1.2,
                     cmap="magma", vmin=-2, vmax=2, rasterized=True,
                     linewidths=0)
    axs.set_aspect("equal"); axs.invert_yaxis()
    axs.set_xticks([]); axs.set_yticks([])
    axs.set_title(f"{'D' if k == 0 else 'E'}  STARD10 {lab}", fontsize=9,
                  loc="left", fontweight="bold")
    for s in axs.spines.values():
        s.set_visible(False)
cb = fig.colorbar(sc, ax=fig.axes[-2:], orientation="horizontal",
                  fraction=0.05, pad=0.02, shrink=0.55, aspect=28)
cb.set_label("expression (z)", fontsize=6)
cb.ax.tick_params(labelsize=5.5)

# F gene-class comparison
ax = fig.add_subplot(gs[1, 2])
classes = {
    "Vascular": ["PECAM1", "VWF", "CD93", "CLEC14A", "ADGRL4", "PDGFRB", "THBS2"],
    "Immune": ["PTPRC", "CD3E", "CD3D", "CD2", "CD8A", "CD4", "MS4A1", "CD79A",
               "CD68", "CD163", "CD14", "ITGAX", "GZMB", "PDCD1", "CD274",
               "LAG3", "VSIR", "HLA-DRA", "HLA-DRB1", "CD38", "CD40", "ICOS",
               "TIGIT", "FOXP3"],
    "Stromal/ECM": ["VIM", "VCAN", "CAV1", "COL4A1", "COL4A2", "COL1A1",
                    "COL1A2", "FN1", "SPARC", "LGALS3"],
}
x = np.arange(len(classes)); w = 0.36
kv = [kr[kr.gene.isin(v)].spearman.median() for v in classes.values()]
av = [ar[ar.gene.isin(v)].spearman.median() for v in classes.values()]
ax.bar(x - w/2, kv, w, label="Kidney", color="#C0392B", edgecolor="k", linewidth=0.3)
ax.bar(x + w/2, av, w, label="Atera", color="#2874A6", edgecolor="k", linewidth=0.3)
ax.axhline(0, color="k", lw=0.4)
ax.set_xticks(x); ax.set_xticklabels(list(classes.keys()), fontsize=7)
ax.set_ylabel("median Spearman $\\rho$")
ax.set_title("F  Gene-class performance (n kidney/Atera)", fontsize=9,
             loc="left", fontweight="bold")
ax.legend(frameon=False, fontsize=6)
ax.set_ylim(-0.34, 0.78)
for i, gs_ in enumerate(classes.values()):
    nk = kr[kr.gene.isin(gs_)].shape[0]; na = ar[ar.gene.isin(gs_)].shape[0]
    ax.text(i, 0.73, f"n={nk}/{na}", ha="center", fontsize=5.5, color="0.35")

fig.savefig(os.path.join(FIG, "atera_vs_kidney_validation.png"), bbox_inches="tight")
fig.savefig(os.path.join(FIG, "atera_vs_kidney_validation.pdf"), bbox_inches="tight")
print("saved")
