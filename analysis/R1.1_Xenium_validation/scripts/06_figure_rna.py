#!/usr/bin/env python3
"""R1.1 figure: quantitative RNA validation against measured Xenium RNA."""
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
os.makedirs(FIG, exist_ok=True)

d = pd.read_csv(os.path.join(RES, "per_gene_rna_metrics.csv"))
null = pd.read_csv(os.path.join(RES, "rna_permutation_null.csv"))
arr = np.load(os.path.join(RES, "rna_plot_arrays.npz"), allow_pickle=True)
genes = arr["genes"].astype(str)
yt = arr["y_true"]; yp = arr["y_pred"]; xy = arr["xy"]
gidx = {g: i for i, g in enumerate(genes)}

plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.5, "ytick.major.width": 0.5})

fig = plt.figure(figsize=(8.2, 10.4), dpi=300)
gs = GridSpec(4, 4, figure=fig, hspace=0.62, wspace=0.42,
              height_ratios=[1.0, 1.0, 1.0, 1.05])

# A: distribution of per-gene Spearman + null (spans 2 cols)
ax = fig.add_subplot(gs[0, 0:2])
bins = np.linspace(-0.35, 0.75, 45)
ax.hist(null.spearman.dropna(), bins=bins, color="#B2182B", alpha=0.45,
        density=True, label="permutation null")
ax.hist(d.spearman, bins=bins, color="#2166AC", alpha=0.75, density=True,
        label="observed")
ax.axvline(d.spearman.median(), color="#2166AC", lw=1.2, ls="--")
ax.set_xlabel("Spearman $\\rho$ (predicted vs measured)")
ax.set_ylabel("Density")
ax.set_title("Per-gene RNA agreement", fontsize=9, loc="left")
ax.legend(frameon=False, fontsize=7)

# C: gene-class performance
cls = {
    "Vascular": ["PECAM1", "VWF", "CD93", "CLEC14A", "ADGRL4", "PDGFRB", "THBS2"],
    "Immune": ["PTPRC", "CD3E", "CD3D", "CD2", "CD8A", "CD4", "MS4A1", "CD79A",
               "CD68", "CD163", "CD14", "ITGAX", "GZMB", "PDCD1", "CD274",
               "LAG3", "VSIR", "HLA-DRA", "HLA-DRB1", "CD38", "CD40", "ICOS",
               "TIGIT", "FOXP3"],
    "Stromal/ECM": ["VIM", "VCAN", "CAV1", "COL4A1", "COL4A2", "COL1A1",
                    "COL1A2", "FN1", "SPARC", "LGALS3"],
}
ax = fig.add_subplot(gs[0, 2])
data, labels = [], []
short = {"Vascular": "Vasc.", "Immune": "Immune", "Stromal/ECM": "Stromal"}
for k, v in cls.items():
    vals = d[d.gene.isin(v)].spearman.dropna().values
    if len(vals):
        data.append(vals); labels.append(f"{short[k]}\n({len(vals)})")
rest = d[~d.gene.isin(sum(cls.values(), []))].spearman.dropna().values
data.append(rest); labels.append(f"Other\n({len(rest)})")
bp = ax.boxplot(data, tick_labels=labels, showfliers=False, patch_artist=True,
                widths=0.55)
colors = ["#D6604D", "#4393C3", "#92C5DE", "#BDBDBD"]
for patch, c in zip(bp["boxes"], colors):
    patch.set_facecolor(c); patch.set_alpha(0.8)
ax.axhline(0, color="k", lw=0.5)
ax.set_ylabel("Spearman $\\rho$")
ax.set_title("By gene class", fontsize=9, loc="left")
ax.tick_params(axis="x", labelsize=6)

# D: AUROC distribution
ax = fig.add_subplot(gs[0, 3])
ax.hist(d.auroc, bins=np.linspace(0.25, 0.9, 35), color="#5AAE61", alpha=0.8)
ax.axvline(0.5, color="k", lw=0.8, ls=":")
ax.axvline(d.auroc.median(), color="#1B7837", lw=1.2, ls="--")
ax.set_xlabel("AUROC")
ax.set_ylabel("Genes")
ax.set_title(f"Median {d.auroc.median():.2f}", fontsize=9, loc="left")

# Row 1: scatter for representative genes
sel = ["PECAM1", "CD3E", "FKBP11", "VIM"]
for k, g in enumerate(sel):
    ax = fig.add_subplot(gs[1, k])
    j = gidx[g]
    a = yt[:, j]; b = yp[:, j]
    za = (a - a.mean()) / (a.std() + 1e-9)
    zb = (b - b.mean()) / (b.std() + 1e-9)
    ax.hexbin(za, zb, gridsize=45, cmap="viridis", mincnt=1, linewidths=0)
    rho = d.loc[d.gene == g, "spearman"].iloc[0]
    ax.set_title(f"{g}  ($\\rho$={rho:.2f})", fontsize=8)
    ax.set_xlabel("measured (z)")
    ax.set_ylabel("predicted (z)")
    ax.text(0.03, 0.95, f"n={len(a)}", transform=ax.transAxes,
            va="top", fontsize=6)

# Row 2: spatial maps
for row, g in enumerate(["PECAM1", "VIM"]):
    j = gidx[g]
    for col, (mat, lab) in enumerate([(yt, "measured"), (yp, "predicted")]):
        ax = fig.add_subplot(gs[2, row * 2 + col])
        v = mat[:, j]
        z = (v - v.mean()) / (v.std() + 1e-9)
        sc = ax.scatter(xy[:, 0], xy[:, 1], c=z, s=1.2, cmap="magma",
                        vmin=-2, vmax=2, rasterized=True)
        ax.set_aspect("equal"); ax.invert_yaxis()
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{g} {lab}", fontsize=8)
        if row == 1 and col == 1:
            cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.02)
            cb.set_label("z-score", fontsize=7)
            cb.ax.tick_params(labelsize=6)

# Row 3: PAS, spatial bins, detection vs expression, molecular regions
ax = fig.add_subplot(gs[3, 0])
ax.hist(d.pas * 100, bins=35, color="#8073AC", alpha=0.8)
ax.axvline(d.pas.median() * 100, color="#542788", lw=1.2, ls="--")
ax.set_xlabel("PAS (% abnormal spots)")
ax.set_ylabel("Genes")
ax.set_title(f"Median PAS {d.pas.median()*100:.1f}%", fontsize=9, loc="left")

bins_df = pd.read_csv(os.path.join(RES, "rna_spatial_bins.csv"))
ax = fig.add_subplot(gs[3, 1])
grid = np.full((4, 4), np.nan)
for _, r in bins_df.iterrows():
    b = int(r["bin"]); grid[b // 4, b % 4] = r["spearman_median"]
im = ax.imshow(grid, cmap="RdBu_r", vmin=-0.1, vmax=0.5)
ax.set_xticks(range(4)); ax.set_yticks(range(4))
ax.set_title("Median $\\rho$ by 4x4 region", fontsize=9, loc="left")
ax.set_xlabel("x bin"); ax.set_ylabel("y bin")
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
cb.ax.tick_params(labelsize=6)

ax = fig.add_subplot(gs[3, 2])
ax.scatter(d.det_auroc, d.spearman, s=8, alpha=0.6, c="#4393C3")
ax.set_xlabel("detection AUROC")
ax.set_ylabel("expression $\\rho$")
ax.set_title("Detection vs expression", fontsize=9, loc="left")

reg = pd.read_csv(os.path.join(RES, "rna_molecular_regions.csv"))
ax = fig.add_subplot(gs[3, 3])
ax.bar(reg.cluster.astype(str), reg.spearman_median, color="#F4A582",
       yerr=[reg.spearman_median - reg.spearman_q25,
             reg.spearman_q75 - reg.spearman_median], capsize=2)
ax.set_xlabel("molecular region")
ax.set_ylabel("median $\\rho$")
ax.set_title("By expression region", fontsize=9, loc="left")

fig.savefig(os.path.join(FIG, "R1.1_RNA_validation.png"), bbox_inches="tight")
fig.savefig(os.path.join(FIG, "R1.1_RNA_validation.pdf"), bbox_inches="tight")
print("saved figures", flush=True)
