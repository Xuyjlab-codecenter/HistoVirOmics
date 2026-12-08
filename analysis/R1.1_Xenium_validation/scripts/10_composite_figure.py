#!/usr/bin/env python3
"""Composite R1.1 figure (v2): four representative examples per modality.

For each modality row:
  col 1: distribution of accuracy / sensitivity / specificity / F1 / PAS
         across all evaluable genes, proteins or pairs (same format)
  cols 2-5: the same five metrics for four top-performing examples
  bottom: measured and predicted spatial maps for the four examples
          (continuous z-score maps for RNA/protein; five-class maps for
          coupling)
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

ROOT = "/path/to/histoviriomics/analysis/R1.1_Xenium_validation"
RES = os.path.join(ROOT, "results")
DATA = os.path.join(ROOT, "data")
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

METRICS = ["accuracy", "sensitivity", "specificity", "f1", "pas"]
MLAB = ["Acc", "Sen", "Spe", "F1", "PAS"]
MCOL = ["#2166AC", "#D6604D", "#1B7837", "#8073AC", "#B2182B"]

rna = pd.read_csv(os.path.join(RES, "per_gene_rna_metrics.csv"))
prot = pd.read_csv(os.path.join(RES, "per_protein_metrics_official.csv"))
coup = pd.read_csv(os.path.join(RES, "coupling_per_pair_binary.csv"))
coup_cont = pd.read_csv(os.path.join(RES, "coupling_per_pair.csv"))

rna_arr = np.load(os.path.join(RES, "rna_plot_arrays.npz"), allow_pickle=True)
rna_xy = rna_arr["xy"]; rna_yt = rna_arr["y_true"]; rna_yp = rna_arr["y_pred"]
rna_genes = rna_arr["genes"].astype(str)
prot_arr = np.load(os.path.join(RES, "protein_plot_arrays.npz"), allow_pickle=True)
prot_xy = prot_arr["xy"]; prot_yt = prot_arr["yt"]; prot_yp = prot_arr["yp"]
prot_names = prot_arr["names"].astype(str)
spots = pd.read_csv(os.path.join(DATA, "spots_mapped.csv"))
z = np.load(os.path.join(DATA, "measured_pseudospot_rna.npz"), allow_pickle=True)
valid = (z["n_cells"] >= 5) & spots.inside_measured_bbox.to_numpy()
coup_xy = spots.loc[valid, ["x_um", "y_um"]].to_numpy()

plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.55,
                     "xtick.major.width": 0.45, "ytick.major.width": 0.45})

fig = plt.figure(figsize=(16.2, 11.4), dpi=300)
outer = GridSpec(3, 1, figure=fig, hspace=0.28,
                 top=0.97, bottom=0.04, left=0.055, right=0.985)

def dist_panel(ax, df, title):
    data = [df[m].dropna().values for m in METRICS]
    bp = ax.boxplot(data, tick_labels=MLAB, showfliers=False,
                    patch_artist=True, widths=0.62)
    for patch, c in zip(bp["boxes"], MCOL):
        patch.set_facecolor(c); patch.set_alpha(0.68)
    for i, vals in enumerate(data):
        x = np.random.default_rng(10 + i).normal(i + 1, 0.07, len(vals))
        ax.scatter(x, vals, s=3, c="k", alpha=0.20, linewidths=0)
        ax.text(i + 1, 1.05, f"{np.median(vals):.2f}", ha="center",
                fontsize=6)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("value", fontsize=7)
    ax.set_title(title, fontsize=8.5, loc="left")
    ax.tick_params(axis="x", labelsize=6.5, rotation=30)
    ax.tick_params(axis="y", labelsize=6)

def example_bars(ax, row, title):
    vals = [row[m] for m in METRICS]
    ax.bar(range(len(vals)), vals, color=MCOL, alpha=0.88)
    for i, v in enumerate(vals):
        ax.text(i, min(v + 0.04, 1.08), f"{v:.2f}", ha="center",
                fontsize=5.5)
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(MLAB, rotation=45, fontsize=5.6)
    ax.set_ylim(0, 1.15)
    ax.set_yticks([0, 0.5, 1.0])
    ax.tick_params(axis="y", labelsize=5.5)
    ax.set_title(title, fontsize=6.8, loc="left", pad=2)

def cont_map(ax, xy, vals, title):
    v = vals
    zz = (v - np.nanmean(v)) / (np.nanstd(v) + 1e-9)
    ax.scatter(xy[:, 0], xy[:, 1], c=zz, s=0.40, cmap="magma", marker="s",
               vmin=-2, vmax=2, rasterized=True, linewidths=0)
    ax.set_aspect("equal"); ax.invert_yaxis()
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=6.2, pad=1.5)

CAT_COLORS = {"Positive correlation": "#D73027", "mRNA+ protein-": "#FC8D59",
              "mRNA- protein+": "#91BFDB",
              "Negative correlation (other)": "#4575B4",
              "Null correlation": "#DDDDDD"}

def cat_map(ax, xy, labels, title):
    for k, c in CAT_COLORS.items():
        sel = np.array([str(x) == k for x in labels])
        if sel.any():
            ax.scatter(xy[sel, 0], xy[sel, 1], s=0.40, c=c, rasterized=True, marker="s", linewidths=0, edgecolors="none")
    ax.set_aspect("equal"); ax.invert_yaxis()
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=6.2, pad=1.5)

def modality_block(m, df, examples, kind, dist_title):
    inner = outer[m].subgridspec(2, 5,
                                 height_ratios=[1.0, 0.78],
                                 width_ratios=[2.9, 1.55, 1.55, 1.55, 1.55],
                                 hspace=0.42, wspace=0.30)
    dist_panel(fig.add_subplot(inner[0, 0]), df, dist_title)
    map_grid = inner[1, :].subgridspec(1, 8, wspace=0.10)
    map_axes = []
    for k, ex in enumerate(examples):
        if kind == "rna":
            name = ex
            row = df.loc[df.gene == name].iloc[0]
            j = int(np.where(rna_genes == name)[0][0])
            title = f"{name}  ($\\rho$={row.spearman:.2f})"
            yt, yp = rna_yt[:, j], rna_yp[:, j]
        elif kind == "protein":
            name = ex
            row = df.loc[df.protein == name].iloc[0]
            j = int(np.where(prot_names == name)[0][0])
            title = f"{name}  ($\\rho$={row.spearman:.2f})"
            yt, yp = prot_yt[:, j], prot_yp[:, j]
        else:
            pr, g = ex
            name = f"{pr}-{g}"
            row = df.loc[(df.protein == pr) & (df.gene == g)].iloc[0]
            conc = coup_cont.loc[(coup_cont.protein == pr) &
                                 (coup_cont.gene == g),
                                 "r_pred_vs_meas_spearman"].iloc[0]
            title = f"{name}\nconcord. {conc:.2f}"
            zz = np.load(os.path.join(RES, f"coupling_{pr}_{g}.npz"),
                         allow_pickle=True)
            lab_m, lab_p = zz["lab_meas"], zz["lab_pred"]
        axb = fig.add_subplot(inner[0, k + 1])
        example_bars(axb, row, title)
        axm = fig.add_subplot(map_grid[0, 2 * k])
        axp = fig.add_subplot(map_grid[0, 2 * k + 1])
        map_axes.extend([axm, axp])
        if kind == "coupling":
            cat_map(axm, coup_xy, lab_m, f"{name}\nmeasured")
            cat_map(axp, coup_xy, lab_p, f"{name}\npredicted")
        else:
            cont_map(axm, rna_xy if kind == "rna" else prot_xy, yt,
                     f"{name}\nmeasured")
            cont_map(axp, rna_xy if kind == "rna" else prot_xy, yp,
                     f"{name}\npredicted")
    return map_axes

rna_maps = modality_block(
    0, rna, ["CD93", "PECAM1", "VWF", "CD3E"], "rna",
    "RNA: 324 genes, 16,002 spots")
sm = ScalarMappable(norm=Normalize(vmin=-2, vmax=2), cmap="magma")
cb = fig.colorbar(sm, ax=rna_maps, orientation="vertical",
                  fraction=0.012, pad=0.004)
cb.set_label("z-score", fontsize=6)
cb.ax.tick_params(labelsize=5)

prot_maps = modality_block(
    1, prot, ["CD45", "CD45RO", "PanCK", "CD4"], "protein",
    "Protein: 22 channels, 16,002 spots")
sm = ScalarMappable(norm=Normalize(vmin=-2, vmax=2), cmap="magma")
cb = fig.colorbar(sm, ax=prot_maps, orientation="vertical",
                  fraction=0.012, pad=0.004)
cb.set_label("z-score", fontsize=6)
cb.ax.tick_params(labelsize=5)

modality_block(
    2, coup,
    [("CD20", "MS4A1"), ("CD45", "PTPRC"), ("CD45RO", "PTPRC"),
     ("CD31", "PECAM1")],
    "coupling", "Coupling: 24 pairs, 16,002 spots")

for y, lab in [(0.86, "RNA"), (0.575, "Protein"), (0.285, "Coupling")]:
    fig.text(0.012, y, lab, rotation=90, fontsize=10, va="center")

handles = [Line2D([0], [0], marker="o", color="w", markerfacecolor=c,
                  markersize=5, label=k) for k, c in
           [("Positive", "#D73027"), ("mRNA+ protein-", "#FC8D59"),
            ("mRNA- protein+", "#91BFDB"), ("Negative other", "#4575B4"),
            ("Null", "#DDDDDD")]]
fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False,
           fontsize=6.5, bbox_to_anchor=(0.5, 0.006))

fig.savefig(os.path.join(FIG, "R1.1_composite_validation.png"),
            bbox_inches="tight")
fig.savefig(os.path.join(FIG, "R1.1_composite_validation.pdf"),
            bbox_inches="tight")
print("saved composite v2")
