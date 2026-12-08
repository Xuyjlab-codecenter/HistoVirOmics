#!/usr/bin/env python3
"""Final Figure R1.1: predicted RNA and protein vs matched Xenium.

Two modality blocks (RNA, protein), each with:
  * distribution of the same five metrics across all evaluable genes/channels
  * four representative examples with the same five metrics
  * measured vs predicted spatial maps for those examples
Bottom strip:
  * 4x4 spatial-region consistency for RNA and protein
  * independent-sample RNA replication on the shared ~300-gene panel (Atera)
  * the same five metrics across samples on that shared panel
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
from matplotlib.patches import Rectangle

ROOT = "/path/to/histoviriomics/analysis/R1.1_Xenium_validation"
RES = os.path.join(ROOT, "results")
DATA = os.path.join(ROOT, "data")
FIG = os.path.join(ROOT, "figures")
ATERA = "/path/to/histoviriomics/analysis/Atera_validation/results/atera_multi_sample_summary.csv"

METRICS = ["accuracy", "sensitivity", "specificity", "f1", "pas"]
MLAB = ["Acc", "Sen", "Spe", "F1", "PAS"]
MCOL = ["#2166AC", "#D6604D", "#1B7837", "#8073AC", "#B2182B"]
SCOL = {"Kidney": "#C0392B", "Breast": "#E67E22",
        "Cervical": "#8E44AD", "CRC": "#7F8C8D"}

rna = pd.read_csv(os.path.join(RES, "per_gene_rna_metrics.csv"))
prot = pd.read_csv(os.path.join(RES, "per_protein_metrics_official.csv"))
rna_arr = np.load(os.path.join(RES, "rna_plot_arrays.npz"), allow_pickle=True)
rna_xy, rna_yt, rna_yp = rna_arr["xy"], rna_arr["y_true"], rna_arr["y_pred"]
rna_genes = rna_arr["genes"].astype(str)
prot_arr = np.load(os.path.join(RES, "protein_plot_arrays.npz"), allow_pickle=True)
prot_xy, prot_yt, prot_yp = prot_arr["xy"], prot_arr["yt"], prot_arr["yp"]
prot_names = prot_arr["names"].astype(str)

regional = pd.read_csv(os.path.join(RES, "regional_five_metrics.csv"))
glob_reg = pd.read_csv(os.path.join(RES, "regional_five_metrics_global.csv")
                       ).set_index("modality")
atera = pd.read_csv(ATERA)
SAMPLES = ["Kidney", "Breast", "Cervical", "CRC"]
panel = atera[atera.subset == "kidney-panel"].set_index("sample").loc[SAMPLES]
top100 = atera[atera.subset == "top-100 var"].set_index("sample").loc[SAMPLES]

plt.rcParams.update({"font.size": 7.5, "axes.linewidth": 0.55,
                     "xtick.major.width": 0.45, "ytick.major.width": 0.45,
                     "pdf.fonttype": 42, "ps.fonttype": 42,
                     "font.family": "Liberation Sans",
                     "mathtext.fontset": "custom",
                     "mathtext.rm": "Liberation Sans",
                     "mathtext.it": "Liberation Sans:italic",
                     "mathtext.bf": "Liberation Sans:bold",
                     "mathtext.cal": "Liberation Sans"})


def dist_panel(ax, df, title, letter):
    data = [df[m].dropna().values for m in METRICS]
    bp = ax.boxplot(data, tick_labels=MLAB, showfliers=False,
                    patch_artist=True, widths=0.62)
    for patch, c in zip(bp["boxes"], MCOL):
        patch.set_facecolor(c); patch.set_alpha(0.70)
    for i, vals in enumerate(data):
        x = np.random.default_rng(10 + i).normal(i + 1, 0.07, len(vals))
        ax.scatter(x, vals, s=2.5, c="k", alpha=0.18, linewidths=0)
        ax.text(i + 1, 1.06, f"{np.median(vals):.2f}", ha="center", fontsize=6)
    ax.set_ylim(0, 1.13)
    ax.set_ylabel("value", fontsize=7)
    ax.set_title(title, fontsize=8.5, loc="left", fontweight="bold")
    ax.text(-0.20, 1.04, letter, transform=ax.transAxes, fontsize=10,
            fontweight="bold", va="top")
    ax.tick_params(axis="x", labelsize=6, rotation=25)
    ax.tick_params(axis="y", labelsize=6)


def example_bars(ax, row, title, letter):
    vals = [row[m] for m in METRICS]
    ax.bar(range(len(vals)), vals, color=MCOL, alpha=0.90, width=0.72)
    for i, v in enumerate(vals):
        ax.text(i, min(v + 0.045, 1.09), f"{v:.2f}", ha="center", fontsize=5.4)
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(MLAB, rotation=45, fontsize=5.4)
    ax.set_ylim(0, 1.16)
    ax.set_yticks([0, 0.5, 1.0])
    ax.tick_params(axis="y", labelsize=5.4)
    ax.set_title(title, fontsize=6.7, loc="left", pad=2)
    ax.text(-0.22, 1.06, letter, transform=ax.transAxes, fontsize=8.5,
            fontweight="bold", va="top")


def cont_map(ax, xy, vals, title):
    zz = (vals - np.nanmean(vals)) / (np.nanstd(vals) + 1e-9)
    ax.scatter(xy[:, 0], xy[:, 1], c=zz, s=1.0, cmap="magma", marker=",",
               vmin=-2, vmax=2, rasterized=True, linewidths=0,
               antialiased=False, snap=True)
    ax.set_aspect("equal"); ax.invert_yaxis()
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=5.8, pad=1.2)


fig = plt.figure(figsize=(15.8, 11.2), dpi=300)
outer = GridSpec(3, 1, figure=fig, height_ratios=[1.0, 1.0, 1.05],
                 hspace=0.30, top=0.900, bottom=0.095,
                 left=0.060, right=0.985)


def modality_block(row, df, examples, kind, dist_title, letters):
    inner = outer[row].subgridspec(
        2, 5, height_ratios=[1.0, 0.60],
        width_ratios=[2.85, 1.55, 1.55, 1.55, 1.55],
        hspace=0.46, wspace=0.28)
    dist_panel(fig.add_subplot(inner[0, 0]), df, dist_title, letters[0])
    map_grid = inner[1, :].subgridspec(1, 8, wspace=0.08)
    map_axes = []
    for k, ex in enumerate(examples):
        if kind == "rna":
            name = ex
            r = df.loc[df.gene == name].iloc[0]
            j = int(np.where(rna_genes == name)[0][0])
            title = f"{name}  ($\\rho$={r.spearman:.2f})"
            yt, yp = rna_yt[:, j], rna_yp[:, j]
            xy = rna_xy
        else:
            name = ex
            r = df.loc[df.protein == name].iloc[0]
            j = int(np.where(prot_names == name)[0][0])
            title = f"{name}  ($\\rho$={r.spearman:.2f})"
            yt, yp = prot_yt[:, j], prot_yp[:, j]
            xy = prot_xy
        axb = fig.add_subplot(inner[0, k + 1])
        example_bars(axb, r, title, letters[k + 1])
        axm = fig.add_subplot(map_grid[0, 2 * k])
        axp = fig.add_subplot(map_grid[0, 2 * k + 1])
        cont_map(axm, xy, yt, f"{name}\nmeasured")
        cont_map(axp, xy, yp, f"{name}\npredicted")
        map_axes.extend([axm, axp])
    return map_axes


rna_maps = modality_block(
    0, rna, ["CD93", "PECAM1", "VWF", "CD3E"], "rna",
    "RNA: 324 genes, 16,002 pseudospots", list("ABCDE"))
cb = fig.colorbar(ScalarMappable(norm=Normalize(vmin=-2, vmax=2), cmap="magma"),
                  ax=rna_maps, orientation="vertical", fraction=0.012, pad=0.004)
cb.set_label("z-score", fontsize=6); cb.ax.tick_params(labelsize=5)

prot_maps = modality_block(
    1, prot, ["CD45", "CD45RO", "PanCK", "CD4"], "protein",
    "Protein: 22 channels, 16,002 pseudospots", list("FGHIJ"))
cb = fig.colorbar(ScalarMappable(norm=Normalize(vmin=-2, vmax=2), cmap="magma"),
                  ax=prot_maps, orientation="vertical", fraction=0.012, pad=0.004)
cb.set_label("z-score", fontsize=6); cb.ax.tick_params(labelsize=5)

# ---------------- bottom strip: regional five metrics + samples ----------------
bot = outer[2].subgridspec(1, 2, width_ratios=[1.62, 1.0], wspace=0.22)
left = bot[0].subgridspec(2, 1, hspace=0.68)
right = bot[1].subgridspec(1, 2, wspace=0.52)


def regional_panel(ax, modality, letter, row_label):
    """Five metric blocks side by side; each block is a 4x4 spatial grid."""
    d = regional[regional.modality == modality]
    ax.set_xlim(-2.7, 22.0)
    ax.set_ylim(-1.25, 5.15)
    ax.axis("off")
    gap, bw = 0.45, 4.0
    for mi, (m, lab) in enumerate(zip(METRICS, MLAB)):
        x0 = mi * (bw + gap)
        gval = float(glob_reg.loc[modality, m])
        if m == "pas":
            cmap = plt.get_cmap("Reds")
            norm = Normalize(0.0, 0.2)
        else:
            cmap = plt.get_cmap("viridis")
            norm = Normalize(0.0, 1.0)
        for _, r in d.iterrows():
            xr, yr = int(r.x_region), int(r.y_region)
            v = float(r[m])
            fc = cmap(norm(v))
            ax.add_patch(Rectangle((x0 + xr - 1, 4 - yr), 1, 1,
                                   facecolor=fc, edgecolor="white",
                                   linewidth=0.8))
            if m == "pas":
                txt = f"{v*100:.0f}"
                tc = "white" if v * 100 > 12 else "black"
            else:
                txt = f"{v:.2f}"
                tc = "white" if v < 0.55 else "black"
            ax.text(x0 + xr - 0.5, 4 - yr + 0.5, txt, ha="center",
                    va="center", fontsize=4.9, color=tc)
        if m == "pas":
            head = f"{lab} (%)\nall {gval*100:.0f}"
        else:
            head = f"{lab}\nall {gval:.2f}"
        ax.text(x0 + bw / 2, 4.30, head, ha="center", va="bottom",
                fontsize=5.8, fontweight="bold", linespacing=0.95)
        for xr in range(1, 5):
            ax.text(x0 + xr - 0.5, -0.22, str(xr), ha="center", va="top",
                    fontsize=4.6)
    for yr in range(1, 5):
        ax.text(-0.12, 4 - yr + 0.5, str(yr), ha="right", va="center",
                fontsize=4.8)
    ax.text(-0.75, 2, "y region", rotation=90, va="center", ha="center",
            fontsize=5.2)
    ax.text(-2.45, 5.05, letter, fontsize=10, fontweight="bold",
            va="top", ha="left")
    ax.text(-2.10, 2.0, row_label, rotation=90, va="center", ha="center",
            fontsize=8, fontweight="bold")
    ax.text(10.8, -0.95, "x region 1$\\rightarrow$4 (within each metric block)",
            ha="center", va="top", fontsize=5.0)


ax_rna_reg = fig.add_subplot(left[0, 0])
regional_panel(ax_rna_reg, "RNA", "K", "RNA")
ax_prot_reg = fig.add_subplot(left[1, 0])
regional_panel(ax_prot_reg, "Protein", "L", "Protein")

# colourbars for the regional block
pos = ax_prot_reg.get_position()
cax1 = fig.add_axes([pos.x0 + 0.12 * pos.width, pos.y0 - 0.048,
                     0.22 * pos.width, 0.010])
cb1 = fig.colorbar(ScalarMappable(norm=Normalize(0, 1),
                                  cmap=plt.get_cmap("viridis")),
                   cax=cax1, orientation="horizontal")
cb1.set_label("classification metrics (0–1)", fontsize=5.2, labelpad=1)
cb1.ax.tick_params(labelsize=4.6, length=1.5, pad=1)
cax2 = fig.add_axes([pos.x0 + 0.41 * pos.width, pos.y0 - 0.048,
                     0.08 * pos.width, 0.010])
cb2 = fig.colorbar(ScalarMappable(norm=Normalize(0, 20),
                                  cmap=plt.get_cmap("Reds")),
                   cax=cax2, orientation="horizontal")
cb2.set_label("PAS (%)", fontsize=5.2, labelpad=1)
cb2.ax.tick_params(labelsize=4.6, length=1.5, pad=1)

# M: cross-sample Spearman on the shared panel
axM = fig.add_subplot(right[0, 0])
x = np.arange(len(SAMPLES))
axM.bar(x - 0.20, panel.spearman.values, width=0.40, color="#4393C3",
        alpha=0.92, label="shared panel (~300 genes)")
axM.bar(x + 0.20, top100.spearman.values, width=0.40, color="#D6604D",
        alpha=0.92, label="top-100 variable")
for i, (a, b) in enumerate(zip(panel.spearman.values, top100.spearman.values)):
    axM.text(i - 0.20, a + 0.018, f"{a:.2f}", ha="center", fontsize=5.3)
    axM.text(i + 0.20, b + 0.018, f"{b:.2f}", ha="center", fontsize=5.3)
axM.set_xticks(x)
axM.set_xticklabels([s if s != "Kidney" else "Kidney\n(Xenium)" for s in SAMPLES],
                    fontsize=5.6)
axM.set_ylim(0, 0.72)
axM.set_ylabel("median Spearman $\\rho$", fontsize=6.2)
axM.tick_params(axis="y", labelsize=5.4)
axM.set_title("Cross-sample RNA replication", fontsize=7.4, loc="left",
              fontweight="bold", pad=3)
axM.legend(frameon=False, fontsize=5.0, loc="upper left", handlelength=1.0,
           borderaxespad=0.1)
axM.text(0.02, 0.70, "Atera: RNA only", transform=axM.transAxes, fontsize=5.0,
         color="0.35")
axM.text(-0.26, 1.10, "M", transform=axM.transAxes, fontsize=10,
         fontweight="bold", va="top")

# N: same five metrics across samples on the shared panel
axN = fig.add_subplot(right[0, 1])
mat = panel[METRICS].to_numpy(dtype=float)
im = axN.imshow(mat, cmap="viridis", vmin=0.0, vmax=1.0, aspect="auto")
for i in range(mat.shape[0]):
    for j in range(mat.shape[1]):
        v = mat[i, j]
        txt = f"{v*100:.1f}%" if METRICS[j] == "pas" else f"{v:.2f}"
        axN.text(j, i, txt, ha="center", va="center", fontsize=4.9,
                 color="w" if v < 0.55 else "k")
axN.set_xticks(range(len(MLAB)))
axN.set_xticklabels(MLAB, fontsize=5.6)
axN.set_yticks(range(len(SAMPLES)))
axN.set_yticklabels(SAMPLES, fontsize=5.4)
axN.tick_params(length=0)
axN.set_title("Same five metrics, shared panel", fontsize=7.4, loc="left",
              fontweight="bold", pad=3)
axN.text(-0.24, 1.10, "N", transform=axN.transAxes, fontsize=10,
         fontweight="bold", va="top")

fig.text(0.060, 0.965,
         "R1.1  Quantitative validation of predicted RNA and protein against matched Xenium",
         fontsize=11, fontweight="bold", va="top")
fig.text(0.060, 0.933,
         "Same five metrics for all genes/channels and four representative examples; measured vs predicted "
         "spatial maps; 4×4 regional five metrics; independent-sample RNA replication.",
         fontsize=7.5, color="0.25", va="top")
fig.text(0.014, 0.70, "RNA", rotation=90, fontsize=10, fontweight="bold",
         va="center")
fig.text(0.014, 0.40, "Protein", rotation=90, fontsize=10, fontweight="bold",
         va="center")

fig.savefig(os.path.join(FIG, "R1.1_RNA_protein_validation.png"),
            bbox_inches="tight")
fig.savefig(os.path.join(FIG, "R1.1_RNA_protein_validation.pdf"),
            bbox_inches="tight")
print("saved R1.1 figure")
