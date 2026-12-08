#!/usr/bin/env python3
"""Final Figure R1.2: RNA-protein coupling validation.

Panels:
A measured cognate coupling vs random gene control
B local (9-spot) predicted-vs-measured coupling concordance per pair
C five-class agreement (accuracy vs Cohen's kappa)
D global corr(R,P): measured vs predicted per pair
E region-level corr(R,P): measured vs predicted across 24 pairs x 16 bins
F local (9-spot) vs regional (across-bin) concordance
G attenuation: product of individual RNA/protein accuracy vs coupling concordance
H observed local concordance vs shared-image permutation null q95
I representative five-class maps (CD20-MS4A1, CD45-PTPRC)
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from scipy.stats import pearsonr, spearmanr

ROOT = "/path/to/histoviriomics/analysis/R1.1_Xenium_validation"
RES = os.path.join(ROOT, "results")
DATA = os.path.join(ROOT, "data")
FIG = os.path.join(ROOT, "figures")

coup = pd.read_csv(os.path.join(RES, "coupling_per_pair.csv"))
cbin = pd.read_csv(os.path.join(RES, "coupling_per_pair_binary.csv"))
rc = pd.read_csv(os.path.join(RES, "coupling_random_control.csv"))
diag = pd.read_csv(os.path.join(RES, "coupling_diagnostics.csv"))
glob = pd.read_csv(os.path.join(RES, "coupling_global_correlations.csv"))
reg = pd.read_csv(os.path.join(RES, "coupling_global_region_correlations.csv"))
perbin = pd.read_csv(os.path.join(RES, "coupling_global_region_per_pair.csv"))
null = pd.read_csv(os.path.join(RES, "coupling_null.csv"))
spots = pd.read_csv(os.path.join(DATA, "spots_mapped.csv"))
zr = np.load(os.path.join(DATA, "measured_pseudospot_rna.npz"), allow_pickle=True)
valid = (zr["n_cells"] >= 5) & spots.inside_measured_bbox.to_numpy()
xy = spots.loc[valid, ["x_um", "y_um"]].to_numpy()

plt.rcParams.update({"font.size": 7.5, "axes.linewidth": 0.55,
                     "xtick.major.width": 0.45, "ytick.major.width": 0.45,
                     "pdf.fonttype": 42, "ps.fonttype": 42,
                     "font.family": "Liberation Sans",
                     "mathtext.fontset": "custom",
                     "mathtext.rm": "Liberation Sans",
                     "mathtext.it": "Liberation Sans:italic",
                     "mathtext.bf": "Liberation Sans:bold",
                     "mathtext.cal": "Liberation Sans"})
COL = {"cognate": "#C0392B", "random": "#BDBDBD", "local": "#C0392B",
       "region": "#2874A6", "pred": "#2874A6", "meas": "#C0392B"}

fig = plt.figure(figsize=(15.2, 10.0), dpi=300)
gs = GridSpec(3, 1, figure=fig, height_ratios=[1.0, 1.0, 0.58],
              hspace=0.36, top=0.89, bottom=0.070,
              left=0.065, right=0.985)
row1 = gs[0, 0].subgridspec(1, 4, wspace=0.40)
row2 = gs[1, 0].subgridspec(1, 5, wspace=0.54)
row3 = gs[2, 0].subgridspec(1, 4, wspace=0.40)


def letter(ax, s):
    ax.text(-0.20, 1.06, s, transform=ax.transAxes, fontsize=10,
            fontweight="bold", va="top")


def jitter_box(ax, data, labels, colors, ylabel, title):
    bp = ax.boxplot(data, tick_labels=labels, patch_artist=True,
                    showfliers=False, widths=0.55)
    for p, c in zip(bp["boxes"], colors):
        p.set_facecolor(c); p.set_alpha(0.80)
    for i, v in enumerate(data):
        ax.scatter(np.random.default_rng(i).normal(i + 1, 0.06, len(v)), v,
                   s=5, c="k", alpha=0.30, linewidths=0)
    ax.set_ylabel(ylabel, fontsize=7)
    ax.set_title(title, fontsize=8.5, loc="left", fontweight="bold")
    ax.tick_params(labelsize=6.5)


# A measured coupling real
ax = fig.add_subplot(row1[0, 0])
cog = rc[rc.type == "cognate"].median_r.values
rnd = rc[rc.type == "random"].median_r.values
jitter_box(ax, [cog, rnd], ["cognate", "random"], [COL["cognate"], COL["random"]],
           "median local $r$ per pair", "Measured coupling is real")
ax.set_ylim(-0.3, 1.02)
ax.text(0.03, 0.97,
        f"cognate {np.median(cog):.2f}\nrandom {np.median(rnd):.2f}\n"
        f"frac r>0: {np.median(rc[rc.type=='cognate'].frac_positive):.2f} vs "
        f"{np.median(rc[rc.type=='random'].frac_positive):.2f}",
        transform=ax.transAxes, va="top", fontsize=6,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5))
letter(ax, "A")

# B local concordance per pair
ax = fig.add_subplot(row1[0, 1])
vals = coup.r_pred_vs_meas_spearman.values
jitter_box(ax, [vals], ["24 pairs"], ["#4393C3"],
           "Spearman(pred local $r$, meas local $r$)",
           "Local coupling is not recovered")
ax.axhline(0, color="k", lw=0.5)
ax.axhline(0.3, color="0.5", lw=0.5, ls="--")
ax.set_ylim(-0.08, 0.38)
ax.text(1.42, np.median(vals), f"median {np.median(vals):.3f}",
        fontsize=6, va="center")
imax = int(np.argmax(vals)); ax.annotate(
    f"{coup.protein.iloc[imax]}–{coup.gene.iloc[imax]} {vals[imax]:.2f}",
    (1, vals[imax]), xytext=(6, 2), textcoords="offset points", fontsize=5.5)
letter(ax, "B")

# C five-class agreement
ax = fig.add_subplot(row1[0, 2])
ax.scatter(coup.class_accuracy, coup.class_kappa, s=22, c="#8073AC",
           alpha=0.85, linewidths=0)
ax.axhline(0, color="k", lw=0.5)
ax.axhline(coup.class_kappa.median(), color="0.4", lw=0.5, ls="--")
ax.axvline(coup.class_accuracy.median(), color="0.4", lw=0.5, ls="--")
ax.set_xlabel("five-class accuracy", fontsize=7)
ax.set_ylabel("Cohen's kappa", fontsize=7)
ax.set_title("Category agreement is near chance", fontsize=8.5,
             loc="left", fontweight="bold")
ax.text(0.03, 0.95, f"acc {coup.class_accuracy.median():.2f}\n"
        f"kappa {coup.class_kappa.median():.3f}",
        transform=ax.transAxes, va="top", fontsize=6.5)
letter(ax, "C")

# D global coupling
ax = fig.add_subplot(row1[0, 3])
ax.scatter(glob.cor_meas, glob.cor_pred, s=24, c=COL["pred"], alpha=0.85,
           linewidths=0)
lim = [-0.05, 0.95]
ax.plot(lim, lim, "k--", lw=0.6)
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("measured cor(R, P)", fontsize=7)
ax.set_ylabel("predicted cor($\\hat R, \\hat P$)", fontsize=7)
rp = pearsonr(glob.cor_meas, glob.cor_pred)[0]
rs = spearmanr(glob.cor_meas, glob.cor_pred)[0]
ax.set_title("Global coupling partially recovered", fontsize=8.5,
             loc="left", fontweight="bold")
ax.text(0.03, 0.95, f"Pearson {rp:.2f}\nSpearman {rs:.2f}",
        transform=ax.transAxes, va="top", fontsize=6.5)
for _, r in glob.iterrows():
    if r.protein in ["CD20", "CD31", "Vimentin", "PanCK"]:
        ax.annotate(r.protein, (r.cor_meas, r.cor_pred), fontsize=5,
                    xytext=(2, 2), textcoords="offset points")
letter(ax, "D")

# E region-level coupling
ax = fig.add_subplot(row2[0, 0])
ax.scatter(reg.cor_meas, reg.cor_pred, s=6, c="#7FB3D5", alpha=0.55,
           linewidths=0)
lim = [-0.25, 1.0]
ax.plot(lim, lim, "k--", lw=0.6)
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("measured cor(R, P) in bin", fontsize=7)
ax.set_ylabel("predicted cor($\\hat R, \\hat P$) in bin", fontsize=7)
rs = spearmanr(reg.cor_meas, reg.cor_pred)[0]
ax.set_title("Region-level coupling recovered", fontsize=8.5,
             loc="left", fontweight="bold")
ax.text(0.03, 0.95, f"24 pairs × 16 bins\nSpearman {rs:.2f}",
        transform=ax.transAxes, va="top", fontsize=6.5)
letter(ax, "E")

# F local vs regional
ax = fig.add_subplot(row2[0, 1])
loc = coup.r_pred_vs_meas_spearman.values
regv = perbin.corr_across_bins.values
jitter_box(ax, [loc, regv], ["local\n9-spot", "regional\nacross bins"],
           [COL["local"], COL["region"]],
           "concordance (Spearman)", "Scale dependence")
ax.axhline(0, color="k", lw=0.5)
ax.text(1.38, np.median(loc), f"{np.median(loc):.3f}", fontsize=6, va="center")
ax.text(2.38, np.median(regv), f"{np.median(regv):.2f}", fontsize=6, va="center")
letter(ax, "F")

# G attenuation
ax = fig.add_subplot(row2[0, 2])
m = diag
ax.scatter(m.accuracy_product, m.r_pred_vs_meas_spearman, s=24,
           c="#D6604D", alpha=0.85, linewidths=0)
ax.axhline(0, color="k", lw=0.5)
ax.set_xlabel("RNA accuracy × protein accuracy", fontsize=7)
ax.set_ylabel("coupling concordance", fontsize=7)
rho = spearmanr(m.accuracy_product, m.r_pred_vs_meas_spearman)[0]
ax.set_title("Error-product ceiling", fontsize=8.5, loc="left",
             fontweight="bold")
ax.text(0.03, 0.95, f"Spearman {rho:.2f}", transform=ax.transAxes,
        va="top", fontsize=6.5)
letter(ax, "G")

# H null control
ax = fig.add_subplot(row2[0, 3])
ax.scatter(null.null_q95, null.observed, s=26, c="#1B7837", alpha=0.85,
           linewidths=0)
lim = [-0.03, 0.36]
ax.plot(lim, lim, "k--", lw=0.6)
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("permutation null q95", fontsize=7)
ax.set_ylabel("observed local concordance", fontsize=7)
frac = (null.null_p < 0.05).mean()
ax.set_title("Above null, but small effect", fontsize=8.5, loc="left",
             fontweight="bold")
ax.text(0.98, 0.04, f"{frac*100:.0f}% pairs P<0.05\n"
        f"median null q95 {null.null_q95.median():.3f}",
        transform=ax.transAxes, va="bottom", ha="right", fontsize=6.5)
letter(ax, "H")

# I binary five-metric summary for coupling (same metric family as RNA/protein)
ax = fig.add_subplot(row2[0, 4])
BMET = ["accuracy", "sensitivity", "specificity", "f1", "pas"]
BLAB = ["Acc", "Sen", "Spe", "F1", "PAS"]
BCOL = ["#2166AC", "#D6604D", "#1B7837", "#8073AC", "#B2182B"]
bdata = [cbin[m].dropna().values for m in BMET]
bp = ax.boxplot(bdata, tick_labels=BLAB, patch_artist=True, widths=0.62,
                showfliers=False)
for patch, c in zip(bp["boxes"], BCOL):
    patch.set_facecolor(c); patch.set_alpha(0.70)
for i, vals in enumerate(bdata):
    xj = np.random.default_rng(30 + i).normal(i + 1, 0.07, len(vals))
    ax.scatter(xj, vals, s=3, c="k", alpha=0.25, linewidths=0)
    ax.text(i + 1, 1.05, f"{np.median(vals):.2f}", ha="center", fontsize=5.3)
ax.set_ylim(0, 1.16)
ax.set_ylabel("value", fontsize=7)
ax.set_title("Coupling: five metrics", fontsize=8.5, loc="left",
             fontweight="bold")
ax.tick_params(axis="x", labelsize=6, rotation=30)
ax.tick_params(axis="y", labelsize=6)
letter(ax, "I")

# J representative category maps
cat_colors = {"Positive correlation": "#D73027", "mRNA+ protein-": "#FC8D59",
              "mRNA- protein+": "#91BFDB",
              "Negative correlation (other)": "#4575B4",
              "Null correlation": "#DDDDDD"}
labels = list(cat_colors.keys())
for k, (pr, g) in enumerate([("CD20", "MS4A1"), ("CD45", "PTPRC")]):
    zz = np.load(os.path.join(RES, f"coupling_{pr}_{g}.npz"), allow_pickle=True)
    for j, (lab, name) in enumerate([(zz["lab_meas"], "measured"),
                                     (zz["lab_pred"], "predicted")]):
        ax = fig.add_subplot(row3[0, 2 * k + j])
        for cname, col in cat_colors.items():
            sel = np.array([str(x) == cname for x in lab])
            if sel.any():
                ax.scatter(xy[sel, 0], xy[sel, 1], s=0.23, c=col, marker="s",
                           linewidths=0, edgecolors="none", rasterized=True,
                           antialiased=False, snap=True)
        ax.set_aspect("equal"); ax.invert_yaxis()
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{pr}–{g}  {name}", fontsize=7, pad=2)
        if k == 0 and j == 0:
            first_map_ax = ax
            first_map_ax.text(-0.18, 1.06, "J", transform=ax.transAxes,
                              fontsize=10, fontweight="bold", va="top")

pos_i = first_map_ax.get_position()
fig.text(0.065, pos_i.y1 + 0.022,
         "J  Representative five-class maps for the two best-recovered pairs",
         fontsize=8.5, fontweight="bold", va="bottom")

handles = [Line2D([0], [0], marker="s", color="w", markerfacecolor=c,
                  markersize=6, label=k.replace(" correlation", ""))
           for k, c in cat_colors.items()]
fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False,
           fontsize=6.2, bbox_to_anchor=(0.5, 0.010))

fig.text(0.065, 0.965,
         "R1.2  Predicted RNA–protein coupling: local failure, global/regional partial recovery",
         fontsize=11, fontweight="bold", va="top")
fig.text(0.065, 0.930,
         "Measured coupling is real; predicted local (9-spot) coupling does not reproduce it, "
         "while global/region-level co-variation is partly preserved.",
         fontsize=7.5, color="0.25", va="top")

fig.savefig(os.path.join(FIG, "R1.2_coupling_validation.png"),
            bbox_inches="tight")
fig.savefig(os.path.join(FIG, "R1.2_coupling_validation.pdf"),
            bbox_inches="tight")
print("saved R1.2 figure")
