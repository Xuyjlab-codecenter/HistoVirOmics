#!/usr/bin/env python3
"""R1.3 performance-grid figures.

Reads the analysis tables produced by 01_k_r_performance_grid.py and writes:
  figures/R1.3_xenium_performance_grid.png/pdf
      A continuous concordance across k (full map + within-4x4-region check)
      B five-class Cohen's kappa across k x t
      C accuracy minus measured majority-class baseline
      D AUROC for measured r > t
      E fraction of pairs with AUROC >= 0.6
      F measured-positive fraction vs t (class balance)
  figures/R1.3_per_pair_performance.png/pdf
      per-pair Spearman across k, per-pair kappa/AUROC at k=9, and
      aggregate threshold profiles.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, Normalize
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

OUT = "/path/to/histoviriomics/analysis/R1.3_sensitivity/xenium_perf"
RES = os.path.join(OUT, "results")
FIG = os.path.join(OUT, "figures")

K_LIST = [5, 9, 15, 25]
T_LIST = [0.05, 0.10, 0.15, 0.20, 0.30]
DEFAULT_K = 9
DEFAULT_T = 0.10

# Ordinal blue ramp for k (validated with the dataviz ordinal check)
K_COLORS = {5: "#86b6ef", 9: "#5598e7", 15: "#2a78d6", 25: "#184f95"}
# Sequential single-hue blue ramp for magnitude
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cde2fb", "#9ec5f4", "#5598e7", "#2a78d6", "#184f95", "#0d366b"])
# Diverging blue <-> grey <-> red: blue positive / red negative
DIV = LinearSegmentedColormap.from_list(
    "div_br", ["#8c2d2d", "#d03b3b", "#f2a3a2", "#f0efec",
               "#9ec5f4", "#3987e5", "#184f95"])
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRIDC = "#e1e0d9"
AXISC = "#c3c2b7"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 10,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.edgecolor": AXISC,
    "axes.linewidth": 0.8,
    "figure.facecolor": "#fcfcfb",
    "axes.facecolor": "#fcfcfb",
    "savefig.facecolor": "#fcfcfb",
})


def style_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(AXISC)
    ax.spines["bottom"].set_color(AXISC)
    ax.tick_params(length=3, color=AXISC, labelcolor=INK2)


def text_color(cmap, norm, value):
    rgba = cmap(norm(value))
    lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
    return "#ffffff" if lum < 0.55 else INK


def heatmap(ax, mat, row_labels, col_labels, cmap, norm, title,
            fmt="{:.3f}", cbar_label="", xlabel="r threshold t",
            ylabel="neighbourhood k", annot_font=7.2, xrot=0):
    im = ax.imshow(mat, aspect="auto", cmap=cmap, norm=norm)
    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=xrot,
                       ha="right" if xrot else "center")
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels)
    ax.set_xlabel(xlabel, color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    ax.set_title(title, loc="left", fontweight="bold", color=INK, pad=6)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if np.isfinite(v):
                ax.text(j, i, fmt.format(v), ha="center", va="center",
                        fontsize=annot_font, color=text_color(cmap, norm, v))
            else:
                ax.text(j, i, "n/a", ha="center", va="center",
                        fontsize=annot_font, color=MUTED)
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7, length=2, color=AXISC, labelcolor=INK2)
    if cbar_label:
        cb.set_label(cbar_label, fontsize=7.5, color=INK2)
    return im


def grid_matrix(agg, metric):
    return (agg.pivot(index="k", columns="threshold", values=metric)
            .reindex(index=K_LIST, columns=T_LIST).to_numpy(dtype=float))


def load():
    agg = pd.read_csv(os.path.join(RES, "performance_grid.csv"))
    cont = pd.read_csv(os.path.join(RES, "continuous_concordance_by_k.csv"))
    cont_sum = pd.read_csv(os.path.join(RES, "continuous_concordance_summary.csv"))
    met = pd.read_csv(os.path.join(RES, "per_pair_k_t_metrics.csv"))
    best = pd.read_csv(os.path.join(RES, "per_pair_best_settings.csv"))
    return agg, cont, cont_sum, met, best


def main():
    agg, cont, cont_sum, met, best = load()
    cont_sum = cont_sum.sort_values("k")

    # ================================================== main performance grid
    fig = plt.figure(figsize=(15.2, 9.4), layout="constrained")
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.91))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.0], hspace=0.12, wspace=0.10)

    # ---- A: continuous concordance by k
    ax = fig.add_subplot(gs[0, 0])
    data = [cont.loc[cont.k == k, "spearman_r"].dropna().to_numpy() for k in K_LIST]
    bp = ax.boxplot(data, positions=np.arange(1, len(K_LIST) + 1), widths=0.52,
                    patch_artist=True, showfliers=False,
                    medianprops=dict(color=INK, lw=1.4),
                    whiskerprops=dict(color=INK2, lw=1.0),
                    capprops=dict(color=INK2, lw=1.0),
                    boxprops=dict(lw=1.0))
    for patch, k in zip(bp["boxes"], K_LIST):
        patch.set_facecolor(K_COLORS[k])
        patch.set_alpha(0.45)
        patch.set_edgecolor(K_COLORS[k])
    rng = np.random.default_rng(13)
    for i, (k, vals) in enumerate(zip(K_LIST, data)):
        jitter = rng.uniform(-0.15, 0.15, len(vals))
        ax.scatter(np.full(len(vals), i + 1) + jitter, vals, s=16,
                   color=K_COLORS[k], edgecolor="#fcfcfb", linewidth=0.4,
                   zorder=3, alpha=0.95)
    # within-4x4-region robustness medians are reported as text to keep A clean
    ymax = np.nanmax(np.concatenate(data))
    ymin = np.nanmin(np.concatenate(data))
    for i, v in enumerate(cont_sum["spearman_median"]):
        ax.text(i + 1, ymax + 0.028, f"{v:.3f}", ha="center", va="bottom",
                fontsize=7.2, color=INK)
    ax.axhline(0, color=AXISC, lw=0.9, zorder=0)
    ax.set_xticks(np.arange(1, len(K_LIST) + 1))
    ax.set_xticklabels([f"k={k}" for k in K_LIST])
    ax.set_xlabel("neighbourhood size (spot + k−1 nearest spots)")
    ax.set_ylabel("Spearman r:\npredicted vs measured local r")
    ax.set_ylim(ymin - 0.035, ymax + 0.115)
    ax.set_title("A  Continuous concordance across k", loc="left",
                 fontweight="bold", pad=6)
    style_axis(ax)
    p15 = cont_sum.loc[cont_sum.k == 15, "wilcoxon_p_vs_k9"].iloc[0]
    p25 = cont_sum.loc[cont_sum.k == 25, "wilcoxon_p_vs_k9"].iloc[0]
    wb = " / ".join(f"{v:.3f}" for v in cont_sum["spearman_within_bin_median"])
    ax.text(0.02, 0.02,
            f"paired Wilcoxon vs k=9:  k=15 p={p15:.1e}, k=25 p={p25:.1e}\n"
            f"within-4×4-region medians: {wb}",
            transform=ax.transAxes, fontsize=6.6, color=INK2, va="bottom")

    # ---- B: kappa
    ax = fig.add_subplot(gs[0, 1])
    kappa = grid_matrix(agg, "class_kappa_median")
    vmax = max(0.03, np.nanmax(np.abs(kappa)))
    heatmap(ax, kappa, [f"k={k}" for k in K_LIST],
            [f"{t:.2f}" for t in T_LIST], DIV,
            TwoSlopeNorm(vcenter=0, vmin=-vmax, vmax=vmax),
            "B  Five-class Cohen's κ", fmt="{:.3f}",
            cbar_label="median κ (chance = 0)")

    # ---- C: accuracy minus majority baseline
    ax = fig.add_subplot(gs[0, 2])
    delt = grid_matrix(agg, "accuracy_minus_majority_median")
    heatmap(ax, delt, [f"k={k}" for k in K_LIST],
            [f"{t:.2f}" for t in T_LIST], DIV,
            TwoSlopeNorm(vcenter=0, vmin=-0.30, vmax=0.30),
            "C  Accuracy − majority-class baseline", fmt="{:+.3f}",
            cbar_label="median Δaccuracy (0 = baseline)")

    # ---- D: AUROC
    ax = fig.add_subplot(gs[1, 0])
    auroc = grid_matrix(agg, "auroc_median")
    heatmap(ax, auroc, [f"k={k}" for k in K_LIST],
            [f"{t:.2f}" for t in T_LIST], SEQ,
            Normalize(vmin=0.50, vmax=0.58),
            "D  AUROC for measured r > t", fmt="{:.3f}",
            cbar_label="median AUROC (chance = 0.5)")

    # ---- E: fraction of pairs with AUROC >= 0.6
    ax = fig.add_subplot(gs[1, 1])
    frac = grid_matrix(agg, "frac_pairs_auroc_gt06")
    heatmap(ax, frac, [f"k={k}" for k in K_LIST],
            [f"{t:.2f}" for t in T_LIST], SEQ,
            Normalize(vmin=0.0, vmax=0.45),
            "E  Pairs with AUROC ≥ 0.6", fmt="{:.2f}",
            cbar_label="fraction of pairs")

    # ---- F: measured-positive fraction vs t
    ax = fig.add_subplot(gs[1, 2])
    for k in K_LIST:
        sub = agg[agg.k == k].sort_values("threshold")
        ax.plot(sub.threshold, sub.frac_pos_meas_median, color=K_COLORS[k],
                marker="o", ms=4.2, lw=1.8, zorder=3)
        ax.text(sub.threshold.iloc[-1] + 0.010,
                sub.frac_pos_meas_median.iloc[-1], f"k={k}",
                color=K_COLORS[k], fontsize=7.8, va="center", ha="left")
    ax.set_xlim(0.035, 0.345)
    ax.set_ylim(0.50, 0.98)
    ax.set_xticks(T_LIST)
    ax.set_xticklabels([f"{t:.2f}" for t in T_LIST])
    ax.set_xlabel("r threshold t")
    ax.set_ylabel("median fraction of spots\nwith measured r > t")
    ax.set_title("F  Class balance changes with t", loc="left",
                 fontweight="bold", pad=6)
    style_axis(ax)
    ax.text(0.02, 0.03, "at t=0.10: 81% measured-positive at k=9,\n"
                        "91% at k=25 → raw accuracy is dominated\n"
                        "by the positive class",
            transform=ax.transAxes, fontsize=6.8, color=INK2, va="bottom")

    fig.suptitle("Predicted local RNA–protein coupling vs matched Xenium: "
                 "performance across neighbourhood size k and threshold t",
                 fontsize=12.5, fontweight="bold", color=INK, x=0.01, y=0.995,
                 ha="left")
    fig.text(0.01, 0.950,
             "24 pairs, 16,002 spots, one matched Xenium section. "
             "Spearman is threshold-independent; kappa, accuracy and AUROC use t.",
             fontsize=8, color=INK2, ha="left")
    for ext in ["png", "pdf"]:
        fig.savefig(os.path.join(FIG, f"R1.3_xenium_performance_grid.{ext}"),
                    dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ================================================== per-pair figure
    # row order: descending k=9 Spearman
    order = (cont[cont.k == DEFAULT_K]
             .sort_values("spearman_r", ascending=False)
             [["protein", "gene"]].apply(tuple, axis=1).tolist())
    pair_labels = [f"{p}:{g}" for p, g in order]
    ridx = pd.MultiIndex.from_tuples(order, names=["protein", "gene"])

    sp_mat = (cont.pivot_table(index=["protein", "gene"], columns="k",
                               values="spearman_r")
              .reindex(ridx).reindex(columns=K_LIST).to_numpy(dtype=float))
    kap_mat = (met[met.k == DEFAULT_K].pivot_table(
        index=["protein", "gene"], columns="threshold", values="class_kappa")
        .reindex(ridx).reindex(columns=T_LIST).to_numpy(dtype=float))
    au_mat = (met[met.k == DEFAULT_K].pivot_table(
        index=["protein", "gene"], columns="threshold", values="auroc")
        .reindex(ridx).reindex(columns=T_LIST).to_numpy(dtype=float))

    fig = plt.figure(figsize=(16.5, 10.2), layout="constrained")
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.91))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.55, 1.0], hspace=0.10, wspace=0.13)

    # A per-pair Spearman by k
    ax = fig.add_subplot(gs[0, 0])
    vmax = np.nanmax(np.abs(sp_mat))
    heatmap(ax, sp_mat, pair_labels, [f"k={k}" for k in K_LIST], DIV,
            TwoSlopeNorm(vcenter=0, vmin=-vmax, vmax=vmax),
            "A  Per-pair Spearman by k", fmt="{:.2f}",
            cbar_label="Spearman r", xlabel="neighbourhood k",
            ylabel="protein:gene (sorted by k=9)", annot_font=6.4)

    # B per-pair kappa at k=9
    ax = fig.add_subplot(gs[0, 1])
    vmax = max(0.06, np.nanmax(np.abs(kap_mat)))
    heatmap(ax, kap_mat, pair_labels, [f"{t:.2f}" for t in T_LIST], DIV,
            TwoSlopeNorm(vcenter=0, vmin=-vmax, vmax=vmax),
            "B  Per-pair five-class κ (k=9)", fmt="{:.2f}",
            cbar_label="Cohen's κ", xlabel="r threshold t",
            ylabel="", annot_font=6.4, xrot=30)

    # C per-pair AUROC at k=9
    ax = fig.add_subplot(gs[0, 2])
    heatmap(ax, au_mat, pair_labels, [f"{t:.2f}" for t in T_LIST], DIV,
            TwoSlopeNorm(vcenter=0.5, vmin=0.35, vmax=0.65),
            "C  Per-pair AUROC (k=9)", fmt="{:.2f}",
            cbar_label="AUROC (0.5 = chance)", xlabel="r threshold t",
            ylabel="", annot_font=6.4, xrot=30)

    # D median AUROC vs t
    ax = fig.add_subplot(gs[1, 0])
    for k in K_LIST:
        sub = agg[agg.k == k].sort_values("threshold")
        ax.plot(sub.threshold, sub.auroc_median, color=K_COLORS[k],
                marker="o", ms=4.0, lw=1.8)
        ax.text(sub.threshold.iloc[-1] + 0.010, sub.auroc_median.iloc[-1],
                f"k={k}", color=K_COLORS[k], fontsize=7.6, va="center")
    ax.axhline(0.5, color=AXISC, lw=0.9)
    ax.set_xlim(0.035, 0.345)
    ax.set_ylim(0.50, 0.57)
    ax.set_xticks(T_LIST)
    ax.set_xticklabels([f"{t:.2f}" for t in T_LIST])
    ax.set_xlabel("r threshold t")
    ax.set_ylabel("median AUROC")
    ax.set_title("D  AUROC vs t (chance = 0.5)", loc="left",
                 fontweight="bold", pad=6)
    style_axis(ax)

    # E fraction AUROC >= 0.6 vs t
    ax = fig.add_subplot(gs[1, 1])
    for k in K_LIST:
        sub = agg[agg.k == k].sort_values("threshold")
        ax.plot(sub.threshold, sub.frac_pairs_auroc_gt06, color=K_COLORS[k],
                marker="o", ms=4.0, lw=1.8)
        ax.text(sub.threshold.iloc[-1] + 0.010,
                sub.frac_pairs_auroc_gt06.iloc[-1], f"k={k}",
                color=K_COLORS[k], fontsize=7.6, va="center")
    ax.set_xlim(0.035, 0.345)
    ax.set_ylim(0, 0.48)
    ax.set_xticks(T_LIST)
    ax.set_xticklabels([f"{t:.2f}" for t in T_LIST])
    ax.set_xlabel("r threshold t")
    ax.set_ylabel("fraction of pairs\nwith AUROC ≥ 0.6")
    ax.set_title("E  Tail performance vs t", loc="left",
                 fontweight="bold", pad=6)
    style_axis(ax)

    # F median kappa vs t
    ax = fig.add_subplot(gs[1, 2])
    for k in K_LIST:
        sub = agg[agg.k == k].sort_values("threshold")
        ax.plot(sub.threshold, sub.class_kappa_median, color=K_COLORS[k],
                marker="o", ms=4.0, lw=1.8)
        ax.text(sub.threshold.iloc[-1] + 0.010, sub.class_kappa_median.iloc[-1],
                f"k={k}", color=K_COLORS[k], fontsize=7.6, va="center")
    ax.axhline(0, color=AXISC, lw=0.9)
    ax.set_xlim(0.035, 0.345)
    ax.set_ylim(-0.002, 0.030)
    ax.set_xticks(T_LIST)
    ax.set_xticklabels([f"{t:.2f}" for t in T_LIST])
    ax.set_xlabel("r threshold t")
    ax.set_ylabel("median five-class κ")
    ax.set_title("F  Kappa vs t (chance = 0)", loc="left",
                 fontweight="bold", pad=6)
    style_axis(ax)

    fig.suptitle("Per-pair and aggregate recovery of measured local coupling",
                 fontsize=12.5, fontweight="bold", color=INK, x=0.01, y=0.995,
                 ha="left")
    fig.text(0.01, 0.950,
             "Rows sorted by k=9 Spearman. κ and AUROC panels use k=9. "
             "Negative κ/AUROC<0.5 indicates worse-than-chance recovery.",
             fontsize=8, color=INK2, ha="left")
    for ext in ["png", "pdf"]:
        fig.savefig(os.path.join(FIG, f"R1.3_per_pair_performance.{ext}"),
                    dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("wrote figures to", FIG, flush=True)


if __name__ == "__main__":
    main()
