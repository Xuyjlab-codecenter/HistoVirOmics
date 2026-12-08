#!/usr/bin/env python
"""Figures for the matched-Xenium threshold extension.

Outputs (PNG + PDF, 300 dpi):
  figures/fig4_xenium_performance_vs_t.{png,pdf}
  figures/fig5_xenium_per_pair_heterogeneity.{png,pdf}
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = "/path/to/histoviriomics/analysis/R1.3_threshold_variants/statistics"
RESULTS = os.path.join(ROOT, "results")
FIGDIR = os.path.join(ROOT, "figures")

T_LIST = np.array([0.10, 0.30, 0.50, 0.70])
TICK_LABELS = ["0.1", "0.3", "0.5", "0.7"]
K_LIST = [5, 9, 15, 25]
K_COLORS = {5: "#CC79A7", 9: "#D55E00", 15: "#0072B2", 25: "#009E73"}
C_MED = "#D55E00"
C_GREY = "#7F7F7F"


def setup_style():
    mpl.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 8,
        "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
        "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03, "axes.linewidth": 0.5,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "lines.linewidth": 1.0, "patch.linewidth": 0.5,
    })


def panel_label(ax, letter):
    ax.text(-0.17, 1.05, letter, transform=ax.transAxes, fontsize=9,
            fontweight="bold", va="bottom", ha="left")


def fig4(grid):
    specs = [
        ("accuracy_3c", "3-class accuracy", "A"),
        ("kappa_3c", "3-class Cohen's kappa", "B"),
        ("auroc", "AUROC (measured r > t)", "C"),
        ("majority_label_match_rate", "modal-class agreement (fraction of pairs)", "D"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 4.6))
    for ax, (metric, title, letter) in zip(axes.ravel(), specs):
        for k in K_LIST:
            sub = grid[grid.k == k].sort_values("threshold")
            col = (metric if metric == "majority_label_match_rate"
                   else metric + "_median")
            ax.plot(sub.threshold, sub[col], marker="o", ms=3,
                    color=K_COLORS[k], label=f"k={k}")
        if metric == "accuracy_3c":
            sub = grid[grid.k == 9].sort_values("threshold")
            ax.plot(sub.threshold, sub.majority_baseline_accuracy_median,
                    ls="--", color=C_GREY, lw=1,
                    label="majority baseline (k=9)")
        if metric == "auroc":
            ax.axhline(0.5, color=C_GREY, ls=":", lw=0.8)
        ax.set_title(title)
        ax.set_xlabel("correlation threshold t")
        ax.set_xticks(T_LIST)
        ax.set_xticklabels(TICK_LABELS)
        if metric == "majority_label_match_rate":
            ax.set_ylim(0, 1.05)
        panel_label(ax, letter)
    axes[0, 0].set_ylabel("median across 24 pairs")
    axes[1, 0].set_ylabel("median across 24 pairs")
    axes[0, 0].legend(frameon=False, loc="lower left", fontsize=5.5)
    axes[0, 1].legend(frameon=False, loc="upper left", fontsize=5.5)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGDIR, f"fig4_xenium_performance_vs_t.{ext}"))
    plt.close(fig)


def fig5(met, cont):
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.8),
                             gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    rng = np.random.default_rng(20261117)
    for i, k in enumerate(K_LIST):
        v = cont.loc[cont.k == k, "spearman_r"].to_numpy(dtype=float)
        ax.scatter(np.full(len(v), i) + rng.uniform(-0.12, 0.12, len(v)),
                   v, s=6, color=K_COLORS[k], alpha=0.75, lw=0)
        ax.plot([i - 0.25, i + 0.25], [np.median(v)] * 2, color="k", lw=1.2)
    ax.axhline(0, color=C_GREY, lw=0.5, ls=":")
    ax.set_xticks(range(len(K_LIST)))
    ax.set_xticklabels([f"k={k}" for k in K_LIST])
    ax.set_ylabel("per-pair Spearman r (pred vs measured)")
    ax.set_title("Continuous concordance (threshold-free)")
    panel_label(ax, "A")

    ax = axes[1]
    sub = met[met.k == 9]
    piv = sub.pivot_table(index=["protein", "gene"], columns="threshold",
                          values="auroc")
    for _, row in piv.iterrows():
        ax.plot(T_LIST, row.reindex(T_LIST).to_numpy(dtype=float),
                color=C_GREY, alpha=0.35, lw=0.5, marker="", zorder=1)
    ax.plot(T_LIST, piv.reindex(columns=T_LIST).median(axis=0).to_numpy(),
            color=C_MED, lw=1.8, marker="o", ms=3, zorder=3,
            label="median")
    ax.axhline(0.5, color=C_GREY, lw=0.6, ls=":")
    ax.set_xticks(T_LIST)
    ax.set_xticklabels(TICK_LABELS)
    ax.set_xlabel("correlation threshold t")
    ax.set_ylabel("per-pair AUROC")
    ax.set_title("AUROC at k=9: 24 pairs (grey), median (orange)")
    ax.legend(frameon=False, loc="lower right")
    panel_label(ax, "B")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGDIR,
                                 f"fig5_xenium_per_pair_heterogeneity.{ext}"))
    plt.close(fig)


def main():
    os.makedirs(FIGDIR, exist_ok=True)
    setup_style()
    grid = pd.read_csv(os.path.join(RESULTS, "xenium_performance_grid.csv"))
    met = pd.read_csv(os.path.join(RESULTS, "xenium_per_pair_k_t_metrics.csv"))
    cont = pd.read_csv(os.path.join(RESULTS, "xenium_continuous_concordance.csv"))
    fig4(grid)
    fig5(met, cont)
    print("wrote fig4_xenium_performance_vs_t and "
          "fig5_xenium_per_pair_heterogeneity (PNG+PDF)")


if __name__ == "__main__":
    main()
