#!/usr/bin/env python
"""Publication figures for the full-cohort threshold-variant statistics.

Outputs (PNG + PDF, 300 dpi, Type-42 fonts):
  figures/fig1_class_fractions_vs_t.{png,pdf}
  figures/fig2_stability_vs_t.{png,pdf}
  figures/fig3_per_pair_heterogeneity.{png,pdf}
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

THRESHOLDS = np.array([0.10, 0.30, 0.50, 0.70])
TICK_LABELS = ["0.1", "0.3", "0.5", "0.7"]

C_POS = "#D55E00"
C_NEG = "#0072B2"
C_NULL = "#7F7F7F"
C_SKY = "#56B4E9"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_YELLOW = "#E69F00"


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


def series(m, metric):
    med = np.full(len(THRESHOLDS), np.nan)
    q25 = np.full(len(THRESHOLDS), np.nan)
    q75 = np.full(len(THRESHOLDS), np.nan)
    for i, t in enumerate(THRESHOLDS):
        x = m.loc[m.threshold == t, metric].dropna().to_numpy(dtype=float)
        if len(x):
            med[i] = np.median(x)
            q25[i] = np.quantile(x, 0.25)
            q75[i] = np.quantile(x, 0.75)
    return med, q25, q75


def line_iqr(ax, m, metric, color, label, ls="-", marker="o"):
    med, q25, q75 = series(m, metric)
    ax.plot(THRESHOLDS, 100 * med, color=color, ls=ls, marker=marker,
            ms=3, label=label)
    ax.fill_between(THRESHOLDS, 100 * q25, 100 * q75, color=color,
                    alpha=0.16, lw=0)


def fig1(m):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
    ax = axes[0]
    line_iqr(ax, m, "frac_pos_3c", C_POS, "Positive")
    line_iqr(ax, m, "frac_neg_3c", C_NEG, "Negative")
    line_iqr(ax, m, "frac_null_3c", C_NULL, "Null")
    ax.set_title("3-class labels (52 valid pairs)")
    ax.set_xlabel("correlation threshold t")
    ax.set_ylabel("spots (%); median with IQR")
    ax.set_xticks(THRESHOLDS)
    ax.set_xticklabels(TICK_LABELS)
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, loc="center right")
    panel_label(ax, "A")

    ax = axes[1]
    line_iqr(ax, m, "frac_pos_5c", C_POS, "Positive")
    line_iqr(ax, m, "frac_negother_5c", C_NEG, "Negative (other)")
    line_iqr(ax, m, "frac_mrnaP_protN_5c", C_GREEN, "mRNA+ protein-")
    line_iqr(ax, m, "frac_mrnaN_protP_5c", C_PURPLE, "mRNA- protein+")
    line_iqr(ax, m, "frac_null_5c", C_NULL, "Null")
    ax.set_title("5-class labels (52 valid pairs)")
    ax.set_xlabel("correlation threshold t")
    ax.set_ylabel("spots (%); median with IQR")
    ax.set_xticks(THRESHOLDS)
    ax.set_xticklabels(TICK_LABELS)
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, loc="upper right", ncol=1)
    panel_label(ax, "B")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGDIR, f"fig1_class_fractions_vs_t.{ext}"))
    plt.close(fig)


def fig2(m):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.55))
    ax = axes[0]
    line_iqr(ax, m, "majority_change_3c", C_POS, "3-class")
    line_iqr(ax, m, "majority_change_5c", C_NEG, "5-class", ls="--", marker="s")
    ax.set_title("Spot majority_class change vs t=0.1")
    ax.set_xlabel("correlation threshold t")
    ax.set_ylabel("spots changed (%); median with IQR")
    ax.set_xticks(THRESHOLDS)
    ax.set_xticklabels(TICK_LABELS)
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, loc="lower right")
    panel_label(ax, "A")

    ax = axes[1]
    line_iqr(ax, m, "retention_pos_3c", C_POS, "baseline Positive")
    line_iqr(ax, m, "retention_neg_3c", C_NEG, "baseline Negative")
    line_iqr(ax, m, "retention_null_3c", C_NULL, "baseline Null")
    ax.set_title("Retention of t=0.1 3-class calls")
    ax.set_xlabel("correlation threshold t")
    ax.set_ylabel("calls unchanged (%); median with IQR")
    ax.set_xticks(THRESHOLDS)
    ax.set_xticklabels(TICK_LABELS)
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, loc="lower left")
    panel_label(ax, "B")

    ax = axes[2]
    line_iqr(ax, m, "frac_nonnull_calls_3c", C_NULL, "3/5-class non-Null")
    ax.set_title("Non-Null pair calls")
    ax.set_xlabel("correlation threshold t")
    ax.set_ylabel("pair-cells non-Null (%); median with IQR")
    ax.set_xticks(THRESHOLDS)
    ax.set_xticklabels(TICK_LABELS)
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, loc="upper right")
    panel_label(ax, "C")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGDIR, f"fig2_stability_vs_t.{ext}"))
    plt.close(fig)


def fig3(pair):
    valid = pair[pair.is_valid_pair].copy()
    # order pairs by agreement at t=0.3, then t=0.1
    order = (valid[valid.threshold == 0.3]
             .sort_values("agreement_3c_median", ascending=False)["pair"]
             .tolist())
    ag = np.full((len(order), len(THRESHOLDS)), np.nan)
    nn = np.full((len(order), len(THRESHOLDS)), np.nan)
    for i, p in enumerate(order):
        for j, t in enumerate(THRESHOLDS):
            row = valid[(valid.pair == p) & (valid.threshold == t)]
            if len(row):
                ag[i, j] = 100 * row.agreement_3c_median.iloc[0]
                nn[i, j] = 100 * row.nonnull_frac_3c_median.iloc[0]

    fig, axes = plt.subplots(1, 2, figsize=(6.4, 5.4),
                             gridspec_kw={"width_ratios": [1, 1]})
    ax = axes[0]
    im = ax.imshow(ag, aspect="auto", cmap="viridis", vmin=0, vmax=100)
    ax.set_xticks(range(len(THRESHOLDS)))
    ax.set_xticklabels(TICK_LABELS)
    ax.set_xlabel("correlation threshold t")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([p.replace("*", "·") for p in order], fontsize=3.4)
    ax.set_title("Median pair-cell agreement vs t=0.1 (%)")
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    cb.ax.tick_params(labelsize=5)
    panel_label(ax, "A")

    ax = axes[1]
    im = ax.imshow(nn, aspect="auto", cmap="magma", vmin=0, vmax=100)
    ax.set_xticks(range(len(THRESHOLDS)))
    ax.set_xticklabels(TICK_LABELS)
    ax.set_xlabel("correlation threshold t")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([])
    ax.set_title("Median non-Null pair calls (%)")
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    cb.ax.tick_params(labelsize=5)
    panel_label(ax, "B")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGDIR, f"fig3_per_pair_heterogeneity.{ext}"))
    plt.close(fig)


def main():
    os.makedirs(FIGDIR, exist_ok=True)
    setup_style()
    m = pd.read_csv(os.path.join(RESULTS, "per_sample_threshold_metrics.csv"))
    pair = pd.read_csv(os.path.join(RESULTS, "per_pair_summary_by_threshold.csv"))
    fig1(m)
    fig2(m)
    fig3(pair)
    print("wrote fig1_class_fractions_vs_t, fig2_stability_vs_t, "
          "fig3_per_pair_heterogeneity (PNG+PDF)")


if __name__ == "__main__":
    main()
