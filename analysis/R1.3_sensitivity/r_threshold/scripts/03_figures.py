#!/usr/bin/env python
"""Publication figures for the r-threshold sensitivity analysis.

Outputs (PNG + PDF, 300 dpi, Type-42 fonts):
  figures/fig1_class_fraction_vs_t.{png,pdf}
  figures/fig2_majority_change_vs_t.{png,pdf}
  figures/fig3_pair_agreement_and_retention.{png,pdf}
  figures/fig4_per_pair_agreement_heatmap.{png,pdf}
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = "/path/to/histoviriomics/analysis/R1.3_sensitivity/r_threshold"
RESULTS = os.path.join(ROOT, "results")
FIGDIR = os.path.join(ROOT, "figures")

THRESHOLDS = np.array([0.05, 0.10, 0.15, 0.20, 0.30])

# Okabe-Ito colour-blind-safe palette
C_POS = "#D55E00"
C_NEG = "#0072B2"
C_NULL = "#7F7F7F"
C_SKY = "#56B4E9"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_YELLOW = "#E69F00"


def setup_style():
    mpl.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7,
            "axes.labelsize": 7,
            "axes.titlesize": 8,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "legend.fontsize": 6,
            "figure.dpi": 110,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
            "axes.linewidth": 0.5,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "lines.linewidth": 1.0,
            "patch.linewidth": 0.5,
        }
    )


def panel_label(ax, letter):
    ax.text(
        -0.16,
        1.04,
        letter,
        transform=ax.transAxes,
        fontsize=9,
        fontweight="bold",
        va="bottom",
        ha="left",
    )


def get_series(summ, metric):
    """Return median, q25, q75 aligned to THRESHOLDS (NaN where unavailable)."""
    med = np.full(len(THRESHOLDS), np.nan)
    q25 = np.full(len(THRESHOLDS), np.nan)
    q75 = np.full(len(THRESHOLDS), np.nan)
    for i, t in enumerate(THRESHOLDS):
        s = summ[(summ.metric == metric) & (np.isclose(summ.threshold, t))]
        if len(s):
            med[i] = s.iloc[0]["median"]
            q25[i] = s.iloc[0]["q25"]
            q75[i] = s.iloc[0]["q75"]
    return med, q25, q75


def plot_ribbon(ax, metric, summ, color, label, ls="-", marker="o", lw=1.1, alpha=0.18):
    med, q25, q75 = get_series(summ, metric)
    ok = ~np.isnan(med)
    ax.plot(
        THRESHOLDS[ok], med[ok], ls=ls, marker=marker, color=color,
        ms=3.0, lw=lw, label=label, zorder=3,
    )
    ax.fill_between(THRESHOLDS[ok], q25[ok], q75[ok], color=color, alpha=alpha, lw=0, zorder=1)
    return med


def fig1(summ):
    fig, axes = plt.subplots(
        1, 2, figsize=(180 / 25.4, 76 / 25.4), constrained_layout=True
    )
    ax = axes[0]
    for metric, label, color in [
        ("frac_pos_3c", "Positive (r > t)", C_POS),
        ("frac_neg_3c", "Negative (r < -t)", C_NEG),
        ("frac_null_3c", "Null (|r| <= t)", C_NULL),
    ]:
        plot_ribbon(ax, metric, summ, color, label)
    ax.set_xticks(THRESHOLDS)
    ax.set_xticklabels([f"{t:.2f}" for t in THRESHOLDS])
    ax.set_xlabel("Correlation threshold t")
    ax.set_ylabel("Fraction of valid pairs per spot (mean, 52 pairs)")
    ax.set_ylim(0, 0.68)
    ax.set_title("3-class calls")
    ax.legend(frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    panel_label(ax, "A")

    ax = axes[1]
    ax.axvspan(0.05, 0.10, color="0.93", zorder=0, lw=0)
    ax.text(
        0.075, 0.52, "5-class\nunavailable\n(t = 0.05)",
        ha="center", va="center", fontsize=5.6, color="0.35",
    )
    for metric, label, color in [
        ("frac_pos_5c", "Positive", C_POS),
        ("frac_negother_5c", "Negative (other)", C_NEG),
        ("frac_mrnaP_protN_5c", "mRNA+ protein-", C_SKY),
        ("frac_mrnaN_protP_5c", "mRNA- protein+", C_GREEN),
        ("frac_null_5c", "Null", C_NULL),
    ]:
        plot_ribbon(ax, metric, summ, color, label)
    ax.set_xticks(THRESHOLDS)
    ax.set_xticklabels([f"{t:.2f}" for t in THRESHOLDS])
    ax.set_xlabel("Correlation threshold t")
    ax.set_ylabel("Fraction of valid pairs per spot (mean, 52 pairs)")
    ax.set_ylim(0, 0.68)
    ax.set_title("5-class calls (t >= 0.10)")
    ax.legend(frameon=False, loc="upper right", ncol=1, fontsize=5.8)
    ax.spines[["top", "right"]].set_visible(False)
    panel_label(ax, "B")

    fig.suptitle(
        "Class fractions as a function of the correlation threshold "
        "(median and IQR across 1,007 samples)",
        fontsize=8.5,
        y=1.02,
    )
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGDIR, f"fig1_class_fraction_vs_t.{ext}"))
    plt.close(fig)


def fig2(summ, summ_s):
    fig, axes = plt.subplots(
        1, 2, figsize=(180 / 25.4, 76 / 25.4), constrained_layout=True
    )
    ax = axes[0]
    med3 = plot_ribbon(
        ax, "majority_change_3c", summ, C_POS, "3-class majority"
    )
    plot_ribbon(
        ax, "majority_change_5c", summ, C_NEG, "5-class majority"
    )
    plot_ribbon(
        ax, "majority_change_3c_tol", summ, "#555555",
        "3-class, boundary tolerance", ls="--", marker=None, lw=0.9, alpha=0,
    )
    ax.set_xticks(THRESHOLDS)
    ax.set_xticklabels([f"{t:.2f}" for t in THRESHOLDS])
    ax.set_xlabel("Correlation threshold t")
    ax.set_ylabel("Spots with changed majority class\n(fraction vs t = 0.10)")
    ax.set_ylim(0, 0.90)
    ax.set_title("All samples (n = 1,007)")
    ax.legend(frameon=False, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    panel_label(ax, "A")
    # annotate the key points
    i20 = int(np.where(np.isclose(THRESHOLDS, 0.20))[0][0])
    ax.annotate(
        f"{med3[i20]*100:.1f}%",
        xy=(0.20, med3[i20]),
        xytext=(0.212, med3[i20] - 0.06),
        fontsize=5.5,
        color=C_POS,
    )

    ax = axes[1]
    strata = ["<500", "500-999", "1000-1999", "2000-4999", ">=5000"]
    colors = plt.cm.cividis(np.linspace(0.10, 0.88, len(strata)))
    for stratum, color in zip(strata, colors):
        s = summ_s[
            (summ_s.metric == "majority_change_3c")
            & (summ_s.size_stratum == stratum)
        ].sort_values("threshold")
        if not len(s):
            continue
        ax.plot(
            s.threshold, s["median"], "-o", color=color, ms=2.6, lw=1.0,
            label=f"{stratum}  (n={int(s.n_samples.iloc[0])})",
        )
    ax.set_xticks(THRESHOLDS)
    ax.set_xticklabels([f"{t:.2f}" for t in THRESHOLDS])
    ax.set_xlabel("Correlation threshold t")
    ax.set_ylabel("Spots with changed 3-class majority\n(fraction vs t = 0.10)")
    ax.set_ylim(0, 0.90)
    ax.set_title("Stratified by spots per sample")
    ax.legend(frameon=False, loc="upper left", title="spots/sample")
    ax.spines[["top", "right"]].set_visible(False)
    panel_label(ax, "B")

    fig.suptitle(
        "Majority-class stability is much lower than per-cell label stability",
        fontsize=8.5,
        y=1.02,
    )
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGDIR, f"fig2_majority_change_vs_t.{ext}"))
    plt.close(fig)


def fig3(summ, pair_sum):
    fig, axes = plt.subplots(
        1, 3, figsize=(183 / 25.4, 70 / 25.4), constrained_layout=True
    )
    ax = axes[0]
    plot_ribbon(ax, "mean_pair_agreement_3c", summ, C_POS, "3-class")
    plot_ribbon(ax, "mean_pair_agreement_5c", summ, C_NEG, "5-class")
    plot_ribbon(
        ax, "mean_pair_agreement_3c", summ, "#555555",
        "3-class, boundary tolerance", ls="--", marker=None, lw=0.9, alpha=0,
    )
    ax.set_xticks(THRESHOLDS)
    ax.set_xticklabels([f"{t:.2f}" for t in THRESHOLDS])
    ax.set_xlabel("Correlation threshold t")
    ax.set_ylabel("Pair-cell label agreement vs t = 0.10")
    ax.set_ylim(0.62, 1.02)
    ax.set_title("Overall agreement")
    ax.legend(frameon=False, loc="lower left")
    ax.spines[["top", "right"]].set_visible(False)
    panel_label(ax, "A")

    ax = axes[1]
    for metric, label, color in [
        ("retention_pos_3c", "Baseline Positive", C_POS),
        ("retention_neg_3c", "Baseline Negative", C_NEG),
        ("retention_null_3c", "Baseline Null", C_NULL),
    ]:
        plot_ribbon(ax, metric, summ, color, label)
    ax.set_xticks(THRESHOLDS)
    ax.set_xticklabels([f"{t:.2f}" for t in THRESHOLDS])
    ax.set_xlabel("Correlation threshold t")
    ax.set_ylabel("Retention of the t = 0.10 call")
    ax.set_ylim(0.40, 1.02)
    ax.set_title("Retention by baseline class")
    ax.legend(frameon=False, loc="lower left")
    ax.spines[["top", "right"]].set_visible(False)
    panel_label(ax, "B")

    ax = axes[2]
    rng = np.random.default_rng(0)
    data = []
    for t in THRESHOLDS:
        s = pair_sum[
            np.isclose(pair_sum.threshold, t) & pair_sum.is_valid_pair
        ]
        data.append(s.agreement_3c_median.values)
    cat_pos = np.arange(len(THRESHOLDS))
    bp = ax.boxplot(
        data,
        positions=cat_pos,
        widths=0.62,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="black", lw=0.8),
        boxprops=dict(facecolor=C_SKY, alpha=0.55, edgecolor="black", lw=0.4),
        whiskerprops=dict(color="black", lw=0.5),
        capprops=dict(color="black", lw=0.5),
    )
    for pos, vals in zip(cat_pos, data):
        xj = pos + rng.normal(0, 0.075, size=len(vals))
        ax.scatter(xj, vals, s=3, color="#333333", alpha=0.55, lw=0, zorder=3)
    ax.set_xticks(cat_pos)
    ax.set_xticklabels([f"{t:.2f}" for t in THRESHOLDS])
    ax.set_xlabel("Correlation threshold t")
    ax.set_ylabel("Per-pair median agreement vs t = 0.10")
    ax.set_ylim(0.55, 1.02)
    ax.set_xlim(-0.6, len(THRESHOLDS) - 0.4)
    ax.set_title("Heterogeneity across 52 pairs")
    ax.spines[["top", "right"]].set_visible(False)
    panel_label(ax, "C")

    fig.suptitle(
        "Per-cell label agreement and baseline-call retention across thresholds",
        fontsize=8.5,
        y=1.02,
    )
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGDIR, f"fig3_pair_agreement_and_retention.{ext}"))
    plt.close(fig)


def fig4(pair_sum, pair_frac):
    cols = [0.05, 0.15, 0.20, 0.30]  # t=0.10 omitted: agreement is 1 by construction
    piv = (
        pair_sum[pair_sum.is_valid_pair]
        .pivot(index="pair", columns="threshold", values="agreement_3c_median")
        .loc[:, cols]
    )
    # order rows by agreement at the most stringent threshold, then t=0.20
    order = np.lexsort((piv[0.20].values, piv[0.30].values))
    ordered = piv.iloc[order]

    pos = (
        pair_frac[
            pair_frac.is_valid_pair & np.isclose(pair_frac.threshold, 0.10)
        ]
        .set_index("pair")
        .loc[ordered.index, "frac_Positive_3c_median"]
    )

    fig, (ax, axb) = plt.subplots(
        1,
        2,
        figsize=(168 / 25.4, 178 / 25.4),
        constrained_layout=True,
        gridspec_kw={"width_ratios": [4.0, 0.95]},
    )
    im = ax.imshow(
        ordered.values,
        aspect="auto",
        cmap="viridis",
        vmin=0.60,
        vmax=0.95,
        interpolation="nearest",
    )
    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels([f"{t:.2f}" for t in cols])
    ax.set_xlabel("Correlation threshold t")
    ax.set_yticks(np.arange(len(ordered)))
    ax.set_yticklabels(ordered.index, fontsize=4.4)
    ax.tick_params(axis="y", length=1.2, pad=1)
    ax.set_title(
        "Median 3-class agreement vs t = 0.10 (52 valid pairs)\n"
        "t = 0.10 column omitted: agreement = 1 by definition",
        fontsize=7.0,
    )
    for i in range(ordered.shape[0]):
        for j in range(ordered.shape[1]):
            v = ordered.values[i, j]
            ax.text(
                j, i, f"{v:.2f}", ha="center", va="center",
                fontsize=4.3, color="white" if v < 0.75 else "black",
            )
    cb = fig.colorbar(im, ax=ax, shrink=0.36, pad=0.012, aspect=16)
    cb.set_label("Median agreement", fontsize=6)
    cb.ax.tick_params(labelsize=5.5, width=0.4, length=2)
    ax.set_xticks(np.arange(-0.5, len(cols), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(ordered), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.35)
    ax.tick_params(which="minor", length=0)

    axb.barh(
        np.arange(len(ordered)), pos.values, height=0.80,
        color=C_NULL, alpha=0.85, lw=0,
    )
    axb.set_ylim(len(ordered) - 0.5, -0.5)
    axb.set_xlim(0, 1.0)
    axb.set_xticks([0, 0.5, 1.0])
    axb.set_yticks([])
    axb.set_xlabel("Baseline Positive\nfraction (t = 0.10)", fontsize=6)
    axb.set_title("Biological\ncontext", fontsize=6.5)
    axb.spines[["top", "right", "left"]].set_visible(False)
    axb.tick_params(axis="x", labelsize=5.5, width=0.4, length=2)

    fig.text(
        0.01,
        -0.005,
        "PanCK*KRT19 is excluded from all biological metrics (KRT19 absent; r = 0, all labels Null).",
        fontsize=5.5,
        color="0.3",
        ha="left",
    )
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGDIR, f"fig4_per_pair_agreement_heatmap.{ext}"))
    plt.close(fig)


def main():
    setup_style()
    os.makedirs(FIGDIR, exist_ok=True)
    summ = pd.read_csv(os.path.join(RESULTS, "summary_by_threshold.csv"))
    summ_s = pd.read_csv(os.path.join(RESULTS, "summary_by_threshold_size_stratum.csv"))
    pair_sum = pd.read_csv(os.path.join(RESULTS, "per_pair_agreement_summary.csv"))
    pair_frac = pd.read_csv(os.path.join(RESULTS, "per_pair_class_fraction_summary.csv"))

    fig1(summ)
    fig2(summ, summ_s)
    fig3(summ, pair_sum)
    fig4(pair_sum, pair_frac)
    print("figures written to", FIGDIR)
    for f in sorted(os.listdir(FIGDIR)):
        print(" ", f, os.path.getsize(os.path.join(FIGDIR, f)))


if __name__ == "__main__":
    main()
