#!/usr/bin/env python3
"""R1.3 summary figure: threshold, k and matched-Xenium performance."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

ROOT = "/path/to/histoviriomics/analysis/R1.3_sensitivity"
R = os.path.join(ROOT, "r_threshold", "results")
K = os.path.join(ROOT, "k_sweep", "results")
P = os.path.join(ROOT, "xenium_perf", "results")
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.size": 7.5, "axes.linewidth": 0.55,
    "xtick.major.width": 0.45, "ytick.major.width": 0.45,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.family": "Liberation Sans",
    "mathtext.fontset": "custom",
    "mathtext.rm": "Liberation Sans",
    "mathtext.it": "Liberation Sans:italic",
    "mathtext.bf": "Liberation Sans:bold",
    "mathtext.cal": "Liberation Sans",
})

rs = pd.read_csv(os.path.join(R, "summary_by_threshold.csv"))
ks = pd.read_csv(os.path.join(K, "aggregate_key_table.csv")).set_index("k")
pg = pd.read_csv(os.path.join(P, "performance_grid.csv"))

fig = plt.figure(figsize=(12.2, 8.4), dpi=300)
gs = GridSpec(3, 3, figure=fig, hspace=0.52, wspace=0.42,
              top=0.88, bottom=0.08, left=0.075, right=0.985)


def panel(ax, letter, title):
    ax.text(-0.18, 1.07, letter, transform=ax.transAxes, fontsize=10,
            fontweight="bold", va="top")
    ax.set_title(title, fontsize=8.2, loc="left", fontweight="bold")


def med_iqr(ax, metric, color, label):
    d = rs[rs.metric == metric].sort_values("threshold")
    ax.plot(d.threshold, d["median"], "-o", ms=3.2, lw=1.2, color=color,
            label=label)
    ax.fill_between(d.threshold, d.q25, d.q75, color=color, alpha=0.16,
                    linewidth=0)
    return d


# A: 3-class fractions
ax = fig.add_subplot(gs[0, 0])
med_iqr(ax, "frac_pos_3c", "#D6604D", "Positive (r > t)")
med_iqr(ax, "frac_neg_3c", "#4393C3", "Negative (r < -t)")
med_iqr(ax, "frac_null_3c", "#7F7F7F", "Null (|r| <= t)")
ax.set_xlabel("correlation threshold t")
ax.set_ylabel("fraction of pair-spot calls")
ax.set_ylim(0, 0.6)
ax.legend(frameon=False, fontsize=5.8, loc="center right")
panel(ax, "A", "Threshold: class fractions")

# B: majority change
ax = fig.add_subplot(gs[0, 1])
d3 = rs[rs.metric == "majority_change_3c"].sort_values("threshold")
d5 = rs[rs.metric == "majority_change_5c"].dropna(subset=["median"]).sort_values("threshold")
ax.plot(d3.threshold, d3["median"] * 100, "-o", ms=3.2, lw=1.2,
        color="#2166AC", label="3-class")
ax.fill_between(d3.threshold, d3.q25 * 100, d3.q75 * 100,
                color="#2166AC", alpha=0.14, linewidth=0)
ax.plot(d5.threshold, d5["median"] * 100, "-o", ms=3.2, lw=1.2,
        color="#B2182B", label="5-class")
ax.fill_between(d5.threshold, d5.q25 * 100, d5.q75 * 100,
                color="#B2182B", alpha=0.12, linewidth=0)
ax.axvline(0.1, color="0.5", lw=0.7, ls="--")
ax.set_xlabel("correlation threshold t")
ax.set_ylabel("spots with changed majority class (%)")
ax.set_ylim(0, 90)
ax.legend(frameon=False, fontsize=5.8, loc="upper left")
panel(ax, "B", "Threshold: spot majority changes")

# C: k stability
ax = fig.add_subplot(gs[0, 2])
kk = ks.loc[[5, 9, 15, 25]]
ax.plot(kk.index, kk.pair_pearson_median_median, "-o", ms=3.2,
        color="#2166AC", label="r-map Pearson")
ax.fill_between(kk.index, kk.pair_pearson_median_q25,
                kk.pair_pearson_median_q75, color="#2166AC", alpha=0.14,
                linewidth=0)
ax.plot(kk.index, kk.label_agreement_median, "-o", ms=3.2,
        color="#D6604D", label="five-class agreement")
ax.plot(kk.index, kk.majority_agreement_median, "-o", ms=3.2,
        color="#1B7837", label="majority agreement")
ax.axvline(9, color="0.5", lw=0.7, ls="--")
ax.set_xticks([5, 9, 15, 25])
ax.set_xlabel("neighbourhood size k")
ax.set_ylabel("agreement with k=9")
ax.set_ylim(0.5, 1.02)
ax.legend(frameon=False, fontsize=5.8, loc="lower left")
panel(ax, "C", "Neighbourhood size: stability")

# D: Xenium continuous concordance
ax = fig.add_subplot(gs[1, 0])
d = pg.drop_duplicates("k").sort_values("k")
ax.errorbar(d.k, d.spearman_median,
            yerr=[d.spearman_median - d.spearman_q25,
                  d.spearman_q75 - d.spearman_median],
            fmt="-o", ms=3.5, lw=1.2, capsize=2, color="#2166AC")
for _, row in d.iterrows():
    ax.text(row.k, row.spearman_median + 0.012, f"{row.spearman_median:.3f}",
            ha="center", fontsize=5.4)
ax.axhline(0, color="k", lw=0.5)
ax.set_xticks([5, 9, 15, 25])
ax.set_xlabel("neighbourhood size k")
ax.set_ylabel("Spearman(pred r, measured r)")
panel(ax, "D", "Xenium: continuous concordance")

# E: five-class kappa heatmap
ax = fig.add_subplot(gs[1, 1])
piv = pg.pivot(index="k", columns="threshold", values="class_kappa_median")
piv = piv.loc[[5, 9, 15, 25]]
im = ax.imshow(piv.values, cmap="Blues", aspect="auto", vmin=0, vmax=0.03)
for i in range(piv.shape[0]):
    for j in range(piv.shape[1]):
        ax.text(j, i, f"{piv.values[i, j]:.3f}", ha="center", va="center",
                fontsize=5.4)
ax.set_xticks(range(piv.shape[1]))
ax.set_xticklabels([f"{x:.2f}" for x in piv.columns], fontsize=5.6)
ax.set_yticks(range(piv.shape[0]))
ax.set_yticklabels([f"k={x}" for x in piv.index], fontsize=5.6)
ax.set_xlabel("correlation threshold t")
ax.set_ylabel("k")
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
cb.set_label("median Cohen's kappa", fontsize=5.6)
cb.ax.tick_params(labelsize=5)
panel(ax, "E", "Xenium: five-class kappa")

# F: AUROC heatmap
ax = fig.add_subplot(gs[1, 2])
piv = pg.pivot(index="k", columns="threshold", values="auroc_median")
piv = piv.loc[[5, 9, 15, 25]]
im = ax.imshow(piv.values, cmap="RdBu_r", aspect="auto", vmin=0.50, vmax=0.56)
for i in range(piv.shape[0]):
    for j in range(piv.shape[1]):
        ax.text(j, i, f"{piv.values[i, j]:.3f}", ha="center", va="center",
                fontsize=5.4)
ax.set_xticks(range(piv.shape[1]))
ax.set_xticklabels([f"{x:.2f}" for x in piv.columns], fontsize=5.6)
ax.set_yticks(range(piv.shape[0]))
ax.set_yticklabels([f"k={x}" for x in piv.index], fontsize=5.6)
ax.set_xlabel("correlation threshold t")
ax.set_ylabel("k")
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
cb.set_label("median AUROC", fontsize=5.6)
cb.ax.tick_params(labelsize=5)
panel(ax, "F", "Xenium: AUROC for measured r > t")

# G: p-value vs r at n=9
ax = fig.add_subplot(gs[2, 0])
pv = pd.read_csv(os.path.join(R, "spearman_pvalue_table_n9.csv"))
ax.plot(pv.spearman_r, pv.p_exact_permutation_two_sided, "-o", ms=3.2,
        color="#8073AC", label="exact permutation")
ax.plot(pv.spearman_r, pv.p_asymptotic_two_sided, "--", lw=0.9,
        color="#B2182B", label="asymptotic")
ax.axhline(0.05, color="0.5", lw=0.7, ls="--")
ax.axvline(0.1, color="#D6604D", lw=0.8, ls=":")
ax.text(0.11, 0.75, "r = 0.1", color="#D6604D", fontsize=5.8)
ax.set_xlabel("Spearman r")
ax.set_ylabel("two-sided p (n = 9)")
ax.set_xlim(0, 0.75)
ax.set_ylim(0, 1.02)
ax.legend(frameon=False, fontsize=5.4, loc="upper right")
panel(ax, "G", "Why r = 0.1 is not a significance cutoff")

# H: summary text
ax = fig.add_subplot(gs[2, 1:])
ax.axis("off")
txt = (
    "Completed full-cohort evidence (1,007 samples; 2,941,073 spots; 52 valid pairs)\n"
    "• Threshold: pair-level calls are stable (91% agreement at t=0.15, 83% at t=0.20),\n"
    "  but spot-level majority labels change in 11–17% / 34–41% of spots at t=0.15 / 0.20.\n"
    "• k: k=9 is the prespecified 3×3-spot scale (~87 µm); k=15 is the closest alternative\n"
    "  (r-map Pearson 0.761, five-class agreement 63%); k=25 attenuates |r| and inflates Null.\n"
    "• Xenium performance: continuous concordance is weak (median ρ=0.034 at k=9) and\n"
    "  five-class recovery is near chance at every k/t (κ=0.004–0.025; balanced accuracy\n"
    "  0.203–0.216 vs chance 0.20; accuracy below majority baseline throughout).\n"
    "• Conclusion: retain k=9 and |r|>0.1 as primary definitions; report the full k×r grid;\n"
    "  treat the five-class labels and downstream majority classes as descriptive.\n"
    "Wasserstein: schema-compatible pilot, but cell-sampling noise makes the per-spot\n"
    "neighbourhood indistinguishable from random; pooled/standardized and 2D point-cloud\n"
    "redesigns also failed, so no full `_wa` batch was run."
)
ax.text(0.0, 1.0, txt, ha="left", va="top", fontsize=6.4, linespacing=1.45)
ax.text(-0.02, 1.07, "H", transform=ax.transAxes, fontsize=10,
        fontweight="bold", va="top")

fig.text(0.075, 0.955,
         "R1.3  Sensitivity of local RNA–protein coupling to neighbourhood size and correlation threshold",
         fontsize=11, fontweight="bold", va="top")
fig.text(0.075, 0.925,
         "Full cohort: 1,007 samples / 2.94 M spots; matched-Xenium performance: 24 pairs / 16,002 spots.",
         fontsize=7.2, color="0.25", va="top")

fig.savefig(os.path.join(FIG, "R1.3_sensitivity_summary.png"),
            bbox_inches="tight")
fig.savefig(os.path.join(FIG, "R1.3_sensitivity_summary.pdf"),
            bbox_inches="tight")
print("saved R1.3 summary figure")
