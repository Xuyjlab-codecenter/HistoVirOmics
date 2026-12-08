#!/usr/bin/env python3
"""R1.3 full composite: threshold, k, performance, density, Wasserstein, lixue-W."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

ROOT = "/path/to/histoviriomics/analysis/R1.3_sensitivity"
TV = "/path/to/histoviriomics/analysis/R1.3_threshold_variants"
R = os.path.join(ROOT, "r_threshold", "results")
K = os.path.join(ROOT, "k_sweep", "results")
P = os.path.join(ROOT, "xenium_perf", "results")
DEN = os.path.join(ROOT, "cell_density")
WA = os.path.join(TV, "statistics_wa", "results")
NW = os.path.join(TV, "statistics", "results")
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.size": 7.0, "axes.linewidth": 0.55,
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
rho = pd.read_csv(os.path.join(R, "spearman_pvalue_table_n9.csv"))
qs = pd.read_csv(os.path.join(DEN, "density_quartile_summary.csv"), index_col=0)
acc = pd.read_csv(os.path.join(
    ROOT, "wasserstein/v2_morphology/work/acceptance_summary.csv"))
wa = pd.read_csv(os.path.join(WA, "summary_by_threshold.csv"))
nw = pd.read_csv(os.path.join(NW, "summary_by_threshold.csv"))
lix = pd.read_csv(os.path.join(
    ROOT, "wasserstein/v2_morphology/work/lixue_inmemory_summary.csv"))

fig = plt.figure(figsize=(15.8, 10.6), dpi=300)
gs = GridSpec(3, 4, figure=fig, hspace=0.55, wspace=0.42,
              top=0.91, bottom=0.06, left=0.055, right=0.985)


def panel(ax, letter, title):
    ax.text(-0.19, 1.07, letter, transform=ax.transAxes, fontsize=10,
            fontweight="bold", va="top")
    ax.set_title(title, fontsize=7.8, loc="left", fontweight="bold", pad=3)


def med_iqr(ax, metric, color, label):
    d = rs[rs.metric == metric].sort_values("threshold")
    ax.plot(d.threshold, d["median"], "-o", ms=3.0, lw=1.1, color=color,
            label=label)
    ax.fill_between(d.threshold, d.q25, d.q75, color=color, alpha=0.15,
                    linewidth=0)
    return d


# A: threshold class fractions
ax = fig.add_subplot(gs[0, 0])
med_iqr(ax, "frac_pos_3c", "#D6604D", "Positive")
med_iqr(ax, "frac_neg_3c", "#4393C3", "Negative")
med_iqr(ax, "frac_null_3c", "#7F7F7F", "Null")
ax.set_xlabel("threshold t"); ax.set_ylabel("fraction of calls")
ax.set_ylim(0, 0.6); ax.legend(frameon=False, fontsize=5.4, loc="center right")
panel(ax, "A", "Threshold: class fractions")

# B: threshold majority change
ax = fig.add_subplot(gs[0, 1])
d3 = rs[rs.metric == "majority_change_3c"].sort_values("threshold")
d5 = rs[rs.metric == "majority_change_5c"].dropna(subset=["median"]).sort_values("threshold")
ax.plot(d3.threshold, d3["median"] * 100, "-o", ms=3.0, color="#2166AC",
        label="3-class")
ax.fill_between(d3.threshold, d3.q25 * 100, d3.q75 * 100,
                color="#2166AC", alpha=0.14, linewidth=0)
ax.plot(d5.threshold, d5["median"] * 100, "-o", ms=3.0, color="#B2182B",
        label="5-class")
ax.fill_between(d5.threshold, d5.q25 * 100, d5.q75 * 100,
                color="#B2182B", alpha=0.12, linewidth=0)
ax.axvline(0.1, color="0.5", lw=0.7, ls="--")
ax.set_xlabel("threshold t"); ax.set_ylabel("spots with changed majority (%)")
ax.set_ylim(0, 100); ax.legend(frameon=False, fontsize=5.4, loc="upper left")
panel(ax, "B", "Threshold: majority changes")

# C: k stability
ax = fig.add_subplot(gs[0, 2])
kk = ks.loc[[5, 9, 15, 25]]
ax.plot(kk.index, kk.pair_pearson_median_median, "-o", ms=3.0,
        color="#2166AC", label="r-map Pearson")
ax.fill_between(kk.index, kk.pair_pearson_median_q25,
                kk.pair_pearson_median_q75, color="#2166AC", alpha=0.14,
                linewidth=0)
ax.plot(kk.index, kk.label_agreement_median, "-o", ms=3.0,
        color="#D6604D", label="five-class")
ax.plot(kk.index, kk.majority_agreement_median, "-o", ms=3.0,
        color="#1B7837", label="majority")
ax.axvline(9, color="0.5", lw=0.7, ls="--")
ax.set_xticks([5, 9, 15, 25]); ax.set_ylim(0.5, 1.02)
ax.set_xlabel("k"); ax.set_ylabel("agreement with k=9")
ax.legend(frameon=False, fontsize=5.0, loc="lower left")
panel(ax, "C", "Neighbourhood size")

# D: Xenium continuous
ax = fig.add_subplot(gs[0, 3])
d = pg.drop_duplicates("k").sort_values("k")
ax.errorbar(d.k, d.spearman_median,
            yerr=[d.spearman_median - d.spearman_q25,
                  d.spearman_q75 - d.spearman_median],
            fmt="-o", ms=3.2, lw=1.1, capsize=2, color="#2166AC")
for _, row in d.iterrows():
    ax.text(row.k, row.spearman_median + 0.012, f"{row.spearman_median:.3f}",
            ha="center", fontsize=5.0)
ax.axhline(0, color="k", lw=0.5)
ax.set_xticks([5, 9, 15, 25]); ax.set_xlabel("k")
ax.set_ylabel("Spearman(pred, measured)")
panel(ax, "D", "Xenium: continuous")

# E: kappa heatmap
ax = fig.add_subplot(gs[1, 0])
piv = pg.pivot(index="k", columns="threshold", values="class_kappa_median").loc[[5, 9, 15, 25]]
im = ax.imshow(piv.values, cmap="Blues", aspect="auto", vmin=0, vmax=0.03)
for i in range(piv.shape[0]):
    for j in range(piv.shape[1]):
        ax.text(j, i, f"{piv.values[i, j]:.3f}", ha="center", va="center",
                fontsize=5.0)
ax.set_xticks(range(piv.shape[1]))
ax.set_xticklabels([f"{x:.2f}" for x in piv.columns], fontsize=5.2)
ax.set_yticks(range(piv.shape[0]))
ax.set_yticklabels([f"k={x}" for x in piv.index], fontsize=5.2)
ax.set_xlabel("t"); ax.set_ylabel("k")
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
cb.set_label("kappa", fontsize=5.2); cb.ax.tick_params(labelsize=4.6)
panel(ax, "E", "Xenium: five-class kappa")

# F: AUROC heatmap
ax = fig.add_subplot(gs[1, 1])
piv = pg.pivot(index="k", columns="threshold", values="auroc_median").loc[[5, 9, 15, 25]]
im = ax.imshow(piv.values, cmap="RdBu_r", aspect="auto", vmin=0.50, vmax=0.56)
for i in range(piv.shape[0]):
    for j in range(piv.shape[1]):
        ax.text(j, i, f"{piv.values[i, j]:.3f}", ha="center", va="center",
                fontsize=5.0)
ax.set_xticks(range(piv.shape[1]))
ax.set_xticklabels([f"{x:.2f}" for x in piv.columns], fontsize=5.2)
ax.set_yticks(range(piv.shape[0]))
ax.set_yticklabels([f"k={x}" for x in piv.index], fontsize=5.2)
ax.set_xlabel("t"); ax.set_ylabel("k")
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
cb.set_label("AUROC", fontsize=5.2); cb.ax.tick_params(labelsize=4.6)
panel(ax, "F", "Xenium: AUROC")

# G: p-value vs r
ax = fig.add_subplot(gs[1, 2])
ax.plot(rho.spearman_r, rho.p_exact_permutation_two_sided, "-o", ms=3.0,
        color="#8073AC", label="exact")
ax.plot(rho.spearman_r, rho.p_asymptotic_two_sided, "--", lw=0.9,
        color="#B2182B", label="asymptotic")
ax.axhline(0.05, color="0.5", lw=0.7, ls="--")
ax.axvline(0.1, color="#D6604D", lw=0.8, ls=":")
ax.set_xlim(0, 0.75); ax.set_ylim(0, 1.02)
ax.set_xlabel("Spearman r"); ax.set_ylabel("two-sided p (n=9)")
ax.legend(frameon=False, fontsize=5.0, loc="upper right")
panel(ax, "G", "r=0.1 is not significance")

# H: cell density quartiles
ax = fig.add_subplot(gs[1, 3])
x = np.arange(len(qs))
l1, = ax.plot(x, qs.pair_pearson_median_k15, "-o", ms=3.0, color="#2166AC",
              label="r-map Pearson (k15)")
ax.set_ylim(0.5, 0.85); ax.set_ylabel("agreement with k=9")
ax2 = ax.twinx()
l2, = ax2.plot(x, qs["majority_change_3c_t0.15"] * 100, "-o", ms=3.0,
               color="#1B7837", label="majority change t=0.15")
ax2.set_ylim(0, 20); ax2.set_ylabel("spots with changed majority (%)")
ax.set_xticks(x); ax.set_xticklabels(qs.index, fontsize=5.0, rotation=20)
ax.legend(handles=[l1, l2], frameon=False, fontsize=4.8, loc="lower right")
panel(ax, "H", "Cell-density quartiles")

# I: Wasserstein acceptance noise
ax = fig.add_subplot(gs[2, 0])
a = acc[(acc.scaler == "robust") & (acc.pool_k.isin([9, 25]))].copy()
a["tag"] = a["sample"].str.slice(0, 8) + "\n" + a["window"]
ax.bar(np.arange(len(a)), a.noise_corrected_candidate, color="#D6604D",
       alpha=0.85)
ax.axhline(0.20, color="k", lw=0.8, ls="--")
ax.set_xticks(np.arange(len(a)))
ax.set_xticklabels(a.tag, fontsize=4.8)
ax.set_ylabel("split-half noise / between-spot W")
ax.set_ylim(0, 1.05)
panel(ax, "I", "Wasserstein: noise gate failed")

# J: WA vs non-WA class fractions
ax = fig.add_subplot(gs[2, 1])
for df, name, ls in [(nw, "Euclidean", "-"), (wa, "Wasserstein", "--")]:
    d = df[df.metric == "frac_pos_3c"].sort_values("threshold")
    ax.plot(d.threshold, d["median"], ls, marker="o", ms=2.8,
            color="#2166AC" if name == "Euclidean" else "#B2182B",
            label=f"{name} Positive")
    d = df[df.metric == "frac_null_3c"].sort_values("threshold")
    ax.plot(d.threshold, d["median"], ls, marker="s", ms=2.8,
            color="#4393C3" if name == "Euclidean" else "#D6604D",
            label=f"{name} Null")
ax.set_xlabel("threshold t"); ax.set_ylabel("median fraction")
ax.set_ylim(0, 1.0); ax.legend(frameon=False, fontsize=4.6, ncol=2,
                               loc="center right")
panel(ax, "J", "Wasserstein vs Euclidean")

# K: lixue W vs production, full cohort
ax = fig.add_subplot(gs[2, 2])
lw = pd.read_csv(os.path.join(TV, "lixue_wa", "reports", "lixue_wa_vs_lixue.csv"))
bp = ax.boxplot([lw.pearson_avg.dropna(), lw.pearson_gauss.dropna()],
                tick_labels=["Average", "Gauss"], patch_artist=True,
                widths=0.55, showfliers=False)
for patch, c in zip(bp["boxes"], ["#2166AC", "#D6604D"]):
    patch.set_facecolor(c); patch.set_alpha(0.80)
for i, vals in enumerate([lw.pearson_avg.dropna(), lw.pearson_gauss.dropna()]):
    ax.scatter(np.random.default_rng(i).normal(i + 1, 0.06, len(vals)), vals,
               s=2.2, c="k", alpha=0.18, linewidths=0)
    ax.text(i + 1, 1.01, f"{np.median(vals):.2f}", ha="center", fontsize=5.4)
ax.set_ylim(0.3, 1.03); ax.set_ylabel("Pearson vs lixue")
panel(ax, "K", "lixue-W vs production pressure")

# L: summary text
ax = fig.add_subplot(gs[2, 3])
ax.axis("off")
txt = (
    "R1.3 — what is complete\n"
    "• 1,007 samples / 2.94 M spots; 52 valid pairs\n"
    "• t=0.05–0.30; k=5/9/15/25; matched Xenium\n"
    "  24 pairs / 16,002 spots\n"
    "• Pair-level calls are stable; spot-level\n"
    "  majority labels are threshold-sensitive\n"
    "• k=9 is the prespecified 3×3-spot scale;\n"
    "  k=15 closest, k=25 attenuates |r|\n"
    "• Xenium five-class recovery is near chance\n"
    "  at every k×t; coupling is descriptive\n"
    "• Wasserstein: schema-compatible, but v2\n"
    "  morphology-W failed the noise/random gate;\n"
    "  exploratory only, Euclidean remains primary\n"
    "• lixue-W preserves pressure patterns\n"
    "  (full-cohort Pearson 0.92 Average / 0.73 Gauss)\n"
)
ax.text(0.0, 1.0, txt, ha="left", va="top", fontsize=6.0, linespacing=1.35)
ax.text(-0.04, 1.06, "L", transform=ax.transAxes, fontsize=10,
        fontweight="bold", va="top")

fig.text(0.055, 0.965,
         "R1.3  Full sensitivity composite: threshold, neighbourhood, performance, density and Wasserstein",
         fontsize=10.5, fontweight="bold", va="top")
fig.text(0.055, 0.935,
         "Full cohort 1,007 samples; matched Xenium 24 pairs / 16,002 spots. "
         "Wasserstein/lixue-W are exploratory.",
         fontsize=6.8, color="0.25", va="top")

fig.savefig(os.path.join(FIG, "R1.3_full_sensitivity_composite.png"),
            bbox_inches="tight")
fig.savefig(os.path.join(FIG, "R1.3_full_sensitivity_composite.pdf"),
            bbox_inches="tight")
print("saved R1.3 full composite")
