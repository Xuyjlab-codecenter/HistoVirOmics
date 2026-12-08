#!/usr/bin/env python3
"""Compare local Spearman and local gene-protein Wasserstein coupling recovery."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = "/path/to/histoviriomics/analysis/R1.3_sensitivity"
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

pg = pd.read_csv(os.path.join(ROOT, "xenium_perf/results/performance_grid.csv"))
w1 = pd.read_csv(os.path.join(ROOT, "wasserstein_coupling/wasserstein_coupling_xenium_summary.csv"))
w1p = pd.read_csv(os.path.join(ROOT, "wasserstein_coupling/wasserstein_coupling_xenium_per_pair.csv"))
sp = pg.drop_duplicates("k").set_index("k").sort_index()

fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4), dpi=300)

ax = axes[0]
ax.plot(sp.index, sp.spearman_median, "-o", ms=3.5, color="#2166AC",
        label="local Spearman r")
ax.plot(w1.k, w1.median_concordance, "-o", ms=3.5, color="#B2182B",
        label="local gene–protein W1")
for k, v in sp.spearman_median.items():
    ax.text(k, v + 0.006, f"{v:.3f}", ha="center", fontsize=5.6,
            color="#2166AC")
for _, r in w1.iterrows():
    ax.text(r.k, r.median_concordance + 0.006, f"{r.median_concordance:.3f}",
            ha="center", fontsize=5.6, color="#B2182B")
ax.set_xticks([5, 9, 15, 25])
ax.set_xlabel("neighbourhood size k")
ax.set_ylabel("median concordance with measured coupling")
ax.set_ylim(0, 0.13)
ax.legend(frameon=False, fontsize=6, loc="upper left")
ax.set_title("A  Distributional metric vs Spearman",
             fontsize=8.2, loc="left", fontweight="bold")

ax = axes[1]
a = w1p[w1p.k == 9].set_index(["protein", "gene"]).w1_concordance
# per-pair Spearman at k=9, t=0.10
pp = pd.read_csv(os.path.join(ROOT, "xenium_perf/results/per_pair_k_t_metrics.csv"))
pp9 = pp[(pp.k == 9) & (pp.threshold == 0.10)].set_index(["protein", "gene"])
common = a.index.intersection(pp9.index)
x = pp9.loc[common, "spearman_r"].values
y = a.loc[common].values
ax.scatter(x, y, s=20, c="#8073AC", alpha=0.85, linewidths=0)
lim = [-0.02, 0.55]
ax.plot(lim, lim, "k--", lw=0.6)
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("Spearman concordance (k=9)")
ax.set_ylabel("Wasserstein concordance (k=9)")
ax.set_title("B  Per pair, k=9", fontsize=8.2, loc="left", fontweight="bold")
for p, g in [("CD20", "MS4A1"), ("CD45RO", "PTPRC"), ("CD45", "PTPRC")]:
    if (p, g) in common:
        ax.annotate(f"{p}-{g}", (pp9.loc[(p, g), "spearman_r"],
                                 a.loc[(p, g)]), fontsize=5,
                    xytext=(2, 2), textcoords="offset points")

fig.text(0.02, 0.98,
         "Distribution-level Wasserstein coupling metric on matched Xenium",
         fontsize=9.5, fontweight="bold", va="top")
fig.text(0.02, 0.925,
         "1D W1 between local gene and protein values (z-scored) over the k-neighbourhood; "
         "24 pairs / 16,002 spots.",
         fontsize=6.4, color="0.25", va="top")
fig.tight_layout(rect=(0, 0, 1, 0.88))
fig.savefig(os.path.join(FIG, "R1.3_wasserstein_coupling.png"),
            bbox_inches="tight")
fig.savefig(os.path.join(FIG, "R1.3_wasserstein_coupling.pdf"),
            bbox_inches="tight")
print("saved R1.3 Wasserstein coupling figure")
