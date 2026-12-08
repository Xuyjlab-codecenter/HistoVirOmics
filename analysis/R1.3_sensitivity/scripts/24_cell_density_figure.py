#!/usr/bin/env python3
"""Cell-density dependence of k/r sensitivity."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

ROOT = "/path/to/histoviriomics/analysis/R1.3_sensitivity"
OUT = os.path.join(ROOT, "figures")
os.makedirs(OUT, exist_ok=True)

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

d = pd.read_csv(os.path.join(ROOT, "cell_density/density_vs_sensitivity.csv"))
q = pd.read_csv(os.path.join(ROOT, "cell_density/density_quartile_summary.csv"),
                index_col=0)
cor = pd.read_csv(os.path.join(ROOT, "cell_density/density_correlations.csv"))
rho = cor.set_index("metric").spearman_rho

fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.2), dpi=300)

ax = axes[0]
ax.hist(d.cells_per_spot, bins=np.logspace(0, np.log10(140), 28),
        color="#4393C3", alpha=0.85, edgecolor="white", linewidth=0.4)
ax.set_xscale("log")
ax.axvline(d.cells_per_spot.median(), color="#B2182B", lw=1.0, ls="--")
ax.text(d.cells_per_spot.median() * 1.1, ax.get_ylim()[1] * 0.90,
        f"median {d.cells_per_spot.median():.0f}", color="#B2182B",
        fontsize=5.8)
ax.set_xlabel("cells per spot (log scale)")
ax.set_ylabel("samples")
ax.set_title("A  Cell density across 1,007 samples", fontsize=8.2,
             loc="left", fontweight="bold")

ax = axes[1]
x = np.arange(len(q))
ax.plot(x, q.pair_pearson_median_k15, "-o", ms=3.5, color="#2166AC",
        label="r-map Pearson (k=15 vs 9)")
ax.plot(x, q.label_agreement_k15, "-o", ms=3.5, color="#D6604D",
        label="five-class agreement (k=15 vs 9)")
ax.set_xticks(x)
ax.set_xticklabels(q.index, fontsize=5.6, rotation=20)
ax.set_ylim(0.5, 0.82)
ax.set_ylabel("agreement with k=9")
ax.legend(frameon=False, fontsize=5.4, loc="lower right")
ax.set_title("B  k stability by density quartile", fontsize=8.2,
             loc="left", fontweight="bold")
ax.text(0.02, 0.96,
        f"Spearman(cells/spot, metric):\n"
        f"r-map {rho['pair_pearson_median_k15']:.2f}; "
        f"labels {rho['label_agreement_k15']:.2f}",
        transform=ax.transAxes, va="top", fontsize=5.4)

ax = axes[2]
ax.plot(x, q["majority_change_3c_t0.15"] * 100, "-o", ms=3.5,
        color="#1B7837", label="t=0.15")
ax.plot(x, q["majority_change_3c_t0.2"] * 100, "-o", ms=3.5,
        color="#8073AC", label="t=0.20")
ax.set_xticks(x)
ax.set_xticklabels(q.index, fontsize=5.6, rotation=20)
ax.set_ylabel("spots with changed majority class (%)")
ax.set_ylim(0, 45)
ax.legend(frameon=False, fontsize=5.6, loc="upper right")
ax.set_title("C  Threshold sensitivity by density quartile", fontsize=8.2,
             loc="left", fontweight="bold")
ax.text(0.02, 0.96,
        f"Spearman(cells/spot, change):\n"
        f"t=0.15 {rho['majority_change_3c_t0.15']:.2f}; "
        f"t=0.20 {rho['majority_change_3c_t0.2']:.2f}",
        transform=ax.transAxes, va="top", fontsize=5.4)

fig.text(0.02, 0.98,
         "Cell-density dependence of coupling sensitivity",
         fontsize=9.5, fontweight="bold", va="top")
fig.text(0.02, 0.925,
         "Cells per spot = segmented cells / lixue spots; quartiles are across samples. "
         "Effects are weak.",
         fontsize=6.2, color="0.25", va="top")
fig.tight_layout(rect=(0, 0, 1, 0.88))
fig.savefig(os.path.join(OUT, "R1.3_cell_density.png"), bbox_inches="tight")
fig.savefig(os.path.join(OUT, "R1.3_cell_density.pdf"), bbox_inches="tight")
print("saved cell-density figure")
