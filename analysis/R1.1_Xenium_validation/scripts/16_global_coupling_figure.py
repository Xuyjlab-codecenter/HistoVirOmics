#!/usr/bin/env python3
"""R1.2 global/region-level coupling validation figure.

The reviewer's equation is cor(R_hat, P_hat) vs cor(R_meas, P_meas).
This script compares the two at three levels:
  - global, across 24 protein-gene pairs;
  - region-level, across 16 spatial bins per pair;
  - per-pair across-bin concordance;
and contrasts these with the local 9-spot coupling concordance.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.stats import pearsonr, spearmanr

ROOT = "/path/to/histoviriomics/analysis/R1.1_Xenium_validation"
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")

g = pd.read_csv(os.path.join(RES, "coupling_global_correlations.csv"))
gr = pd.read_csv(os.path.join(RES, "coupling_global_region_correlations.csv"))
gp = pd.read_csv(os.path.join(RES, "coupling_global_region_per_pair.csv"))
loc = pd.read_csv(os.path.join(RES, "coupling_per_pair.csv"))

plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6})
fig = plt.figure(figsize=(8.0, 6.6), dpi=300)
gs = GridSpec(2, 2, figure=fig, hspace=0.42, wspace=0.35)

# A: global pair-level
ax = fig.add_subplot(gs[0, 0])
ax.scatter(g.cor_meas, g.cor_pred, s=22, c="#2166AC")
lim = [-0.05, 0.9]
ax.plot(lim, lim, "k--", lw=0.6)
for _, r in g.iterrows():
    if (r.protein, r.gene) in [("CD20", "MS4A1"), ("CD31", "PECAM1"),
                               ("Vimentin", "VIM"), ("PanCK", "KRT8")]:
        ax.annotate(r.protein, (r.cor_meas, r.cor_pred), fontsize=5.5,
                    xytext=(2, 2), textcoords="offset points")
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("measured cor(R, P)")
ax.set_ylabel("predicted cor($\\hat R$, $\\hat P$)")
ax.set_title("Global: 24 pairs", fontsize=8, loc="left")
r1 = pearsonr(g.cor_meas, g.cor_pred)[0]
r2 = spearmanr(g.cor_meas, g.cor_pred)[0]
ax.text(0.03, 0.95, f"Pearson {r1:.2f}\nSpearman {r2:.2f}",
        transform=ax.transAxes, va="top", fontsize=6.5)

# B: paired bars
ax = fig.add_subplot(gs[0, 1])
d = g.sort_values("cor_meas")
y = np.arange(len(d))
ax.barh(y - 0.18, d.cor_meas, height=0.36, color="#D6604D", label="measured")
ax.barh(y + 0.18, d.cor_pred, height=0.36, color="#4393C3", label="predicted")
ax.set_yticks(y)
ax.set_yticklabels([f"{p}:{g}" for p, g in zip(d.protein, d.gene)],
                   fontsize=4.5)
ax.set_xlabel("Spearman correlation")
ax.set_title("Global pair-level values", fontsize=8, loc="left")
ax.legend(frameon=False, fontsize=6, loc="lower right")

# C: region-level
ax = fig.add_subplot(gs[1, 0])
ax.scatter(gr.cor_meas, gr.cor_pred, s=3, alpha=0.35, c="#2166AC")
lim = [-0.2, 1.0]
ax.plot(lim, lim, "k--", lw=0.6)
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("measured cor(R, P) in bin")
ax.set_ylabel("predicted cor($\\hat R$, $\\hat P$) in bin")
ax.set_title("Region-level: 24 pairs x 16 bins", fontsize=8, loc="left")
r3 = spearmanr(gr.cor_meas, gr.cor_pred)[0]
ax.text(0.03, 0.95, f"Spearman {r3:.2f}", transform=ax.transAxes,
        va="top", fontsize=6.5)

# D: local vs regional concordance
ax = fig.add_subplot(gs[1, 1])
data = [gp.corr_across_bins.values, loc.r_pred_vs_meas_spearman.values]
bp = ax.boxplot(data, tick_labels=["regional\n(across bins)", "local\n(9-spot)"],
                patch_artist=True, showfliers=False, widths=0.55)
for p, c in zip(bp["boxes"], ["#4393C3", "#B2182B"]):
    p.set_facecolor(c); p.set_alpha(0.75)
for i, v in enumerate(data):
    ax.scatter(np.random.default_rng(i).normal(i + 1, 0.06, len(v)), v,
               s=8, c="k", alpha=0.35, linewidths=0)
ax.axhline(0, color="k", lw=0.4)
ax.set_ylabel("concordance (Spearman)")
ax.set_title("Predicted vs measured coupling", fontsize=8, loc="left")
ax.text(0.03, 0.05,
        f"regional median {np.median(data[0]):.2f}\nlocal median {np.median(data[1]):.3f}",
        transform=ax.transAxes, fontsize=6)

fig.savefig(os.path.join(FIG, "R1.1_coupling_global_validation.png"),
            bbox_inches="tight")
fig.savefig(os.path.join(FIG, "R1.1_coupling_global_validation.pdf"),
            bbox_inches="tight")
print("saved global coupling figure")
print(f"global Pearson {r1:.3f}, Spearman {r2:.3f}; region Spearman {r3:.3f}")
