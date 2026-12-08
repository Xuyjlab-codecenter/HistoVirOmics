#!/usr/bin/env python3
"""Why predicted coupling is weak: diagnostic figure.

A. Measured local coupling is real: cognate protein-gene pairs vs random
   gene pairs (fraction of spots with r > 0.1; median r).
B. Prediction error attenuation: product of individual RNA and protein
   accuracies vs observed coupling concordance.
C. Local-statistic reliability: k=9 vs k=17 and k=9 vs k=25.
D. Measured category composition and predicted-vs-measured kappa.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

ROOT = "/path/to/histoviriomics/analysis/R1.1_Xenium_validation"
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")

rc = pd.read_csv(os.path.join(RES, "coupling_random_control.csv"))
diag = pd.read_csv(os.path.join(RES, "coupling_diagnostics.csv"))
coup = pd.read_csv(os.path.join(RES, "coupling_per_pair.csv"))
merged = diag.merge(coup, on=["protein", "gene"], how="inner")

plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6})
fig = plt.figure(figsize=(8.0, 7.0), dpi=300)
gs = GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.38)

# A
ax = fig.add_subplot(gs[0, 0])
data = [rc[rc.type == "cognate"].frac_positive.values,
        rc[rc.type == "random"].frac_positive.values]
bp = ax.boxplot(data, tick_labels=["cognate", "random"], patch_artist=True,
                showfliers=False, widths=0.55)
for p, c in zip(bp["boxes"], ["#D6604D", "#BDBDBD"]):
    p.set_facecolor(c); p.set_alpha(0.8)
for i, v in enumerate(data):
    ax.scatter(np.random.default_rng(i).normal(i + 1, 0.06, len(v)), v,
               s=4, c="k", alpha=0.3, linewidths=0)
ax.set_ylabel("fraction of spots with local r > 0.1")
ax.set_title("Measured coupling is real, not a random baseline", fontsize=8, loc="left")
ax.text(0.03, 0.95, f"cognate median {np.median(data[0]):.2f}\nrandom median {np.median(data[1]):.2f}",
        transform=ax.transAxes, va="top", fontsize=6.5)

# B
ax = fig.add_subplot(gs[0, 1])
ax.scatter(merged.accuracy_product, merged.r_pred_vs_meas_spearman,
           s=25, c="#2166AC")
for _, r in merged.iterrows():
    if r.protein in ["CD20", "CD45", "Vimentin", "CD31"]:
        ax.annotate(r.protein, (r.accuracy_product, r.r_pred_vs_meas_spearman),
                    fontsize=5.5, xytext=(2, 2), textcoords="offset points")
ax.axhline(0, color="k", lw=0.4)
ax.set_xlabel("product of individual RNA and protein accuracy")
ax.set_ylabel("coupling concordance (Spearman)")
ax.set_title("Attenuation by prediction error", fontsize=8, loc="left")
rho = merged[["accuracy_product", "r_pred_vs_meas_spearman"]].corr(method="spearman").iloc[0, 1]
ax.text(0.03, 0.95, f"Spearman = {rho:.2f}", transform=ax.transAxes,
        va="top", fontsize=7)

# C
ax = fig.add_subplot(gs[1, 0])
ax.hist(diag.reliability_k9_k17, bins=15, alpha=0.7, color="#4393C3",
        label="k=9 vs k=17")
ax.hist(diag.reliability_k9_k25, bins=15, alpha=0.5, color="#F4A582",
        label="k=9 vs k=25")
ax.set_xlabel("Spearman between local-r maps")
ax.set_ylabel("pairs")
ax.set_title("Local coupling statistic reliability", fontsize=8, loc="left")
ax.legend(frameon=False, fontsize=6)

# D
ax = fig.add_subplot(gs[1, 1])
ax.hist(coup.class_kappa, bins=15, color="#8073AC")
ax.axvline(coup.class_kappa.median(), color="k", ls="--")
ax.set_xlabel("Cohen's kappa (predicted vs measured 5-class)")
ax.set_ylabel("pairs")
ax.set_title(f"Category agreement: median {coup.class_kappa.median():.3f}",
             fontsize=8, loc="left")

fig.savefig(os.path.join(FIG, "R1.1_coupling_diagnostics.png"), bbox_inches="tight")
fig.savefig(os.path.join(FIG, "R1.1_coupling_diagnostics.pdf"), bbox_inches="tight")
print("saved")
