#!/usr/bin/env python3
"""R1.1/R1.2 region-stratified performance and coupling-null panels.

Outputs:
  results/region_stratification.csv
  figures/R1.1_region_stratification.png
  figures/R1.1_coupling_null.png
"""
import glob
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.stats import spearmanr

ROOT = "/path/to/histoviriomics/analysis/R1.1_Xenium_validation"
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")

# bins and arrays
z = np.load(os.path.join(RES, "rna_plot_arrays.npz"), allow_pickle=True)
bins = z["bins"]
rna_yt, rna_yp = z["y_true"], z["y_pred"]
rna_genes = z["genes"].astype(str)
p = np.load(os.path.join(RES, "protein_plot_arrays.npz"), allow_pickle=True)
prot_yt, prot_yp = p["yt"], p["yp"]
prot_names = p["names"].astype(str)

# RNA per-bin medians (already computed)
rna_bins = pd.read_csv(os.path.join(RES, "rna_spatial_bins.csv"))
rna_grid = np.full((4, 4), np.nan)
for _, r in rna_bins.iterrows():
    b = int(r["bin"]); rna_grid[b // 4, b % 4] = r["spearman_median"]

# Protein per-bin median Spearman
prot_grid = np.full((4, 4), np.nan)
for b in range(16):
    sel = bins == b
    if sel.sum() < 100:
        continue
    rs = []
    for j in range(prot_yt.shape[1]):
        a, c = prot_yt[sel, j], prot_yp[sel, j]
        if a.std() < 1e-9 or c.std() < 1e-9:
            continue
        rs.append(spearmanr(a, c)[0])
    if rs:
        prot_grid[b // 4, b % 4] = np.nanmedian(rs)

# Coupling per-bin median concordance
coup_grid = np.full((4, 4), np.nan)
for b in range(16):
    sel = bins == b
    if sel.sum() < 100:
        continue
    rs = []
    for f in sorted(glob.glob(os.path.join(RES, "coupling_*_*.npz"))):
        base = os.path.basename(f)[len("coupling_"):-len(".npz")]
        if "_" not in base:
            continue
        zz = np.load(f, allow_pickle=True)
        rp, rm = zz["r_pred"], zz["r_meas"]
        ok = sel & np.isfinite(rp) & np.isfinite(rm)
        if ok.sum() < 30 or rp[ok].std() < 1e-9 or rm[ok].std() < 1e-9:
            continue
        rs.append(spearmanr(rp[ok], rm[ok])[0])
    if rs:
        coup_grid[b // 4, b % 4] = np.nanmedian(rs)

rows = []
for b in range(16):
    rows.append(dict(bin=b, rna_spearman_median=rna_grid[b // 4, b % 4],
                     protein_spearman_median=prot_grid[b // 4, b % 4],
                     coupling_concordance_median=coup_grid[b // 4, b % 4]))
pd.DataFrame(rows).to_csv(os.path.join(RES, "region_stratification.csv"),
                          index=False)

# region figure
plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6})
fig = plt.figure(figsize=(7.6, 2.8), dpi=300)
gs = GridSpec(1, 3, figure=fig, wspace=0.35)
for k, (grid, title, vmin, vmax) in enumerate([
        (rna_grid, "RNA (median gene $\\rho$)", -0.1, 0.6),
        (prot_grid, "Protein (median channel $\\rho$)", -0.1, 0.6),
        (coup_grid, "Coupling (median pair concordance)", -0.1, 0.6)]):
    ax = fig.add_subplot(gs[0, k])
    im = ax.imshow(grid, cmap="RdBu_r", vmin=vmin, vmax=vmax)
    ax.set_xticks(range(4)); ax.set_yticks(range(4))
    ax.set_title(title, fontsize=8, loc="left")
    ax.set_xlabel("x bin"); ax.set_ylabel("y bin")
    if k == 2:
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.ax.tick_params(labelsize=6)
fig.savefig(os.path.join(FIG, "R1.1_region_stratification.png"),
            bbox_inches="tight")
fig.savefig(os.path.join(FIG, "R1.1_region_stratification.pdf"),
            bbox_inches="tight")
plt.close(fig)

# coupling null figure
nul = pd.read_csv(os.path.join(RES, "coupling_null.csv"))
fig, ax = plt.subplots(figsize=(6.2, 3.0), dpi=300)
x = np.arange(len(nul))
ax.bar(x, nul.observed, color="#2166AC", alpha=0.75, label="observed")
ax.plot(x, nul.null_q95, "r_", markersize=8, label="shared-image null 95th")
ax.axhline(0, color="k", lw=0.5)
ax.set_xticks(x)
ax.set_xticklabels([f"{p}:{g}" for p, g in zip(nul.protein, nul.gene)],
                   rotation=75, fontsize=5.5)
ax.set_ylabel("coupling concordance (Spearman)")
ax.set_title("Predicted vs measured coupling: observed and shared-image null",
             fontsize=8, loc="left")
ax.legend(frameon=False, fontsize=6)
fig.savefig(os.path.join(FIG, "R1.1_coupling_null.png"), bbox_inches="tight")
fig.savefig(os.path.join(FIG, "R1.1_coupling_null.pdf"), bbox_inches="tight")
print("saved region and null figures")
print(pd.read_csv(os.path.join(RES, "region_stratification.csv")).round(3).to_string(index=False))
