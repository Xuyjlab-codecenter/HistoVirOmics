#!/usr/bin/env python3
"""Square, rotated density figure: three stacked horizontal density panels."""
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FuncFormatter, FixedLocator
from scipy.stats import gaussian_kde

CSV = "/path/to/histoviriomics/analysis/resource_scale_density/data/per_slide_counts.csv"
OUT_PDF = "/path/to/histoviriomics/analysis/resource_scale_density/figures/HistoVirOmics_spots_cells_pixels_density_rotated.pdf"
OUT_PNG = "/path/to/histoviriomics/analysis/resource_scale_density/figures/HistoVirOmics_spots_cells_pixels_density_rotated.png"

INK = "#1F2329"
COLORS = {"spots": "#0072B2", "cells": "#D55E00", "pixels": "#009E73"}
LABELS = {"spots": "Spots per slide (log10)",
          "cells": "Cells per slide (log10)",
          "pixels": "Pixels per slide (log10)"}

plt.rcParams.update({
    "font.family": "Liberation Sans",
    "font.size": 6.8,
    "axes.linewidth": 0.5,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

rows = list(csv.DictReader(open(CSV)))
data = {k: np.array([float(r[k]) for r in rows if r[k] not in ("", "NA")]) for k in ("spots", "cells", "pixels")}

fig = plt.figure(figsize=(180/25.4, 90/25.4))
# three stacked panels, each wide and short; overall square
left, right = 0.10, 0.98
bottom, top = 0.10, 0.94
gap = 0.055
h = (top - bottom - gap * 2) / 3
axes = []
for i, key in enumerate(("spots", "cells", "pixels")):
    y0 = top - (i + 1) * h - i * gap
    axes.append(fig.add_axes([left, y0, right - left, h]))

for ax, key, letter in zip(axes, ("spots", "cells", "pixels"), "abc"):
    vals = np.log10(data[key])
    colour = COLORS[key]
    ax.hist(vals, bins="fd", density=True, orientation="horizontal",
            color=colour, alpha=0.28, edgecolor="white", linewidth=0.25, zorder=1)
    kde = gaussian_kde(vals)
    grid = np.linspace(vals.min(), vals.max(), 512)
    ax.plot(kde(grid), grid, color=colour, lw=1.15, zorder=3, solid_capstyle="round")
    ax.set_ylim(vals.min() - 0.08 * (vals.max() - vals.min()),
                vals.max() + 0.10 * (vals.max() - vals.min()))
    ax.set_xlim(0, ax.get_xlim()[1] * 1.02)
    ax.set_ylabel(LABELS[key], labelpad=2.0)
    ax.set_xlabel("Density" if key == "pixels" else "", labelpad=1.5)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=3, prune=None))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
    lo = int(np.ceil(vals.min())); hi = int(np.floor(vals.max()))
    exps = list(range(lo, hi + 1))
    if len(exps) > 4:
        step = int(np.ceil(len(exps) / 4))
        exps = exps[::step] + [hi]
        exps = sorted(set(exps))
    ax.yaxis.set_major_locator(FixedLocator(exps))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: rf"$10^{{{int(round(v))}}}$"))
    ax.grid(True, axis="x", color="#ECECEC", lw=0.3, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", which="major", labelsize=5.8, pad=1.2)
    ax.text(-0.075, 1.03, letter, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=8, fontweight="bold", color="black", zorder=7)

fig.savefig(OUT_PDF, dpi=600)
fig.savefig(OUT_PNG, dpi=600)
print("saved", OUT_PDF)
print("saved", OUT_PNG)
print("size mm", 180, 90)
