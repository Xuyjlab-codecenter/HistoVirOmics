#!/usr/bin/env python3
"""Schematic mockup of the proposed R1.8 six-panel layout.

This is NOT final data. All marks are placeholders; the file exists only to
check panel geometry, reading order and typography at 180 x 210 mm.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch

OUT = ("/path/to/histoviriomics/analysis/R1.8_uncertainty/figure_integration/"
       "R1.8_mockup.png")

rng = np.random.default_rng(7)

CLASS_COLORS = {
    "Energy": "#0072B2",
    "Carbohydrate": "#E69F00",
    "Lipid": "#009E73",
    "Amino acid": "#CC79A7",
    "Nucleotide": "#56B4E9",
    "Other": "#999999",
}
CLASSES = list(CLASS_COLORS)

plt.rcParams.update({
    "font.size": 7,
    "axes.linewidth": 0.55,
    "xtick.major.width": 0.45,
    "ytick.major.width": 0.45,
    "xtick.major.size": 2.0,
    "ytick.major.size": 2.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "DejaVu Sans",
})

fig = plt.figure(figsize=(180 / 25.4, 210 / 25.4), dpi=300)
fig.patch.set_facecolor("white")

gs = GridSpec(
    4, 2, figure=fig,
    height_ratios=[1.5, 1.0, 1.0, 1.0],
    width_ratios=[1.0, 1.0],
    hspace=0.45, wspace=0.28,
    top=0.880, bottom=0.075, left=0.075, right=0.975,
)

A = fig.add_subplot(gs[0, 0])
B = fig.add_subplot(gs[0, 1])
C = fig.add_subplot(gs[1:4, 0])
Dsub = gs[1, 1].subgridspec(1, 2, width_ratios=[1.65, 1.0], wspace=0.55)
D1 = fig.add_subplot(Dsub[0, 0])
D2 = fig.add_subplot(Dsub[0, 1])
E = fig.add_subplot(gs[2, 1])
F = fig.add_subplot(gs[3, 1])


def panel_letter(ax, letter, x=-0.10, y=1.10):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10,
            fontweight="bold", va="top", ha="left")


def title(ax, text):
    ax.set_title(text, fontsize=7.6, loc="left", fontweight="bold", pad=3)


# ---------------- A: pathway score scatter (hexbin) ----------------
n = 6000
xm = rng.normal(0, 1, n)
yp = 0.35 * xm + rng.normal(0, 0.92, n)
A.hexbin(xm, yp, gridsize=24, cmap="Blues", mincnt=1, linewidths=0)
A.plot([-2.6, 2.6], [-2.6, 2.6], color="0.35", lw=0.6, ls="--")
A.set_xlim(-2.6, 2.6)
A.set_ylim(-2.6, 2.6)
A.set_xlabel("measured pathway score (z)", fontsize=6.6, labelpad=2)
A.set_ylabel("predicted pathway score (z)", fontsize=6.6, labelpad=2)
A.tick_params(labelsize=5.8)
A.text(0.03, 0.97, "placeholder\nmedian ρ = —", transform=A.transAxes,
       fontsize=6.0, va="top", color="0.30",
       bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1.5))
title(A, "Pathway score recovery (spot level)")
panel_letter(A, "A")

# ---------------- B: per-pathway correlation + CI ----------------
n_path = 18
rho = np.sort(rng.normal(0.08, 0.20, n_path))
ci_lo = rho - rng.uniform(0.06, 0.16, n_path)
ci_hi = rho + rng.uniform(0.06, 0.16, n_path)
y = np.arange(n_path)
B.axvline(0, color="0.35", lw=0.55)
B.axvline(0.3, color="0.65", lw=0.55, ls="--")
B.errorbar(rho, y, xerr=[rho - ci_lo, ci_hi - rho], fmt="o", ms=2.4,
           lw=0.7, capsize=1.3, color="#0072B2", mfc="#0072B2",
           mec="white", mew=0.3)
B.set_yticks(y[::2])
B.set_yticklabels([f"P{i+1:02d}" for i in y[::2]], fontsize=5.0)
B.set_xlim(-0.55, 0.82)
B.set_ylim(-0.8, n_path - 0.2)
B.set_xlabel("per-pathway Spearman ρ (95% CI)", fontsize=6.6, labelpad=2)
B.tick_params(axis="x", labelsize=5.8)
B.text(0.03, 0.97, "placeholder\nCI > 0: —%\nρ > 0.3: —%", transform=B.transAxes,
       fontsize=6.0, va="top", color="0.30",
       bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1.5))
title(B, "Per-pathway correlation distribution")
panel_letter(B, "B")

# ---------------- C: pathway x sample heatmap ----------------
n_rows = 24
breast = rng.normal(0.08, 0.22, n_rows)
cerv = 0.45 * breast + rng.normal(0.04, 0.18, n_rows)
crc = rng.normal(0.02, 0.22, n_rows)
mat = np.clip(np.column_stack([breast, cerv, crc]), -0.35, 0.75)
im = C.imshow(mat, cmap="viridis", vmin=-0.35, vmax=0.75, aspect="auto",
              interpolation="nearest")
C.set_xticks([0, 1, 2])
C.set_xticklabels(["Breast\n(primary)", "Cervical", "CRC"], fontsize=6.0)
C.set_yticks(np.arange(n_rows))
C.set_yticklabels([f"P{i+1:02d}" for i in range(n_rows)], fontsize=5.0)
for lab, cls in zip(C.get_yticklabels(),
                    [CLASSES[i % len(CLASSES)] for i in range(n_rows)]):
    lab.set_color(CLASS_COLORS[cls])
C.tick_params(axis="both", length=0)
C.set_ylabel("KEGG metabolic pathways\n(grouped by class)", fontsize=6.4, labelpad=4)
title(C, "Pathway × Atera sample")
panel_letter(C, "C", x=-0.16, y=1.035)
cax = C.inset_axes([1.035, 0.55, 0.020, 0.35])
cb = fig.colorbar(im, cax=cax, orientation="vertical")
cb.set_label("Spearman ρ", fontsize=4.9, labelpad=2)
cb.ax.tick_params(labelsize=4.4, length=1.2, pad=1)

# ---------------- D: uncertainty propagation ----------------
n_genes = rng.integers(5, 110, 26)
x_ind = 1 / np.sqrt(n_genes)
y_err = 0.04 + 0.55 * x_ind + rng.normal(0, 0.025, 26)
cls_d = rng.choice(CLASSES, 26)
for c in CLASSES:
    m = cls_d == c
    D1.scatter(x_ind[m], y_err[m], s=7, color=CLASS_COLORS[c],
               edgecolor="white", linewidth=0.25, alpha=0.9)
D1.plot(np.linspace(0.09, 0.45, 50), 0.04 + 0.55 * np.linspace(0.09, 0.45, 50),
        color="0.35", lw=0.6, ls="--")
D1.set_xlabel("1/√n pathway genes", fontsize=6.2, labelpad=1)
D1.set_ylabel("residual / signal SD", fontsize=6.2, labelpad=1)
D1.tick_params(labelsize=5.6)
title(D1, "Uncertainty propagation")
panel_letter(D1, "D", x=-0.14)
D2.hist(rng.normal(0.24, 0.14, 400), bins=14, color="#999999", alpha=0.8,
        edgecolor="white", linewidth=0.3)
D2.axvline(0.24, color="#D55E00", lw=0.7)
D2.set_xlabel("residual r", fontsize=4.8, labelpad=0.5)
D2.set_yticks([])
D2.tick_params(axis="x", labelsize=4.4)
D2.set_title("pairwise", fontsize=4.8, pad=1)

# ---------------- E: clinical reliability ----------------
tiers = [(0.0, 0.5, "#D55E00", "poor"), (0.5, 0.75, "#E69F00", "moderate"),
         (0.75, 0.9, "#009E73", "good"), (0.9, 1.0, "#0072B2", "excellent")]
for lo, hi, col, lab in tiers:
    E.axvspan(lo, hi, color=col, alpha=0.07, lw=0)
icc = np.clip(rng.beta(2.0, 5.0, 34) * 0.8, 0, 0.95)
ciw = 0.55 - 0.35 * icc + rng.normal(0, 0.06, 34)
cls_e = rng.choice(CLASSES, 34)
for c in CLASSES:
    m = cls_e == c
    E.scatter(icc[m], ciw[m], s=6, color=CLASS_COLORS[c],
              edgecolor="white", linewidth=0.2, alpha=0.9)
E.set_xlim(0, 1.0)
E.set_ylim(0, 0.72)
E.set_xlabel("ICC(2,1)", fontsize=6.2, labelpad=1)
E.set_ylabel("95% CI width", fontsize=6.2, labelpad=1)
E.tick_params(labelsize=5.6)
for lo, hi, col, lab in tiers:
    E.text((lo + hi) / 2, 0.70, lab, ha="center", va="top", fontsize=4.4,
           color=col)
title(E, "Clinical reliability")
panel_letter(E, "E", x=-0.14)

# ---------------- F: summary decision map ----------------
F.axvline(0.5, color="0.55", lw=0.55, ls="--")
F.axhline(0.3, color="0.55", lw=0.55, ls="--")
icc_f = np.clip(rng.beta(2.2, 4.5, 34) * 0.8, 0, 0.95)
cons = np.clip(0.15 + 0.55 * icc_f + rng.normal(0, 0.17, 34), -0.3, 0.8)
cls_f = rng.choice(CLASSES, 34)
for c in CLASSES:
    m = cls_f == c
    F.scatter(icc_f[m], cons[m], s=6, color=CLASS_COLORS[c],
              edgecolor="white", linewidth=0.2, alpha=0.9)
F.set_xlim(0, 1.0)
F.set_ylim(-0.35, 0.8)
F.set_xlabel("ICC(2,1) — reliability", fontsize=6.2, labelpad=1)
F.set_ylabel("cross-sample consistency", fontsize=6.2, labelpad=1)
F.tick_params(labelsize=5.6)
F.text(0.97, 0.96, "clinical /\ntranslational", transform=F.transAxes,
       ha="right", va="top", fontsize=4.9, color="0.25")
F.text(0.03, 0.96, "cohort-level\ntrend", transform=F.transAxes,
       ha="left", va="top", fontsize=4.9, color="0.25")
F.text(0.97, 0.04, "sample-specific\n(discovery)", transform=F.transAxes,
       ha="right", va="bottom", fontsize=4.9, color="0.25")
F.text(0.03, 0.04, "not recommended", transform=F.transAxes,
       ha="left", va="bottom", fontsize=4.9, color="0.25")
title(F, "Summary: what is usable")
panel_letter(F, "F", x=-0.14)

# ---------------- header / legend / watermark ----------------
fig.text(0.075, 0.968,
         "R1.8 | Pathway-level validation and uncertainty propagation",
         fontsize=12, fontweight="bold", va="top")
fig.text(0.075, 0.940,
         "Schematic layout — NOT final data. Panel geometry and reading order only; "
         "all marks are placeholders.",
         fontsize=7.0, color="0.30", va="top")

# Row-label colours in panel C encode the pathway class; the final legend
# will define the classes in the caption, so no figure-level legend is needed.

fig.text(0.075, 0.010,
         "Proposed 180 × 210 mm · 6 panels · target 7–8 pt type · standalone "
         "figure, not merged into R1.1/R1.2",
         fontsize=6.0, color="0.40", va="bottom")

fig.text(0.5, 0.50, "SCHEMATIC — NOT FINAL DATA", rotation=28,
         ha="center", va="center", fontsize=42, color="0.55", alpha=0.10,
         fontweight="bold", zorder=100)

fig.savefig(OUT, dpi=300, facecolor="white")
print("saved", OUT)
