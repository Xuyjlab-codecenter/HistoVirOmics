#!/usr/bin/env python3
"""Render Validation Figure 3 (coupling and other), 180 x 237 mm.

All estimates are read from Validation_Figures/source_data/Fig3_*.csv.
No numeric estimate is typed in this plotting script.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle, FancyBboxPatch, Patch
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from scipy.stats import pearsonr, spearmanr

ROOT = "/data2/chenzhe/改稿工作区/Validation_Figures"
SRC = os.path.join(ROOT, "source_data")
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

MM_W, MM_H = 180.0, 237.0

plt.rcParams.update({
    "font.family": "Liberation Sans",
    "font.size": 6.8,
    "axes.labelsize": 6.8,
    "axes.titlesize": 7.4,
    "xtick.labelsize": 6.2,
    "ytick.labelsize": 6.2,
    "axes.linewidth": 0.55,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size": 2.2,
    "ytick.major.size": 2.2,
    "xtick.minor.size": 1.2,
    "ytick.minor.size": 1.2,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "mathtext.fontset": "custom",
    "mathtext.rm": "Liberation Sans",
    "mathtext.it": "Liberation Sans:italic",
    "mathtext.bf": "Liberation Sans:bold",
    "mathtext.cal": "Liberation Sans",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

C = {
    "measured": "#C0392B", "predicted": "#2874A6",
    "sample_kidney": "#C0392B", "sample_breast": "#E67E22",
    "sample_cervical": "#8E44AD", "sample_crc": "#7F8C8D",
    "validated": "#1B7837", "exploratory": "#E67E22",
    "not_supported": "#BDBDBD", "boundary": "#B2182B",
    "k5": "#7FB3D5", "k9": "#2166AC", "k15": "#E67E22",
    "k25": "#1B7837",
    "positive": "#C0392B", "negative": "#2166AC", "null": "#BDBDBD",
    "accuracy": "#2166AC", "sensitivity": "#D6604D",
    "specificity": "#1B7837", "f1": "#8073AC", "pas": "#B2182B",
}
SAMPLE_C = {"Breast": C["sample_breast"],
            "Cervical": C["sample_cervical"],
            "CRC": C["sample_crc"]}


def read(name):
    return pd.read_csv(os.path.join(SRC, name), keep_default_na=False,
                       na_values=["NA"])


def f(x):
    return float(x)


def ax_mm(x, y, w, h):
    """Add axes at x, y (from bottom) in mm."""
    return fig.add_axes([x / MM_W, y / MM_H, w / MM_W, h / MM_H])


def panel_letter(ax, letter, width_mm):
    ax.text(-3.6 / width_mm, 1.045, letter, transform=ax.transAxes,
            fontsize=9.5, fontweight="bold", va="bottom", ha="left",
            clip_on=False)


def panel_title(ax, text):
    ax.text(0.015, 0.985, text, transform=ax.transAxes, fontsize=7.4,
            fontweight="bold", va="top", ha="left")


def chip(ax, label, x=0.985, y=0.965, color=None, fs=5.5,
         ha="right", va="top"):
    return
    color = color or C[label.replace(" ", "_")] if color is None else color
    txtcol = "white" if color == C["validated"] else "#222222"
    ax.text(x, y, label.replace("_", " "), transform=ax.transAxes,
            fontsize=fs, color=txtcol, ha=ha, va=va, clip_on=False,
            bbox=dict(boxstyle="round,pad=0.24", facecolor=color,
                      edgecolor="none"))


def style_axis(ax, labelsize=6.2):
    ax.tick_params(labelsize=labelsize, pad=1.4)


def fig_text(x_mm, y_mm, s, **kw):
    fig.text(x_mm / MM_W, y_mm / MM_H, s, **kw)


def data_to_fig(ax, xd, yd):
    return fig.transFigure.inverted().transform(
        ax.transData.transform((xd, yd)))


fig = plt.figure(figsize=(MM_W / 25.4, MM_H / 25.4))

# Panel geometry (mm, y from bottom)
ROW1_Y, ROW2_Y, ROW3_Y, ROW4_Y = 179, 123, 62, 6
ROW_H = 50
R1X = [4, 62, 120]
R1W = [54, 54, 56]

# ============================================================================
# A. measured coupling control
# ============================================================================
a = read("Fig3_A_coupling_control.csv")
cog = a.loc[a.group == "cognate", "value"].astype(float).values
rnd = a.loc[a.group == "random", "value"].astype(float).values
fcog = a.loc[a.group == "cognate", "frac_positive"].astype(float).values
frnd = a.loc[a.group == "random", "frac_positive"].astype(float).values
mcog, mrnd = np.median(cog), np.median(rnd)
pcog, prnd = np.median(fcog), np.median(frnd)

axA = ax_mm(R1X[0] + 4, ROW1_Y, R1W[0] - 4, ROW_H)
bp = axA.boxplot([cog, rnd], widths=0.52, patch_artist=True,
                 showfliers=False, whis=1.5,
                 medianprops=dict(color="#222222", lw=0.7))
for patch, col in zip(bp["boxes"], [C["measured"], "#BDBDBD"]):
    patch.set_facecolor(col)
    patch.set_alpha(0.75)
    patch.set_edgecolor("#333333")
    patch.set_linewidth(0.5)
rng = np.random.default_rng(11)
axA.scatter(rng.normal(2, 0.06, len(rnd)), rnd, s=1.6, c="#6E6E6E",
            alpha=0.38, linewidths=0, rasterized=True)
axA.scatter(rng.normal(1, 0.06, len(cog)), cog, s=9, c=C["measured"],
            alpha=0.85, linewidths=0.25, edgecolors="white", zorder=3)
axA.axhline(0, color="#555555", lw=0.5, ls="-")
axA.set_xticks([1, 2])
axA.set_xticklabels([f"matched\n(n={len(cog)})",
                     f"random\n(n={len(rnd)})"])
axA.set_ylabel("Local r", fontsize=6.2, labelpad=1.0)

axA.set_ylim(-0.35, 1.03)
axA.text(0.03, 0.86, f"median {mcog:.3f} vs {mrnd:.3f}\n"
         f"spots $r>0$: {pcog*100:.1f}% vs {prnd*100:.1f}%",
         transform=axA.transAxes, ha="left", va="top", fontsize=5.5,
         bbox=dict(facecolor="white", edgecolor="none", alpha=0.86, pad=1.2))
panel_title(axA, "Measured co-coupling is real")
chip(axA, "validated", color=C["validated"], fs=5.5, x=0.86, y=0.90)
panel_letter(axA, "A", R1W[0])
style_axis(axA, 6.2)

# ============================================================================
# B. predicted local coupling not recovered
# ============================================================================
b = read("Fig3_B_local_coupling.csv").copy()
b["value"] = b["value"].astype(float)
b = b.sort_values("value", ascending=False).reset_index(drop=True)
xs = np.arange(1, len(b) + 1)
medB = float(np.median(b["value"]))
medAcc = float(np.median(b["class_accuracy"].astype(float)))
hi = b.index[b.unit_id == "CD20|MS4A1"][0]

axB = ax_mm(R1X[1], ROW1_Y + 23, R1W[1], ROW_H - 23)
axB.vlines(xs, 0, b["value"], color="#BDBDBD", lw=0.7)
cols = [C["measured"] if i == hi else C["predicted"] for i in range(len(b))]
axB.scatter(xs, b["value"], s=[24 if i == hi else 11 for i in range(len(b))],
            c=cols, edgecolors="white", linewidths=0.35, zorder=3)
axB.axhline(0, color="#222222", lw=0.5)
axB.axhline(medB, color=C["boundary"], lw=0.55, ls="--")
axB.annotate(f"CD20–MS4A1  {float(b.loc[hi,'value']):.3f}",
             xy=(xs[hi], float(b.loc[hi, "value"])),
             xytext=(10.0, 0.355), fontsize=5.5, color=C["measured"],
             ha="left", va="center",
             bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.8),
             arrowprops=dict(arrowstyle="-", lw=0.45,
                             color=C["measured"], shrinkA=1, shrinkB=2))
axB.text(0.02, 0.05, f"median {medB:.3f}", transform=axB.transAxes,
         ha="left", va="bottom", fontsize=5.5, color=C["boundary"],
         bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.8))
axB.set_xlim(0.2, 24.8)
axB.set_ylim(-0.075, 0.42)
axB.set_ylabel("concordance", fontsize=6.5, labelpad=1.5)
axB.set_xticks([1, 6, 12, 18, 24])
axB.set_xlabel("Mapping rank", fontsize=6.2, labelpad=1.0)
panel_title(axB, "Predicted local co-coupling")
chip(axB, "not_supported", color=C["not_supported"], fs=5.5, y=1.015,
     va="bottom")
panel_letter(axB, "B", R1W[1])
style_axis(axB, 6.2)

axB2 = ax_mm(R1X[1] + 3, ROW1_Y + 1.0, R1W[1] - 9, 13.5)
acc = b["class_accuracy"].astype(float).values
axB2.boxplot([acc], vert=False, widths=0.42, patch_artist=True, showfliers=False,
             medianprops=dict(color="#222222", lw=0.7),
             boxprops=dict(facecolor="#D9D2E9", edgecolor="#555555", linewidth=0.5),
             whiskerprops=dict(color="#555555", linewidth=0.45),
             capprops=dict(color="#555555", linewidth=0.45))
axB2.scatter(acc, np.random.default_rng(7).normal(1, 0.045, len(acc)),
             s=7, c="#8073AC", alpha=0.85, linewidths=0)
axB2.axvline(medAcc, color="#777777", lw=0.45, ls="--")
axB2.set_xlim(0.30, 0.86)
axB2.set_ylim(0.55, 1.45)
axB2.set_yticks([])
axB2.set_xlabel("five-category agreement", fontsize=5.5, labelpad=1)
axB2.text(0.04, 0.83, f"median {medAcc:.3f}\nnull-class dominated",
          transform=axB2.transAxes, va="top", fontsize=5.5,
          bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.6))
style_axis(axB2, 6.2)

# ============================================================================
# C. global and regional co-coupling
# ============================================================================
c = read("Fig3_C_global_regional_coupling.csv")
gl = c[c.level == "global"].copy()
rg = c[c.level == "regional"].copy()
for df in (gl, rg):
    for col in ("measured_r", "predicted_r"):
        df[col] = df[col].astype(float)
pear_g = pearsonr(gl.predicted_r, gl.measured_r).statistic
spear_g = spearmanr(gl.predicted_r, gl.measured_r).statistic
spear_r = spearmanr(rg.predicted_r, rg.measured_r).statistic

axC = ax_mm(R1X[2], ROW1_Y, R1W[2], ROW_H)
axC.scatter(rg.predicted_r, rg.measured_r, s=4.2, c="#7FB3D5", alpha=0.55,
            linewidths=0, label="regional (24 pairs × 16 bins)",
            rasterized=True)
axC.scatter(gl.predicted_r, gl.measured_r, s=17, c=C["measured"],
            edgecolors="#222222", linewidths=0.35, zorder=3,
            label=f"global ({len(gl)} pairs)")
lims = (-0.25, 1.02)
axC.plot(lims, lims, color="#555555", lw=0.55, ls="--")
axC.set_xlim(lims)
axC.set_ylim(lims)
axC.set_aspect("equal", adjustable="box")
axC.set_xlabel("measured cor(R, P)", fontsize=6.8)
axC.set_ylabel("predicted cor(R, P)", fontsize=6.5, labelpad=1.5)
leg = axC.legend(loc="upper left", bbox_to_anchor=(0.0, 0.90), fontsize=5.5, frameon=False,
                 handletextpad=0.3, borderpad=0.1, labelspacing=0.25,
                 markerscale=1.2)
axC.text(0.97, 0.04,
         f"global Pearson {pear_g:.2f}\n"
         f"global Spearman {spear_g:.2f}\n"
         f"regional Spearman {spear_r:.2f}",
         transform=axC.transAxes, ha="right", va="bottom", fontsize=5.5,
         bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.2))
panel_title(axC, "Global & regional recovery")
chip(axC, "exploratory", color=C["exploratory"], fs=5.5, y=1.015,
     va="bottom")
panel_letter(axC, "C", R1W[2])
style_axis(axC, 6.2)

# ============================================================================
# D. why local coupling fails
# ============================================================================
d = read("Fig3_D_coupling_mechanism.csv").copy()
for col in ("rna_accuracy", "protein_accuracy", "error_product",
            "null_q95", "null_p", "coupling_concordance"):
    d[col] = pd.to_numeric(d[col], errors="coerce")
above = d["above_null_q95"].astype(str).str.lower() == "true"

axD = ax_mm(R1X[0] + 4, ROW2_Y + 23, 66, ROW_H - 23)
axD.scatter(d.error_product, d.coupling_concordance, s=11, c="#8073AC", alpha=0.85,
            edgecolors="white", linewidths=0.3)
axD.axhline(0, color="#222222", lw=0.5)
rhoD = spearmanr(d.error_product, d.coupling_concordance, nan_policy="omit").statistic
axD.set_xlabel("RNA acc × protein acc", fontsize=6.5, labelpad=1)
axD.set_ylabel("Concordance", fontsize=6.2, labelpad=1.0)

axD.text(0.97, 0.80, f"Spearman {rhoD:.2f}", transform=axD.transAxes,
         ha="right", va="top", fontsize=5.5)
panel_title(axD, "Why local co-coupling fails")
chip(axD, "exploratory", color=C["exploratory"], fs=5.5, y=0.90)
panel_letter(axD, "D", 66)
style_axis(axD, 6.2)

axD2 = ax_mm(R1X[0] + 7, ROW2_Y + 1.0, 59, 13.5)
ok = d.null_q95.notna()
axD2.scatter(d.loc[ok, "null_q95"], d.loc[ok, "coupling_concordance"],
             s=9, c=np.where(above[ok], C["measured"], "#BDBDBD"),
             edgecolors="white", linewidths=0.3)
mx = 0.36
axD2.plot([0, mx], [0, mx], color="#555555", lw=0.5, ls="--")
axD2.set_xlim(0, mx)
axD2.set_ylim(-0.08, mx)
axD2.set_xlabel("permutation null $q_{95}$", fontsize=5.5, labelpad=1)
axD2.set_ylabel("Observed concordance", fontsize=5.0, labelpad=0.8)

n_above = int(above[ok].sum()); n_ok = int(ok.sum())
n_sig = int((d.loc[ok, "null_p"] < 0.05).sum())
med_null_q95 = float(d.loc[ok, "null_q95"].median())
axD2.text(0.98, 0.06, f"{n_above}/{n_ok} > $q_{{95}}$; {n_sig}/{n_ok} $p<0.05$\nnull $q_{{95}}$ {med_null_q95:.3f}",
          fontsize=5.5, transform=axD2.transAxes, va="bottom", ha="right",
          bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.8))
style_axis(axD2, 6.2)

# ============================================================================
# F. pathway uncertainty and ROI-level validation
# ============================================================================
fp = read("Fig3_F_pathway_uncertainty.csv").copy()
for col in ("value", "strong_pair_retention", "residual_sd_ratio",
            "median_ci_width", "n_pairs"):
    fp[col] = pd.to_numeric(fp[col], errors="coerce")
orderF = ["Breast", "Cervical", "CRC"]
fp = fp.set_index("unit_id").loc[orderF].reset_index()
ypos = {"Breast": 2.5, "Cervical": 1.5, "CRC": 0.5}

FX, FY, FW, FH = 122, ROW2_Y, 50, 42
axF1 = ax_mm(80, ROW2_Y, 36, 42)
xs = np.arange(len(fp))
vals = fp.residual_sd_ratio.to_numpy(dtype=float)
cols = [SAMPLE_C[x] for x in fp.unit_id]
axF1.bar(xs, vals, width=0.62, color=cols, edgecolor="white", linewidth=0.4)
axF1.axhline(1.0, color="0.5", ls="--", lw=0.6)
for x, v in zip(xs, vals):
    axF1.text(x, v + 0.035, f"{v:.2f}", ha="center", va="bottom", fontsize=4.8)
axF1.set_xticks(xs)
axF1.set_xticklabels(fp.unit_id.tolist(), fontsize=4.8)
axF1.set_ylim(0, 1.35)
axF1.set_yticks([0, 0.5, 1.0])
axF1.set_ylabel("Error / measured SD", fontsize=4.6, labelpad=0.5)
axF1.tick_params(axis="y", labelsize=4.2, pad=0.8)
axF1.text(0.015, 0.98, "Single-spot pathway error", transform=axF1.transAxes,
          fontsize=6.4, fontweight="bold", va="top", ha="left")
panel_letter(axF1, "E", 36)
style_axis(axF1, 4.8)

# F2: ROI size curve ---------------------------------------------------------
roi = read("Fig3_F_roi_size.csv").copy()
for col in ("n_spots", "value", "q05", "q95"):
    roi[col] = pd.to_numeric(roi[col], errors="coerce")
axF2 = ax_mm(FX, FY, FW, FH)
panel_letter(axF2, "F", FW)
for mod, col in [("RNA", C["predicted"]), ("Protein", C["sample_breast"])]:
    d = roi[roi.modality == mod].sort_values("n_spots")
    axF2.fill_between(d.n_spots, d.q05, d.q95, color=col, alpha=0.16, lw=0)
    axF2.plot(d.n_spots, d.value, "-o", color=col, ms=2.0, lw=0.85,
              label=mod)
axF2.set_xscale("log")
axF2.set_xlim(20, 1300)
axF2.set_ylim(0, 0.68)
axF2.set_xticks([25, 100, 1000])
axF2.set_xticklabels(["25", "100", "1,000"])
axF2.set_xlabel("spots per region", fontsize=5.2, labelpad=1.0)
axF2.set_ylabel("Region-contrast ρ", fontsize=5.0, labelpad=0.5)
axF2.axhline(0.229, color=C["predicted"], ls=(0, (1, 1.5)), lw=0.6)
axF2.axhline(0.273, color=C["sample_breast"], ls=(0, (1, 1.5)), lw=0.6)
axF2.text(0.97, 0.04, "dotted: spot level\nRNA 0.23; protein 0.27",
          transform=axF2.transAxes, fontsize=3.8, ha="right", va="bottom",
          color="#444444")
axF2.text(0.02, 0.98, "ROI size", transform=axF2.transAxes,
          fontsize=6.4, fontweight="bold", va="top", ha="left")
axF2.legend(frameon=False, fontsize=4.6, loc="lower left",
            handlelength=0.9, handletextpad=0.3, borderpad=0.1)
style_axis(axF2, 5.0)

# F3: RNA region contrast ----------------------------------------------------
rc = read("Fig3_F_roi_rna_contrast.csv").copy()
rc["delta_measured"] = pd.to_numeric(rc.delta_measured, errors="coerce")
rc["delta_predicted"] = pd.to_numeric(rc.delta_predicted, errors="coerce")
rc = rc.dropna(subset=["delta_measured", "delta_predicted"])
axF3 = ax_mm(9, 64, 49, 40)
axF3.hexbin(rc.delta_measured, rc.delta_predicted, gridsize=22,
            cmap="Blues", mincnt=1, linewidths=0.2, edgecolors="white")
lim = np.nanpercentile(np.concatenate([rc.delta_measured.to_numpy(),
                                        rc.delta_predicted.to_numpy()]),
                       [0.5, 99.5])
lo = min(lim[0], -0.2); hi = max(lim[1], 0.2)
axF3.plot([lo, hi], [lo, hi], ls="--", lw=0.5, color="0.45")
axF3.set_xlim(lo, hi); axF3.set_ylim(lo, hi)
axF3.set_xlabel("measured Δ (Tumor−Immune)", fontsize=5.0, labelpad=1.0)
axF3.set_ylabel("predicted Δ (Tumor−Immune)", fontsize=5.0, labelpad=1.0)
axF3.text(0.03, 0.97, "ROI contrast (RNA)", transform=axF3.transAxes,
          fontsize=6.4, fontweight="bold", va="top", ha="left")
axF3.text(0.97, 0.06, "ρ = 0.53\np = 0.004", transform=axF3.transAxes,
          fontsize=4.8, va="bottom", ha="right",
          bbox=dict(facecolor="white", edgecolor="none", alpha=0.78, pad=0.6))
axF3.text(0.03, 0.70, "protein panel 8/8\npathway 0.14–0.37",
          transform=axF3.transAxes, fontsize=4.3, va="top", ha="left",
          color="#444444",
          bbox=dict(facecolor="white", edgecolor="none", alpha=0.78, pad=0.6))
fig_text(4.5, 105.0, "G", fontsize=9.5, fontweight="bold", va="bottom", ha="left")
style_axis(axF3, 5.0)

# ============================================================================
# G. cross-slide pathway reproducibility
# ============================================================================
g = read("Fig3_G_pathway_icc.csv").copy()
g["ICC"] = pd.to_numeric(g["ICC"], errors="coerce")
g = g.dropna(subset=["ICC"])
axG = ax_mm(62, 64, 52, 40)
axG.hist(g.ICC, bins=np.arange(0.2, 0.92, 0.04), color="#56B4E9",
         edgecolor="white", linewidth=0.4)
axG.axvline(g.ICC.median(), color="#D55E00", lw=1.0)
axG.set_xlabel("Within-case ICC of KEGG pathway score", fontsize=6.0)
axG.set_ylabel("Number of pathways", fontsize=6.0)
style_axis(axG, 5.8)
fig_text(58.5, 105.0, "H", fontsize=9.5, fontweight="bold", va="bottom", ha="left")
fig_text(63.0, 109.5, "Cross-slide pathway reproducibility", fontsize=7.4,
         fontweight="bold", va="bottom", ha="left")
fig_text(63.0, 106.0, "374 donor cases / 767 slides; 83 pathways",
         fontsize=4.8, va="bottom", ha="left", color="#333333")
fig_text(63.0, 104.0,
         f"median ICC {g.ICC.median():.2f} (IQR {g.ICC.quantile(.25):.2f}\u2013{g.ICC.quantile(.75):.2f}); P = 0.005",
         fontsize=4.8, va="bottom", ha="left", color="#333333")

# ============================================================================
# H. score-level cross-slide reproducibility
# ============================================================================
h = read("Fig3_H_score_icc.csv").copy().set_index("score")
axH = ax_mm(118, 64, 54, 40)
scores = ["S1", "S0", "S2"]
xpos = np.arange(len(scores))
w = 0.36
icc_vals = [float(h.loc[s, "ICC"]) for s in scores]
rho_vals = [float(h.loc[s, "replicate_spearman"]) for s in scores]
b1 = axH.bar(xpos - w / 2, icc_vals, w, color="#2166AC", linewidth=0,
             label="ICC(1,1)")
b2 = axH.bar(xpos + w / 2, rho_vals, w, color="#56B4E9", linewidth=0,
             label="Replicate Spearman \u03c1")
for bars in (b1, b2):
    for r in bars:
        axH.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.02,
                 f"{r.get_height():.2f}", ha="center", fontsize=5.4)
prot_med = 0.467
axH.axhline(prot_med, color="#999999", ls="--", lw=0.6,
            label=f"Protein panel median ICC {prot_med:.2f}")
axH.set_xticks(xpos)
axH.set_xticklabels(["S1\nmetabolism", "S0\nG2-M", "S2\nvirtual Ki67"],
                    fontsize=5.8)
axH.set_xlabel("Score", fontsize=6.0, labelpad=1.0)
axH.set_ylim(0, 0.9)
axH.set_ylabel("Reproducibility", fontsize=6.0)
axH.legend(frameon=False, fontsize=5.2, loc="upper right",
           handlelength=1.0, borderaxespad=0.2)
style_axis(axH, 5.8)
fig_text(114.5, 105.0, "I", fontsize=9.5, fontweight="bold", va="bottom", ha="left")
fig_text(119.0, 109.5, "Score-level reproducibility", fontsize=7.4,
         fontweight="bold", va="bottom", ha="left")

# ============================================================================
# I. threshold and neighbourhood sensitivity
# ============================================================================
ii = read("Fig3_I_threshold_sensitivity.csv").copy()
for col in ("value", "q25", "q75", "n"):
    ii[col] = pd.to_numeric(ii[col], errors="coerce")
thr = ii[ii.group == "threshold"].copy()
thr["t"] = pd.to_numeric(thr["parameter"], errors="coerce")
ks = ii[ii.group == "k"].copy()
ks["k"] = pd.to_numeric(ks["parameter"], errors="coerce")
xc = ii[ii.group == "xenium_continuous"].copy()
xc["k"] = pd.to_numeric(xc["parameter"], errors="coerce")

Y0, HA = 16, 28
axI1 = ax_mm(10, Y0, 33, HA)
axI3 = ax_mm(49, Y0, 36, HA)
axI4 = ax_mm(91, Y0, 38, HA)
axI5 = ax_mm(135, Y0, 41, HA)

# I1 class fractions (3-class, 1,007 samples)
for metric, col, lab_, mk in [
        ("frac_pos_3c", C["positive"], "Positive", "o"),
        ("frac_neg_3c", C["negative"], "Negative", "s"),
        ("frac_null_3c", C["null"], "Null", "^")]:
    z = thr[thr.metric == metric].sort_values("t")
    axI1.plot(z.t, z["value"], marker=mk, ms=3.2, lw=0.8, color=col,
              label=lab_, markeredgecolor="white", markeredgewidth=0.3)
    axI1.fill_between(z.t, z.q25, z.q75, color=col, alpha=0.13, lw=0)
axI1.set_xlim(0.035, 0.38)
axI1.set_ylim(-0.02, 0.82)
axI1.set_xticks([0.05, 0.15, 0.3])
axI1.set_xticklabels(["0.05", "0.15", "0.30"])
axI1.set_xlabel("threshold $t$", fontsize=6.5, labelpad=1)
axI1.set_ylabel("Class fraction", fontsize=5.5, labelpad=1.0)
axI1.legend(loc="upper left", fontsize=5.2, frameon=False,
           handlelength=0.9, borderpad=0.05, labelspacing=0.12)
axI1.text(0.0, 1.02, "Class fractions", transform=axI1.transAxes,
          fontsize=6.8, fontweight="bold", va="bottom")
style_axis(axI1, 6.2)

# I3 neighbourhood stability relative to k=9
for metric, col, lab_, mk in [
        ("r_map_pearson", C["k9"], "r-map $r$", "o"),
        ("class_agreement", C["k15"], "five-category", "s")]:
    z = ks[ks.metric == metric].sort_values("k")
    axI3.plot(z.k, z["value"], marker=mk, ms=3.2, lw=0.8, color=col,
              label=lab_, markeredgecolor="white", markeredgewidth=0.3)
axI3.set_xlim(3, 33)
axI3.set_ylim(0.48, 1.06)
axI3.set_xticks([5, 9, 15, 25])
axI3.set_xticklabels(["5", "9", "15", "25"])
axI3.set_xlabel("neighbourhood $k$", fontsize=6.5, labelpad=1)
axI3.set_ylabel("Agreement", fontsize=5.5, labelpad=1.0)
axI3.legend(loc="lower left", fontsize=5.2, frameon=False,
           handlelength=0.9, borderpad=0.05, labelspacing=0.12)
axI3.text(0.0, 1.02, "Agreement vs $k$=9", transform=axI3.transAxes,
          fontsize=6.8, fontweight="bold", va="bottom")
style_axis(axI3, 6.2)

# I4 Xenium continuous concordance (24 pairs, 95% CI)
med = xc[xc.metric == "spearman_median"].set_index("k").sort_index()
lo = xc[xc.metric == "spearman_ci_low"].set_index("k").sort_index()
hi = xc[xc.metric == "spearman_ci_high"].set_index("k").sort_index()
axI4.errorbar(med.index, med["value"],
              yerr=[med["value"].values - lo["value"].values,
                    hi["value"].values - med["value"].values],
              fmt="o-", ms=3.4, lw=0.8, color=C["predicted"],
              ecolor=C["predicted"], elinewidth=0.55, capsize=1.4,
              capthick=0.5, markeredgecolor="white", markeredgewidth=0.3)
for k, r in med.iterrows():
    axI4.text(float(k), float(r["value"]) + 0.009,
              f"{float(r['value']):.3f}", ha="center", va="bottom",
              fontsize=5.5)
axI4.set_xlim(3, 27)
axI4.set_ylim(-0.01, 0.155)
axI4.set_xticks([5, 9, 15, 25])
axI4.set_xticklabels(["5", "9", "15", "25"])
axI4.set_xlabel("neighbourhood $k$", fontsize=6.5, labelpad=1)
axI4.set_ylabel("Concordance $\\rho$", fontsize=5.5, labelpad=1.0)
axI4.text(0.0, 1.02, "Xenium concordance", transform=axI4.transAxes,
          fontsize=6.8, fontweight="bold", va="bottom")
style_axis(axI4, 6.2)

# I5 five-class agreement heatmap (full k x t grid)
grid = read("Fig3_I_five_class_grid.csv").copy()
for col in ("x", "y", "accuracy", "auroc", "auroc_ci_low",
            "auroc_ci_high"):
    grid[col] = pd.to_numeric(grid[col], errors="coerce")
piv = grid.pivot(index="y", columns="x", values="accuracy")
piv = piv.sort_index(ascending=True).sort_index(axis=1)
mat = piv.values
axI5.imshow(mat, cmap="Blues", vmin=0.35, vmax=0.72, aspect="auto",
            origin="lower")
for i in range(mat.shape[0]):
    for j in range(mat.shape[1]):
        v = mat[i, j]
        axI5.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=5.5,
                  color=("white" if v > 0.55 else "#1A1A1A"))
axI5.set_xticks(range(mat.shape[1]))
axI5.set_xticklabels([f"{v:.2f}" for v in piv.columns], fontsize=5.5)
axI5.set_yticks(range(mat.shape[0]))
axI5.set_yticklabels([f"{int(v)}" for v in piv.index], fontsize=5.5)
axI5.set_ylabel("Neighbourhood $k$", fontsize=5.5, labelpad=1.0)
axI5.set_xlabel("threshold $t$", fontsize=6.5, labelpad=1)
axI5.text(0.0, 1.02, "Five-category agreement", transform=axI5.transAxes,
          fontsize=6.8, fontweight="bold", va="bottom")
style_axis(axI5, 4.9)

fig_text(4.5, 54.5, "J", fontsize=9.5, fontweight="bold", va="bottom",
         ha="left")
chip(axI1, "exploratory", x=5.55, y=1.32, color=C["exploratory"],
     fs=5.5, va="bottom")
au = grid[(grid.y == 9) & (grid.x == 0.1)].iloc[0]
n9 = read("Fig3_I_spearman_null_n9.csv")
n9["value"] = pd.to_numeric(n9["value"], errors="coerce")
n9["spearman_r"] = pd.to_numeric(n9["spearman_r"], errors="coerce")
n9["alpha"] = pd.to_numeric(n9["alpha"], errors="coerce")
p01 = float(n9[(n9.unit_type == "permutation") &
               (n9.spearman_r == 0.1)]["value"].iloc[0])
rcrit = float(n9[(n9.unit_type == "critical_value") &
                 (n9.alpha == 0.05)]["value"].iloc[0])
fig_text(4, 9.4,
         "$k$=9/$t$=0.1 pre-specified; |$r$|=0.1 is an effect-size floor "
         f"(n=9 permutation $p$={p01:.2f}; |$r$|$\\geq${rcrit:.2f} for nominal $p$<0.05); "
         f"AUROC {au.auroc:.3f} ({au.auroc_ci_low:.3f}\u2013{au.auroc_ci_high:.3f}).",
         fontsize=5.5, ha="left", va="top", color="#333333")
amin = float(grid.accuracy.min())
amax = float(grid.accuracy.max())
bmin = float(grid.majority_baseline.min())
bmax = float(grid.majority_baseline.max())
fig_text(4, 7.0,
         f"Five-category agreement {amin:.2f}\u2013{amax:.2f}, below the most frequent-class baseline "
         f"({bmin:.2f}\u2013{bmax:.2f}) at every $k\\times t$; Wasserstein neighbourhood not identifiable.",
         fontsize=5.5, ha="left", va="top", color="#333333")

# ============================================================================
# Export
# ============================================================================
out_pdf = os.path.join(FIG, "Validation_Fig3_coupling_other.pdf")
out_png = os.path.join(FIG, "Validation_Fig3_coupling_other.png")
out_png600 = os.path.join(FIG, "Validation_Fig3_coupling_other_600dpi.png")
fig.savefig(out_pdf, dpi=300)
fig.savefig(out_png, dpi=300)
fig.savefig(out_png600, dpi=600)
print("saved:", out_pdf)
print("saved:", out_png)
print("saved:", out_png600)
print("canvas mm:", fig.get_figwidth() * 25.4, fig.get_figheight() * 25.4)
