#!/usr/bin/env python3
"""R1.8 publication figure: Atera pathway-level validation and uncertainty.

Reads only the completed atera_pathway/ outputs and writes:
  figures/R1.8_pathway_uncertainty.png / .pdf
No R1.1/R1.2 figure, script or Atera raw data is modified.
"""
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize, TwoSlopeNorm
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D

ROOT = "/path/to/histoviriomics/analysis/R1.8_uncertainty"
AP = os.path.join(ROOT, "atera_pathway_fullmap")
FIG = os.path.join(ROOT, "figures")
OUT_PNG = os.path.join(FIG, "R1.8_pathway_uncertainty.png")
OUT_PDF = os.path.join(FIG, "R1.8_pathway_uncertainty.pdf")

SAMPLES = {
    "Breast": dict(
        csv="per_pathway_metrics_WTA_Preview_FFPE_Breast_Cancer.csv",
        score="pathway_score_matrix_WTA_Preview_FFPE_Breast_Cancer.npz",
        resid="residual_model_WTA_Preview_FFPE_Breast_Cancer.npz",
        color="#C0392B", marker="o", role="primary"),
    "Cervical": dict(
        csv="per_pathway_metrics_WTA_Preview_FFPE_Cervical_Cancer.csv",
        score="pathway_score_matrix_WTA_Preview_FFPE_Cervical_Cancer.npz",
        resid="residual_model_WTA_Preview_FFPE_Cervical_Cancer.npz",
        color="#2874A6", marker="s", role="secondary"),
    "CRC": dict(
        csv="per_pathway_metrics_Atera_CRC.csv",
        score="pathway_score_matrix_Atera_CRC.npz",
        resid="residual_model_Atera_CRC.npz",
        color="#E67E22", marker="^", role="secondary"),
}
ORDER = ["Breast", "Cervical", "CRC"]

MET = {k: pd.read_csv(os.path.join(AP, v["csv"])).set_index("pathway")
       for k, v in SAMPLES.items()}
RHO = pd.DataFrame({k: MET[k]["spearman"] for k in ORDER})
MEAS = pd.DataFrame({k: MET[k]["measurable"] for k in ORDER})
ALL_PATHWAYS = list(MET["Breast"].index)

# evidence tiers (rho >= 0.3 in >= 2 samples; breast-only; not replicated)
N_GE = (RHO >= 0.3).sum(axis=1)
TIER = pd.Series("not_supported", index=RHO.index)
TIER[N_GE >= 2] = "replicated"
TIER[(N_GE < 2) & (RHO["Breast"] >= 0.3)] = "breast_only"
SECONDARY_ONLY = (N_GE == 1) & (TIER == "not_supported")
NONE_HIGH = N_GE == 0
TIER_COL = {
    "replicated": "#0072B2",
    "breast_only": "#D55E00",
    "secondary_only": "#56B4E9",
    "not_supported": "#8C8C8C",
}

# ------------------------------------------------------------------ style
plt.rcParams.update({
    "font.size": 7.0, "axes.linewidth": 0.55,
    "xtick.major.width": 0.45, "ytick.major.width": 0.45,
    "xtick.major.size": 2.0, "ytick.major.size": 2.0,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.family": "Liberation Sans",
    "mathtext.fontset": "custom",
    "mathtext.rm": "Liberation Sans",
    "mathtext.it": "Liberation Sans:italic",
    "mathtext.bf": "Liberation Sans:bold",
    "axes.unicode_minus": True,
    "figure.facecolor": "white", "axes.facecolor": "white",
})

W_MM, H_MM = 180.0, 210.0
W, H = W_MM / 25.4, H_MM / 25.4
fig = plt.figure(figsize=(W, H), dpi=300)


def fx(mm):
    return mm / W_MM


def fy(mm):
    return mm / H_MM


def rect(x, y, w, h):
    return [fx(x), fy(y), w / W_MM, h / H_MM]


def panel_letter(x, y, s):
    fig.text(fx(x), fy(y), s, fontsize=10, fontweight="bold",
             ha="right", va="top")


def title(ax, s, pad=2.0, size=8.2):
    ax.set_title(s, loc="left", fontsize=size, fontweight="bold", pad=pad)


# ================================================================== A
# representative pathways: robust / median / failing (breast)
BS = MET["Breast"]
median_rho = BS["spearman"].median()
median_path = BS[BS["measurable"]].iloc[
    np.argmin(np.abs(BS[BS["measurable"]]["spearman"] - median_rho))].name
REPS = [
    ("Steroid biosynthesis", "Robust"),
    (median_path, "Median"),
    ("Inositol phosphate metabolism", "Failing"),
]
sc = np.load(os.path.join(AP, SAMPLES["Breast"]["score"]), allow_pickle=True)
paths_sc = sc["pathways"].astype(str)

a_axes = []
a_boxes = []
A_Y0, A_H = 168.0, 29.0
A_XS = [12.0, 63.0, 114.0]
hbs = []
for i, (pname, tag) in enumerate(REPS):
    ax = fig.add_axes(rect(A_XS[i], A_Y0, 46.0, A_H))
    a_axes.append(ax)
    j = int(np.where(paths_sc == pname)[0][0])
    x = sc["measured_auc"][:, j].astype(float)
    y = sc["predicted_auc"][:, j].astype(float)
    x = (x - x.mean()) / x.std()
    y = (y - y.mean()) / y.std()
    lim = np.nanpercentile(np.r_[x, y], [0.2, 99.8])
    lo = min(-0.5, lim[0] - 0.25)
    hi = max(lim[1] + 0.25, 1.0)
    hb = ax.hexbin(x, y, gridsize=32, extent=(lo, hi, lo, hi),
                   mincnt=1, bins="log", cmap="magma", linewidths=0)
    hbs.append(hb)
    ax.plot([lo, hi], [lo, hi], ls="--", lw=0.6, color="0.35")
    rho = float(BS.loc[pname, "spearman"])
    ax.text(0.0, 1.135, f"Breast: {tag.lower()}   ρ = {rho:.2f}",
            transform=ax.transAxes, fontsize=7.0, fontweight="bold",
            va="bottom")
    ax.text(0.0, 1.025, pname, transform=ax.transAxes, fontsize=6.3,
            va="bottom")
    ax.text(0.97, 0.045, "n = 8,657 spots", transform=ax.transAxes,
            fontsize=5.2, ha="right", va="bottom",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.80,
                      pad=1.0))
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("measured AUCell (z-score)", fontsize=6.2, labelpad=1.5)
    if i == 0:
        ax.set_ylabel("predicted AUCell\n(pathway z-score)", fontsize=6.2,
                      labelpad=1.5)
    ax.tick_params(labelsize=5.6, pad=1.5)
    a_boxes.append(ax.get_position())

vmax = max(np.ma.max(h.get_array()) for h in hbs)
norm = LogNorm(vmin=1, vmax=max(2, float(vmax)))
for h in hbs:
    h.set_norm(norm)
cbax = fig.add_axes(rect(163.0, A_Y0 + 4.0, 3.2, A_H - 8.0))
cb = fig.colorbar(ScalarMappable(norm=norm, cmap="magma"), cax=cbax)
cb.set_label("spots per bin (log)", fontsize=5.2, labelpad=2)
cb.ax.tick_params(labelsize=4.8, pad=1.2)
cb.outline.set_linewidth(0.4)
panel_letter(10.0, 204.5, "A")

# ================================================================== B
# per-pathway Spearman with bootstrap CI, breast
bdf = BS[BS["measurable"]].sort_values("spearman", ascending=False)
nB = len(bdf)
B_Y0, B_H = 112.0, 40.0
axB = fig.add_axes(rect(12.0, B_Y0, 110.0, B_H))
axB.axhspan(-0.5, 7.5, color="#2166AC", alpha=0.07, lw=0)
axB.axhspan(nB - 8.5, nB - 0.5, color="#B2182B", alpha=0.07, lw=0)
for i, (_, r) in enumerate(bdf.iterrows()):
    lo, hi = r["spearman_ci_lo"], r["spearman_ci_hi"]
    if lo > 0:
        c = "#2166AC"
    elif hi < 0:
        c = "#B2182B"
    else:
        c = "#9E9E9E"
    axB.hlines(i, lo, hi, color=c, lw=0.55, alpha=0.95)
    axB.plot(r["spearman"], i, "o", ms=1.45, color=c, mec="none")
axB.axvline(0, color="k", lw=0.55)
axB.axvline(0.3, color="0.35", lw=0.55, ls="--")
axB.set_ylim(nB - 0.5, -0.5)
axB.set_xlim(-0.35, 0.70)
axB.set_yticks([])
axB.set_xlabel("Spearman ρ (measured vs predicted AUCell)", fontsize=6.4,
               labelpad=2)
axB.set_ylabel(f"{nB} measurable pathways\n(ranked by ρ)", fontsize=6.2,
               labelpad=2)
axB.tick_params(axis="x", labelsize=5.8, pad=1.5)
for sp in ["top", "right"]:
    axB.spines[sp].set_visible(False)
frac_ci = float((bdf["spearman_ci_lo"] > 0).mean())
frac_gt3 = float((bdf["spearman"] > 0.3).mean())
frac_pos = float((bdf["spearman"] > 0).mean())
axB.text(0.018, 0.975,
         f"CI > 0: {frac_ci*100:.1f}%\nρ > 0.3: {frac_gt3*100:.1f}%\n"
         f"ρ > 0: {frac_pos*100:.1f}%",
         transform=axB.transAxes, va="top", ha="left", fontsize=5.5,
         bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5))
title(axB, f"Per-pathway agreement in breast (n = {nB} pathways)", pad=3)
panel_letter(10.0, 157.5, "B")

# key for top / bottom 8
ABBR = {
    "Pentose and glucuronate interconversions": "Pentose/glucuronate interconv.",
    "Ascorbate and aldarate metabolism": "Ascorbate/aldarate metabolism",
    "Steroid biosynthesis": "Steroid biosynthesis",
    "Oxidative phosphorylation": "Oxidative phosphorylation",
    "Valine, leucine and isoleucine degradation": "Val/Leu/Ile degradation",
    "Fatty acid degradation": "Fatty acid degradation",
    "Amino sugar and nucleotide sugar metabolism": "Amino/nucleotide sugar metab.",
    "Glycosylphosphatidylinositol (GPI)-anchor biosynthesis": "GPI-anchor biosynthesis",
    "Inositol phosphate metabolism": "Inositol phosphate metabolism",
    "Lysine degradation": "Lysine degradation",
    "Tryptophan metabolism": "Tryptophan metabolism",
    "Glycine, serine and threonine metabolism": "Gly/Ser/Thr metabolism",
    "Mannose type O-glycan biosynthesis": "Mannose O-glycan biosynthesis",
    "Galactose metabolism": "Galactose metabolism",
    "Pentose phosphate pathway": "Pentose phosphate pathway",
    "Folate biosynthesis": "Folate biosynthesis",
    "Various types of N-glycan biosynthesis": "Various N-glycan biosynthesis",
    "N-Glycan biosynthesis": "N-glycan biosynthesis",
}
key_x0, key_x1, key_x2 = 126.0, 129.5, 169.5
key_y = 152.5
step = 1.8
fig.text(fx(key_x0), fy(key_y + 2.0), "Top 8", fontsize=5.4,
         fontweight="bold", color="#2166AC")
for k, (pname, r) in enumerate(bdf.head(8).iterrows(), start=1):
    yy = key_y - (k - 1) * step
    fig.text(fx(key_x0), fy(yy), f"{k}", fontsize=4.8, ha="left", va="center")
    fig.text(fx(key_x1), fy(yy), ABBR.get(pname, pname), fontsize=4.7, ha="left",
             va="center")
    fig.text(fx(key_x2), fy(yy), f"{r['spearman']:+.2f}", fontsize=4.8,
             ha="right", va="center")
key_y2 = key_y - 8 * step - 2.8
fig.text(fx(key_x0), fy(key_y2), "Bottom 8", fontsize=5.4,
         fontweight="bold", color="#B2182B")
for k, (pname, r) in enumerate(bdf.tail(8).iterrows(), start=1):
    yy = key_y2 - 1.9 - (k - 1) * step
    rank = nB - 8 + k
    fig.text(fx(key_x0), fy(yy), f"{rank}", fontsize=4.7, ha="left",
             va="center")
    fig.text(fx(key_x1), fy(yy), ABBR.get(pname, pname), fontsize=4.7, ha="left",
             va="center")
    fig.text(fx(key_x2), fy(yy), f"{r['spearman']:+.2f}", fontsize=4.8,
             ha="right", va="center")

# ================================================================== C
# pathway x sample heatmap, rows ordered by breast rho
C_X0, C_W = 23.0, 34.0
C_Y0, C_H = 15.0, 76.0
axC = fig.add_axes(rect(C_X0, C_Y0, C_W, C_H))
ord_df = BS.copy()
ord_df["_ord"] = ord_df["spearman"].rank(ascending=False, method="first",
                                         na_option="bottom")
ord_df = ord_df.sort_values("_ord")
heat = np.full((len(ord_df), 3), np.nan)
for ci, s in enumerate(ORDER):
    heat[:, ci] = RHO[s].reindex(ord_df.index).to_numpy(dtype=float)
cmap = plt.get_cmap("RdBu_r").copy()
cmap.set_bad("#D9D9D9")
im = axC.imshow(np.ma.masked_invalid(heat), aspect="auto",
                interpolation="nearest", cmap=cmap,
                norm=TwoSlopeNorm(vmin=-0.4, vcenter=0.0, vmax=0.65))
axC.set_xticks(range(3))
axC.set_xticklabels(["Breast\n(primary)", "Cervical\n(secondary)",
                     "CRC\n(secondary)"], fontsize=5.7)
axC.xaxis.tick_top()
axC.tick_params(axis="x", pad=2, length=0)
axC.set_yticks([0, 9, 19, 29, 39, 49, 59, 68])
axC.set_yticklabels([1, 10, 20, 30, 40, 50, 60, len(ALL_PATHWAYS)], fontsize=5.2)
axC.set_ylabel(f"{len(ALL_PATHWAYS)} pathways, ordered by breast ρ", fontsize=6.0, labelpad=1.5)
axC.tick_params(axis="y", pad=1.5, length=1.5)
for sp in axC.spines.values():
    sp.set_linewidth(0.4)
# mark steroid and nitrogen
row_index = {p: i for i, p in enumerate(ord_df.index)}
for pname, disp, dx, dy in [
        ("Steroid biosynthesis", "Steroid", 0.0, 0.0),
        ("Nitrogen metabolism", "Nitrogen", 0.0, 0.0)]:
    ri = row_index[pname]
    axC.annotate(disp, xy=(2.44, ri), xytext=(2.78, ri),
                 fontsize=4.6, ha="left", va="center",
                 arrowprops=dict(arrowstyle="-", lw=0.45, color="0.25"),
                 annotation_clip=False)
caxC = fig.add_axes(rect(C_X0, 10.2, 28.0, 2.2))
cbC = fig.colorbar(im, cax=caxC, orientation="horizontal")
cbC.set_label("Spearman ρ", fontsize=5.4, labelpad=1.2)
cbC.ax.tick_params(labelsize=4.8, pad=1.0)
cbC.outline.set_linewidth(0.4)
title(axC, "Pathway × sample correlation", pad=9)
panel_letter(10.0, 100.5, "C")

# ================================================================== D
# D1 residual SD / measured SD vs 1/sqrt(overlap genes)
D_X0, D_W = 76.0, 42.0
axD1 = fig.add_axes(rect(D_X0, 56.0, D_W, 35.0))
for s in ORDER:
    m = MET[s]
    m = m[m["measurable"]]
    x = 1.0 / np.sqrt(m["n_overlap_genes"].to_numpy(float))
    y = m["resid_sd_raw"].to_numpy(float) / m["measured_sd"].to_numpy(float)
    axD1.scatter(x, y, s=5.0, color=SAMPLES[s]["color"],
                 marker=SAMPLES[s]["marker"], alpha=0.62, linewidths=0,
                 label=s)
axD1.axhline(1.0, color="k", lw=0.6, ls="--")
axD1.text(0.085, 1.03, "ratio = 1", fontsize=4.9, ha="left", va="bottom",
          bbox=dict(facecolor="white", edgecolor="none", alpha=0.80, pad=0.8))
axD1.set_xlim(0.08, 0.47)
axD1.set_ylim(0.75, 3.05)
axD1.set_xlabel("1/√(overlap genes)", fontsize=6.2, labelpad=1.5)
axD1.set_ylabel("residual SD /\nmeasured SD", fontsize=6.2, labelpad=1.5)
axD1.tick_params(labelsize=5.6, pad=1.5)
for sp in ["top", "right"]:
    axD1.spines[sp].set_visible(False)
axD1.text(0.975, 0.965, "median ratio", transform=axD1.transAxes,
          fontsize=4.8, va="top", ha="right",
          bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.2))
for i, s in enumerate(ORDER):
    m = MET[s][MET[s]["measurable"]]
    rr = (m["resid_sd_raw"] / m["measured_sd"]).median()
    axD1.text(0.975, 0.895 - i * 0.075, f"{s} {rr:.2f}",
              transform=axD1.transAxes, fontsize=4.8, va="top", ha="right",
              color=SAMPLES[s]["color"])
title(axD1, "Error-to-signal vs pathway size", pad=2.5)
panel_letter(72.0, 98.5, "D")

# D2 off-diagonal residual correlation distribution
axD2 = fig.add_axes(rect(D_X0, 18.0, D_W, 29.0))
corr_stats = {}
for s in ORDER:
    z = np.load(os.path.join(AP, SAMPLES[s]["resid"]), allow_pickle=True)
    R = z["residual_corr"]
    iu = np.triu_indices_from(R, 1)
    vals = R[iu]
    corr_stats[s] = dict(n=len(vals), mean=float(vals.mean()),
                         lo=float(np.percentile(vals, 2.5)),
                         hi=float(np.percentile(vals, 97.5)))
    axD2.hist(vals, bins=np.linspace(-0.62, 0.95, 64), density=True,
              histtype="step", lw=0.7, color=SAMPLES[s]["color"],
              label=f"{s} {vals.mean():.2f}")
    axD2.axvline(vals.mean(), color=SAMPLES[s]["color"], lw=0.5, ls=":")
axD2.set_xlim(-0.62, 0.95)
axD2.set_xlabel("off-diagonal residual correlation", fontsize=6.2,
                labelpad=1.5)
axD2.set_ylabel("density", fontsize=6.2, labelpad=1.5)
axD2.tick_params(labelsize=5.6, pad=1.5)
for sp in ["top", "right"]:
    axD2.spines[sp].set_visible(False)
axD2.legend(loc="upper right", fontsize=4.6, frameon=False, title="mean",
            title_fontsize=4.6, handlelength=1.0, handletextpad=0.3,
            borderpad=0.1, labelspacing=0.2)
title(axD2, "Residual correlation (off-diagonal)", pad=3, size=7.6)

# ================================================================== E
E_X0, E_W = 128.0, 42.0
axE = fig.add_axes(rect(E_X0, 56.0, E_W, 35.0))
E = pd.DataFrame({"breast": RHO["Breast"],
                  "secondary": RHO[["Cervical", "CRC"]].mean(axis=1)}).dropna()
E["tier"] = TIER.reindex(E.index)
E["color"] = E["tier"].map(TIER_COL)
for t in ["not_supported", "secondary_only", "breast_only", "replicated"]:
    d = E[E["tier"] == t]
    if len(d):
        axE.scatter(d["breast"], d["secondary"], s=7.5, color=TIER_COL[t],
                    alpha=0.85, linewidths=0, zorder=3)
axE.axvline(0.3, color="0.45", lw=0.55, ls="--")
axE.axhline(0.3, color="0.45", lw=0.55, ls="--")
axE.set_xlim(-0.34, 0.70)
axE.set_ylim(-0.25, 0.55)
axE.set_xlabel("breast ρ", fontsize=6.2, labelpad=1.5)
axE.set_ylabel("mean cervical/CRC ρ", fontsize=6.2, labelpad=1.5)
axE.tick_params(labelsize=5.7, pad=1.5)
for sp in ["top", "right"]:
    axE.spines[sp].set_visible(False)
q_counts = {
    "concordant_high": int(((E.breast >= 0.3) & (E.secondary >= 0.3)).sum()),
    "secondary_high": int(((E.breast < 0.3) & (E.secondary >= 0.3)).sum()),
    "breast_high": int(((E.breast >= 0.3) & (E.secondary < 0.3)).sum()),
    "neither": int(((E.breast < 0.3) & (E.secondary < 0.3)).sum()),
}
axE.text(0.685, 0.548, f"Concordant high\nn = {q_counts['concordant_high']}",
         fontsize=4.5, ha="right", va="top", color="#00456B")
axE.text(-0.325, 0.548, f"Secondary-high\nn = {q_counts['secondary_high']}",
         fontsize=4.5, ha="left", va="top", color="#1B5E20")
axE.text(0.685, -0.240, f"Breast-high\nn = {q_counts['breast_high']}",
         fontsize=4.5, ha="right", va="bottom", color="#8A3A00")
axE.text(-0.325, -0.240, f"Neither high\nn = {q_counts['neither']}",
         fontsize=4.5, ha="left", va="bottom", color="#555555")
LAB = {
    "Steroid biosynthesis": ((0.685, 0.438), "Steroid biosynthesis", "right"),
    "Nitrogen metabolism": ((0.315, 0.070), "Nitrogen metabolism", "left"),
    "Pentose and glucuronate interconversions": ((0.690, -0.065),
                                                 "Pentose–glucuronate", "right"),
    "Inositol phosphate metabolism": ((-0.125, -0.135),
                                      "Inositol phosphate", "left"),
    "Glutathione metabolism": ((0.025, 0.445), "Glutathione", "left"),
}
for pname, (xytext, disp, ha) in LAB.items():
    if pname in E.index:
        axE.annotate(disp, (E.loc[pname, "breast"], E.loc[pname, "secondary"]),
                     xytext=xytext, textcoords="data", fontsize=4.6,
                     color="0.15", ha=ha, va="center",
                     bbox=dict(facecolor="white", edgecolor="none",
                               alpha=0.65, pad=0.4),
                     arrowprops=dict(arrowstyle="-", lw=0.4, color="0.35",
                                     shrinkA=0, shrinkB=1))
title(axE, "Cross-sample consistency", pad=3)
panel_letter(126.0, 98.5, "E")

# ================================================================== F
axF = fig.add_axes(rect(137.0, 17.0, 33.0, 28.0))
n_rep = int((TIER == "replicated").sum())
n_bo = int((TIER == "breast_only").sum())
n_so = int(SECONDARY_ONLY.sum())
n_none = int(NONE_HIGH.sum())
n_ns = n_so + n_none
ypos = [2, 1, 0]
axF.barh(ypos[0], n_rep, height=0.58, color=TIER_COL["replicated"], lw=0)
axF.barh(ypos[1], n_bo, height=0.58, color=TIER_COL["breast_only"], lw=0)
axF.barh(ypos[2], n_none, height=0.58, color=TIER_COL["not_supported"], lw=0)
axF.barh(ypos[2], n_so, left=n_none, height=0.58,
         color="#C8C8C8", lw=0.4, edgecolor="white")
axF.set_yticks(ypos)
axF.set_yticklabels(["Replicated\n≥2 samples ≥ 0.3",
                     "Breast-only\nbreast only",
                     "Not supported"], fontsize=4.6)
axF.set_xlim(0, 66)
axF.set_ylim(-0.55, 2.55)
axF.set_xticks([0, 20, 40, 60])
axF.tick_params(axis="x", labelsize=5.4, pad=1.2)
axF.tick_params(axis="y", length=0, pad=2.2)
for sp in ["top", "right"]:
    axF.spines[sp].set_visible(False)
axF.text(n_rep + 1.2, ypos[0], str(n_rep), fontsize=5.6, va="center",
         fontweight="bold", color=TIER_COL["replicated"])
axF.text(n_bo + 1.2, ypos[1], str(n_bo), fontsize=5.6, va="center",
         fontweight="bold", color=TIER_COL["breast_only"])
axF.text(n_none / 2, ypos[2], str(n_none), fontsize=5.0, va="center",
         ha="center", color="white")
axF.text(n_none + n_so / 2, ypos[2], str(n_so), fontsize=4.8, va="center",
         ha="center", color="0.25")
axF.text(n_ns + 1.2, ypos[2], str(n_ns), fontsize=5.6, va="center",
         fontweight="bold", color="0.35")
title(axF, f"Evidence tiers (n = {len(ALL_PATHWAYS)} pathways)", pad=3, size=7.6)
panel_letter(134.5, 52.5, "F")
fig.text(fx(128.0), fy(12.3),
         f"Not supported: {n_none} none + {n_so} one secondary only",
         fontsize=4.6, ha="left", va="bottom", color="0.35")

fig.savefig(OUT_PNG, dpi=300, facecolor="white", edgecolor="none")
fig.savefig(OUT_PDF, dpi=300, facecolor="white", edgecolor="none")

# console summary for QA
print(json.dumps({
    "median_pathway": median_path,
    "median_rho_breast": round(float(median_rho), 4),
    "n_measurable_breast": int(BS["measurable"].sum()),
    "frac_ci_gt0": round(frac_ci, 4),
    "frac_rho_gt0p3": round(frac_gt3, 4),
    "frac_rho_gt0": round(frac_pos, 4),
    "tiers": {"replicated": n_rep, "breast_only": n_bo,
              "secondary_only": n_so, "none_high": n_none,
              "not_supported_total": n_ns},
    "quadrants": q_counts,
    "nitrogen_rank": int(row_index["Nitrogen metabolism"] + 1),
    "steroid_rank": int(row_index["Steroid biosynthesis"] + 1),
    "corr_stats": corr_stats,
}, indent=1))
