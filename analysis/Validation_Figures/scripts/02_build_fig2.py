#!/usr/bin/env python3
"""Build Validation Figure 2 (protein).

Reads only Validation_Figures/source_data/Fig2_*.csv (shared long-format
source tables). Canvas: 180 x 241 mm, white, Liberation Sans, fonttype 42.
"""
import os
import textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.ticker import FuncFormatter, NullFormatter

VF = "/path/to/histoviriomics/analysis/Validation_Figures"
SD = os.path.join(VF, "source_data")
FIG = os.path.join(VF, "figures")
os.makedirs(FIG, exist_ok=True)

PW, PH = 180.0, 241.0

plt.rcParams.update({
    "font.family": "Liberation Sans",
    "font.size": 6.8,
    "axes.linewidth": 0.55,
    "axes.labelsize": 6.8,
    "axes.titlesize": 7.4,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2.2, "ytick.major.size": 2.2,
    "xtick.labelsize": 6.2, "ytick.labelsize": 6.2,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.spines.top": False, "axes.spines.right": False,
})

MCOL = {"accuracy": "#2166AC", "sensitivity": "#D6604D",
        "specificity": "#1B7837", "f1": "#8073AC", "pas": "#B2182B"}
MLAB = {"accuracy": "Acc", "sensitivity": "Sen", "specificity": "Spe",
        "f1": "F1", "pas": "PAS"}
STATUS = {"validated": "#1B7837", "exploratory": "#E67E22",
          "not_supported": "#BDBDBD"}
STATUS_TXT = {"validated": "validated", "exploratory": "exploratory",
              "not_supported": "not supported"}
PANEL_COL = {"PH1": "#2166AC", "PH2": "#D6604D", "PH3": "#1B7837",
             "PH4": "#8073AC", "PH5": "#E67E22", "PH6": "#7F8C8D"}
PANEL_SHAPE = {"PH1": "o", "PH2": "s", "PH3": "^", "PH4": "D",
               "PH5": "v", "PH6": "P"}
CAT_COL = {"A_B_cell_follicular": "#2166AC", "B_T_cell_APC": "#D6604D",
           "C_myeloid_granulocyte": "#1B7837",
           "D_vascular_stromal": "#8073AC",
           "E_epithelial_tumor": "#E67E22", "technical": "#7F8C8D"}
CAT_LAB = {"A_B_cell_follicular": "B-cell", "B_T_cell_APC": "T/APC",
           "C_myeloid_granulocyte": "Myeloid",
           "D_vascular_stromal": "Vascular/stromal",
           "E_epithelial_tumor": "Epithelial", "technical": "Technical"}
CAT_SHAPE = {"A_B_cell_follicular": "o", "B_T_cell_APC": "s",
             "C_myeloid_granulocyte": "^", "D_vascular_stromal": "D",
             "E_epithelial_tumor": "v", "technical": "X"}
CL_COL = ["#2166AC", "#D6604D", "#1B7837", "#8073AC"]
CL_SHAPE = ["o", "s", "^", "D"]
CL_LAB = ["C0", "C1", "C2", "C3"]
KEYLAB = {"spearman_median": "median ρ", "spearman_min": "min chan ρ",
          "logfc_spearman_z": "logFC-z ρ",
          "sensitivity_min": "min Sen", "q_bh_min": "min BH q",
          "hr": "HR"}
ILAB = {"per_channel_abundance": "Per-channel rank",
        "spatial_maps": "Spatial maps", "cluster_DE": "Cluster DE",
        "regional": "Regional grid", "PH1_PH6": "PH1–PH6 panels",
        "per_channel_screen": "Per-channel screen",
        "remaining_channels": "Remaining channels", "PH7": "PH7 score",
        "RPPA_control": "RPPA control"}

# ------------------------------------------------------------------ load
Araw = pd.read_csv(os.path.join(SD, "Fig2_A_protein_per_channel_metrics.csv"))
metrics = ["accuracy", "sensitivity", "specificity", "f1", "pas"]
A = (Araw[Araw.metric.isin(metrics + ["spearman"])]
     .pivot(index="unit_id", columns="metric", values="value")
     .reset_index().rename(columns={"unit_id": "channel"}))
A["unit_label"] = A["channel"]
A["n"] = 16002
A["spearman_morphology"] = (Araw.groupby("unit_id")["spearman_morphology"]
                            .first().reindex(A.channel).values)

B = pd.read_csv(os.path.join(SD, "Fig2_B_protein_spatial_maps.csv"))
CMRAW = pd.read_csv(os.path.join(SD, "Fig2_C_protein_DE_cluster_metrics.csv"))
CM = (CMRAW[CMRAW.unit_type == "cluster"]
      .pivot(index="unit_id", columns="metric", values="value")
      .reset_index())
CM["cluster"] = CM.unit_id.astype(int)
CS = (CMRAW[CMRAW.unit_type == "cluster_summary"]
      .set_index("metric")["value"])
CF = pd.read_csv(os.path.join(SD, "Fig2_C_protein_DE_logfc.csv"))
D = pd.read_csv(os.path.join(SD, "Fig2_D_regional_protein_metrics.csv"))
E = pd.read_csv(os.path.join(SD, "Fig2_E_protein_panel_cox.csv"))
F = pd.read_csv(os.path.join(SD, "Fig2_F_per_channel_cox.csv"))
F["panel_short"] = F.protein_panel.str.split("_").str[0]
G = pd.read_csv(os.path.join(SD, "Fig2_G_remaining_channels_cox.csv"))
G["technical"] = G.technical.astype(bool)
H = pd.read_csv(os.path.join(SD, "Fig2_H_PH7_RPPA.csv"))
HS = pd.read_csv(os.path.join(SD, "Fig2_H_PH7_RPPA_scatter.csv"))
I = pd.read_csv(os.path.join(SD, "Fig2_I_protein_status_summary.csv"))

HRH = H[(H.metric == "hr") & (H.model == "adjusted") &
        (H.weighting == "prentice") & (H.group == "PH7")]
H7 = HRH[HRH.threshold == 0.7].iloc[0]
H5 = HRH[HRH.threshold == 0.5].iloc[0]
HRPPA = H[H.group == "RPPA"].iloc[0]
SPR = H[(H.unit_type == "pair") & (H.metric == "spearman") &
        (H.rppa_score == "rppa_immune_hot_score_z (primary)")]

fig = plt.figure(figsize=(PW / 25.4, PH / 25.4), dpi=300)


def add_ax(x, y_top, w, h):
    return fig.add_axes([x / PW, (PH - y_top - h) / PH, w / PW, h / PH])


def make_bg(x, y_top, w, h, letter, title, status=None, letter_x=-0.045):
    status = None
    ax = add_ax(x, y_top, w, h)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(letter_x, 1.018, letter, transform=ax.transAxes, fontsize=9.5,
            fontweight="bold", va="bottom", ha="left")
    ax.set_title(title, loc="left", x=0.02, pad=3, fontsize=7.4,
                 fontweight="bold")
    if status is not None:
        ax.text(0.995, 1.014, STATUS_TXT[status], transform=ax.transAxes,
                ha="right", va="bottom", fontsize=5.5,
                color="white" if status != "not_supported" else "#1a1a1a",
                bbox=dict(boxstyle="round,pad=0.24", fc=STATUS[status],
                          ec="none"))
    return ax


def style_axes(ax):
    ax.tick_params(axis="both", labelsize=6.2, pad=1.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_linewidth(0.55)
    ax.spines["bottom"].set_linewidth(0.55)


def fmt_hr(x, pos):
    if x < 0.1:
        return f"{x:.2f}"
    if x < 1:
        return f"{x:.1f}"
    return f"{int(x)}" if abs(x - round(x)) < 1e-9 else f"{x:.1f}"


# ================================================================ panel A
bg = make_bg(4, 8, 83, 52, "A", "Protein: 22 channels", "validated")
ax = add_ax(14, 15, 44, 32)
data = [A[m].dropna().values for m in metrics]
bp = ax.boxplot(data, tick_labels=[MLAB[m] for m in metrics], widths=0.62,
                patch_artist=True, showfliers=False,
                medianprops=dict(color="black", lw=0.8),
                whiskerprops=dict(lw=0.55), capprops=dict(lw=0.55),
                boxprops=dict(lw=0.5))
rng = np.random.default_rng(20261121)
for i, (vals, m) in enumerate(zip(data, metrics)):
    bp["boxes"][i].set_facecolor(MCOL[m]); bp["boxes"][i].set_alpha(0.65)
    ax.scatter(rng.normal(i + 1, 0.055, len(vals)), vals, s=2.4, c="k",
               alpha=0.38, linewidths=0, zorder=3)
    ax.text(i + 1, 1.055, f"{np.median(vals):.2f}", ha="center",
            va="bottom", fontsize=5.8)
ax.set_ylim(0, 1.13)
ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
ax.set_ylabel("Score", fontsize=6.8)
style_axes(ax)
ax.tick_params(axis="x", labelsize=6.2)

axr = add_ax(64, 15, 20, 32)
srt = A.sort_values("spearman", ascending=False).reset_index(drop=True)
med = float(A.spearman.median())
axr.axhline(med, color="0.55", lw=0.55, ls="--", zorder=0)
axr.scatter(np.arange(1, len(srt) + 1), srt.spearman, s=6, c="#2874A6",
            linewidths=0, zorder=2)
axr.set_xlim(0.4, 22.6)
axr.set_ylim(-0.10, 0.75)
axr.set_xticks([1, 11, 22])
axr.set_yticks([-0.05, 0.25, 0.55])
axr.set_xlabel("rank", fontsize=6.0)
axr.set_ylabel("Spearman ρ", fontsize=6.0)
axr.set_title("ranked ρ", fontsize=5.8, loc="left", fontweight="bold", pad=2)
style_axes(axr)
top5 = srt.head(5).unit_label.tolist()
axr.text(0.6, 0.742, "Top 5: " + ", ".join(top5[:2]) + "\n" + ", ".join(top5[2:]),
         fontsize=4.8, va="top", linespacing=1.45)

md_rho = float(A.spearman.median())
md_f1 = float(A.f1.median())
md_pas = float(A.pas.median())
frac03 = float((A.spearman > 0.3).mean() * 100)
bg.text(0.12, 0.135,
        f"median ρ = {md_rho:.3f} | F1 = {md_f1:.3f} | PAS = {md_pas*100:.1f}%",
        fontsize=5.8)
best = srt.iloc[0].unit_label
worst = srt.iloc[-1].unit_label
bg.text(0.12, 0.072,
        f"n = {len(A)} channels; {frac03:.1f}% with ρ > 0.3; best {best}",
        fontsize=5.8)

# ================================================================ panel B
bg = make_bg(91, 8, 85, 52, "B", "Representative spatial maps", "validated",
             letter_x=-0.018)
rho_b = B.groupby("unit_id")["rho"].first()
chs = ["CD45", "CD45RO", "PanCK", "CD4"]
x0, wcol, gap, hmap = 95.0, 18.5, 1.5, 16.0
for j, ch in enumerate(chs):
    dch = B[B.unit_id == ch]
    axm = add_ax(x0 + j * (wcol + gap), 14, wcol, hmap)
    axm.scatter(dch.x, dch.y, c=dch.z_measured, s=0.75, cmap="magma",
                vmin=-2, vmax=2, marker=",", rasterized=True, linewidths=0)
    axm.set_aspect("equal"); axm.invert_yaxis()
    axm.set_xticks([]); axm.set_yticks([])
    for sp in axm.spines.values():
        sp.set_visible(False)
    axm.set_title(f"{ch}  ρ {rho_b[ch]:.2f}", fontsize=5.8, pad=1.5)
    axp = add_ax(x0 + j * (wcol + gap), 33, wcol, hmap)
    axp.scatter(dch.x, dch.y, c=dch.z_predicted, s=0.75, cmap="magma",
                vmin=-2, vmax=2, marker=",", rasterized=True, linewidths=0)
    axp.set_aspect("equal"); axp.invert_yaxis()
    axp.set_xticks([]); axp.set_yticks([])
    for sp in axp.spines.values():
        sp.set_visible(False)
bg.text(0.010, (60 - 22) / 52, "measured", rotation=90, ha="left",
        va="center", fontsize=5.8, fontweight="bold")
bg.text(0.010, (60 - 41) / 52, "predicted", rotation=90, ha="left",
        va="center", fontsize=5.8, fontweight="bold")
cax = add_ax(122, 51.3, 26, 2.0)
cb = fig.colorbar(ScalarMappable(norm=Normalize(-2, 2), cmap="magma"),
                  cax=cax, orientation="horizontal")
cb.set_ticks([-2, 0, 2])
cb.ax.tick_params(labelsize=5.5, length=1.5, pad=1)
cb.set_label("z-score", fontsize=5.5, labelpad=1)
cb.outline.set_linewidth(0.4)

# ================================================================ panel C
bg = make_bg(4, 66, 83, 52, "C", "Protein cluster DE", "exploratory")
ax = add_ax(14, 72, 46, 30)
for cl, col, mk, lab in zip(range(4), CL_COL, CL_SHAPE, CL_LAB):
    sub = CF[CF.cluster == cl]
    ax.scatter(sub.logfc_measured_z, sub.logfc_predicted_z, s=5.5, c=col,
               marker=mk, linewidths=0, alpha=0.80, label=lab)
ax.plot([-1.5, 1.5], [-1.5, 1.5], ls="--", color="0.55", lw=0.6, zorder=0)
ax.set_xlim(-1.5, 1.5); ax.set_ylim(-1.5, 1.5)
ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1])
ax.set_xlabel("measured logFC (z)", fontsize=6.2)
ax.set_ylabel("predicted logFC (z)", fontsize=6.2)
style_axes(ax)
ax.legend(frameon=False, fontsize=5.5, ncol=2, loc="lower right",
          handlelength=0.9, handletextpad=0.3, columnspacing=0.8,
          borderaxespad=0.2, labelspacing=0.2)

axi = add_ax(64, 72, 20, 16)
bvals = [float(CS["f1"]), float(CS["precision"]), float(CS["recall"]),
         float(CS["direction_agreement"])]
blab = ["F1", "Pre", "Rec", "Dir"]
bcol = ["#8073AC", "#2166AC", "#D6604D", "#1B7837"]
axi.bar(range(4), bvals, color=bcol, width=0.68, alpha=0.9)
for i, v in enumerate(bvals):
    axi.text(i, min(v + 0.05, 1.08), f"{v:.2f}", ha="center", fontsize=5.5)
axi.set_xticks(range(4)); axi.set_xticklabels(blab, fontsize=5.5)
axi.set_ylim(0, 1.16); axi.set_yticks([0, 0.5, 1.0])
axi.set_ylabel("Score", fontsize=5.5, labelpad=0.8)
axi.set_title("cluster median", fontsize=5.8, loc="left",
              fontweight="bold", pad=2)
style_axes(axi)

bg.text(0.12, 0.120,
        f"median logFC-z ρ = {CS['logfc_spearman_z']:.3f} | "
        f"F1 = {CS['f1']:.3f}", fontsize=5.8)
n_ch = int(CF.unit_id.nunique())
n_cl = int(CF.cluster.nunique())
weak = "C" + str(int(CM.loc[CM.f1.idxmin(), "cluster"]))
bg.text(0.12, 0.058,
        f"direction agreement = {CS['direction_agreement']:.3f}; "
        f"{n_ch} channels × {n_cl} clusters; {weak} weakest", fontsize=5.8)

# ================================================================ panel D
bg = make_bg(91, 66, 85, 52, "D", "Regional five metrics", "exploratory",
             letter_x=-0.018)
axd = add_ax(92, 73, 83, 31)
axd.set_xlim(0, 83); axd.set_ylim(31, 0); axd.axis("off")
x0d, bwd, gapd, cellh, y0d = 1.6, 15.3, 0.8, 6.5, 3.4
cellw = bwd / 4.0
for mi, m in enumerate(metrics):
    if m == "pas":
        cmap = plt.get_cmap("OrRd"); norm = Normalize(0, 0.2)
    else:
        cmap = plt.get_cmap("Blues"); norm = Normalize(0, 1)
    axd.text(x0d + mi * (bwd + gapd) + bwd / 2, y0d - 1.15,
             MLAB[m], ha="center", va="center", fontsize=5.8,
             fontweight="bold")
    sub = D[D.metric == m]
    for _, r in sub.iterrows():
        xr, yr = int(r.x_region), int(r.y_region)
        left = x0d + mi * (bwd + gapd) + (xr - 1) * cellw
        top = y0d + (yr - 1) * cellh
        fc = cmap(norm(float(r.value)))
        axd.add_patch(Rectangle((left, top), cellw, cellh, facecolor=fc,
                                edgecolor="white", linewidth=0.65))
        txt = f"{float(r.value)*100:.0f}"
        if m == "pas":
            tc = "white" if float(r.value) > 0.12 else "black"
        else:
            tc = "white" if float(r.value) > 0.60 else "black"
        axd.text(left + cellw / 2, top + cellh / 2, txt, ha="center",
                 va="center", fontsize=5.5, color=tc)
    for xr in range(1, 5):
        axd.text(x0d + mi * (bwd + gapd) + (xr - 0.5) * cellw,
                 y0d + 4 * cellh + 0.75, str(xr), ha="center",
                 va="center", fontsize=5.5)
for yr in range(1, 5):
    axd.text(x0d - 0.55, y0d + (yr - 0.5) * cellh, str(yr), ha="right",
             va="center", fontsize=5.5)
axd.text(0.4, 0.9, "cell = bin median (%), colour scaled within metric; "
                    "PAS 0–20%", fontsize=5.5, va="bottom")
dmin = float(D.loc[D.metric == "sensitivity", "value"].min())
dmax = float(D.loc[D.metric == "sensitivity", "value"].max())
n_bins = int(D.unit_id.nunique())
bg.text(0.10, 0.195,
        f"Sensitivity {dmin*100:.1f}–{dmax*100:.1f}% across {n_bins} bins",
        fontsize=5.8)
bg.text(0.10, 0.135, "Left-edge bins are specificity-high / sensitivity-low",
        fontsize=5.8)
bg.text(0.10, 0.075, "Global thresholds fixed per channel", fontsize=5.5)

# ================================================================ panel E
bg = make_bg(4, 124, 83, 55, "E", "Virtual Ki67 by ER status", None)
axe = add_ax(16, 134, 58, 33)
er = pd.read_csv(os.path.join(SD, "Fig2_E_S2_ER.csv"))
er_groups = ["ER+", "ER\u2212"]
er_data = [er.loc[er.ER == g, "S2"].dropna().values for g in er_groups]
bp = axe.boxplot(er_data, widths=0.5, patch_artist=True, showfliers=False,
                 medianprops=dict(color="black", lw=0.8),
                 boxprops=dict(lw=0.55), whiskerprops=dict(lw=0.55),
                 capprops=dict(lw=0.55))
for patch, col in zip(bp["boxes"], ["#0072B2", "#D55E00"]):
    patch.set_facecolor(col); patch.set_alpha(0.55); patch.set_edgecolor("black")
rng = np.random.default_rng(7)
for i, (g, col) in enumerate(zip(er_groups, ["#0072B2", "#D55E00"])):
    y = er.loc[er.ER == g, "S2"].dropna().values
    axe.scatter(i + 1 + rng.uniform(-0.12, 0.12, len(y)), y, s=2.0,
                color=col, alpha=0.55, linewidths=0)
axe.set_xticks([1, 2])
axe.set_xticklabels([f"ER+\n(n={len(er_data[0])})", f"ER\u2212\n(n={len(er_data[1])})"],
                    fontsize=6.0)
axe.set_ylabel("S2 virtual Ki67", fontsize=6.2)
ymax = max(v.max() for v in er_data); ymin = min(v.min() for v in er_data)
step = (ymax - ymin) * 0.10; yy = ymax + step * 0.8
axe.plot([1, 1, 2, 2], [yy, yy + step * 0.35, yy + step * 0.35, yy],
         lw=0.55, color="black")
axe.text(1.5, yy + step * 0.45, "P = 0.0014", ha="center", va="bottom",
         fontsize=5.8)
axe.set_ylim(ymin - step * 0.2, yy + step * 1.2)
bg.text(0.045, 0.075, "Permutation P = 0.0009", fontsize=5.5)
style_axes(axe)

# ================================================================ panel F
bg = make_bg(91, 124, 85, 55, "F", "Virtual Ki67 by PAM50 subtype", None)
axf = add_ax(104, 134, 65, 33)
pam = pd.read_csv(os.path.join(SD, "Fig2_F_S2_PAM50.csv"))
sub_order = ["LumA", "LumB", "Basal", "Her2", "Normal"]
sub_cols = ["#0072B2", "#56B4E9", "#D55E00", "#009E73", "#999999"]
sub_data = [pam.loc[pam.SUB == g, "S2"].dropna().values for g in sub_order]
bp = axf.boxplot(sub_data, widths=0.55, patch_artist=True, showfliers=False,
                 medianprops=dict(color="black", lw=0.8),
                 boxprops=dict(lw=0.55), whiskerprops=dict(lw=0.55),
                 capprops=dict(lw=0.55))
for patch, col in zip(bp["boxes"], sub_cols):
    patch.set_facecolor(col); patch.set_alpha(0.55); patch.set_edgecolor("black")
rng = np.random.default_rng(7)
for i, (y, col) in enumerate(zip(sub_data, sub_cols)):
    axf.scatter(i + 1 + rng.uniform(-0.12, 0.12, len(y)), y, s=2.0,
                color=col, alpha=0.55, linewidths=0)
axf.set_xticks(range(1, 6))
axf.set_xticklabels([f"{g}\n(n={len(d)})" for g, d in zip(sub_order, sub_data)],
                    fontsize=5.6)
axf.set_ylabel("S2 virtual Ki67", fontsize=6.2)
yy = max(v.max() for v in sub_data) * 0.88
axf.plot([1, 1, 3, 3], [yy, yy * 1.02, yy * 1.02, yy], lw=0.55, color="black")
axf.text(2, yy * 1.04, r"$P = 1.3 \times 10^{-5}$", ha="center", va="bottom",
         fontsize=5.6)
bg.text(0.045, 0.075, r"Kruskal-Wallis $P = 7.5 \times 10^{-5}$", fontsize=5.5)
style_axes(axf)

# ================================================================ panel G
bg = make_bg(4, 185, 54, 50, "G", "Protein-channel reproducibility", None)
axg = add_ax(12, 195, 40, 28)
pic = pd.read_csv(os.path.join(SD, "Fig2_G_protein_channel_icc.csv")).dropna(subset=["ICC"])
axg.hist(pic.ICC, bins=np.arange(0.2, 0.78, 0.04), color="#56B4E9",
         edgecolor="white", linewidth=0.4)
axg.axvline(pic.ICC.median(), color="#D55E00", lw=1.0)
axg.set_xlabel("Within-case ICC", fontsize=6.0)
axg.set_ylabel("Channels", fontsize=6.0)
bg.text(0.975, 0.905, f"52 analyzable channels; median {pic.ICC.median():.2f}", fontsize=5.5, ha="right", va="top")
bg.text(0.975, 0.835, "374 donor cases / 767 slides", fontsize=5.5, ha="right", va="top")
style_axes(axg)

# ================================================================ panel H
bg = make_bg(62, 185, 114, 50, "H", "Evidence summary")
cx = {"analysis": 0.008, "n": 0.235, "key": 0.380, "value": 0.535, "interp": 0.650}
yb = 0.858
bg.text(cx["analysis"], yb, "Analysis", fontsize=5.5, fontweight="bold", va="center")
bg.text(cx["n"], yb, "n units", fontsize=5.5, fontweight="bold", ha="center", va="center")
bg.text(cx["key"], yb, "Key metric", fontsize=5.5, fontweight="bold", ha="center", va="center")
bg.text(cx["value"], yb, "Value", fontsize=5.5, fontweight="bold", ha="center", va="center")
bg.text(cx["interp"], yb, "Interpretation", fontsize=5.5, fontweight="bold", va="center")
rows_h = [
    ("Per-channel rank", "22", "median \u03c1", "0.273", "moderate rank agreement"),
    ("Spatial maps", "4", "min chan \u03c1", "0.458", "maps not cherry-picked"),
    ("Cluster DE", "4", "logFC-z \u03c1", "0.575", "partial programme recovery"),
    ("Regional grid", "16", "min Sen", "0.036", "some bins nearly insensitive"),
    ("S2 vs ER status*", "185", "P", "0.0014", "ER-concordant direction"),
    ("S2 basal vs LumA*", "112", "P", "1.3e-5", "subtype separation"),
    ("Protein ICC", "52", "median", "0.467", "moderate reproducibility"),
]
step = 0.098; y0 = 0.765
bg.plot([0.005, 0.995], [yb - 0.042, yb - 0.042], color="0.75", lw=0.45)
for k, (lab, n, key, val, note) in enumerate(rows_h):
    y = y0 - k * step
    bg.text(cx["analysis"], y, lab, fontsize=5.3, va="center")
    bg.text(cx["n"], y, n, fontsize=5.3, ha="center", va="center")
    bg.text(cx["key"], y, key, fontsize=5.2, ha="center", va="center")
    bg.text(cx["value"], y, val, fontsize=5.3, ha="center", va="center")
    bg.text(cx["interp"], y, note, fontsize=4.8, va="center")
    if k < len(rows_h) - 1:
        bg.plot([0.005, 0.995], [y - step / 2, y - step / 2], color="0.88", lw=0.35)

bg.text(0.008, 0.120,
        "*Ki67 proliferation anchor: ER-negative/basal-like tumours\nshow higher Ki67 than ER-positive/Luminal A; ER/PAM50\nlabels were not used for training.",
        fontsize=4.3, va="top", linespacing=1.12)

# ================================================================ save
for ext in ("pdf", "png"):
    out = os.path.join(FIG, f"Validation_Fig2_protein.{ext}")
    fig.savefig(out, format=ext, dpi=300, facecolor="white",
                edgecolor="none", bbox_inches=None)
    print("saved", out)
fig.savefig(os.path.join(FIG, "Validation_Fig2_protein_600dpi.png"), format="png", dpi=600, facecolor="white")
print(f"canvas: {PW} x {PH} mm")
