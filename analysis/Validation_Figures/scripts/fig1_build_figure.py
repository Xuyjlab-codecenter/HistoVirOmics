#!/usr/bin/env python3
"""Build Validation Figure 1 (gene/RNA validation) at exactly 180 x 240 mm.

Reads ONLY the Fig1_*.csv files in source_data/ for every plotted estimate.
Style follows VALIDATION_MASTER_PLAN.md sections 2.1-2.4:
  Liberation Sans, 6.8 pt base (min 5.5), pdf.fonttype/ps.fonttype 42,
  0.55 pt spines, white background, bold 9.5 pt panel letters,
  status chips using the three-label vocabulary.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

ROOT = "/path/to/histoviriomics/analysis/Validation_Figures"
SRC = os.path.join(ROOT, "source_data")
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

W, H = 180.0, 240.0          # mm
IN = 25.4
FONTSIZE = 6.8

plt.rcParams.update({
    "font.family": "Liberation Sans",
    "font.size": FONTSIZE,
    "axes.titlesize": 7.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 6.8,
    "xtick.labelsize": 6.2,
    "ytick.labelsize": 6.2,
    "legend.fontsize": 5.8,
    "axes.linewidth": 0.55,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "xtick.major.size": 2.2, "ytick.major.size": 2.2,
    "xtick.direction": "out", "ytick.direction": "out",
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.facecolor": "white", "figure.facecolor": "white",
    "axes.facecolor": "white",
    "mathtext.fontset": "custom",
    "mathtext.rm": "Liberation Sans",
    "mathtext.it": "Liberation Sans:italic",
    "mathtext.bf": "Liberation Sans:bold",
    "mathtext.cal": "Liberation Sans",
    "legend.frameon": False,
})

# colour tokens (master plan 2.3)
MCOL = {"accuracy": "#2166AC", "sensitivity": "#D6604D",
        "specificity": "#1B7837", "f1": "#8073AC", "pas": "#B2182B"}
MEAS, PRED = "#C0392B", "#2874A6"
SCOL = {"Kidney": "#C0392B", "Breast": "#E67E22",
        "Cervical": "#8E44AD", "CRC": "#7F8C8D"}
STATUS_COL = {"validated": ("#1B7837", "white"),
              "validated (top-100 only)": ("#1B7837", "white"),
              "exploratory": ("#E67E22", "black"),
              "not supported": ("#BDBDBD", "black")}


def rect(x, y, w, h):
    """mm (bottom-left origin) -> figure fraction rectangle."""
    return [x / W, y / H, w / W, h / H]


def fig_text(x, y, s, **kw):
    kw.setdefault("fontsize", 5.5)
    kw.setdefault("va", "bottom")
    kw.setdefault("ha", "left")
    return fig.text(x / W, y / H, s, **kw)


def panel_letter(x, ytop, letter):
    fig_text(x - 1.1, ytop + 0.6, letter, fontsize=9.5, fontweight="bold",
             va="bottom", ha="left")


def status_chip(xright, ytop, status):
    return
    fc, tc = STATUS_COL[status]
    fig_text(xright, ytop + 0.55, status, fontsize=5.8, ha="right",
             va="bottom", color=tc,
             bbox=dict(boxstyle="round,pad=0.28", facecolor=fc,
                       edgecolor="none", linewidth=0))


def clean(ax, left=True, bottom=True, top=False, right=False, labelsize=6.2):
    ax.spines["top"].set_visible(top)
    ax.spines["right"].set_visible(right)
    ax.spines["left"].set_visible(left)
    ax.spines["bottom"].set_visible(bottom)
    ax.tick_params(labelsize=labelsize)


# ------------------------------------------------------------------ load
# The workspace is shared with a parallel source-data builder that writes the
# same panels in long form (one row per unit x metric).  Loaders below accept
# either the long form or a one-row-per-unit wide table, so the figure is
# reproducible from whichever frozen export is present.
A = pd.read_csv(os.path.join(SRC, "Fig1_A_RNA_per_gene_metrics.csv"))
AN = pd.read_csv(os.path.join(SRC, "Fig1_A_RNA_permutation_null.csv"))
B = pd.read_csv(os.path.join(SRC, "Fig1_B_RNA_class_summary.csv"))
C = pd.read_csv(os.path.join(SRC, "Fig1_C_RNA_spatial_maps.csv"))
D = pd.read_csv(os.path.join(SRC, "Fig1_D_RNA_cross_sample.csv"))
EM = pd.read_csv(os.path.join(SRC, "Fig1_E_RNA_DE_cluster_metrics.csv"))
EL = pd.read_csv(os.path.join(SRC, "Fig1_E_RNA_DE_logfc.csv"))
F = pd.read_csv(os.path.join(SRC, "Fig1_F_pathway_metrics.csv"))
FS = pd.read_csv(os.path.join(SRC, "Fig1_F_pathway_validation_summary.csv"))
Hh = pd.read_csv(os.path.join(SRC, "Fig1_H_regional_RNA_metrics.csv"))
ES_PATH = os.path.join(SRC, "Fig1_E_RNA_DE_summary.csv")

# ---- normalise panel A
if "metric" in A.columns and "value" in A.columns:
    meta = A.drop_duplicates("unit_id")[["unit_id", "gene_class"]].rename(
        columns={"unit_id": "gene"})
    aw = A.pivot_table(index="unit_id", columns="metric", values="value",
                       aggfunc="first").reset_index().rename(
                           columns={"unit_id": "gene"})
    aw = aw.merge(meta, on="gene", how="left")
    qmap = A[A.metric == "spearman"].set_index("unit_id")["q_bh"]
    aw["q_bh"] = aw["gene"].map(qmap)
    aw["n"] = int(A["n"].iloc[0])
    A = aw
A["gene_class"] = A["gene_class"].replace({"Stromal/ECM": "Stromal-ECM"}).fillna("Other")
rank = A.measured_mean_logcpm.rank(method="first", ascending=False)
A["expression_stratum"] = np.where(rank <= 50, "Top-50",
                                   np.where(rank > len(A) - 50, "Bottom-50",
                                            "Middle"))
if "null_median" not in A.columns:
    nm = AN.groupby("unit_label")["spearman"].median()
    nq = AN.groupby("unit_label")["spearman"].quantile(0.95)
    A["null_median"] = A.gene.map(nm)
    A["null_q95"] = A.gene.map(nq)

# ---- normalise panel B
if "metric" in B.columns and "value" in B.columns:
    meta = B.drop_duplicates("unit_id")[["unit_id", "group", "n"]]
    bw = B.pivot_table(index="unit_id", columns="metric", values="value",
                       aggfunc="first").reset_index()
    bw = bw.merge(meta, on="unit_id")
    bw["n_genes"] = bw["n"]
    B = bw
B = B.rename(columns={"spearman": "spearman_median", "pearson": "pearson_median",
                      "auroc": "auroc_median", "f1": "f1_median",
                      "accuracy": "accuracy_median",
                      "sensitivity": "sensitivity_median",
                      "specificity": "specificity_median",
                      "pas": "pas_median", "det_auroc": "det_auroc_median",
                      "det_f1": "det_f1_median"})
B["unit_key"] = B.unit_id.map({
    "All evaluable genes": "All",
    "Top 50 by measured expression": "Top-50",
    "Bottom 50 by measured expression": "Bottom-50",
    "Stromal/ECM": "Stromal-ECM",
    "Other genes": "Other"}).fillna(B.unit_id)

# ---- normalise panel D
if "metric" in D.columns and "value" in D.columns:
    meta = D.drop_duplicates(["sample", "subset"])[["sample", "subset", "n"]]
    dw = D.pivot_table(index=["sample", "subset"], columns="metric",
                       values="value", aggfunc="first").reset_index()
    dw = dw.merge(meta, on=["sample", "subset"])
    D = dw

# ---- normalise panel E cluster table (long form also carries "All clusters")
if "metric" in EM.columns and "value" in EM.columns:
    emw = EM.pivot_table(index="unit_id", columns="metric", values="value",
                         aggfunc="first").reset_index()
    eall = emw[emw.unit_id == "All clusters"]
    EM = emw[emw.unit_id != "All clusters"].copy()
    EM["cluster"] = EM.unit_id.astype(int)
    if len(eall):
        er = eall.iloc[0]
        ES = pd.Series({
            "logfc_spearman_median": er["logfc_spearman"],
            "logfc_pearson_median": er["logfc_pearson"],
            "sign_agreement_median": er["sign_agreement_all"],
            "direction_agreement_measured_sig_median": er["direction_agreement"],
            "jaccard_median": er["jaccard"],
            "precision_median": er["precision"],
            "recall_median": er["recall"],
            "f1_median": er["f1"]})
    else:
        ES = pd.read_csv(ES_PATH).iloc[0]
else:
    ES = pd.read_csv(ES_PATH).iloc[0]

# ---- normalise panel F
if "spearman" not in F.columns and "value" in F.columns:
    F["spearman"] = F["value"]
if "spearman_ci_lo" not in F.columns:
    F["spearman_ci_lo"] = F["ci_low"]
    F["spearman_ci_hi"] = F["ci_high"]
if "pathway" not in F.columns:
    F["pathway"] = F["unit_id"]
if "n_spots" not in F.columns:
    F["n_spots"] = F["n"]
if "measured_logFC" not in EL.columns:
    EL["measured_logFC"] = EL["logfc_measured"]
    EL["predicted_logFC"] = EL["logfc_predicted"]

# ---- QA gates: counts and headline values must match the frozen tables ----
assert len(A) == 324 and len(AN) == 32400 and len(B) == 7 and len(C) == 64008
assert len(D) == 16 and len(EM) == 4 and len(EL) == 1296
assert len(F) == 240 and len(FS) == 3 and len(Hh) == 80
med_rho = A.spearman.median()
med_f1 = A.f1.median()
med_pas = A.pas.median()
n_bh = int((A.q_bh < 0.05).sum())
null_med = A.null_median.median()
null_q95 = A.null_q95.median()
assert abs(med_rho - 0.22890249791823894) < 1e-9
assert abs(med_f1 - 0.34478880279930013) < 1e-9
assert abs(med_pas - 0.10233095863017119) < 1e-9
assert n_bh == 298
assert abs(ES.logfc_spearman_median - 0.6332034964233108) < 1e-9
assert abs(ES.f1_median - 0.7315965698318639) < 1e-9
assert abs(ES.direction_agreement_measured_sig_median - 0.8219138374578789) < 1e-9
# Drug-target panel (old G) removed 2026-12-06; no target-table gate.
hb = Hh[Hh.metric == "sensitivity"]
h_min = hb.value.min()
h_max = hb.value.max()
assert abs(h_min - 0.0704485744867179) < 1e-9
assert abs(h_max - 0.6365644490644491) < 1e-9

fig = plt.figure(figsize=(W / IN, H / IN), dpi=300)

# ================================================================== A
fA = (4, 180, 108, 52)
axA = fig.add_axes(rect(11, 180.5, 58, 44.5))
metrics4 = ["accuracy", "sensitivity", "specificity", "f1"]
mlabels = ["Acc", "Sen", "Spe", "F1"]
data4 = [A[m].values for m in metrics4]
# PAS is plotted on the same 0-1 axis after scaling by its 0.25 ceiling; the
# right-hand twin axis only carries the percent scale (no second boxplot, so
# the shared x tick labels stay intact).
data5 = data4 + [A.pas.values / 0.25]
bp = axA.boxplot(data5, positions=[1, 2, 3, 4, 5], widths=0.62,
                 patch_artist=True, showfliers=False, whis=1.5,
                 medianprops=dict(color="black", lw=0.8),
                 whiskerprops=dict(lw=0.55), capprops=dict(lw=0.55))
for patch, m in zip(bp["boxes"], metrics4 + ["pas"]):
    patch.set_facecolor(MCOL[m])
    patch.set_alpha(0.72)
    patch.set_edgecolor("black")
    patch.set_linewidth(0.45)
rng = np.random.default_rng(7)
for i, vals in enumerate(data4):
    axA.scatter(rng.normal(i + 1, 0.06, len(vals)), vals, s=1.8, c="k",
                alpha=0.13, linewidths=0, rasterized=True)
axA.scatter(rng.normal(5, 0.06, len(A)), A.pas.values / 0.25, s=1.8, c="k",
            alpha=0.13, linewidths=0, rasterized=True)
axA.set_xlim(0.4, 5.6)
axA.set_ylim(0, 1.12)
axA.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
axA.set_xticks(range(1, 6))
axA.set_xticklabels(mlabels + ["PAS"], fontsize=6.2)
axA.set_ylabel("fraction (0–1)", fontsize=6.8)
clean(axA)

axA2 = axA.twinx()
axA2.set_ylim(0, 1.0)
axA2.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
axA2.set_yticklabels(["0", "5", "10", "15", "20", "25"], fontsize=5.5)
axA2.set_ylabel("PAS (%)", fontsize=6.8, labelpad=1.0)
axA2.spines["top"].set_visible(False)
axA2.spines["left"].set_visible(False)
axA2.spines["bottom"].set_visible(False)
axA2.spines["right"].set_linewidth(0.55)
axA2.tick_params(axis="x", length=0, labelbottom=False)

for x, m, fmt in zip([1, 2, 3, 4], metrics4, ["{:.2f}", "{:.2f}", "{:.2f}", "{:.3f}"]):
    axA.text(x, 1.045, fmt.format(A[m].median()), ha="center", va="bottom",
             fontsize=5.5)
axA.text(5, 0.93, f"{med_pas*100:.1f}%", ha="center", va="bottom",
         fontsize=5.5)
axA.set_title("Per-gene RNA agreement", fontsize=7.4, loc="left", pad=2.5)

# inset: observed rho histogram + permutation null
axH = fig.add_axes(rect(76, 207.0, 36, 22.0))
axH.patch.set_alpha(0)
axH.hist(A.spearman, bins=np.linspace(-0.3, 0.7, 33), density=True,
         color=PRED, alpha=0.82, edgecolor="white", linewidth=0.3)
axH.axvline(med_rho, color=MCOL["pas"], lw=0.9, ls="--")
axH.set_xlim(-0.3, 0.7)
axH.set_xticks([-0.2, 0.0, 0.2, 0.4, 0.6])
axH.set_yticks([])
axH.set_xlabel("Spearman $\\rho$ per gene", fontsize=5.8, labelpad=1)
axH.tick_params(labelsize=5.5)
axH.text(0.03, 0.95, f"median {med_rho:.3f}", transform=axH.transAxes,
         fontsize=5.5, va="top")
for s in ["top", "right"]:
    axH.spines[s].set_visible(False)

axNull = fig.add_axes(rect(76, 192.0, 36, 9.0))
axNull.patch.set_alpha(0)
axNull.hist(AN.spearman, bins=np.linspace(-0.3, 0.7, 81), color="#BDBDBD",
            edgecolor="#6E6E6E", linewidth=0.3)
axNull.axvline(0, color="k", lw=0.6)
axNull.set_xlim(-0.3, 0.7)
axNull.set_xticks([])
axNull.set_yticks([])
axNull.tick_params(labelsize=5.5)
axNull.text(0.98, 0.90, "permutation null", transform=axNull.transAxes,
            ha="right", va="top", fontsize=5.5, color="0.30")
for s in ["top", "right"]:
    axNull.spines[s].set_visible(False)

fig_text(76, 180.8,
         f"{len(A)} genes; {int(A.n.iloc[0]):,} spots\n"
         f"{n_bh}/{len(A)} genes BH q < 0.05\n"
         f"F1 {med_f1:.3f}; PAS {med_pas*100:.1f}%\n"
         f"null median {null_med:.4f}; q95 {null_q95:.3f}",
         fontsize=5.5, linespacing=1.22)
panel_letter(fA[0], fA[1] + fA[3], "A")
status_chip(fA[0] + fA[2], fA[1] + fA[3], "validated")

# ================================================================== B
fB = (116, 180, 60, 52)
axB = fig.add_axes(rect(124, 185.5, 44, 40.5))
border = ["All", "Top-50", "Bottom-50", "Vascular", "Immune",
          "Stromal-ECM", "Other"]
bmap = B.set_index("unit_key").loc[border]
xpos = np.arange(len(border))
bcols = ["#4D4D4D", "#2166AC", "#92C5DE", "#C0392B", "#2874A6",
         "#BDBDBD", "#7F8C8D"]
axB.bar(xpos, bmap.spearman_median.values, width=0.68, color=bcols,
        alpha=0.90, edgecolor="black", linewidth=0.35)
membership = {
    "All": A,
    "Top-50": A[A.expression_stratum == "Top-50"],
    "Bottom-50": A[A.expression_stratum == "Bottom-50"],
    "Vascular": A[A.gene_class == "Vascular"],
    "Immune": A[A.gene_class == "Immune"],
    "Stromal-ECM": A[A.gene_class == "Stromal-ECM"],
    "Other": A[A.gene_class == "Other"],
}
for i, key in enumerate(border):
    vals = membership[key].spearman.values
    axB.scatter(rng.normal(i, 0.065, len(vals)), vals, s=1.6, c="k",
                alpha=0.20, linewidths=0, rasterized=True)
axB.axhline(0, color="k", lw=0.55)
for i, key in enumerate(border):
    v = bmap.loc[key, "spearman_median"]
    axB.text(i, v + (0.022 if v >= 0 else -0.032), f"{v:.2f}",
             ha="center", va="bottom" if v >= 0 else "top", fontsize=5.5)
axB.set_xlim(-0.55, 6.55)
axB.set_ylim(-0.48, 0.74)
axB.set_xticks(xpos)
axB.set_xticklabels([f"{lab}\n{int(bmap.loc[k,'n'])}"
                     for k, lab in zip(border,
                                       ["All", "Top50", "Bot50", "Vasc",
                                        "Imm", "Strom", "Other"])],
                    fontsize=5.5)
axB.set_ylabel("median Spearman $\\rho$", fontsize=6.8)
clean(axB, labelsize=5.5)
axB.set_title("Gene class / expression strata", fontsize=7.4, loc="left", pad=2.5)
panel_letter(fB[0], fB[1] + fB[3], "B")
status_chip(fB[0] + fB[2], fB[1] + fB[3], "validated")

# ================================================================== C
fC = (4, 126, 116, 48)
genesC = ["CD93", "PECAM1", "VWF", "CD3E"]
rhos = A.set_index("gene").loc[genesC, "spearman"]
mapw, maph = 26.25, 26.25 / 1.97785
x0, gap = 9.0, 2.0
y_meas, y_pred = 150.5, 133.5
for k, g in enumerate(genesC):
    xk = x0 + k * (mapw + gap)
    d = C[C.unit_id == g]
    for yb, col, tag in ((y_meas, "z_measured", "measured"),
                         (y_pred, "z_predicted", "predicted")):
        axm = fig.add_axes(rect(xk, yb, mapw, maph))
        axm.scatter(d.x, d.y, c=d[col], s=0.35, marker=",", cmap="magma",
                    vmin=-2, vmax=2, rasterized=True, linewidths=0,
                    antialiased=False)
        axm.set_aspect("equal")
        axm.invert_yaxis()
        axm.set_xticks([])
        axm.set_yticks([])
        for s in axm.spines.values():
            s.set_visible(False)
    fig_text(xk + mapw / 2, y_meas + maph + 1.0,
             f"{g}  $\\rho$={rhos[g]:.2f}", fontsize=5.8, ha="center",
             va="bottom")
fig_text(6.0, y_meas + maph / 2, "measured", rotation=90, fontsize=5.8,
         ha="center", va="center")
fig_text(6.0, y_pred + maph / 2, "predicted", rotation=90, fontsize=5.8,
         ha="center", va="center")
fig_text(9, 169.0, "Representative measured vs predicted RNA", fontsize=7.4,
         fontweight="bold")
cax = fig.add_axes(rect(48, 127.8, 30, 1.9))
cb = fig.colorbar(ScalarMappable(norm=Normalize(-2, 2), cmap="magma"),
                  cax=cax, orientation="horizontal")
cb.set_label("z-score", fontsize=5.5, labelpad=1)
cb.ax.tick_params(labelsize=5.5, length=1.5, pad=1)
panel_letter(fC[0], fC[1] + fC[3], "C")
status_chip(fC[0] + fC[2], fC[1] + fC[3], "validated")

# ================================================================== D
fD = (124, 126, 52, 48)
axD = fig.add_axes(rect(131, 136, 42, 35.5))
samples = ["Kidney", "Breast", "Cervical", "CRC"]
Dx = D.set_index(["sample", "subset"])
series = [("all", "all genes", "#BDBDBD", -0.26),
          ("kidney-panel", "shared panel (~300)", "#4393C3", 0.0),
          ("top-100 var", "top-100 variable", "#C0392B", 0.26)]
for subset, lab, col, off in series:
    vals = [Dx.loc[(s, subset), "spearman"] for s in samples]
    axD.bar(np.arange(4) + off, vals, width=0.24, color=col, alpha=0.92,
            label=lab, edgecolor="black", linewidth=0.25)
    if subset == "top-100 var":
        for i, v in enumerate(vals):
            axD.text(i + off, v + 0.018, f"{v:.2f}", ha="center",
                     fontsize=5.5)
axD.set_ylim(0, 0.80)
axD.set_xlim(-0.55, 3.55)
axD.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
axD.set_xticks(range(4))
axD.set_xticklabels(["Kidney\n(Xenium)", "Breast", "Cervical", "CRC"],
                    fontsize=5.8)
axD.set_ylabel("median Spearman $\\rho$", fontsize=6.8)
clean(axD, labelsize=5.8)
axD.legend(loc="upper left", bbox_to_anchor=(-0.03, 0.90), fontsize=5.5,
           handlelength=0.9, borderaxespad=0, labelspacing=0.20,
           ncol=3, columnspacing=0.8, handletextpad=0.4,
           labels=["all genes", "shared panel", "top-100 var"])
axD.set_title("Cross-sample RNA replication", fontsize=7.4, loc="left", pad=3)
panel_letter(fD[0], fD[1] + fD[3], "D")
status_chip(fD[0] + fD[2], fD[1] + fD[3], "validated (top-100 only)")

# ================================================================== E
fE = (4, 65, 83, 55)
emap = EM.set_index("cluster")
facets = [(0, 11, 100.5), (1, 48.5, 100.5), (2, 11, 81.0), (3, 48.5, 81.0)]
lim = 2.8
for cl, xb, yb in facets:
    ax = fig.add_axes(rect(xb, yb, 34.5, 17.0))
    d = EL[EL.cluster == cl]
    ax.scatter(d.measured_logFC, d.predicted_logFC, s=1.8, c="#4D4D4D",
               alpha=0.28, linewidths=0, rasterized=True)
    ax.plot([-lim, lim], [-lim, lim], color="#7F8C8D", lw=0.55, ls="--")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xticks([-2, 0, 2])
    ax.set_yticks([-2, 0, 2])
    ax.tick_params(labelsize=5.5)
    clean(ax, labelsize=5.5)
    ax.set_title(f"Cluster {cl} (n={int(emap.loc[cl,'n_spots']):,})",
                 fontsize=6.2, loc="left", pad=1.8)
    ax.text(0.04, 0.95, f"$\\rho$={emap.loc[cl,'logfc_spearman']:.2f}",
            transform=ax.transAxes, fontsize=5.5, va="top")
    if cl in (0, 2):
        ax.set_ylabel("predicted logFC", fontsize=5.8)
    if cl == 2:
        ax.set_xlabel("measured logFC", fontsize=5.8)

axEB = fig.add_axes(rect(11, 66, 44, 9.5))
bmetrics = [("Precision", ES.precision_median, "#4393C3"),
            ("Recall", ES.recall_median, "#D6604D"),
            ("F1", ES.f1_median, "#8073AC"),
            ("Direction", ES.direction_agreement_measured_sig_median, "#1B7837")]
axEB.bar(range(4), [v for _, v, _ in bmetrics], color=[c for _, _, c in bmetrics],
         width=0.68, alpha=0.9, edgecolor="black", linewidth=0.25)
for i, (_, v, _) in enumerate(bmetrics):
    axEB.text(i, v + 0.03, f"{v:.2f}", ha="center", fontsize=5.5)
axEB.set_ylim(0, 1.0)
axEB.set_ylabel("Score", fontsize=5.8, labelpad=1.0)
axEB.set_yticks([0, 0.5, 1.0])
axEB.set_xticks(range(4))
axEB.set_xticklabels([b[0] for b in bmetrics], fontsize=5.5)
axEB.tick_params(axis="y", labelsize=5.5)
clean(axEB, labelsize=5.5)
fig_text(58, 68.0,
         f"logFC $\\rho$ = {ES.logfc_spearman_median:.3f}\n"
         f"F1 = {ES.f1_median:.3f}\n"
         f"direction = {ES.direction_agreement_measured_sig_median:.3f}\n"
         f"{len(EM)} clusters $\\times$ {int(EM.n_genes.iloc[0])} genes",
         fontsize=5.5, linespacing=1.25)
panel_letter(fE[0], fE[1] + fE[3], "E")
status_chip(fE[0] + fE[2], fE[1] + fE[3], "validated")

# ================================================================== F
fF = (91, 65, 85, 55)
axF = fig.add_axes(rect(99, 77, 52, 38))
cancers = ["Breast", "Cervical", "CRC"]
canc_col = {"Breast": SCOL["Breast"], "Cervical": SCOL["Cervical"],
            "CRC": SCOL["CRC"]}
fdata = [F[(F.group == c) & (F.measurable.astype(bool))].spearman.values
         for c in cancers]
bpf = axF.boxplot(fdata, positions=[1, 2, 3], widths=0.55, patch_artist=True,
                  showfliers=False, whis=1.5,
                  medianprops=dict(color="black", lw=0.8),
                  whiskerprops=dict(lw=0.55), capprops=dict(lw=0.55))
for patch, c in zip(bpf["boxes"], cancers):
    patch.set_facecolor(canc_col[c])
    patch.set_alpha(0.60)
    patch.set_edgecolor("black")
    patch.set_linewidth(0.4)
for i, vals in enumerate(fdata):
    axF.scatter(rng.normal(i + 1, 0.055, len(vals)), vals, s=2.0,
                c=canc_col[cancers[i]], alpha=0.45, linewidths=0,
                rasterized=True)
axF.axhline(0, color="k", lw=0.55)
axF.set_xlim(0.45, 3.55)
axF.set_ylim(-0.42, 0.70)
axF.set_yticks([-0.4, -0.2, 0, 0.2, 0.4, 0.6])
axF.set_xticks([1, 2, 3])
fsmap = FS.set_index("cancer")
axF.set_xticklabels([f"{c}\n{int(fsmap.loc[c,'n_pathways_measurable'])}"
                     for c in cancers], fontsize=5.8)
axF.set_ylabel("per-pathway Spearman $\\rho$ (spot)", fontsize=6.8)
clean(axF, labelsize=5.8)
axF.set_title("KEGG metabolic pathways (Atera)", fontsize=7.4, loc="left", pad=2.5)
ster = F[F.pathway.str.contains("Steroid biosynthesis", case=False, na=False)]
ster_vals = [float(ster[ster.group == c].spearman.iloc[0]) for c in cancers]
axF.plot([1, 2, 3], ster_vals, color=MCOL["pas"], lw=0.9, marker="o",
         ms=3.2, zorder=6)
axF.text(2.05, ster_vals[1] + 0.055, "Steroid biosynthesis", fontsize=5.5,
         color=MCOL["pas"], ha="center", va="bottom")
for i, c in enumerate(cancers):
    v = fsmap.loc[c, "spearman_median"]
    axF.text(i + 1, 0.655, f"{v:.3f}", ha="center", fontsize=5.5)

meds = [fsmap.loc[c, "spearman_median"] for c in cancers]
fracs = [fsmap.loc[c, "frac_ci_lo_gt_0"] for c in cancers]
pbs = [fsmap.loc[c, "pseudobulk_spearman"] for c in cancers]
ns = [int(fsmap.loc[c, "n_pathways_measurable"]) for c in cancers]
ranks = []
for c in cancers:
    dm = F[(F.group == c) & (F.measurable.astype(bool))].sort_values(
        "spearman", ascending=False).reset_index(drop=True)
    hits = dm.index[dm.pathway.str.contains("Steroid biosynthesis",
                                            case=False, na=False)]
    ranks.append(int(hits[0]) + 1)
fig_text(152, 113.5,
         "median $\\rho$\n"
         + " / ".join(f"{v:.3f}" for v in meds) + "\n"
         "CI lower > 0\n"
         + " / ".join(f"{v*100:.1f}" for v in fracs) + "%\n"
         "pseudobulk $\\rho$\n"
         + " / ".join(f"{v:.3f}" for v in pbs) + "\n"
         "n (pathways)\n"
         + " / ".join(str(v) for v in ns),
         fontsize=5.5, linespacing=1.28, va="top")
fig_text(152, 88.8,
         "Steroid biosynthesis\n"
         + " / ".join(f"{v:.3f}" for v in ster_vals)
         + "\nrank " + " / ".join(str(v) for v in ranks),
         fontsize=5.5, color=MCOL["pas"], linespacing=1.28, va="top")
fig_text(99, 67.2, "one sample per cancer; cancers not pooled",
         fontsize=5.5, color="0.30")
panel_letter(fF[0], fF[1] + fF[3], "F")
status_chip(fF[0] + fF[2], fF[1] + fF[3], "exploratory")

# ================================================================== G
fG = (4, 9, 172, 50)
metricsH = [("accuracy", "Acc", "Blues", 1.0),
            ("sensitivity", "Sen", "Blues", 1.0),
            ("specificity", "Spe", "Blues", 1.0),
            ("f1", "F1", "Blues", 1.0),
            ("pas", "PAS (%)", "OrRd", 0.2)]
blocks = [(4.0, 12.0, metricsH[0], True, True),
          (38.0, 12.0, metricsH[1], False, True),
          (72.0, 12.0, metricsH[2], False, True),
          (106.0, 12.0, metricsH[3], False, True),
          (140.0, 12.0, metricsH[4], False, True)]
for xb, yb, (metric, title, cmap_name, vmax), show_y, show_x in blocks:
    ax = fig.add_axes(rect(xb, yb, 30, 40))
    d = Hh[Hh.metric == metric]
    cmap = plt.get_cmap(cmap_name)
    norm = Normalize(0, vmax)
    for _, rr in d.iterrows():
        xr = int(rr["x_region"]) if "x_region" in d.columns else int(rr["x"])
        yr = int(rr["y_region"]) if "y_region" in d.columns else int(rr["y"])
        v = float(rr.value)
        ax.add_patch(Rectangle((xr - 1, 4 - yr), 1, 1, facecolor=cmap(norm(v)),
                               edgecolor="white", linewidth=0.7))
        if metric == "pas":
            txt = f"{v*100:.0f}"
            tc = "white" if v > 0.12 else "black"
        else:
            txt = f"{v:.2f}"
            tc = "white" if v > 0.62 else "black"
        ax.text(xr - 0.5, 4 - yr + 0.5, txt, ha="center", va="center",
                fontsize=5.5, color=tc)
    ax.set_xlim(-0.5 if show_y else 0, 4)
    ax.set_ylim(-0.35 if show_x else 0, 4.45)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.text(2, 4.12, title, ha="center", va="bottom", fontsize=5.8,
            fontweight="bold")
    if show_x:
        for xr in range(1, 5):
            ax.text(xr - 0.5, -0.12, str(xr), ha="center", va="top",
                    fontsize=5.5)
    if show_y:
        for yr in range(1, 5):
            ax.text(-0.10, 4 - yr + 0.5, str(yr), ha="right", va="center",
                    fontsize=5.5)

# legend strip below the heatmaps
cax1 = fig.add_axes(rect(4, 3.0, 30.0, 1.5))
cb1 = fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap="Blues"),
                   cax=cax1, orientation="horizontal")
cb1.set_ticks([])
fig_text(4, 5.0, "classification 0–1 (blue)", fontsize=5.5)
cax2 = fig.add_axes(rect(38, 3.0, 30.0, 1.5))
cb2 = fig.colorbar(ScalarMappable(norm=Normalize(0, 0.2), cmap="OrRd"),
                   cax=cax2, orientation="horizontal")
cb2.set_ticks([])
fig_text(38, 5.0, "PAS 0–20% (orange)", fontsize=5.5)
hs = Hh[Hh.metric == "sensitivity"].sort_values("value")
hrow = hs.iloc[0]
fig_text(76, 3.0,
         f"lowest Sen {h_min:.2f} (y{int(hrow['y_region'])},x{int(hrow['x_region'])}); max Sen {h_max:.2f}",
         fontsize=5.5, color=MCOL["pas"], linespacing=1.25)
fig_text(4, 56.6, "Regional RNA metrics (4×4 equal-area bins)",
         fontsize=7.4, fontweight="bold")
panel_letter(4, 59, "G")
status_chip(176, 59, "exploratory")

# ------------------------------------------------------------------ save
png = os.path.join(FIG, "Validation_Fig1_RNA_gene_target_DEG_pathway.png")
pdf = os.path.join(FIG, "Validation_Fig1_RNA_gene_target_DEG_pathway.pdf")
fig.savefig(png, dpi=600)
fig.savefig(pdf, dpi=600)
print("saved", png)
print("saved", pdf)
print("figure size in:", fig.get_size_inches(), "=>", fig.get_size_inches() * 25.4, "mm")
