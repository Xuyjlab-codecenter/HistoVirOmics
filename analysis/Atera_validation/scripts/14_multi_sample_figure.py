#!/usr/bin/env python3
"""Cross-sample comparison: kidney Xenium + all processed Atera cancers."""
import glob
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

ROOT = "/path/to/histoviriomics/analysis"
K = os.path.join(ROOT, "R1.1_Xenium_validation", "results")
A = os.path.join(ROOT, "Atera_validation")
RES = os.path.join(A, "results")
FIG = os.path.join(A, "figures")

# label, per-gene csv, plot-array npz (None for kidney -> uses kidney npz)
SAMPLES = [
    ("Kidney\n(Xenium)", os.path.join(K, "per_gene_rna_metrics.csv"),
     os.path.join(K, "rna_plot_arrays.npz"), "#C0392B"),
    ("Breast\n(Atera)", os.path.join(RES, "WTA_Preview_FFPE_Breast_Cancer_per_gene_rna_metrics.csv"),
     os.path.join(RES, "WTA_Preview_FFPE_Breast_Cancer_plot_arrays.npz"), "#2874A6"),
    ("Cervical\n(Atera)", os.path.join(RES, "WTA_Preview_FFPE_Cervical_Cancer_per_gene_rna_metrics.csv"),
     os.path.join(RES, "WTA_Preview_FFPE_Cervical_Cancer_plot_arrays.npz"), "#1F8A70"),
    ("CRC\n(Atera)", os.path.join(RES, "Atera_CRC_per_gene_rna_metrics.csv"),
     os.path.join(RES, "Atera_CRC_plot_arrays.npz"), "#D68910"),
]

# fall back to the breast per-gene file produced by 03b if the renamed one is absent
if not os.path.exists(SAMPLES[1][1]):
    SAMPLES[1] = (SAMPLES[1][0], os.path.join(RES, "atera_per_gene_rna_metrics.csv"),
                  os.path.join(RES, "atera_plot_arrays.npz"), SAMPLES[1][3])


def load_sample(row):
    label, csv, npz, color = row
    d = pd.read_csv(csv)
    z = np.load(npz, allow_pickle=True)
    genes = z["genes"].astype(str)
    var = z["y_true"].var(0)
    vmap = dict(zip(genes, var))
    d["variance"] = d.gene.map(vmap)
    return label, d, color


def subset(d, n):
    if n >= len(d):
        return d
    return d.nlargest(n, "variance")


def metric_row(name, d, subset_name):
    return dict(sample=name, subset=subset_name, n_genes=len(d),
                spearman=d.spearman.median(),
                accuracy=d.accuracy.median(), sensitivity=d.sensitivity.median(),
                specificity=d.specificity.median(), f1=d.f1.median(),
                pas=d.pas.median(), auroc=d.auroc.median())


def main():
    data = [load_sample(s) for s in SAMPLES]
    kidney_genes = set(data[0][1].gene)

    rows = []
    for label, d, _ in data:
        name = label.split("\n")[0]
        rows.append(metric_row(name, d, "all"))
        rows.append(metric_row(name, d[d.gene.isin(kidney_genes)], "kidney-panel"))
        rows.append(metric_row(name, subset(d, 100), "top-100 var"))
        rows.append(metric_row(name, subset(d, 500), "top-500 var"))
    summ = pd.DataFrame(rows)
    summ.to_csv(os.path.join(RES, "atera_multi_sample_summary.csv"), index=False)
    print(summ.round(3).to_string(index=False), flush=True)

    plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(11.4, 7.6), dpi=300)
    gs = GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.36)

    def boxes(ax, n, title):
        vals, labs, cols = [], [], []
        for label, d, c in data:
            vals.append(subset(d, n).spearman.values)
            labs.append(label)
            cols.append(c)
        bp = ax.boxplot(vals, tick_labels=labs, patch_artist=True, showfliers=False,
                        widths=0.6)
        for p, c in zip(bp["boxes"], cols):
            p.set_facecolor(c); p.set_alpha(0.85); p.set_edgecolor("k")
            p.set_linewidth(0.5)
        for i, v in enumerate(vals):
            ax.scatter(np.random.default_rng(i).normal(i + 1, 0.07, len(v)), v,
                       s=1.5, c="k", alpha=0.12, linewidths=0)
        ax.axhline(0, color="k", lw=0.4)
        ax.set_ylim(-0.7, 0.95)
        ax.set_ylabel("Spearman $\\rho$")
        ax.set_title(title, fontsize=9, loc="left", fontweight="bold")
        ax.tick_params(axis="x", labelsize=6.2)
        for i, v in enumerate(vals):
            ax.text(i + 1, 0.90, f"{np.median(v):.2f}", ha="center",
                    fontsize=6, fontweight="bold")

    boxes(fig.add_subplot(gs[0, 0]), 10 ** 9, "A  All evaluable genes")
    boxes(fig.add_subplot(gs[0, 1]), 500, "B  Top-500 variable genes")

    # heatmap of five metrics: sample x (all, top-500)
    ax = fig.add_subplot(gs[0, 2])
    metrics = ["accuracy", "sensitivity", "specificity", "f1", "pas"]
    mlabels = ["Acc", "Sen", "Spe", "F1", "PAS"]
    hm_rows, hm_labels = [], []
    for label, d, _ in data:
        name = label.split("\n")[0]
        for sub, dd in [("all", d), ("top500", subset(d, 500))]:
            r = [dd[m].median() for m in metrics]
            hm_rows.append(r)
            hm_labels.append(f"{name} {sub}" + ("*" if name == "Kidney" and sub == "top500" else ""))
    H = np.array(hm_rows)
    im = ax.imshow(H, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(metrics))); ax.set_xticklabels(mlabels, fontsize=6.5)
    ax.set_yticks(range(len(hm_labels))); ax.set_yticklabels(hm_labels, fontsize=5.6)
    for i in range(H.shape[0]):
        for j in range(H.shape[1]):
            ax.text(j, i, f"{H[i,j]:.2f}", ha="center", va="center", fontsize=5,
                    color="white" if H[i, j] > 0.55 else "k")
    ax.set_title("C  Five metrics (*kidney n=324)", fontsize=9, loc="left",
                 fontweight="bold")
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.ax.tick_params(labelsize=5)

    # median rho by subset
    ax = fig.add_subplot(gs[1, 0])
    subsets = ["all", "kidney-panel", "top-100 var", "top-500 var"]
    x = np.arange(len(subsets)); w = 0.2
    for k, (label, d, c) in enumerate(data):
        name = label.split("\n")[0]
        vals = [summ[(summ["sample"] == name) & (summ.subset == s)].spearman.iloc[0]
                for s in subsets]
        ax.bar(x + (k - 1.5) * w, vals, w, label=name, color=c,
               edgecolor="k", linewidth=0.3)
    ax.set_xticks(x); ax.set_xticklabels(["all", "kidney\npanel", "top-100", "top-500"],
                                        fontsize=6.5)
    ax.set_ylabel("median Spearman $\\rho$")
    ax.set_title("D  Gene-subset sensitivity (kidney n=324)", fontsize=9,
                 loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=5.6, ncol=2)
    ax.set_ylim(0, 0.72)

    # cross-sample gene-level reproducibility
    for k, idx in enumerate([2, 3]):
        ax = fig.add_subplot(gs[1, 1 + k])
        base = data[1][1][["gene", "spearman"]]
        other = data[idx][1][["gene", "spearman"]]
        m = base.merge(other, on="gene", suffixes=("_breast", "_other"))
        if len(m) == 0:
            ax.axis("off"); continue
        ax.scatter(m.spearman_breast, m.spearman_other, s=3, alpha=0.25,
                   c=data[idx][2], linewidths=0)
        rr = np.corrcoef(m.spearman_breast, m.spearman_other)[0, 1]
        rho = pd.Series(m.spearman_breast).corr(pd.Series(m.spearman_other),
                                                method="spearman")
        ax.axhline(0, color="k", lw=0.3); ax.axvline(0, color="k", lw=0.3)
        ax.set_xlim(-0.8, 0.95); ax.set_ylim(-0.8, 0.95)
        ax.set_xlabel("Breast $\\rho$ (per gene)", fontsize=6.5)
        ax.set_ylabel(f"{data[idx][0].split(chr(10))[0]} $\\rho$", fontsize=6.5)
        ax.text(0.03, 0.95, f"n={len(m):,}\nPearson r={rr:.2f}\nSpearman={rho:.2f}",
                transform=ax.transAxes, va="top", fontsize=6)
        ax.set_title(f"{'E' if k == 0 else 'F'}  Gene-level concordance",
                     fontsize=9, loc="left", fontweight="bold")

    fig.savefig(os.path.join(FIG, "atera_multi_sample_validation.png"),
                bbox_inches="tight")
    fig.savefig(os.path.join(FIG, "atera_multi_sample_validation.pdf"),
                bbox_inches="tight")
    print("saved figure", flush=True)


if __name__ == "__main__":
    main()
