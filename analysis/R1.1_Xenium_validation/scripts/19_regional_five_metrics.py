#!/usr/bin/env python3
"""Regional five-metric stratification for RNA, protein and coupling.

For each of the 16 spatial bins (4 x 4), compute the same five metrics used
globally (top-quartile accuracy/sensitivity/specificity/F1 and PAS), using
the global per-gene/channel thresholds and z-scores, then take the median
across genes/channels. For coupling, positive coupling is local r > 0.1.

Outputs:
  results/regional_five_metrics.csv
  results/regional_five_metrics_global.csv
"""
import os
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, recall_score, f1_score,
                             confusion_matrix)

ROOT = "/path/to/histoviriomics/analysis/R1.1_Xenium_validation"
RES = os.path.join(ROOT, "results")
METRICS = ["accuracy", "sensitivity", "specificity", "f1", "pas"]


def region_metrics(yt, yp, bins, modality):
    rows = []
    for b in range(16):
        sel = bins == b
        if sel.sum() < 100:
            continue
        vals = {k: [] for k in METRICS}
        for j in range(yt.shape[1]):
            t, p = yt[:, j], yp[:, j]
            if t.std() < 1e-9 or p.std() < 1e-9:
                continue
            # global thresholds, exactly as in the global per-unit metrics
            bt = (t > np.quantile(t, 0.75)).astype(int)
            bp = (p > np.quantile(p, 0.75)).astype(int)
            tn, fp, fn, tp = confusion_matrix(
                bt[sel], bp[sel], labels=[0, 1]).ravel()
            vals["accuracy"].append(accuracy_score(bt[sel], bp[sel]))
            vals["sensitivity"].append(
                recall_score(bt[sel], bp[sel], zero_division=0))
            vals["specificity"].append(
                tn / (tn + fp) if (tn + fp) else np.nan)
            vals["f1"].append(f1_score(bt[sel], bp[sel], zero_division=0))
            zt = (t - t.mean()) / (t.std() + 1e-9)
            zp = (p - p.mean()) / (p.std() + 1e-9)
            vals["pas"].append(float(np.mean(np.abs(zp[sel] - zt[sel]) > 2)))
        rows.append(dict(modality=modality, bin=b,
                         y_region=b // 4 + 1, x_region=b % 4 + 1,
                         n_spots=int(sel.sum()), n_units=len(vals["accuracy"]),
                         **{k: float(np.nanmedian(v)) for k, v in vals.items()}))
    return pd.DataFrame(rows)


def coupling_region_metrics(bins, modality="Coupling"):
    """Same five metrics for positive coupling (local r > 0.1) per region."""
    pairs = pd.read_csv(os.path.join(RES, "coupling_per_pair.csv"))
    rows = []
    for b in range(16):
        sel = bins == b
        vals = {k: [] for k in METRICS}
        for _, r in pairs.iterrows():
            f = os.path.join(RES, f"coupling_{r.protein}_{r.gene}.npz")
            if not os.path.exists(f):
                continue
            z = np.load(f, allow_pickle=True)
            rp, rm = z["r_pred"], z["r_meas"]
            ok = np.isfinite(rp) & np.isfinite(rm)
            if ok.sum() < 100:
                continue
            zp = (rp - rp[ok].mean()) / (rp[ok].std() + 1e-9)
            zm = (rm - rm[ok].mean()) / (rm[ok].std() + 1e-9)
            m = sel & ok
            if m.sum() < 30:
                continue
            bt = (rm[m] > 0.1).astype(int)
            bp = (rp[m] > 0.1).astype(int)
            tn, fp, fn, tp = confusion_matrix(bt, bp, labels=[0, 1]).ravel()
            vals["accuracy"].append(accuracy_score(bt, bp))
            vals["sensitivity"].append(
                recall_score(bt, bp, zero_division=0))
            vals["specificity"].append(
                tn / (tn + fp) if (tn + fp) else np.nan)
            vals["f1"].append(f1_score(bt, bp, zero_division=0))
            vals["pas"].append(float(np.mean(np.abs(zp[m] - zm[m]) > 2)))
        rows.append(dict(modality=modality, bin=b,
                         y_region=b // 4 + 1, x_region=b % 4 + 1,
                         n_spots=int(sel.sum()), n_units=len(vals["accuracy"]),
                         **{k: float(np.nanmedian(v)) for k, v in vals.items()}))
    return pd.DataFrame(rows)


def main():
    zr = np.load(os.path.join(RES, "rna_plot_arrays.npz"), allow_pickle=True)
    bins = zr["bins"]
    rna = region_metrics(zr["y_true"], zr["y_pred"], bins, "RNA")

    zp = np.load(os.path.join(RES, "protein_plot_arrays.npz"),
                 allow_pickle=True)
    prot = region_metrics(zp["yt"], zp["yp"], bins, "Protein")
    coup = coupling_region_metrics(bins)

    out = pd.concat([rna, prot, coup], ignore_index=True)
    out.to_csv(os.path.join(RES, "regional_five_metrics.csv"), index=False)

    # global medians for the figure headers
    rg = pd.read_csv(os.path.join(RES, "per_gene_rna_metrics.csv"))
    pg = pd.read_csv(os.path.join(RES, "per_protein_metrics_official.csv"))
    grows = []
    cg = pd.read_csv(os.path.join(RES, "coupling_per_pair_binary.csv"))
    for modality, df in [("RNA", rg), ("Protein", pg), ("Coupling", cg)]:
        rec = dict(modality=modality, n_units=len(df))
        for m in METRICS:
            rec[m] = float(df[m].median())
        grows.append(rec)
    gl = pd.DataFrame(grows)
    gl.to_csv(os.path.join(RES, "regional_five_metrics_global.csv"),
              index=False)
    print(out.round(3).to_string(index=False))
    print(gl.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
