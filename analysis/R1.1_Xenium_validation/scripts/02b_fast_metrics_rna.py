#!/usr/bin/env python3
"""R1.1 step 2b (fast): per-gene RNA metrics, detection metrics, permutation
null, spatial-bin and molecular-region stratification. Vectorised where it
matters; replaces the slow loop in 02_metrics_rna.py.
"""
import json
import os
import numpy as np
import pandas as pd
import h5py
from scipy.stats import rankdata
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             accuracy_score, recall_score, precision_score,
                             f1_score, confusion_matrix)
from sklearn.cluster import KMeans

ROOT = "/path/to/histoviriomics/analysis/R1.1_Xenium_validation"
DATA = os.path.join(ROOT, "data")
RES = os.path.join(ROOT, "results")
PRED_H5AD = "/path/to/models/cz_test1/out/stpath/Xenium_V1_Human_Kidney_FFPE_Protein_updated_he_image/pred_gene_expression.h5ad"
RNG = np.random.default_rng(20261116)
N_PERM = 100
N_PERM_CLS = 20

def bin_metrics(y_true, y_pred, thr_q=0.75):
    thr = np.quantile(y_true, thr_q)
    bt = (y_true > thr).astype(int)
    bp = (y_pred > np.quantile(y_pred, thr_q)).astype(int)
    tn, fp, fn, tp = confusion_matrix(bt, bp, labels=[0, 1]).ravel()
    return dict(
        accuracy=accuracy_score(bt, bp),
        sensitivity=recall_score(bt, bp, zero_division=0),
        specificity=tn / (tn + fp) if (tn + fp) else np.nan,
        precision=precision_score(bt, bp, zero_division=0),
        f1=f1_score(bt, bp, zero_division=0),
        auroc=roc_auc_score(bt, y_pred) if len(np.unique(bt)) > 1 else np.nan,
        auprc=average_precision_score(bt, y_pred) if len(np.unique(bt)) > 1 else np.nan,
    )

def detection_metrics(y_true_counts, y_pred):
    """detected = measured pseudospot count > 0; predicted detected = > median."""
    bt = (y_true_counts > 0).astype(int)
    bp = (y_pred > np.median(y_pred)).astype(int)
    tn, fp, fn, tp = confusion_matrix(bt, bp, labels=[0, 1]).ravel()
    return dict(
        det_accuracy=accuracy_score(bt, bp),
        det_sensitivity=recall_score(bt, bp, zero_division=0),
        det_specificity=tn / (tn + fp) if (tn + fp) else np.nan,
        det_precision=precision_score(bt, bp, zero_division=0),
        det_f1=f1_score(bt, bp, zero_division=0),
        det_auroc=roc_auc_score(bt, y_pred) if len(np.unique(bt)) > 1 else np.nan,
        det_auprc=average_precision_score(bt, y_pred) if len(np.unique(bt)) > 1 else np.nan,
        det_frac_measured=float(bt.mean()),
    )

def main():
    os.makedirs(RES, exist_ok=True)
    with h5py.File(PRED_H5AD, "r") as f:
        pred_genes = np.array([x.decode() for x in f["var"]["_index"][:]])
        Xpred = f["X"][:]
    z = np.load(os.path.join(DATA, "measured_pseudospot_rna.npz"), allow_pickle=True)
    genes_meas = z["genes"].astype(str)
    logcpm = z["logcpm_spot"]
    mean_logcpm = z["mean_logcpm"]
    n_cells = z["n_cells"]
    counts_spot = z.get("counts_spot") if "counts_spot" in z else None
    spots = pd.read_csv(os.path.join(DATA, "spots_mapped.csv"))
    valid = (n_cells >= 5) & spots.inside_measured_bbox.to_numpy()
    pidx = {g: i for i, g in enumerate(pred_genes)}
    common = [g for g in genes_meas if g in pidx]
    mi = np.array([np.where(genes_meas == g)[0][0] for g in common])
    pi = np.array([pidx[g] for g in common])
    yt_all = logcpm[:, mi][valid]
    ya_all = mean_logcpm[:, mi][valid]
    yp_all = Xpred[valid][:, pi]
    det_frac = (yt_all > 0).mean(0)
    keep = (det_frac >= 0.10) & (yt_all.var(0) > 1e-8)
    common = [g for g, k in zip(common, keep) if k]
    yt_all, ya_all, yp_all = yt_all[:, keep], ya_all[:, keep], yp_all[:, keep]
    det_frac = det_frac[keep]
    n = yt_all.shape[0]
    xy = spots.loc[valid, ["x_um", "y_um"]].to_numpy()
    print("valid spots", n, "genes", len(common), flush=True)

    # rank matrices for fast null
    rows = []
    for j, g in enumerate(common):
        yt, ya, yp = yt_all[:, j], ya_all[:, j], yp_all[:, j]
        if yt.std() < 1e-9 or yp.std() < 1e-9:
            continue
        zt = (yt - yt.mean()) / yt.std(); zp = (yp - yp.mean()) / yp.std()
        r = float(np.corrcoef(zp, zt)[0, 1])
        rho = float(np.corrcoef(rankdata(yp), rankdata(yt))[0, 1])
        m = bin_metrics(yt, yp)
        dm = detection_metrics(yt > 0, yp) if counts_spot is None else detection_metrics(counts_spot[:, mi[j]][valid], yp)
        pas = float(np.mean(np.abs(zp - zt) > 2))
        rank_pas = float(np.mean(np.abs(rankdata(yp) / n - rankdata(yt) / n) > 0.5))
        rho_mean = float(np.corrcoef(rankdata(yp), rankdata(ya))[0, 1]) if ya.std() > 1e-9 else np.nan
        rows.append(dict(gene=g, n_spots=n, measured_detection_frac=float(det_frac[j]),
                         measured_mean_logcpm=float(yt.mean()), pearson=r, spearman=rho,
                         spearman_mean_agg=rho_mean,
                         rmse_z=float(np.sqrt(np.mean((zp - zt) ** 2))),
                         mae_z=float(np.mean(np.abs(zp - zt))),
                         pas=pas, rank_pas=rank_pas, **m, **dm))
    per_gene = pd.DataFrame(rows).sort_values("spearman", ascending=False)
    per_gene.to_csv(os.path.join(RES, "per_gene_rna_metrics.csv"), index=False)

    # ---- permutation null: Spearman/Pearson 100 perms, classification 20 ----
    null_rows = []
    for j, g in enumerate(common):
        yt, yp = yt_all[:, j], yp_all[:, j]
        if yt.std() < 1e-9 or yp.std() < 1e-9:
            continue
        rt = rankdata(yt)
        rp = rankdata(yp)
        zt = (yt - yt.mean()) / yt.std()
        zp = (yp - yp.mean()) / yp.std()
        for b in range(N_PERM):
            perm = RNG.permutation(n)
            rho = float(np.corrcoef(rp[perm], rt)[0, 1])
            r = float(np.corrcoef(zp[perm], zt)[0, 1])
            rec = dict(gene=g, perm=b, spearman=rho, pearson=r)
            if b < N_PERM_CLS:
                m = bin_metrics(yt, yp[perm])
                rec.update(f1=m["f1"], auroc=m["auroc"])
            null_rows.append(rec)
    null = pd.DataFrame(null_rows)
    null.to_csv(os.path.join(RES, "rna_permutation_null.csv"), index=False)

    # ---- summary ----
    def q(s, p): return float(np.nanpercentile(s, p))
    summary = {
        "sample": "Xenium_V1_Human_Kidney_FFPE_Protein_updated_he_image",
        "n_spots_total": int(len(spots)), "n_spots_valid": int(n),
        "n_cells_assigned": int(n_cells.sum()),
        "n_genes_measured_panel": int(len(genes_meas)),
        "n_genes_overlap": int(len(common)),
        "pearson_median": q(per_gene.pearson, 50), "pearson_q25": q(per_gene.pearson, 25),
        "pearson_q75": q(per_gene.pearson, 75),
        "spearman_median": q(per_gene.spearman, 50), "spearman_q25": q(per_gene.spearman, 25),
        "spearman_q75": q(per_gene.spearman, 75),
        "spearman_mean_agg_median": q(per_gene.spearman_mean_agg, 50),
        "accuracy_median": q(per_gene.accuracy, 50), "sensitivity_median": q(per_gene.sensitivity, 50),
        "specificity_median": q(per_gene.specificity, 50), "f1_median": q(per_gene.f1, 50),
        "auroc_median": q(per_gene.auroc, 50), "auprc_median": q(per_gene.auprc, 50),
        "pas_median": q(per_gene.pas, 50), "rank_pas_median": q(per_gene.rank_pas, 50),
        "det_accuracy_median": q(per_gene.det_accuracy, 50),
        "det_sensitivity_median": q(per_gene.det_sensitivity, 50),
        "det_specificity_median": q(per_gene.det_specificity, 50),
        "det_f1_median": q(per_gene.det_f1, 50), "det_auroc_median": q(per_gene.det_auroc, 50),
        "frac_genes_spearman_gt_0.3": float((per_gene.spearman > 0.3).mean()),
        "frac_genes_spearman_gt_0.5": float((per_gene.spearman > 0.5).mean()),
        "frac_genes_auroc_gt_0.7": float((per_gene.auroc > 0.7).mean()),
        "null_spearman_median": q(null.spearman, 50), "null_spearman_q95": q(null.spearman, 95),
        "null_f1_median": q(null.f1, 50), "null_auroc_median": q(null.auroc, 50),
        "n_perm": N_PERM, "n_perm_classification": N_PERM_CLS,
    }
    obs_med = per_gene.spearman.median()
    null_med = null.groupby("gene").spearman.median()
    summary["empirical_p_median_spearman"] = float((null_med >= obs_med).mean())
    with open(os.path.join(RES, "rna_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)

    # ---- spatial bins ----
    xmin, xmax = xy[:, 0].min(), xy[:, 0].max(); ymin, ymax = xy[:, 1].min(), xy[:, 1].max()
    bx = np.clip(((xy[:, 0] - xmin) / (xmax - xmin) * 4).astype(int), 0, 3)
    by = np.clip(((xy[:, 1] - ymin) / (ymax - ymin) * 4).astype(int), 0, 3)
    bins = by * 4 + bx
    bin_rows = []
    for b in range(16):
        sel = bins == b
        if sel.sum() < 100: continue
        rs = []
        for j in range(len(common)):
            yt, yp = yt_all[sel, j], yp_all[sel, j]
            if yt.std() < 1e-9 or yp.std() < 1e-9: continue
            rs.append(np.corrcoef(rankdata(yp), rankdata(yt))[0, 1])
        if rs:
            bin_rows.append(dict(bin=b, n_spots=int(sel.sum()), n_genes=len(rs),
                                 spearman_median=float(np.nanmedian(rs)),
                                 spearman_q25=float(np.nanpercentile(rs, 25)),
                                 spearman_q75=float(np.nanpercentile(rs, 75))))
    pd.DataFrame(bin_rows).to_csv(os.path.join(RES, "rna_spatial_bins.csv"), index=False)

    # ---- molecular regions ----
    kmeans = KMeans(n_clusters=4, n_init=20, random_state=20261116)
    clusters = kmeans.fit_predict(np.log1p(np.maximum(yt_all, 0)))
    cl_rows = []
    for c in range(4):
        sel = clusters == c
        if sel.sum() < 100: continue
        rs = []
        for j in range(len(common)):
            yt, yp = yt_all[sel, j], yp_all[sel, j]
            if yt.std() < 1e-9 or yp.std() < 1e-9: continue
            rs.append(np.corrcoef(rankdata(yp), rankdata(yt))[0, 1])
        cl_rows.append(dict(cluster=c, n_spots=int(sel.sum()), n_genes=len(rs),
                            spearman_median=float(np.nanmedian(rs)),
                            spearman_q25=float(np.nanpercentile(rs, 25)),
                            spearman_q75=float(np.nanpercentile(rs, 75))))
    pd.DataFrame(cl_rows).to_csv(os.path.join(RES, "rna_molecular_regions.csv"), index=False)
    np.save(os.path.join(RES, "rna_cluster_labels.npy"), clusters)
    # save arrays needed for figures
    np.savez_compressed(os.path.join(RES, "rna_plot_arrays.npz"),
                        genes=np.array(common), y_true=yt_all.astype(np.float32),
                        y_pred=yp_all.astype(np.float32), valid=valid,
                        xy=xy.astype(np.float32), bins=bins, clusters=clusters)
    print("done", flush=True)

if __name__ == "__main__":
    main()
