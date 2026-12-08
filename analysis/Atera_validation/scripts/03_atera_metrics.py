#!/usr/bin/env python3
"""R1.1 cross-sample extension: Atera breast cancer whole-transcriptome
validation of STPath RNA predictions.

- Map STPath 112-px spot centres from the Atera H&E image to the measured
  micrometre frame using the SpatialData affine.
- Assign measured cells within half a spot spacing.
- Aggregate native spots to 2x2 blocks (~61 um, matching the Xenium kidney
  benchmark) for robust pseudospots.
- Compute the same metrics as the kidney analysis.
"""
import json
import os
import numpy as np
import pandas as pd
import anndata as ad
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             accuracy_score, recall_score, precision_score,
                             f1_score, confusion_matrix)

ROOT = "/path/to/histoviriomics/analysis/Atera_validation"
DATA = os.path.join(ROOT, "data")
STPATH = os.path.join(ROOT, "stpath", "WTA_Preview_FFPE_Breast_Cancer")
RES = os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)

# SpatialData affine: H&E image pixel (x, y) -> global units -> um.
A = np.array([[0.012629412318247074, 1.2883796127033547],
              [-1.2884365525468615, 0.015321689877289097]])
T = np.array([-2675.253648818707, 30398.146727691565])
GLOBAL_UM = 0.2125
SPOT_PX = 224
BLOCK_PX = 224  # native 61-um spots
RNG = np.random.default_rng(20261116)
N_PERM = 20

def to_um(xy_px):
    g = xy_px @ A.T + T
    return g * GLOBAL_UM

def bin_metrics(y_true, y_pred, q=0.75):
    bt = (y_true > np.quantile(y_true, q)).astype(int)
    bp = (y_pred > np.quantile(y_pred, q)).astype(int)
    tn, fp, fn, tp = confusion_matrix(bt, bp, labels=[0, 1]).ravel()
    return dict(accuracy=accuracy_score(bt, bp),
                sensitivity=recall_score(bt, bp, zero_division=0),
                specificity=tn / (tn + fp) if (tn + fp) else np.nan,
                precision=precision_score(bt, bp, zero_division=0),
                f1=f1_score(bt, bp, zero_division=0),
                auroc=roc_auc_score(bt, y_pred) if len(np.unique(bt)) > 1 else np.nan,
                auprc=average_precision_score(bt, y_pred) if len(np.unique(bt)) > 1 else np.nan)

def main():
    # predicted
    pred = ad.read_h5ad(os.path.join(STPATH, "pred_gene_expression.h5ad"))
    coords = pd.read_csv(os.path.join(STPATH, "pred_coords.csv"), index_col=0)
    xy_um = to_um(coords[["x", "y"]].to_numpy())
    print("pred", pred.shape, "coords", coords.shape, "um range",
          xy_um.min(0), xy_um.max(0), flush=True)

    # measured
    meas = ad.read_h5ad(os.path.join(DATA,
        "WTA_Preview_FFPE_Breast_Cancer_measured.h5ad"))
    mxy = meas.obsm["spatial"]
    print("measured", meas.shape, "um range", mxy.min(0), mxy.max(0), flush=True)

    # assign cells to native spots
    tree_c = cKDTree(mxy)
    dnn, _ = cKDTree(xy_um).query(xy_um, k=2)
    spacing = float(np.median(dnn[:, 1]))
    radius = spacing / 2.0
    print("spot spacing um", spacing, "radius", radius, flush=True)
    lists = tree_c.query_ball_point(xy_um, r=radius)
    rows, cols = [], []
    n_cells = np.zeros(len(xy_um), dtype=np.int32)
    for i, lst in enumerate(lists):
        n_cells[i] = len(lst)
        if lst:
            rows.extend([i] * len(lst)); cols.extend(lst)
    M = csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                   shape=(len(xy_um), meas.n_obs))
    print("membership", M.nnz, "spots with cells", (n_cells > 0).sum(),
          ">=2", (n_cells >= 2).sum(), flush=True)

    # measured gene overlap
    pgenes = np.array(pred.var_names.astype(str))
    mgenes = np.array(meas.var_names.astype(str))
    pidx = {g: i for i, g in enumerate(pgenes)}
    midx = {g: i for i, g in enumerate(mgenes)}
    common = [g for g in mgenes if g in pidx]
    mi = np.array([midx[g] for g in common])
    pi = np.array([pidx[g] for g in common])
    print("common genes", len(common), flush=True)

    # pseudospot counts, native
    Xm = meas.X[:, mi].tocsr()
    counts_native = M @ Xm  # spots x genes sparse
    tot_native = np.asarray(counts_native.sum(1)).ravel()
    # predicted native
    Xp = np.asarray(pred.X)[:, pi].astype(np.float32)

    # native 224-px spots are already ~61 um; no further aggregation
    counts_block = counts_native.toarray().astype(np.float32)
    cells_block = n_cells.astype(np.float32)
    pred_block = Xp
    block_xy = xy_um
    n_blocks = len(xy_um)
    print("blocks", n_blocks, "cells/block median", np.median(cells_block), flush=True)

    # logCPM per block
    logcpm = np.log1p(counts_block / np.maximum(counts_block.sum(1, keepdims=True), 1) * 1e4)
    valid = (cells_block >= 5) & np.all(np.isfinite(block_xy), axis=1)
    print("valid blocks", valid.sum(), flush=True)
    yt_all = logcpm[valid]
    yp_all = pred_block[valid]
    det_frac = (yt_all > 0).mean(0)
    keep = (det_frac >= 0.10) & (yt_all.var(0) > 1e-8)
    genes = [g for g, k in zip(common, keep) if k]
    yt_all = yt_all[:, keep]; yp_all = yp_all[:, keep]
    det_frac = det_frac[keep]
    print("genes evaluable", len(genes), flush=True)

    rows = []
    for j, g in enumerate(genes):
        yt, yp = yt_all[:, j], yp_all[:, j]
        if yt.std() < 1e-9 or yp.std() < 1e-9:
            continue
        zt = (yt - yt.mean()) / yt.std(); zp = (yp - yp.mean()) / yp.std()
        rho = float(np.corrcoef(rankdata(yp), rankdata(yt))[0, 1])
        r = float(np.corrcoef(zp, zt)[0, 1])
        m = bin_metrics(yt, yp)
        pas = float(np.mean(np.abs(zp - zt) > 2))
        rows.append(dict(gene=g, n_blocks=int(valid.sum()),
                         measured_detection_frac=float(det_frac[j]),
                         measured_mean_logcpm=float(yt.mean()),
                         pearson=r, spearman=rho,
                         rmse_z=float(np.sqrt(np.mean((zp - zt) ** 2))),
                         pas=pas, **m))
    d = pd.DataFrame(rows).sort_values("spearman", ascending=False)
    d.to_csv(os.path.join(RES, "atera_per_gene_rna_metrics.csv"), index=False)
    print(d[["spearman", "pearson", "auroc", "f1", "accuracy", "sensitivity",
             "specificity", "pas"]].describe(percentiles=[.25, .5, .75]).round(3).to_string(), flush=True)

    # permutation null for a random subset
    subset = RNG.choice(len(genes), size=min(300, len(genes)), replace=False)
    null = []
    for j in subset:
        yt, yp = yt_all[:, j], yp_all[:, j]
        if yt.std() < 1e-9 or yp.std() < 1e-9:
            continue
        for b in range(N_PERM):
            perm = RNG.permutation(len(yp))
            null.append(np.corrcoef(rankdata(yp[perm]), rankdata(yt))[0, 1])
    null = np.array(null)
    summary = {
        "sample": "Atera WTA breast cancer (preview)",
        "n_blocks": int(valid.sum()),
        "n_genes_evaluable": int(len(d)),
        "spearman_median": float(d.spearman.median()),
        "spearman_q25": float(d.spearman.quantile(.25)),
        "spearman_q75": float(d.spearman.quantile(.75)),
        "pearson_median": float(d.pearson.median()),
        "accuracy_median": float(d.accuracy.median()),
        "sensitivity_median": float(d.sensitivity.median()),
        "specificity_median": float(d.specificity.median()),
        "f1_median": float(d.f1.median()),
        "auroc_median": float(d.auroc.median()),
        "pas_median": float(d.pas.median()),
        "frac_spearman_gt_0.3": float((d.spearman > 0.3).mean()),
        "frac_spearman_gt_0.5": float((d.spearman > 0.5).mean()),
        "null_spearman_median": float(np.median(null)),
        "null_spearman_q95": float(np.quantile(null, .95)),
        "n_perm": N_PERM,
    }
    with open(os.path.join(RES, "atera_rna_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)

    # save arrays for figures
    np.savez_compressed(os.path.join(RES, "atera_plot_arrays.npz"),
                        genes=np.array(genes), y_true=yt_all.astype(np.float32),
                        y_pred=yp_all.astype(np.float32),
                        xy=block_xy[valid].astype(np.float32))
    np.save(os.path.join(RES, "atera_block_xy.npy"), block_xy.astype(np.float32))

if __name__ == "__main__":
    main()
