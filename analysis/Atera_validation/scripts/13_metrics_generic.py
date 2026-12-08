#!/usr/bin/env python3
"""Vectorized R1.1 RNA metrics for one Atera sample (same definitions as kidney)."""
import argparse
import json
import os

import numpy as np
import pandas as pd
import anndata as ad
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.stats import rankdata

RNG = np.random.default_rng(20261116)
N_PERM = 20


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--sample", required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--spot-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--meta", required=True)
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    with open(args.meta) as f:
        meta = json.load(f)
    A = np.array(meta["affine_A_xy"], dtype=float)
    T = np.array(meta["affine_T"], dtype=float)
    global_um = float(meta.get("global_um", 0.2125))

    def to_um(xy):
        return (xy @ A.T + T) * global_um

    pred = ad.read_h5ad(os.path.join(args.spot_dir, "pred_gene_expression.h5ad"))
    coords = pd.read_csv(os.path.join(args.spot_dir, "pred_coords.csv"), index_col=0)
    xy_um = to_um(coords[["x", "y"]].to_numpy())
    meas = ad.read_h5ad(os.path.join(args.data_dir,
                                     f"{args.sample}_measured.h5ad"))
    mxy = meas.obsm["spatial"]
    print("pred", pred.shape, "measured", meas.shape, flush=True)
    print("um range pred", xy_um.min(0), xy_um.max(0), flush=True)
    print("um range meas", mxy.min(0), mxy.max(0), flush=True)

    # assign measured cells to spots
    dnn, _ = cKDTree(xy_um).query(xy_um, k=2)
    spacing = float(np.median(dnn[:, 1]))
    radius = spacing / 2.0
    lists = cKDTree(mxy).query_ball_point(xy_um, r=radius)
    rows, cols = [], []
    n_cells = np.zeros(len(xy_um), dtype=np.int32)
    for i, lst in enumerate(lists):
        n_cells[i] = len(lst)
        if lst:
            rows.extend([i] * len(lst)); cols.extend(lst)
    M = csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                   shape=(len(xy_um), meas.n_obs))
    print("spacing um", spacing, "radius", radius, "membership", M.nnz,
          "spots>=5 cells", int((n_cells >= 5).sum()), flush=True)

    # common genes; multiply full matrix then select (cheaper than column slicing)
    pgenes = np.array(pred.var_names.astype(str))
    mgenes = np.array(meas.var_names.astype(str))
    pidx = {g: i for i, g in enumerate(pgenes)}
    midx = {g: i for i, g in enumerate(mgenes)}
    common = [g for g in mgenes if g in pidx]
    mi = np.array([midx[g] for g in common])
    pi = np.array([pidx[g] for g in common])
    print("common genes", len(common), flush=True)

    counts_all = (M @ meas.X).toarray().astype(np.float32)
    counts = counts_all[:, mi]
    del counts_all
    Xp = np.asarray(pred.X)[:, pi].astype(np.float32)

    logcpm = np.log1p(counts / np.maximum(counts.sum(1, keepdims=True), 1) * 1e4)
    valid = (n_cells >= 5) & np.all(np.isfinite(xy_um), axis=1)
    yt = logcpm[valid]
    yp = Xp[valid]
    cnt = counts[valid]
    det = (yt > 0).mean(0)
    keep = (det >= 0.10) & (yt.var(0) > 1e-8)
    genes = [g for g, k in zip(common, keep) if k]
    yt = yt[:, keep]; yp = yp[:, keep]; cnt = cnt[:, keep]
    print("valid spots", int(valid.sum()), "evaluable genes", len(genes), flush=True)

    n = yt.shape[0]
    zt = (yt - yt.mean(0)) / (yt.std(0) + 1e-9)
    zp = (yp - yp.mean(0)) / (yp.std(0) + 1e-9)
    pearson = (zt * zp).mean(0)
    # rank gene-major (contiguous rows) then transpose back; much faster than
    # ranking strided columns of a spot-major matrix
    rt_raw = rankdata(np.ascontiguousarray(yt.T), axis=1).T
    rp_raw = rankdata(np.ascontiguousarray(yp.T), axis=1).T
    rt = (rt_raw - rt_raw.mean(0)) / (rt_raw.std(0) + 1e-9)
    rp = (rp_raw - rp_raw.mean(0)) / (rp_raw.std(0) + 1e-9)
    spearman = (rt * rp).mean(0)
    pas = (np.abs(zp - zt) > 2).mean(0)

    bt = yt > np.quantile(yt, 0.75, axis=0)
    bp = yp > np.quantile(yp, 0.75, axis=0)
    tp = (bt & bp).sum(0).astype(float); fp = (~bt & bp).sum(0).astype(float)
    fn = (bt & ~bp).sum(0).astype(float); tn = (~bt & ~bp).sum(0).astype(float)
    acc = (tp + tn) / n
    sens = tp / np.maximum(tp + fn, 1)
    spec = tn / np.maximum(tn + fp, 1)
    prec = tp / np.maximum(tp + fp, 1)
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    npos = bt.sum(0).astype(float); nneg = n - npos
    sumrank = (rp_raw * bt).sum(0)
    auroc = (sumrank - npos * (npos + 1) / 2) / np.maximum(npos * nneg, 1)

    btd = cnt > 0
    bpd = yp > np.median(yp, axis=0)
    tpd = (btd & bpd).sum(0).astype(float); fpd = (~btd & bpd).sum(0).astype(float)
    fnd = (btd & ~bpd).sum(0).astype(float); tnd = (~btd & ~bpd).sum(0).astype(float)
    dacc = (tpd + tnd) / n
    dsens = tpd / np.maximum(tpd + fnd, 1)
    dspec = tnd / np.maximum(tnd + fpd, 1)
    df1 = 2 * tpd / np.maximum(2 * tpd + fpd + fnd, 1)
    dnpos = btd.sum(0).astype(float); dnneg = n - dnpos
    dsum = (rp_raw * btd).sum(0)
    dauroc = (dsum - dnpos * (dnpos + 1) / 2) / np.maximum(dnpos * dnneg, 1)

    d = pd.DataFrame(dict(
        gene=genes, n_spots=int(valid.sum()), measured_detection_frac=det[keep],
        measured_mean_logcpm=yt.mean(0), pearson=pearson, spearman=spearman,
        accuracy=acc, sensitivity=sens, specificity=spec, precision=prec, f1=f1,
        auroc=auroc, pas=pas, det_accuracy=dacc, det_sensitivity=dsens,
        det_specificity=dspec, det_f1=df1, det_auroc=dauroc))
    d = d.sort_values("spearman", ascending=False)
    d.to_csv(os.path.join(args.out_dir,
                          f"{args.sample}_per_gene_rna_metrics.csv"), index=False)
    print(d[["spearman", "pearson", "auroc", "f1", "accuracy", "sensitivity",
             "specificity", "pas"]].describe(percentiles=[.25, .5, .75]).round(3).to_string(),
          flush=True)

    sub = RNG.choice(len(genes), size=min(300, len(genes)), replace=False)
    null = []
    for j in sub:
        ytj, ypj = yt[:, j], yp[:, j]
        if ytj.std() < 1e-9 or ypj.std() < 1e-9:
            continue
        for _ in range(N_PERM):
            perm = RNG.permutation(n)
            null.append(np.corrcoef(rankdata(ypj[perm]), rankdata(ytj))[0, 1])
    null = np.array(null)
    summary = dict(
        sample=args.sample, tissue=meta.get("tissue"), disease=meta.get("disease"),
        n_spots=int(valid.sum()), n_genes_evaluable=int(len(d)),
        spot_spacing_um=spacing,
        spearman_median=float(d.spearman.median()),
        spearman_q25=float(d.spearman.quantile(.25)),
        spearman_q75=float(d.spearman.quantile(.75)),
        pearson_median=float(d.pearson.median()),
        accuracy_median=float(d.accuracy.median()),
        sensitivity_median=float(d.sensitivity.median()),
        specificity_median=float(d.specificity.median()),
        f1_median=float(d.f1.median()), auroc_median=float(d.auroc.median()),
        pas_median=float(d.pas.median()),
        det_auroc_median=float(d.det_auroc.median()),
        frac_spearman_gt_0p3=float((d.spearman > 0.3).mean()),
        frac_spearman_gt_0p5=float((d.spearman > 0.5).mean()),
        null_spearman_median=float(np.median(null)),
        null_spearman_q95=float(np.quantile(null, .95)), n_perm=N_PERM)
    with open(os.path.join(args.out_dir, f"{args.sample}_rna_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)

    np.savez_compressed(os.path.join(args.out_dir, f"{args.sample}_plot_arrays.npz"),
                        genes=np.array(genes), y_true=yt.astype(np.float32),
                        y_pred=yp.astype(np.float32),
                        xy=xy_um[valid].astype(np.float32))


if __name__ == "__main__":
    main()
