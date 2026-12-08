#!/usr/bin/env python3
"""Check CRC spot-to-cell alignment by scanning small x/y shifts.

If the affine is correct, per-gene Spearman should peak at (0, 0).  A peak at
a non-zero shift indicates residual misalignment and would explain low
whole-transcriptome performance.
"""
import json
import os
import numpy as np
import pandas as pd
import anndata as ad
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.stats import rankdata

ROOT = "/path/to/histoviriomics/analysis/Atera_validation"
DATA = os.path.join(ROOT, "data")
SPOT = os.path.join(ROOT, "stpath", "Atera_CRC")
RES = os.path.join(ROOT, "results")
GENES = ["COL6A2", "CEACAM5", "COL3A1", "TAGLN", "SPARC"]
SHIFTS = [-122.7, -61.4, 0.0, 61.4, 122.7]


def main():
    meta = json.load(open(os.path.join(DATA, "Atera_CRC_meta.json")))
    A = np.array(meta["affine_A_xy"]); T = np.array(meta["affine_T"])
    gu = meta["global_um"]
    coords = pd.read_csv(os.path.join(SPOT, "pred_coords.csv"), index_col=0)
    xy0 = (coords[["x", "y"]].to_numpy() @ A.T + T) * gu
    pred = np.load(os.path.join(SPOT, "pred_expression.npz"), allow_pickle=True)
    pgenes = pred["genes"].astype(str)
    pidx = [int(np.where(pgenes == g)[0][0]) for g in GENES]
    Xp = pred["X"][:, pidx].astype(np.float32)

    meas = ad.read_h5ad(os.path.join(DATA, "Atera_CRC_measured.h5ad"))
    mgenes = np.array(meas.var_names.astype(str))
    midx = [int(np.where(mgenes == g)[0][0]) for g in GENES]
    Xm = meas.X[:, midx].tocsr()
    mxy = meas.obsm["spatial"]

    dnn, _ = cKDTree(xy0).query(xy0, k=2)
    radius = float(np.median(dnn[:, 1])) / 2
    print("genes", GENES, "radius", radius, flush=True)

    rows = []
    for dx in SHIFTS:
        for dy in SHIFTS:
            xy = xy0 + np.array([dx, dy])
            lists = cKDTree(mxy).query_ball_point(xy, r=radius)
            rows_i, cols_i, nc = [], [], np.zeros(len(xy), dtype=np.int32)
            for i, lst in enumerate(lists):
                nc[i] = len(lst)
                if lst:
                    rows_i.extend([i] * len(lst)); cols_i.extend(lst)
            M = csr_matrix((np.ones(len(rows_i), dtype=np.float32),
                            (rows_i, cols_i)), shape=(len(xy), meas.n_obs))
            counts = (M @ Xm).toarray().astype(np.float32)
            logcpm = np.log1p(counts / np.maximum(counts.sum(1, keepdims=True), 1) * 1e4)
            valid = (nc >= 5)
            yt = logcpm[valid]; yp = Xp[valid]
            for j, g in enumerate(GENES):
                rho = np.corrcoef(rankdata(yp[:, j]), rankdata(yt[:, j]))[0, 1]
                rows.append(dict(dx_um=dx, dy_um=dy, gene=g, n_valid=int(valid.sum()),
                                 spearman=float(rho)))
            print(f"shift {dx:+.1f},{dy:+.1f} n={valid.sum()} "
                  f"median={np.median([r['spearman'] for r in rows[-len(GENES):]]):.3f}",
                  flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(RES, "Atera_CRC_shift_scan.csv"), index=False)
    print("\nbest shift per gene:")
    print(d.loc[d.groupby("gene").spearman.idxmax()].to_string(index=False))
    print("\nmean rho by shift:")
    print(d.pivot_table(index="dx_um", columns="dy_um", values="spearman",
                        aggfunc="mean").round(3).to_string())


if __name__ == "__main__":
    main()
