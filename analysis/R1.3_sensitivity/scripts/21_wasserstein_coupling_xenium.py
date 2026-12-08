#!/usr/bin/env python3
"""Distribution-level Wasserstein coupling metric on the matched Xenium section.

For each spot and protein-gene pair, compute the 1D Wasserstein distance
between the local gene and protein values over the k-neighbourhood
(gene/protein z-scored across spots first).  Compare predicted W1 with
measured W1 across spots, for k=5/9/15/25.
"""
import os
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import wasserstein_distance, spearmanr

ROOT = "/path/to/histoviriomics/analysis/R1.3_sensitivity"
R11 = "/path/to/histoviriomics/analysis/R1.1_Xenium_validation"
OUT = os.path.join(ROOT, "wasserstein_coupling")
os.makedirs(OUT, exist_ok=True)

zr = np.load(os.path.join(R11, "results/rna_plot_arrays.npz"), allow_pickle=True)
zp = np.load(os.path.join(R11, "results/protein_plot_arrays.npz"), allow_pickle=True)
xy = zr["xy"]
rna_t, rna_p = zr["y_true"].astype(np.float64), zr["y_pred"].astype(np.float64)
rna_genes = zr["genes"].astype(str)
prot_t, prot_p = zp["yt"].astype(np.float64), zp["yp"].astype(np.float64)
prot_names = zp["names"].astype(str)

# pair list from the coupling npz files (same 24 pairs as R1.2)
import glob
pairs = []
for f in sorted(glob.glob(os.path.join(R11, "results/coupling_*_*.npz"))):
    base = os.path.basename(f)[len("coupling_"):-len(".npz")]
    if "_" not in base:
        continue
    p, g = base.split("_", 1)
    pairs.append((p, g))

G = {g: i for i, g in enumerate(rna_genes)}
P = {p: i for i, p in enumerate(prot_names)}

# global z-score per feature
Rz = (rna_t - rna_t.mean(0)) / (rna_t.std(0) + 1e-9)
Rpz = (rna_p - rna_p.mean(0)) / (rna_p.std(0) + 1e-9)
Pz = (prot_t - prot_t.mean(0)) / (prot_t.std(0) + 1e-9)
Ppz = (prot_p - prot_p.mean(0)) / (prot_p.std(0) + 1e-9)

rows = []
for k in [5, 9, 15, 25]:
    _, idx = cKDTree(xy).query(xy, k=k)
    for p, g in pairs:
        if g not in G or p not in P:
            continue
        gm, gp = Rz[:, G[g]], Rpz[:, G[g]]
        pm, pp = Pz[:, P[p]], Ppz[:, P[p]]
        wm = np.array([wasserstein_distance(gm[idx[i]], pm[idx[i]])
                       for i in range(len(xy))])
        wp = np.array([wasserstein_distance(gp[idx[i]], pp[idx[i]])
                       for i in range(len(xy))])
        ok = np.isfinite(wm) & np.isfinite(wp)
        rho = spearmanr(wp[ok], wm[ok]).correlation if ok.sum() > 10 else np.nan
        rows.append(dict(k=k, protein=p, gene=g, n_spots=int(ok.sum()),
                         w1_concordance=rho,
                         w1_measured_median=float(np.nanmedian(wm)),
                         w1_predicted_median=float(np.nanmedian(wp))))

d = pd.DataFrame(rows)
d.to_csv(os.path.join(OUT, "wasserstein_coupling_xenium_per_pair.csv"),
         index=False)
summary = d.groupby("k").agg(
    n_pairs=("w1_concordance", "count"),
    median_concordance=("w1_concordance", "median"),
    q25=("w1_concordance", lambda x: x.quantile(.25)),
    q75=("w1_concordance", lambda x: x.quantile(.75)),
    mean_concordance=("w1_concordance", "mean"),
).reset_index()
summary.to_csv(os.path.join(OUT, "wasserstein_coupling_xenium_summary.csv"),
               index=False)
print(summary.round(4).to_string(index=False))
print(d.sort_values(["k", "w1_concordance"], ascending=[True, False])
      .groupby("k").head(5).to_string(index=False))
