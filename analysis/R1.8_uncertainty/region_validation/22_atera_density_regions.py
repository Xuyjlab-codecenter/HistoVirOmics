#!/usr/bin/env python3
"""Atera density-region pathway comparison.

Single spots are noisy; are group-level comparisons between high- and
low-cell-density regions reliable?  For each Atera sample we split spots into
the top and bottom quartiles of cells per spot and compare measured vs
predicted pathway means between the two groups.
"""
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = "/path/to/histoviriomics/analysis/R1.8_uncertainty/atera_pathway_fullmap"
OUT = "/path/to/histoviriomics/analysis/R1.8_uncertainty/region_validation"
SAMPLES = {
    "Breast": "WTA_Preview_FFPE_Breast_Cancer",
    "Cervical": "WTA_Preview_FFPE_Cervical_Cancer",
    "CRC": "Atera_CRC",
}
RNG = np.random.default_rng(20261130)
N_BOOT = 1000


def zscore_cols(x):
    mu = x.mean(0, keepdims=True)
    sd = x.std(0, keepdims=True)
    sd[sd < 1e-9] = 1.0
    return (x - mu) / sd


def main():
    out = {}
    rows = []
    for label, sample in SAMPLES.items():
        z = np.load(os.path.join(ROOT, f"pathway_score_matrix_{sample}.npz"),
                    allow_pickle=True)
        measured = z["measured_auc"].astype(np.float64)
        predicted = z["predicted_auc"].astype(np.float64)
        n_cells = z["n_cells"].astype(np.float64)
        pathways = [str(p) for p in z["pathways"]]
        q25, q75 = np.quantile(n_cells, [0.25, 0.75])
        low = n_cells <= q25
        high = n_cells >= q75
        print(label, "low", int(low.sum()), "high", int(high.sum()),
              "pathways", len(pathways), flush=True)

        mz = zscore_cols(measured)
        pz = zscore_cols(predicted)
        dm = mz[high].mean(0) - mz[low].mean(0)
        dp = pz[high].mean(0) - pz[low].mean(0)
        rho = float(np.corrcoef(rankdata(dm), rankdata(dp))[0, 1])
        pear = float(np.corrcoef(dm, dp)[0, 1])
        boot = []
        ih = np.where(high)[0]
        il = np.where(low)[0]
        for _ in range(N_BOOT):
            bh = RNG.choice(ih, len(ih), replace=True)
            bl = RNG.choice(il, len(il), replace=True)
            dmb = mz[bh].mean(0) - mz[bl].mean(0)
            dpb = pz[bh].mean(0) - pz[bl].mean(0)
            boot.append(float(np.corrcoef(rankdata(dmb), rankdata(dpb))[0, 1]))
        lo, hi = np.percentile(boot, [2.5, 97.5])

        # region profile correlation (measured vs predicted high-region mean)
        prof_rho = float(np.corrcoef(rankdata(mz[high].mean(0)),
                                     rankdata(pz[high].mean(0)))[0, 1])
        out[label] = dict(
            n_spots=int(len(n_cells)),
            n_low=int(low.sum()), n_high=int(high.sum()),
            density_cut_low=float(q25), density_cut_high=float(q75),
            n_pathways=len(pathways),
            contrast_spearman=rho, contrast_pearson=pear,
            contrast_ci_lo=float(lo), contrast_ci_hi=float(hi),
            high_region_profile_spearman=prof_rho,
        )
        for j, p in enumerate(pathways):
            rows.append(dict(sample=label, pathway=p,
                             delta_measured=float(dm[j]),
                             delta_predicted=float(dp[j])))
    json.dump(out, open(os.path.join(OUT, "atera_density_regions.json"), "w"),
              indent=2)
    pd.DataFrame(rows).to_csv(
        os.path.join(OUT, "atera_density_region_contrasts.csv"), index=False)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
