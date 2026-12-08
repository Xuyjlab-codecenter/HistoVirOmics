#!/usr/bin/env python3
"""Permutation null for the Atera high-vs-low-density pathway contrast."""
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
N_PERM = 1000


def zscore_cols(x):
    mu = x.mean(0, keepdims=True)
    sd = x.std(0, keepdims=True)
    sd[sd < 1e-9] = 1.0
    return (x - mu) / sd


def main():
    out = {}
    for label, sample in SAMPLES.items():
        z = np.load(os.path.join(ROOT, f"pathway_score_matrix_{sample}.npz"),
                    allow_pickle=True)
        m = zscore_cols(z["measured_auc"].astype(np.float64))
        p = zscore_cols(z["predicted_auc"].astype(np.float64))
        nc = z["n_cells"].astype(np.float64)
        q25, q75 = np.quantile(nc, [0.25, 0.75])
        y = np.where(nc <= q25, 0, np.where(nc >= q75, 1, -1))
        keep = y >= 0
        m, p, y = m[keep], p[keep], y[keep]
        def corr(yy):
            a = m[yy == 1].mean(0) - m[yy == 0].mean(0)
            b = p[yy == 1].mean(0) - p[yy == 0].mean(0)
            return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])
        obs = corr(y)
        null = np.array([corr(RNG.permutation(y)) for _ in range(N_PERM)])
        out[label] = dict(
            observed=obs, null_median=float(np.median(null)),
            null_q95=float(np.quantile(null, .95)),
            p_empirical=float((1 + np.sum(null >= obs)) / (N_PERM + 1)),
            n_perm=N_PERM, n_low=int((y == 0).sum()), n_high=int((y == 1).sum()),
            n_pathways=int(m.shape[1]),
        )
    json.dump(out, open(os.path.join(OUT, "atera_density_null.json"), "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
