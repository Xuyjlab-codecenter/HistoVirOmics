#!/usr/bin/env python3
"""Atera 4x4 spatial-bin pathway-mean comparison.

Single spots are noisy; do pathway means aggregated over spatial regions track
the measured region pattern?  For each sample, spots are split into 16
equal-area bins and, for each pathway, measured and predicted bin means are
correlated across the 16 bins.
"""
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

ROOT = "/path/to/histoviriomics/analysis/R1.8_uncertainty/atera_pathway_fullmap"
OUT = "/path/to/histoviriomics/analysis/R1.8_uncertainty/region_validation"
SAMPLES = {
    "Breast": "WTA_Preview_FFPE_Breast_Cancer",
    "Cervical": "WTA_Preview_FFPE_Cervical_Cancer",
    "CRC": "Atera_CRC",
}


def main():
    out = {}
    rows = []
    for label, sample in SAMPLES.items():
        z = np.load(os.path.join(ROOT, f"pathway_score_matrix_{sample}.npz"),
                    allow_pickle=True)
        measured = z["measured_auc"].astype(np.float64)
        predicted = z["predicted_auc"].astype(np.float64)
        xy = z["xy"].astype(np.float64)
        pathways = [str(p) for p in z["pathways"]]
        # equal-area 4x4 bins by within-sample quantiles
        qx = np.quantile(xy[:, 0], np.linspace(0, 1, 5))
        qy = np.quantile(xy[:, 1], np.linspace(0, 1, 5))
        bx = np.clip(np.searchsorted(qx, xy[:, 0], side="right") - 1, 0, 3)
        by = np.clip(np.searchsorted(qy, xy[:, 1], side="right") - 1, 0, 3)
        b = bx * 4 + by
        rhos = []
        for j in range(measured.shape[1]):
            mb = np.array([measured[b == k, j].mean() for k in range(16)
                           if np.any(b == k)])
            pb = np.array([predicted[b == k, j].mean() for k in range(16)
                           if np.any(b == k)])
            if len(mb) >= 4 and mb.std() > 1e-12 and pb.std() > 1e-12:
                rhos.append(float(spearmanr(mb, pb).statistic))
        rhos = np.array(rhos)
        out[label] = dict(
            n_spots=int(len(b)), n_bins=16, n_pathways=len(rhos),
            bin_mean_spearman_median=float(np.median(rhos)),
            q25=float(np.quantile(rhos, .25)),
            q75=float(np.quantile(rhos, .75)),
            frac_gt_0p3=float((rhos > 0.3).mean()),
            frac_gt_0p5=float((rhos > 0.5).mean()),
            frac_positive=float((rhos > 0).mean()),
        )
        for j, p in enumerate(pathways):
            # per-pathway rho for the table
            mb = np.array([measured[b == k, j].mean() for k in range(16)
                           if np.any(b == k)])
            pb = np.array([predicted[b == k, j].mean() for k in range(16)
                           if np.any(b == k)])
            rho = (float(spearmanr(mb, pb).statistic)
                   if len(mb) >= 4 and mb.std() > 1e-12 and pb.std() > 1e-12
                   else np.nan)
            rows.append(dict(sample=label, pathway=p, bin_mean_spearman=rho))
    json.dump(out, open(os.path.join(OUT, "atera_bin_pathway.json"), "w"), indent=2)
    pd.DataFrame(rows).to_csv(
        os.path.join(OUT, "atera_bin_pathway.csv"), index=False)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
