#!/usr/bin/env python3
"""Protein region-mean uncertainty on the matched Xenium kidney section.

For Tumor vs Immune regions, propagate the empirical 22-protein residual
covariance (measured minus predicted, per spot) to region-mean differences.
This is the protein counterpart of the pathway Monte Carlo analysis.
"""
import json
import os

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import rankdata

ROOT = "/path/to/histoviriomics/analysis"
OUT = os.path.join(ROOT, "R1.8_uncertainty/region_validation")
RNG = np.random.default_rng(20261130)
N_DRAW = 2000

SPOTS = os.path.join(ROOT, "R1.1_Xenium_validation/data/spots_mapped.csv")
PATCH = os.path.join(ROOT, "R1.6_annotation_validation/results/patch_level_annotations.csv")
MEAS_PROT = os.path.join(ROOT, "R1.1_Xenium_validation/data/measured_pseudospot_protein_official.npz")
PRED_PROT = os.path.join(ROOT, "R1.1_Xenium_validation/data/predicted_protein_rosie.npz")
PAIRS_OFFICIAL = {
    "CD45": (1, "CD45"), "CD68": (2, "CD68"), "PD1": (4, "PD-1"),
    "CD8": (6, "CD8A"), "HLA-DR": (7, "HLA-DR"), "PanCK": (8, "PanCK"),
    "CD3e": (9, "CD3E"), "CD4": (10, "CD4"), "aSMA": (11, "alphaSMA"),
    "CD31": (12, "CD31"), "Vimentin": (13, "Vimentin"),
    "CD45RO": (14, "CD45RO"), "Ki67": (15, "Ki-67"), "CD20": (16, "CD20"),
    "CD11c": (17, "CD11c"), "PDL1": (19, "PD-L1"),
    "GranzymeB": (20, "GranzymeB"), "CD163": (24, "CD163"),
    "LAG3": (26, "LAG-3"), "ECad": (35, "E-Cadherin"),
    "VISTA": (37, "VISTA"), "PCNA": (40, "PCNA"),
}


def zscore_cols(x):
    mu = x.mean(0, keepdims=True)
    sd = x.std(0, keepdims=True)
    sd[sd < 1e-9] = 1.0
    return (x - mu) / sd


def main():
    spots = pd.read_csv(SPOTS)
    patch = pd.read_csv(PATCH, usecols=["X", "Y", "pathology_3class"])
    tree = cKDTree(patch[["X", "Y"]].to_numpy())
    _, idx = tree.query(spots[["he_x", "he_y"]].to_numpy(), k=1)
    spots["pathology_3class"] = patch["pathology_3class"].to_numpy()[idx]

    mp = np.load(MEAS_PROT, allow_pickle=True)
    meas_names = [str(x) for x in mp["proteins"]]
    meas = mp["mean"].astype(np.float64)
    pp = np.load(PRED_PROT, allow_pickle=True)
    pred_all = pp["raw"].astype(np.float64).T
    pairs = [(k, pi, meas_names.index(mi)) for k, (pi, mi) in PAIRS_OFFICIAL.items()
             if mi in meas_names]
    names = [p[0] for p in pairs]
    pm = np.column_stack([meas[:, p[2]] for p in pairs])
    ppred = np.column_stack([pred_all[:, p[1]] for p in pairs])

    valid = ((spots.n_cells_in_radius.to_numpy() >= 5)
             & spots.inside_measured_bbox.to_numpy()
             & spots.pathology_3class.isin(["Tumor", "Immune"]).to_numpy())
    labels = spots.pathology_3class.to_numpy()[valid]
    pm, ppred = pm[valid], ppred[valid]
    ok = np.isfinite(pm).all(1) & np.isfinite(ppred).all(1)
    pm, ppred, labels = pm[ok], ppred[ok], labels[ok]
    pm = zscore_cols(pm)
    ppred = zscore_cols(ppred)
    resid = pm - ppred
    print("spots", len(labels), "tumor", int((labels == "Tumor").sum()),
          "immune", int((labels == "Immune").sum()), flush=True)

    it = np.where(labels == "Tumor")[0]
    ii = np.where(labels == "Immune")[0]
    dm = pm[it].mean(0) - pm[ii].mean(0)
    dp = ppred[it].mean(0) - ppred[ii].mean(0)
    rho = float(np.corrcoef(rankdata(dm), rankdata(dp))[0, 1])

    # empirical residual bootstrap: resample residual vectors by spot within
    # each region, add to the predicted value, recompute the mean difference
    draws = np.empty((N_DRAW, len(names)), dtype=np.float32)
    for b in range(N_DRAW):
        rt = resid[RNG.choice(it, len(it), replace=True)]
        ri = resid[RNG.choice(ii, len(ii), replace=True)]
        sim_t = ppred[it] + rt
        sim_i = ppred[ii] + ri
        draws[b] = sim_t.mean(0) - sim_i.mean(0)
    lo = np.percentile(draws, 2.5, axis=0)
    hi = np.percentile(draws, 97.5, axis=0)

    rows = []
    for j, name in enumerate(names):
        rows.append(dict(
            protein=name,
            measured_tumor_minus_immune=float(dm[j]),
            predicted_tumor_minus_immune=float(dp[j]),
            ci_lo=float(lo[j]), ci_hi=float(hi[j]),
            ci_excludes_zero=bool(lo[j] > 0 or hi[j] < 0),
            direction_concordant=bool(np.sign(dm[j]) == np.sign(dp[j])),
        ))
    df = pd.DataFrame(rows).sort_values("measured_tumor_minus_immune",
                                        ascending=False)
    df.to_csv(os.path.join(OUT, "protein_region_uncertainty.csv"), index=False)

    summary = dict(
        n_spots_tumor=len(it), n_spots_immune=len(ii),
        n_proteins=len(names),
        contrast_spearman=rho,
        n_draws=N_DRAW,
        n_ci_excludes_zero=int(df.ci_excludes_zero.sum()),
        n_direction_concordant=int(df.direction_concordant.sum()),
        median_ci_width=float(np.median(hi - lo)),
        note="Empirical residual bootstrap within Tumor and Immune regions; "
             "residuals measured-minus-predicted after per-protein z-scoring; "
             "independent spot resampling ignores spatial autocorrelation.",
        rows=rows,
    )
    json.dump(summary, open(os.path.join(OUT, "protein_region_uncertainty.json"), "w"),
              indent=2)
    print(df.to_string(index=False))
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
