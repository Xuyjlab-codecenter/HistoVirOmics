#!/usr/bin/env python3
"""Mechanical-score input-uncertainty propagation on the Xenium kidney section.

The absolute mechanical score cannot be validated without a measured mechanical
reference.  Here we ask a narrower question: how much does the score move when
the RNA and protein inputs are perturbed by their measured prediction errors?

We compute a reduced mechanical score from the components available on this
section - cell density, PIEZO1/YAP1/WWTR1 (predicted RNA) and
Vimentin/aSMA (predicted protein; CollagenIV was all-NaN and excluded) - and propagate the empirical
RNA/protein residual SDs by Monte Carlo.  Morphology is measured and held
fixed.  This is an input-propagation analysis, not a validation of absolute
mechanical pressure.
"""
import json
import os

import anndata as ad
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = "/path/to/histoviriomics/analysis"
OUT = os.path.join(ROOT, "R1.8_uncertainty/region_validation")
RNG = np.random.default_rng(20261130)
N_DRAW = 1000
RADIUS_UM = 30.698949658457007

SPOTS = os.path.join(ROOT, "R1.1_Xenium_validation/data/spots_mapped.csv")
CELLS = "/path/to/data/dierpi/raw/extracted/cells.csv.gz"
PATCH = os.path.join(ROOT, "R1.6_annotation_validation/results/patch_level_annotations.csv")
MEAS_RNA = os.path.join(ROOT, "R1.1_Xenium_validation/data/measured_pseudospot_rna.npz")
PRED_RNA = ("/path/to/models/cz_test1/out/stpath/"
            "Xenium_V1_Human_Kidney_FFPE_Protein_updated_he_image/"
            "pred_gene_expression.h5ad")
MEAS_PROT = os.path.join(ROOT, "R1.1_Xenium_validation/data/measured_pseudospot_protein_official.npz")
PRED_PROT = os.path.join(ROOT, "R1.1_Xenium_validation/data/predicted_protein_rosie.npz")

PROT_IDX = {"aSMA": 11, "Vimentin": 13}
MEAS_PROT_NAMES = {"aSMA": "alphaSMA", "Vimentin": "Vimentin"}


def zscore(x):
    return (x - x.mean()) / (x.std() if x.std() > 0 else 1.0)


def minmax_fit(x):
    lo, hi = float(np.min(x)), float(np.max(x))
    if hi - lo < 1e-9:
        return np.zeros_like(x), lo, hi
    return (x - lo) / (hi - lo), lo, hi


def minmax_apply(x, lo, hi):
    return np.clip((x - lo) / (hi - lo if hi - lo > 1e-9 else 1.0), 0, 1)


def main():
    spots = pd.read_csv(SPOTS)
    cells = pd.read_csv(CELLS, usecols=["x_centroid", "y_centroid", "cell_area"])
    # assign cells to spots
    tree = cKDTree(cells[["x_centroid", "y_centroid"]].to_numpy())
    lists = tree.query_ball_point(spots[["x_um", "y_um"]].to_numpy(), r=RADIUS_UM)
    n_cells = np.array([len(x) for x in lists], dtype=np.float64)
    area_mean = np.array([cells.cell_area.to_numpy()[x].mean() if x else np.nan
                          for x in lists], dtype=np.float64)
    density = np.where(n_cells > 0, n_cells / np.maximum(area_mean, 1e-6), 0.0)

    # pathology labels
    patch = pd.read_csv(PATCH, usecols=["X", "Y", "pathology_3class"])
    ptree = cKDTree(patch[["X", "Y"]].to_numpy())
    _, pidx = ptree.query(spots[["he_x", "he_y"]].to_numpy(), k=1)
    labels = patch["pathology_3class"].to_numpy()[pidx]

    # predicted RNA components
    pred = ad.read_h5ad(PRED_RNA, backed="r")
    pred_genes = np.asarray(pred.var_names.astype(str))
    rna_idx = {g: int(np.where(pred_genes == g)[0][0])
               for g in ["PIEZO1", "YAP1", "WWTR1"]}
    Xpred = np.asarray(pred.X, dtype=np.float32)
    rna = np.column_stack([Xpred[:, rna_idx[g]] for g in
                           ["PIEZO1", "YAP1", "WWTR1"]]).astype(np.float64)
    del pred

    # predicted protein components
    pp = np.load(PRED_PROT, allow_pickle=True)
    praw = pp["raw"].astype(np.float64).T
    prot = np.column_stack([praw[:, PROT_IDX[k]] for k in
                            ["Vimentin", "aSMA"]])

    # measured RNA/protein for residual SDs
    mr = np.load(MEAS_RNA, allow_pickle=True)
    meas_genes = mr["genes"].astype(str)
    logcpm = mr["logcpm_spot"]
    # common measured/predicted genes for an RNA error scale
    common = [g for g in meas_genes if g in set(pred_genes)]
    mi = np.array([np.where(meas_genes == g)[0][0] for g in common])
    pi = np.array([np.where(pred_genes == g)[0][0] for g in common])
    rna_resid_sd = []
    for j in range(len(common)):
        a = zscore(logcpm[:, mi[j]].astype(np.float64))
        b = zscore(Xpred[:, pi[j]].astype(np.float64))
        rna_resid_sd.append(float(np.std(a - b)))
    rna_sd = float(np.median(rna_resid_sd))

    mp = np.load(MEAS_PROT, allow_pickle=True)
    mnames = [str(x) for x in mp["proteins"]]
    mprot = mp["mean"].astype(np.float64)
    prot_sd = {}
    for k, mn in MEAS_PROT_NAMES.items():
        j = mnames.index(mn)
        a = zscore(mprot[:, j])
        b = zscore(prot[:, ["Vimentin", "aSMA"].index(k)])
        prot_sd[k] = float(np.std(a - b))


    # valid spots
    valid = ((n_cells >= 5) & spots.inside_measured_bbox.to_numpy()
             & np.isin(labels, ["Tumor", "Immune"]))
    density = density[valid]
    rna = rna[valid]
    prot = prot[valid]
    labels = labels[valid]
    print("valid", int(valid.sum()), "tumor", int((labels == "Tumor").sum()),
          "immune", int((labels == "Immune").sum()), flush=True)

    # fit min-max on predicted values; components
    d_n, d_lo, d_hi = minmax_fit(density)
    r_norm = []
    r_pars = []
    for j in range(rna.shape[1]):
        v, lo, hi = minmax_fit(rna[:, j])
        r_norm.append(v); r_pars.append((lo, hi))
    p_norm = []
    p_pars = []
    for j in range(prot.shape[1]):
        v, lo, hi = minmax_fit(prot[:, j])
        p_norm.append(v); p_pars.append((lo, hi))
    score = (d_n + sum(r_norm) + sum(p_norm)) / (1 + len(r_norm) + len(p_norm))

    # Monte Carlo: density fixed; RNA/protein z-values perturbed by their
    # empirical residual SD, then mapped through the fixed min-max scale.
    # Convert SD from z units to raw units by multiplying by the raw SD.
    rna_raw_sd = [float(np.std(rna[:, j])) * rna_sd for j in range(rna.shape[1])]
    prot_raw_sd = [float(np.std(prot[:, j])) * prot_sd[k] for j, k in
                   enumerate(["Vimentin", "aSMA"])]

    draws = np.empty((N_DRAW, len(score)), dtype=np.float32)
    for b in range(N_DRAW):
        comps = [d_n]
        for j in range(rna.shape[1]):
            x = rna[:, j] + RNG.normal(0, rna_raw_sd[j], len(score))
            comps.append(minmax_apply(x, *r_pars[j]))
        for j in range(prot.shape[1]):
            x = prot[:, j] + RNG.normal(0, prot_raw_sd[j], len(score))
            comps.append(minmax_apply(x, *p_pars[j]))
        draws[b] = np.mean(comps, axis=0)
    spot_lo = np.percentile(draws, 2.5, axis=0)
    spot_hi = np.percentile(draws, 97.5, axis=0)

    it = np.where(labels == "Tumor")[0]
    ii = np.where(labels == "Immune")[0]
    diff_draws = draws[:, it].mean(1) - draws[:, ii].mean(1)
    diff_lo, diff_hi = np.percentile(diff_draws, [2.5, 97.5])
    rows = []
    for name, idx in [("Tumor", it), ("Immune", ii)]:
        mc = draws[:, idx].mean(1)
        rows.append(dict(
            region=name, n_spots=int(len(idx)),
            score_point=float(score[idx].mean()),
            score_mc_mean=float(mc.mean()),
            score_mean_ci_lo=float(np.percentile(mc, 2.5)),
            score_mean_ci_hi=float(np.percentile(mc, 97.5)),
            region_mean_ci_width=float(np.percentile(mc, 97.5) - np.percentile(mc, 2.5)),
            spot_interval_width_median=float(np.median(spot_hi[idx] - spot_lo[idx])),
        ))
    summary = dict(
        n_spots=int(valid.sum()),
        n_components=1 + len(r_norm) + len(p_norm),
        components=["density", "PIEZO1", "YAP1", "WWTR1",
                    "Vimentin", "aSMA"],
        rna_residual_sd_z=rna_sd,
        protein_residual_sd_z=prot_sd,
        spot_interval_width_median=float(np.median(spot_hi - spot_lo)),
        tumor_minus_immune=float(score[it].mean() - score[ii].mean()),
        tumor_minus_immune_ci_lo=float(diff_lo),
        tumor_minus_immune_ci_hi=float(diff_hi),
        regions=rows,
        note="Reduced mechanical score (density + PIEZO1/YAP1/WWTR1 + "
             "Vimentin/aSMA); morphology measured and fixed; CollagenIV was all-NaN "
             "and excluded; eccentricity/compactness not available on this section. "
             "Input-propagation only, not a measured mechanical validation.",
    )
    json.dump(summary, open(os.path.join(OUT, "mechanical_uncertainty.json"), "w"),
              indent=2)
    pd.DataFrame(rows).to_csv(
        os.path.join(OUT, "mechanical_region_summary.csv"), index=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
