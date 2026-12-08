#!/usr/bin/env python3
"""Permutation null for the Tumor-vs-Immune region contrast correlation.

Both measured and predicted expression are spatially smooth, so a high
region-contrast correlation could in principle reflect shared spatial
structure rather than prediction accuracy.  We permute the region labels
across spots (preserving group sizes), recompute both contrasts and their
cross-feature correlation, and report the empirical p value.
"""
import json
import os

import anndata as ad
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import rankdata

ROOT = "/path/to/histoviriomics/analysis"
OUT = os.path.join(ROOT, "R1.8_uncertainty/region_validation")
RNG = np.random.default_rng(20261130)
N_PERM = 1000

SPOTS = os.path.join(ROOT, "R1.1_Xenium_validation/data/spots_mapped.csv")
PATCH = os.path.join(ROOT, "R1.6_annotation_validation/results/patch_level_annotations.csv")
MEAS_RNA = os.path.join(ROOT, "R1.1_Xenium_validation/data/measured_pseudospot_rna.npz")
PRED_RNA = ("/path/to/models/cz_test1/out/stpath/"
            "Xenium_V1_Human_Kidney_FFPE_Protein_updated_he_image/"
            "pred_gene_expression.h5ad")
PER_GENE = os.path.join(ROOT, "R1.1_Xenium_validation/results/per_gene_rna_metrics.csv")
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


def contrast_corr(meas, pred, labels, n1, n2):
    it = np.where(labels == 0)[0]
    ii = np.where(labels == 1)[0]
    dm = meas[it].mean(0) - meas[ii].mean(0)
    dp = pred[it].mean(0) - pred[ii].mean(0)
    return float(np.corrcoef(rankdata(dm), rankdata(dp))[0, 1])


def main():
    spots = pd.read_csv(SPOTS)
    patch = pd.read_csv(PATCH, usecols=["X", "Y", "pathology_3class"])
    tree = cKDTree(patch[["X", "Y"]].to_numpy())
    _, idx = tree.query(spots[["he_x", "he_y"]].to_numpy(), k=1)
    labels = patch["pathology_3class"].to_numpy()[idx]

    z = np.load(MEAS_RNA, allow_pickle=True)
    mg = z["genes"].astype(str)
    meas = z["logcpm_spot"]
    n_cells = z["n_cells"]
    pred = ad.read_h5ad(PRED_RNA, backed="r")
    pg = np.asarray(pred.var_names.astype(str))
    per_gene = pd.read_csv(PER_GENE)
    keep = [g for g in per_gene.gene.astype(str) if g in set(mg) and g in set(pg)]
    mi = np.array([np.where(mg == g)[0][0] for g in keep])
    pi = np.array([np.where(pg == g)[0][0] for g in keep])
    Xp = np.asarray(pred.X, dtype=np.float32)[:, pi]
    meas = meas[:, mi]
    del pred
    valid = ((n_cells >= 5) & spots.inside_measured_bbox.to_numpy()
             & np.isin(labels, ["Tumor", "Immune"]))
    lab = labels[valid]
    mz = zscore_cols(meas[valid])
    pz = zscore_cols(Xp[valid])
    y = (lab == "Immune").astype(int)  # 1 = Immune, 0 = Tumor
    obs = contrast_corr(mz, pz, y, int((y == 0).sum()), int((y == 1).sum()))
    null = []
    for _ in range(N_PERM):
        yp = RNG.permutation(y)
        null.append(contrast_corr(mz, pz, yp, int((yp == 0).sum()),
                                  int((yp == 1).sum())))
    null = np.array(null)
    rna = dict(observed=obs, null_median=float(np.median(null)),
               null_q95=float(np.quantile(null, .95)),
               p_empirical=float((1 + np.sum(null >= obs)) / (N_PERM + 1)),
               n_perm=N_PERM, n_features=len(keep))

    mp = np.load(MEAS_PROT, allow_pickle=True)
    mn = [str(x) for x in mp["proteins"]]
    mprot = mp["mean"].astype(np.float64)
    pp = np.load(PRED_PROT, allow_pickle=True)
    praw = pp["raw"].astype(np.float64).T
    pairs = [(k, p, mn.index(m)) for k, (p, m) in PAIRS_OFFICIAL.items()
             if m in mn]
    pm = np.column_stack([mprot[:, p[2]] for p in pairs])[valid]
    ppred = np.column_stack([praw[:, p[1]] for p in pairs])[valid]
    ok = np.isfinite(pm).all(1) & np.isfinite(ppred).all(1)
    pmz = zscore_cols(pm[ok])
    ppz = zscore_cols(ppred[ok])
    y2 = (lab[ok] == "Immune").astype(int)
    obs2 = contrast_corr(pmz, ppz, y2, int((y2 == 0).sum()), int((y2 == 1).sum()))
    null2 = []
    for _ in range(N_PERM):
        yp = RNG.permutation(y2)
        null2.append(contrast_corr(pmz, ppz, yp, int((yp == 0).sum()),
                                   int((yp == 1).sum())))
    null2 = np.array(null2)
    prot = dict(observed=obs2, null_median=float(np.median(null2)),
                null_q95=float(np.quantile(null2, .95)),
                p_empirical=float((1 + np.sum(null2 >= obs2)) / (N_PERM + 1)),
                n_perm=N_PERM, n_features=len(pairs))

    out = dict(rna=rna, protein=prot,
               note="Region labels permuted across spots within the Tumor/Immune "
                    "subset; both contrasts recomputed; empirical p is "
                    "one-sided for the observed correlation.")
    json.dump(out, open(os.path.join(OUT, "region_null.json"), "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
