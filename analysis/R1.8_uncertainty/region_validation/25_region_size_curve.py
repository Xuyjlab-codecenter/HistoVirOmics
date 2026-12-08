#!/usr/bin/env python3
"""How large must an ROI be for a reliable region-level comparison?

Subsample Tumor and Immune spots to n spots per region, recompute the
measured-vs-predicted region contrast across genes/proteins, and report the
median correlation and 5th-95th percentile over random draws.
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
SIZES = [25, 50, 100, 200, 500, 1000, 2000]
N_DRAW = 200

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


def curve(meas, pred, it, ii, features):
    rows = []
    for n in SIZES:
        if n > len(it) or n > len(ii):
            continue
        vals = []
        for _ in range(N_DRAW):
            a = RNG.choice(it, n, replace=False)
            b = RNG.choice(ii, n, replace=False)
            dm = meas[a].mean(0) - meas[b].mean(0)
            dp = pred[a].mean(0) - pred[b].mean(0)
            vals.append(float(np.corrcoef(rankdata(dm), rankdata(dp))[0, 1]))
        rows.append(dict(n_per_region=n, n_features=len(features),
                         median=float(np.median(vals)),
                         q05=float(np.percentile(vals, 5)),
                         q95=float(np.percentile(vals, 95))))
    return rows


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
    meas_z = zscore_cols(meas[valid])
    pred_z = zscore_cols(Xp[valid])
    it = np.where(lab == "Tumor")[0]
    ii = np.where(lab == "Immune")[0]
    rna = curve(meas_z, pred_z, it, ii, keep)

    mp = np.load(MEAS_PROT, allow_pickle=True)
    mn = [str(x) for x in mp["proteins"]]
    mprot = mp["mean"].astype(np.float64)
    pp = np.load(PRED_PROT, allow_pickle=True)
    praw = pp["raw"].astype(np.float64).T
    pairs = [(k, p, mn.index(m)) for k, (p, m) in PAIRS_OFFICIAL.items()
             if m in mn]
    pm = np.column_stack([mprot[:, p[2]] for p in pairs])[valid]
    ppred = np.column_stack([praw[:, p[1]] for p in pairs])[valid]
    both = np.isfinite(pm).all(1) & np.isfinite(ppred).all(1)
    pm_z = zscore_cols(pm[both])
    pp_z = zscore_cols(ppred[both])
    lab2 = lab[both]
    it2 = np.where(lab2 == "Tumor")[0]
    ii2 = np.where(lab2 == "Immune")[0]
    prot = curve(pm_z, pp_z, it2, ii2, [p[0] for p in pairs])

    out = dict(
        rna=dict(n_features=len(keep), n_tumor=len(it), n_immune=len(ii),
                 curve=rna),
        protein=dict(n_features=len(pairs), n_tumor=len(it2),
                     n_immune=len(ii2), curve=prot),
        note="Random subsampling of spots within Tumor/Immune regions; "
             "correlation is across features of the measured-vs-predicted "
             "region mean contrast. 200 draws per size.",
    )
    json.dump(out, open(os.path.join(OUT, "region_size_curve.json"), "w"),
              indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
