#!/usr/bin/env python3
"""Region-level (ROI-like) validation on the matched Xenium kidney section.

Question: single-spot predictions are noisy, but are group-level comparisons
between tissue regions reliable?  We use the official 10x pathology annotation
(Tumor / Immune / Stroma) and compare measured vs predicted region means for
RNA and protein.

Outputs:
  region_metrics.json
  rna_region_contrasts.csv
  protein_region_contrasts.csv
  rna_region_means.csv
  protein_region_means.csv
"""
import json
import os
import sys

import anndata as ad
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import rankdata

ROOT = "/path/to/histoviriomics/analysis"
OUT = os.path.join(ROOT, "R1.8_uncertainty/region_validation")
os.makedirs(OUT, exist_ok=True)

SPOTS = os.path.join(ROOT, "R1.1_Xenium_validation/data/spots_mapped.csv")
PATCH = os.path.join(ROOT, "R1.6_annotation_validation/results/patch_level_annotations.csv")
MEAS_RNA = os.path.join(ROOT, "R1.1_Xenium_validation/data/measured_pseudospot_rna.npz")
PRED_RNA = ("/path/to/models/cz_test1/out/stpath/"
            "Xenium_V1_Human_Kidney_FFPE_Protein_updated_he_image/"
            "pred_gene_expression.h5ad")
PER_GENE = os.path.join(ROOT, "R1.1_Xenium_validation/results/per_gene_rna_metrics.csv")
MEAS_PROT = os.path.join(ROOT, "R1.1_Xenium_validation/data/"
                                "measured_pseudospot_protein_official.npz")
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
REGIONS = ["Tumor", "Immune", "Stroma"]
PAIRS = [("Tumor", "Immune"), ("Tumor", "Stroma"), ("Immune", "Stroma")]
RNG = np.random.default_rng(20261130)
N_BOOT = 1000


def region_means(mat, labels, regions):
    out = {}
    for r in regions:
        m = labels == r
        out[r] = mat[m].mean(0)
    return out


def contrast_table(means, genes, modality):
    rows = []
    for a, b in PAIRS:
        delta = means[a] - means[b]
        rows.append(pd.DataFrame({
            "modality": modality, "region_a": a, "region_b": b,
            "feature": genes, "delta": delta,
            "mean_a": means[a], "mean_b": means[b],
        }))
    return pd.concat(rows, ignore_index=True)


def contrast_corr(meas_means, pred_means, genes, a, b, meas_mat, pred_mat,
                  labels, idx_a, idx_b):
    dm = meas_means[a] - meas_means[b]
    dp = pred_means[a] - pred_means[b]
    rho = float(np.corrcoef(rankdata(dm), rankdata(dp))[0, 1])
    pear = float(np.corrcoef(dm, dp)[0, 1])
    # bootstrap spots within each region; recompute both means and the
    # cross-feature contrast correlation
    boot = []
    for _ in range(N_BOOT):
        ia = RNG.choice(idx_a, len(idx_a), replace=True)
        ib = RNG.choice(idx_b, len(idx_b), replace=True)
        dmb = meas_mat[ia].mean(0) - meas_mat[ib].mean(0)
        dpb = pred_mat[ia].mean(0) - pred_mat[ib].mean(0)
        boot.append(float(np.corrcoef(rankdata(dmb), rankdata(dpb))[0, 1]))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(region_a=a, region_b=b, n_a=len(idx_a), n_b=len(idx_b),
                spearman=rho, pearson=pear, ci_lo=float(lo), ci_hi=float(hi))


def zscore_cols(mat):
    mu = mat.mean(0, keepdims=True)
    sd = mat.std(0, keepdims=True)
    sd[sd < 1e-9] = 1.0
    return (mat - mu) / sd


def main():
    spots = pd.read_csv(SPOTS)
    patch = pd.read_csv(PATCH, usecols=["X", "Y", "pathology_3class"])
    tree = cKDTree(patch[["X", "Y"]].to_numpy())
    dist, idx = tree.query(spots[["he_x", "he_y"]].to_numpy(), k=1)
    spots["pathology_3class"] = patch["pathology_3class"].to_numpy()[idx]
    spots["patch_dist_px"] = dist

    z = np.load(MEAS_RNA, allow_pickle=True)
    meas_genes = z["genes"].astype(str)
    meas = z["logcpm_spot"]
    n_cells = z["n_cells"]
    pred = ad.read_h5ad(PRED_RNA, backed="r")
    pred_genes = np.asarray(pred.var_names.astype(str))
    # evaluable genes from R1.1 (detection >= 10%, non-zero variance)
    per_gene = pd.read_csv(PER_GENE)
    keep = [g for g in per_gene.gene.astype(str) if g in set(meas_genes) and g in set(pred_genes)]
    mi = np.array([np.where(meas_genes == g)[0][0] for g in keep])
    pi = np.array([np.where(pred_genes == g)[0][0] for g in keep])
    Xpred = np.asarray(pred.X, dtype=np.float32)[:, pi]
    meas = meas[:, mi]
    del pred

    valid = ((n_cells >= 5) & spots.inside_measured_bbox.to_numpy()
             & spots.pathology_3class.isin(REGIONS).to_numpy())
    labels = spots.pathology_3class.to_numpy()[valid]
    meas_v = meas[valid]
    pred_v = Xpred[valid]
    print("valid spots", valid.sum(), {r: int((labels == r).sum()) for r in REGIONS},
          "genes", len(keep), flush=True)

    # z-score each gene across valid spots so region contrasts are not
    # dominated by baseline expression level
    meas_z = zscore_cols(meas_v)
    pred_z = zscore_cols(pred_v)
    means_m = region_means(meas_z, labels, REGIONS)
    means_p = region_means(pred_z, labels, REGIONS)
    rna_contrasts = contrast_table(
        {r: means_m[r] - means_p[r] for r in REGIONS}, keep, "RNA")  # placeholder
    # measured and predicted contrast tables separately
    rows = []
    for a, b in PAIRS:
        rows.append(pd.DataFrame({
            "modality": "RNA", "region_a": a, "region_b": b, "feature": keep,
            "delta_measured": means_m[a] - means_m[b],
            "delta_predicted": means_p[a] - means_p[b],
            "mean_measured_a": means_m[a], "mean_measured_b": means_m[b],
            "mean_predicted_a": means_p[a], "mean_predicted_b": means_p[b],
        }))
    rna_contrasts = pd.concat(rows, ignore_index=True)
    rna_contrasts.to_csv(os.path.join(OUT, "rna_region_contrasts.csv"), index=False)

    rna_metrics = []
    for a, b in PAIRS:
        ia = np.where(labels == a)[0]
        ib = np.where(labels == b)[0]
        rna_metrics.append(contrast_corr(
            means_m, means_p, keep, a, b, meas_z, pred_z, labels, ia, ib))

    # region-mean profile correlation (measured vs predicted) per region
    rna_region_profile = {}
    for r in REGIONS:
        dm, dp = means_m[r], means_p[r]
        rna_region_profile[r] = dict(
            spearman=float(np.corrcoef(rankdata(dm), rankdata(dp))[0, 1]),
            pearson=float(np.corrcoef(dm, dp)[0, 1]))

    # ---------------- protein ----------------
    mp = np.load(MEAS_PROT, allow_pickle=True)
    meas_prot_names = [str(x) for x in mp["proteins"]]
    meas_prot = mp["mean"].astype(np.float64)
    pp = np.load(PRED_PROT, allow_pickle=True)
    pred_prot_all = pp["raw"].astype(np.float64).T  # spots x 50
    pairs = [(k, pi, meas_prot_names.index(mi)) for k, (pi, mi) in PAIRS_OFFICIAL.items()
             if mi in meas_prot_names]
    prot_names = [p[0] for p in pairs]
    pm = np.column_stack([meas_prot[:, p[2]] for p in pairs])
    ppred = np.column_stack([pred_prot_all[:, p[1]] for p in pairs])
    pm = pm[valid]
    ppred = ppred[valid]
    ok = np.isfinite(pm).all(1) & np.isfinite(ppred).all(1)
    pm, ppred, plabels = pm[ok], ppred[ok], labels[ok]
    print("protein spots", ok.sum(), "channels", len(prot_names), flush=True)
    pm_z = zscore_cols(pm)
    pp_z = zscore_cols(ppred)
    pmeans_m = region_means(pm_z, plabels, REGIONS)
    pmeans_p = region_means(pp_z, plabels, REGIONS)
    prows = []
    for a, b in PAIRS:
        prows.append(pd.DataFrame({
            "modality": "protein", "region_a": a, "region_b": b, "feature": prot_names,
            "delta_measured": pmeans_m[a] - pmeans_m[b],
            "delta_predicted": pmeans_p[a] - pmeans_p[b],
            "mean_measured_a": pmeans_m[a], "mean_measured_b": pmeans_m[b],
            "mean_predicted_a": pmeans_p[a], "mean_predicted_b": pmeans_p[b],
        }))
    protein_contrasts = pd.concat(prows, ignore_index=True)
    protein_contrasts.to_csv(os.path.join(OUT, "protein_region_contrasts.csv"), index=False)

    protein_metrics = []
    for a, b in PAIRS:
        ia = np.where(plabels == a)[0]
        ib = np.where(plabels == b)[0]
        protein_metrics.append(contrast_corr(
            pmeans_m, pmeans_p, prot_names, a, b, pm_z, pp_z, plabels, ia, ib))

    protein_region_profile = {}
    for r in REGIONS:
        dm, dp = pmeans_m[r], pmeans_p[r]
        protein_region_profile[r] = dict(
            spearman=float(np.corrcoef(rankdata(dm), rankdata(dp))[0, 1]),
            pearson=float(np.corrcoef(dm, dp)[0, 1]))

    # key marker region differences (z units)
    key_markers = [m for m in ["CD45", "CD3e", "CD8", "PanCK", "ECad",
                               "Vimentin", "aSMA", "CD68", "CD163"]
                   if m in prot_names]
    key_rows = []
    for m in key_markers:
        j = prot_names.index(m)
        for a, b in [("Immune", "Tumor"), ("Tumor", "Immune"),
                     ("Stroma", "Tumor"), ("Tumor", "Stroma")]:
            key_rows.append(dict(
                marker=m, region_a=a, region_b=b,
                measured_delta=float(pmeans_m[a][j] - pmeans_m[b][j]),
                predicted_delta=float(pmeans_p[a][j] - pmeans_p[b][j])))

    metrics = dict(
        n_spots_total=int(len(spots)),
        n_spots_valid=int(valid.sum()),
        region_counts={r: int((labels == r).sum()) for r in REGIONS},
        n_genes=len(keep),
        n_proteins=len(prot_names),
        rna_region_profile=rna_region_profile,
        rna_region_contrasts=rna_metrics,
        protein_region_profile=protein_region_profile,
        protein_region_contrasts=protein_metrics,
        key_marker_region_differences=key_rows,
        note="Official 10x pathology annotation assigned to spots by nearest "
             "Loki patch; regions are Tumor/Immune/Stroma. Z-scored per feature "
             "across valid spots before region means. Bootstrap resamples spots "
             "within regions and ignores spatial autocorrelation.",
    )
    json.dump(metrics, open(os.path.join(OUT, "region_metrics.json"), "w"), indent=2)

    # region mean tables (z units)
    pd.DataFrame({r: means_m[r] for r in REGIONS}, index=keep).to_csv(
        os.path.join(OUT, "rna_region_means.csv"))
    pd.DataFrame({r: pmeans_m[r] for r in REGIONS}, index=prot_names).to_csv(
        os.path.join(OUT, "protein_region_means.csv"))
    print(json.dumps({k: metrics[k] for k in
                      ["region_counts", "rna_region_contrasts",
                       "protein_region_contrasts"]}, indent=2))


if __name__ == "__main__":
    main()
