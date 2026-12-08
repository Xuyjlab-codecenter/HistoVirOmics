#!/usr/bin/env python3
"""R1.1 diagnostics: why is measured R1A-protein coupling hard to recover?

1. Measured local coupling is re-estimated with k=17 and k=25 and compared
   with the k=9 map (reliability of the local statistic).
2. For each pair, the product of the individual RNA and protein prediction
   accuracies is compared with the observed coupling concordance (attenuation
   expected from prediction error).
3. Measured coupling category fractions (positive / null / negative).
"""
import glob
import json
import os
import numpy as np
import pandas as pd
import h5py
from scipy.spatial import cKDTree
from scipy.stats import rankdata, spearmanr

ROOT = "/path/to/histoviriomics/analysis/R1.1_Xenium_validation"
DATA = os.path.join(ROOT, "data")
RES = os.path.join(ROOT, "results")
PRED_H5AD = "/path/to/models/cz_test1/out/stpath/Xenium_V1_Human_Kidney_FFPE_Protein_updated_he_image/pred_gene_expression.h5ad"
R_THR = 0.1

PROTEIN_TO_GENES = {
    "CD45": ["PTPRC"], "CD68": ["CD68"], "PD1": ["PDCD1"], "CD8": ["CD8A"],
    "HLA-DR": ["HLA-DRA", "HLA-DRB1"], "PanCK": ["KRT8", "KRT18"],
    "CD3e": ["CD3E"], "CD4": ["CD4"], "aSMA": ["ACTA2"], "CD31": ["PECAM1"],
    "Vimentin": ["VIM"], "CD45RO": ["PTPRC"], "Ki67": ["MKI67"],
    "CD20": ["MS4A1"], "CD11c": ["ITGAX"], "PDL1": ["CD274"],
    "GranzymeB": ["GZMB"], "CD163": ["CD163"], "LAG3": ["LAG3"],
    "ECad": ["CDH1"], "VISTA": ["VSIR"], "PCNA": ["PCNA"],
}
PROT_NAME = {"CD45": "CD45", "CD68": "CD68", "PD1": "PD-1", "CD8": "CD8A",
             "HLA-DR": "HLA-DR", "PanCK": "PanCK", "CD3e": "CD3E", "CD4": "CD4",
             "aSMA": "alphaSMA", "CD31": "CD31", "Vimentin": "Vimentin",
             "CD45RO": "CD45RO", "Ki67": "Ki-67", "CD20": "CD20",
             "CD11c": "CD11c", "PDL1": "PD-L1", "GranzymeB": "GranzymeB",
             "CD163": "CD163", "LAG3": "LAG-3", "ECad": "E-Cadherin",
             "VISTA": "VISTA", "PCNA": "PCNA"}

def local_corr(X, Y, nb):
    A = X[nb]; B = Y[nb]
    ra = rankdata(A, axis=1); rb = rankdata(B, axis=1)
    ra = ra - ra.mean(axis=1, keepdims=True)
    rb = rb - rb.mean(axis=1, keepdims=True)
    num = (ra * rb).sum(1)
    den = np.sqrt((ra * ra).sum(1) * (rb * rb).sum(1))
    out = np.full(len(nb), np.nan)
    ok = den > 1e-12
    out[ok] = num[ok] / den[ok]
    return out

def main():
    with h5py.File(PRED_H5AD, "r") as f:
        pgenes = np.array([x.decode() for x in f["var"]["_index"][:]])
        Xr = f["X"][:]
    pidx = {g: i for i, g in enumerate(pgenes)}
    z = np.load(os.path.join(DATA, "measured_pseudospot_rna.npz"), allow_pickle=True)
    mgenes = z["genes"].astype(str); logcpm = z["logcpm_spot"]; n_cells = z["n_cells"]
    midx = {g: i for i, g in enumerate(mgenes)}
    off = np.load(os.path.join(DATA, "measured_pseudospot_protein_official.npz"),
                  allow_pickle=True)
    onames = [str(x) for x in off["proteins"]]; oidx = {n: i for i, n in enumerate(onames)}
    Mp = off["mean"].T
    spots = pd.read_csv(os.path.join(DATA, "spots_mapped.csv"))
    valid = (n_cells >= 5) & spots.inside_measured_bbox.to_numpy()
    xy = spots.loc[valid, ["x_um", "y_um"]].to_numpy()
    tree = cKDTree(xy)
    nbs = {k: tree.query(xy, k=k)[1] for k in (9, 17, 25)}
    rna_tab = pd.read_csv(os.path.join(RES, "per_gene_rna_metrics.csv"))
    prot_tab = pd.read_csv(os.path.join(RES, "per_protein_metrics_official.csv"))
    rows = []
    for prot, genes in PROTEIN_TO_GENES.items():
        mname = PROT_NAME.get(prot)
        if mname is None or mname not in oidx:
            continue
        mi = oidx[mname]
        for g in genes:
            if g not in pidx or g not in midx:
                continue
            yg = logcpm[:, midx[g]][valid].astype(np.float64)
            yp = Mp[mi][valid].astype(np.float64)
            if yg.std() < 1e-9 or yp.std() < 1e-9:
                continue
            r9 = local_corr(yg, yp, nbs[9])
            r17 = local_corr(yg, yp, nbs[17])
            r25 = local_corr(yg, yp, nbs[25])
            ok = np.isfinite(r9) & np.isfinite(r17) & np.isfinite(r25)
            if ok.sum() < 100:
                continue
            rel17 = float(spearmanr(r9[ok], r17[ok])[0])
            rel25 = float(spearmanr(r9[ok], r25[ok])[0])
            frac_pos = float((r9[ok] > R_THR).mean())
            frac_null = float((np.abs(r9[ok]) <= R_THR).mean())
            frac_neg = float((r9[ok] < -R_THR).mean())
            rr = rna_tab.loc[rna_tab.gene == g, "spearman"]
            pp = prot_tab.loc[prot_tab.protein == prot, "spearman"]
            product = float(rr.iloc[0] * pp.iloc[0]) if len(rr) and len(pp) else np.nan
            rows.append(dict(protein=prot, gene=g, reliability_k9_k17=rel17,
                             reliability_k9_k25=rel25,
                             measured_frac_positive=frac_pos,
                             measured_frac_null=frac_null,
                             measured_frac_negative=frac_neg,
                             rho_rna=float(rr.iloc[0]) if len(rr) else np.nan,
                             rho_protein=float(pp.iloc[0]) if len(pp) else np.nan,
                             accuracy_product=product))
    d = pd.DataFrame(rows)
    coup = pd.read_csv(os.path.join(RES, "coupling_per_pair.csv"))
    d = d.merge(coup[["protein", "gene", "r_pred_vs_meas_spearman"]],
                on=["protein", "gene"], how="left")
    d.to_csv(os.path.join(RES, "coupling_diagnostics.csv"), index=False)
    summary = {
        "n_pairs": len(d),
        "median_reliability_k9_k17": float(d.reliability_k9_k17.median()),
        "median_reliability_k9_k25": float(d.reliability_k9_k25.median()),
        "median_measured_frac_positive": float(d.measured_frac_positive.median()),
        "median_measured_frac_null": float(d.measured_frac_null.median()),
        "median_measured_frac_negative": float(d.measured_frac_negative.median()),
        "median_accuracy_product": float(d.accuracy_product.median()),
        "corr_product_vs_coupling": float(spearmanr(
            d.accuracy_product.dropna(),
            d.r_pred_vs_meas_spearman.loc[d.accuracy_product.notna()])[0]),
    }
    with open(os.path.join(RES, "coupling_diagnostics_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(d.round(3).to_string(index=False))
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
