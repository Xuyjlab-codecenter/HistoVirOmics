#!/usr/bin/env python3
"""R1.1 step 5: validate predicted RNA-protein coupling against measured
Xenium RNA + protein coupling on the same spots.

Predicted: STPath RNA (z-score) + ROSIE protein (raw).
Measured:  Xenium pseudospot logCPM RNA + morphology protein (raw).
Neighbourhood: k=9 (spot + 8 nearest valid spots), local Spearman r.
Categories: positive (r>0.1), mRNA+protein-, mRNA-protein+, other negative
(r<-0.1), null (|r|<=0.1), following the manuscript.
Concordance: per-pair correlation of predicted vs measured local r; 5-class
accuracy / Cohen's kappa / per-class F1; shared-image permutation null.
"""
import json
import os
import numpy as np
import pandas as pd
import h5py
from scipy.spatial import cKDTree
from scipy.stats import rankdata, spearmanr, pearsonr
from sklearn.metrics import (accuracy_score, cohen_kappa_score, f1_score,
                             confusion_matrix)

ROOT = "/path/to/histoviriomics/analysis/R1.1_Xenium_validation"
DATA = os.path.join(ROOT, "data")
RES = os.path.join(ROOT, "results")
PRED_H5AD = "/path/to/models/cz_test1/out/stpath/Xenium_V1_Human_Kidney_FFPE_Protein_updated_he_image/pred_gene_expression.h5ad"
R_THRESHOLD = 0.1
K = 9
N_PERM = 20
RNG = np.random.default_rng(20261116)

PROTEIN_TO_GENES = {
    "CD45": ["PTPRC"], "CD68": ["CD68"], "CD14": ["CD14"], "PD1": ["PDCD1"],
    "FoxP3": ["FOXP3"], "CD8": ["CD8A"], "HLA-DR": ["HLA-DRA", "HLA-DRB1"],
    "PanCK": ["KRT8", "KRT18", "KRT19"], "CD3e": ["CD3E"], "CD4": ["CD4"],
    "aSMA": ["ACTA2"], "CD31": ["PECAM1"], "Vimentin": ["VIM"],
    "CD45RO": ["PTPRC"], "Ki67": ["MKI67"], "CD20": ["MS4A1"],
    "CD11c": ["ITGAX"], "Podoplanin": ["PDPN"], "PDL1": ["CD274"],
    "GranzymeB": ["GZMB"], "CD38": ["CD38"], "CD141": ["THBD"],
    "CD21": ["CR2"], "CD163": ["CD163"], "BCL2": ["BCL2"], "LAG3": ["LAG3"],
    "EpCAM": ["EPCAM"], "CD44": ["CD44"], "ICOS": ["ICOS"], "GATA3": ["GATA3"],
    "Gal3": ["LGALS3"], "CD39": ["ENTPD1"], "CD34": ["CD34"], "TIGIT": ["TIGIT"],
    "ECad": ["CDH1"], "CD40": ["CD40"], "VISTA": ["VSIR"], "HLA-A": ["HLA-A"],
    "PCNA": ["PCNA"], "ATM": ["ATM"], "TP63": ["TP63"], "IFNg": ["IFNG"],
    "Keratin8/18": ["KRT8", "KRT18"], "IDO1": ["IDO1"], "CD79a": ["CD79A"],
    "HLA-E": ["HLA-E"], "CollagenIV": ["COL4A1", "COL4A2"], "CD66": ["CEACAM5"],
}

FIRST_GENE = {prot: genes[0] for prot, genes in PROTEIN_TO_GENES.items()}
# ROSIE index -> official measured protein feature name (None if absent)
PROT_IDX = {"CD45": (1, "CD45"), "CD68": (2, "CD68"), "PD1": (4, "PD-1"),
            "CD8": (6, "CD8A"), "HLA-DR": (7, "HLA-DR"), "PanCK": (8, "PanCK"),
            "CD3e": (9, "CD3E"), "CD4": (10, "CD4"), "aSMA": (11, "alphaSMA"),
            "CD31": (12, "CD31"), "Vimentin": (13, "Vimentin"),
            "CD45RO": (14, "CD45RO"), "Ki67": (15, "Ki-67"), "CD20": (16, "CD20"),
            "CD11c": (17, "CD11c"), "PDL1": (19, "PD-L1"),
            "GranzymeB": (20, "GranzymeB"), "CD163": (24, "CD163"),
            "LAG3": (26, "LAG-3"), "ECad": (35, "E-Cadherin"),
            "VISTA": (37, "VISTA"), "PCNA": (40, "PCNA")}

def local_corr(X, Y, nb):
    """Row-wise Spearman for windows nb (n x k). X/Y are (n,) arrays."""
    A = X[nb]; B = Y[nb]
    ra = rankdata(A, axis=1); rb = rankdata(B, axis=1)
    ra = ra - ra.mean(axis=1, keepdims=True); rb = rb - rb.mean(axis=1, keepdims=True)
    num = (ra * rb).sum(axis=1)
    den = np.sqrt((ra * ra).sum(axis=1) * (rb * rb).sum(axis=1))
    out = np.full(len(nb), np.nan)
    ok = den > 1e-12
    out[ok] = num[ok] / den[ok]
    return out

def classify(r, gene_center, prot_center, gene_med, prot_med):
    lab = np.full(len(r), "Null correlation", dtype=object)
    pos = r > R_THRESHOLD
    neg = r < -R_THRESHOLD
    lab[pos] = "Positive correlation"
    lab[neg & (gene_center > gene_med) & (prot_center < prot_med)] = "mRNA+ protein-"
    lab[neg & (gene_center < gene_med) & (prot_center > prot_med)] = "mRNA- protein+"
    lab[neg & ~(((gene_center > gene_med) & (prot_center < prot_med)) |
                ((gene_center < gene_med) & (prot_center > prot_med)))] = "Negative correlation (other)"
    return lab

def main():
    # predicted RNA
    with h5py.File(PRED_H5AD, "r") as f:
        pgenes = np.array([x.decode() for x in f["var"]["_index"][:]])
        Xr = f["X"][:]
    pidx = {g: i for i, g in enumerate(pgenes)}
    # measured RNA
    z = np.load(os.path.join(DATA, "measured_pseudospot_rna.npz"), allow_pickle=True)
    mgenes = z["genes"].astype(str)
    logcpm = z["logcpm_spot"]
    n_cells = z["n_cells"]
    midx = {g: i for i, g in enumerate(mgenes)}
    # proteins
    pr = np.load(os.path.join(DATA, "predicted_protein_rosie.npz"), allow_pickle=True)["raw"]
    off = np.load(os.path.join(DATA, "measured_pseudospot_protein_official.npz"),
                  allow_pickle=True)
    onames = [str(x) for x in off["proteins"]]
    oidx = {n: i for i, n in enumerate(onames)}
    me = off["mean"].T  # official proteins x spots
    spots = pd.read_csv(os.path.join(DATA, "spots_mapped.csv"))
    valid = (n_cells >= 5) & spots.inside_measured_bbox.to_numpy()
    xy = spots.loc[valid, ["x_um", "y_um"]].to_numpy()
    tree = cKDTree(xy)
    _, nb = tree.query(xy, k=K)
    print("valid spots", valid.sum(), "neighbours", nb.shape, flush=True)

    # build pair list that exists in both modalities
    pairs = []
    for prot, genes in PROTEIN_TO_GENES.items():
        if prot not in PROT_IDX:
            continue
        pi, mname = PROT_IDX[prot]
        if mname not in oidx:
            continue
        mi = oidx[mname]
        for g in genes:
            if g in pidx and g in midx:
                pairs.append((prot, g, pi, mi, pidx[g], midx[g]))
    print("pairs", len(pairs), [f"{p}:{g}" for p, g, *_ in pairs], flush=True)

    per_pair = []
    null_rows = []
    for prot, g, pi, mi, pgi, mgi in pairs:
        yp_gene = Xr[valid, pgi].astype(np.float64)
        yp_prot = pr[pi][valid].astype(np.float64)
        ym_gene = logcpm[:, mgi][valid].astype(np.float64)
        ym_prot = me[mi][valid].astype(np.float64)
        if min(np.std(yp_gene), np.std(yp_prot), np.std(ym_gene), np.std(ym_prot)) < 1e-9:
            continue
        r_pred = local_corr(yp_gene, yp_prot, nb)
        r_meas = local_corr(ym_gene, ym_prot, nb)
        # category labels
        gp_med = np.median(yp_gene[nb], axis=1); pp_med = np.median(yp_prot[nb], axis=1)
        gm_med = np.median(ym_gene[nb], axis=1); pm_med = np.median(ym_prot[nb], axis=1)
        lab_pred = classify(r_pred, yp_gene, yp_prot, gp_med, pp_med)
        lab_meas = classify(r_meas, ym_gene, ym_prot, gm_med, pm_med)
        ok = np.isfinite(r_pred) & np.isfinite(r_meas)
        rr = float(pearsonr(r_pred[ok], r_meas[ok])[0]) if ok.sum() > 10 else np.nan
        rs = float(spearmanr(r_pred[ok], r_meas[ok])[0]) if ok.sum() > 10 else np.nan
        acc = accuracy_score(lab_meas[ok], lab_pred[ok])
        kappa = cohen_kappa_score(lab_meas[ok], lab_pred[ok])
        labels = ["Positive correlation", "mRNA+ protein-", "mRNA- protein+",
                  "Negative correlation (other)", "Null correlation"]
        f1s = f1_score(lab_meas[ok], lab_pred[ok], labels=labels,
                       average=None, zero_division=0)
        per_pair.append(dict(protein=prot, gene=g, n_spots=int(ok.sum()),
                             r_pred_vs_meas_pearson=rr, r_pred_vs_meas_spearman=rs,
                             class_accuracy=acc, class_kappa=kappa,
                             f1_positive=f1s[0], f1_mRNA_pos_prot_neg=f1s[1],
                             f1_mRNA_neg_prot_pos=f1s[2], f1_neg_other=f1s[3],
                             f1_null=f1s[4],
                             frac_positive_meas=float((lab_meas == labels[0]).mean()),
                             frac_null_meas=float((lab_meas == labels[4]).mean())))
        # save r vectors for every pair
        safe = (prot + "_" + g).replace("/", "_").replace(" ", "_")
        np.savez_compressed(os.path.join(RES, f"coupling_{safe}.npz"),
                            r_pred=r_pred.astype(np.float32),
                            r_meas=r_meas.astype(np.float32),
                            lab_pred=lab_pred, lab_meas=lab_meas)
        # shared-image permutation null on first gene per protein
        if g == FIRST_GENE[prot]:
            null_vals = []
            for b in range(N_PERM):
                perm = RNG.permutation(len(yp_prot))
                r_perm = local_corr(yp_gene, yp_prot[perm], nb)
                ok2 = np.isfinite(r_perm) & np.isfinite(r_meas)
                if ok2.sum() > 10:
                    null_vals.append(float(spearmanr(r_perm[ok2], r_meas[ok2])[0]))
            null_rows.append(dict(protein=prot, gene=g, observed=rs,
                                  null_median=float(np.median(null_vals)) if null_vals else np.nan,
                                  null_q95=float(np.quantile(null_vals, 0.95)) if null_vals else np.nan,
                                  null_p=float((1 + np.sum(np.array(null_vals) >= rs)) /
                                               (1 + len(null_vals))) if null_vals else np.nan))
        print(f"{prot}:{g} rho(r_pred,r_meas)={rs:.3f} kappa={kappa:.3f}", flush=True)
    d = pd.DataFrame(per_pair)
    d.to_csv(os.path.join(RES, "coupling_per_pair.csv"), index=False)
    nulldf = pd.DataFrame(null_rows)
    nulldf.to_csv(os.path.join(RES, "coupling_null.csv"), index=False)
    summary = {
        "sample": "Xenium_V1_Human_Kidney_FFPE_Protein_updated_he_image",
        "n_pairs": int(len(d)),
        "n_spots": int(valid.sum()),
        "k_neighbors": K,
        "r_threshold": R_THRESHOLD,
        "coupling_pearson_median": float(d.r_pred_vs_meas_pearson.median()),
        "coupling_spearman_median": float(d.r_pred_vs_meas_spearman.median()),
        "class_accuracy_median": float(d.class_accuracy.median()),
        "class_kappa_median": float(d.class_kappa.median()),
        "f1_positive_median": float(d.f1_positive.median()),
        "frac_pairs_spearman_gt_0.3": float((d.r_pred_vs_meas_spearman > 0.3).mean()),
        "frac_pairs_spearman_gt_0.5": float((d.r_pred_vs_meas_spearman > 0.5).mean()),
        "null_median_concordance": float(nulldf.null_median.median()) if len(nulldf) else np.nan,
        "null_q95_concordance": float(nulldf.null_q95.median()) if len(nulldf) else np.nan,
        "frac_pairs_empirical_p_lt_0.05": float((nulldf.null_p < 0.05).mean()) if len(nulldf) else np.nan,
    }
    with open(os.path.join(RES, "coupling_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)

if __name__ == "__main__":
    main()
