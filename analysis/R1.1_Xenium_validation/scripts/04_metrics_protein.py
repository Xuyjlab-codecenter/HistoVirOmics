#!/usr/bin/env python3
"""R1.1 step 4: quantitative virtual-protein validation.

Primary measured protein: the official 10x cell_feature_matrix 'Protein
Expression' features (27 channels), aggregated to the same spots as the RNA
pseudospots. Secondary sanity check: morphology-image block extraction.
Predicted protein: ROSIE 50-plex at the same spots.

Metrics match the RNA analysis: Pearson/Spearman, accuracy/sensitivity/
specificity/F1/AUROC for top-quartile expression, PAS and rank-PAS.
"""
import json
import os
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             accuracy_score, recall_score, precision_score,
                             f1_score, confusion_matrix)

ROOT = "/path/to/histoviriomics/analysis/R1.1_Xenium_validation"
DATA = os.path.join(ROOT, "data")
RES = os.path.join(ROOT, "results")

# ROSIE index -> official protein feature name (None if no ROSIE counterpart)
PAIRS_OFFICIAL = {
    "CD45": (1, "CD45"), "CD68": (2, "CD68"), "PD1": (4, "PD-1"),
    "CD8": (6, "CD8A"), "HLA-DR": (7, "HLA-DR"), "PanCK": (8, "PanCK"),
    "CD3e": (9, "CD3E"), "CD4": (10, "CD4"), "aSMA": (11, "alphaSMA"),
    "CD31": (12, "CD31"), "Vimentin": (13, "Vimentin"),
    "CD45RO": (14, "CD45RO"), "Ki67": (15, "Ki-67"), "CD20": (16, "CD20"),
    "CD11c": (17, "CD11c"), "PDL1": (19, "PD-L1"), "GranzymeB": (20, "GranzymeB"),
    "CD163": (24, "CD163"), "LAG3": (26, "LAG-3"), "ECad": (35, "E-Cadherin"),
    "VISTA": (37, "VISTA"), "PCNA": (40, "PCNA"),
}
# morphology channel indices for the same proteins (secondary)
PAIRS_MORPH = {
    "DAPI": (0, 0), "CD45": (1, 33), "CD68": (2, 15), "PD1": (4, 19),
    "CD8": (6, 10), "HLA-DR": (7, 13), "PanCK": (8, 30), "CD3e": (9, 11),
    "CD4": (10, 8), "aSMA": (11, 32), "CD31": (12, 28), "Vimentin": (13, 31),
    "CD45RO": (14, 25), "Ki67": (15, 26), "CD20": (16, 9), "CD11c": (17, 14),
    "PDL1": (19, 21), "GranzymeB": (20, 17), "CD163": (24, 18),
    "LAG3": (26, 22), "ECad": (35, 34), "VISTA": (37, 20), "PCNA": (40, 24),
}

def bin_metrics(y_true, y_pred, q=0.75):
    bt = (y_true > np.quantile(y_true, q)).astype(int)
    bp = (y_pred > np.quantile(y_pred, q)).astype(int)
    tn, fp, fn, tp = confusion_matrix(bt, bp, labels=[0, 1]).ravel()
    return dict(accuracy=accuracy_score(bt, bp),
                sensitivity=recall_score(bt, bp, zero_division=0),
                specificity=tn / (tn + fp) if (tn + fp) else np.nan,
                precision=precision_score(bt, bp, zero_division=0),
                f1=f1_score(bt, bp, zero_division=0),
                auroc=roc_auc_score(bt, y_pred) if len(np.unique(bt)) > 1 else np.nan,
                auprc=average_precision_score(bt, y_pred) if len(np.unique(bt)) > 1 else np.nan)

def compute(Praw, Mraw, pairs, valid, kind):
    rows = []
    for name, (pi, mi) in pairs.items():
        yp = Praw[pi].astype(np.float64)
        yt = Mraw[mi].astype(np.float64)
        ok = valid & np.isfinite(yp) & np.isfinite(yt)
        if ok.sum() < 1000:
            continue
        yp, yt = yp[ok], yt[ok]
        if yp.std() < 1e-9 or yt.std() < 1e-9:
            continue
        zp = (yp - yp.mean()) / yp.std(); zt = (yt - yt.mean()) / yt.std()
        m = bin_metrics(yt, yp)
        rows.append(dict(protein=name, n_spots=int(ok.sum()),
                         measured_mean=float(yt.mean()),
                         pearson=float(np.corrcoef(zp, zt)[0, 1]),
                         spearman=float(spearmanr(yp, yt)[0]),
                         rmse_z=float(np.sqrt(np.mean((zp - zt) ** 2))),
                         mae_z=float(np.mean(np.abs(zp - zt))),
                         pas=float(np.mean(np.abs(zp - zt) > 2)),
                         rank_pas=float(np.mean(np.abs(rankdata(yp) / len(yp) -
                                                       rankdata(yt) / len(yt)) > 0.5)),
                         **m))
    d = pd.DataFrame(rows).sort_values("spearman", ascending=False)
    d.to_csv(os.path.join(RES, f"per_protein_metrics_{kind}.csv"), index=False)
    summary = dict(kind=kind, n_proteins=len(d), n_spots=int(valid.sum()),
                   pearson_median=float(d.pearson.median()),
                   spearman_median=float(d.spearman.median()),
                   spearman_q25=float(d.spearman.quantile(.25)),
                   spearman_q75=float(d.spearman.quantile(.75)),
                   accuracy_median=float(d.accuracy.median()),
                   sensitivity_median=float(d.sensitivity.median()),
                   specificity_median=float(d.specificity.median()),
                   f1_median=float(d.f1.median()),
                   auroc_median=float(d.auroc.median()),
                   pas_median=float(d.pas.median()),
                   rank_pas_median=float(d.rank_pas.median()),
                   frac_spearman_gt_03=float((d.spearman > 0.3).mean()),
                   frac_spearman_gt_05=float((d.spearman > 0.5).mean()),
                   frac_auroc_gt_07=float((d.auroc > 0.7).mean()))
    return d, summary

def main():
    pred = np.load(os.path.join(DATA, "predicted_protein_rosie.npz"), allow_pickle=True)
    Praw = pred["raw"]
    spots = pd.read_csv(os.path.join(DATA, "spots_mapped.csv"))
    z = np.load(os.path.join(DATA, "measured_pseudospot_rna.npz"), allow_pickle=True)
    valid = (z["n_cells"] >= 5) & spots.inside_measured_bbox.to_numpy()

    off = np.load(os.path.join(DATA, "measured_pseudospot_protein_official.npz"),
                  allow_pickle=True)
    onames = [str(x) for x in off["proteins"]]
    oidx = {n: i for i, n in enumerate(onames)}
    Mofficial = off["mean"].T  # proteins x spots
    pairs_off = {k: (pi, oidx[name]) for k, (pi, name) in PAIRS_OFFICIAL.items()
                 if name in oidx}
    d_off, s_off = compute(Praw, Mofficial, pairs_off, valid, "official")
    print(d_off.round(3).to_string(index=False))
    print(json.dumps(s_off, indent=2), flush=True)
    # arrays for figures: all matched channels, valid spots
    names = list(pairs_off.keys())
    yp_all = np.vstack([Praw[pi][valid] for _, (pi, _) in pairs_off.items()]).T
    yt_all = np.vstack([Mofficial[mi][valid] for _, (_, mi) in pairs_off.items()]).T
    xy = spots.loc[valid, ["x_um", "y_um"]].to_numpy()
    np.savez_compressed(os.path.join(RES, "protein_plot_arrays.npz"),
                        names=np.array(names), yp=yp_all.astype(np.float32),
                        yt=yt_all.astype(np.float32), xy=xy.astype(np.float32))

    morph = np.load(os.path.join(DATA, "measured_protein_morphology.npz"),
                    allow_pickle=True)
    Mmorph = morph["raw"]
    d_m, s_m = compute(Praw, Mmorph, PAIRS_MORPH, valid, "morphology")
    with open(os.path.join(RES, "protein_summary.json"), "w") as f:
        json.dump({"official": s_off, "morphology": s_m}, f, indent=2)
    print(json.dumps(s_m, indent=2), flush=True)

if __name__ == "__main__":
    main()
