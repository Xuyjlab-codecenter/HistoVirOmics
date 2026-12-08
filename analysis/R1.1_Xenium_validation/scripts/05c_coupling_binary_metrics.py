#!/usr/bin/env python3
"""R1.1 step 5c: coupling metrics in the same binary format as RNA/protein.

For each protein-gene pair, define "positive coupling" as local r > 0.1 in
each modality. Compute accuracy, sensitivity, specificity, precision, F1,
AUROC, AUPRC, PAS (|z_pred - z_meas| > 2) and rank-PAS across spots.
"""
import glob
import os
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import (accuracy_score, recall_score, precision_score,
                             f1_score, roc_auc_score, average_precision_score,
                             confusion_matrix)

ROOT = "/path/to/histoviriomics/analysis/R1.1_Xenium_validation"
RES = os.path.join(ROOT, "results")
R_THR = 0.1
rows = []
for f in sorted(glob.glob(os.path.join(RES, "coupling_*_*.npz"))):
    base = os.path.basename(f)[len("coupling_"):-len(".npz")]
    if "_" not in base:
        continue
    prot, gene = base.split("_", 1)
    z = np.load(f, allow_pickle=True)
    rp, rm = z["r_pred"].astype(np.float64), z["r_meas"].astype(np.float64)
    ok = np.isfinite(rp) & np.isfinite(rm)
    rp, rm = rp[ok], rm[ok]
    if len(rp) < 100 or rp.std() < 1e-9 or rm.std() < 1e-9:
        continue
    bt = (rm > R_THR).astype(int)
    bp = (rp > R_THR).astype(int)
    tn, fp, fn, tp = confusion_matrix(bt, bp, labels=[0, 1]).ravel()
    zp = (rp - rp.mean()) / rp.std()
    zm = (rm - rm.mean()) / rm.std()
    rows.append(dict(
        protein=prot, gene=gene, n_spots=int(len(rp)),
        measured_positive_frac=float(bt.mean()),
        predicted_positive_frac=float(bp.mean()),
        accuracy=accuracy_score(bt, bp),
        sensitivity=recall_score(bt, bp, zero_division=0),
        specificity=tn / (tn + fp) if (tn + fp) else np.nan,
        precision=precision_score(bt, bp, zero_division=0),
        f1=f1_score(bt, bp, zero_division=0),
        auroc=roc_auc_score(bt, rp) if len(np.unique(bt)) > 1 else np.nan,
        auprc=average_precision_score(bt, rp) if len(np.unique(bt)) > 1 else np.nan,
        pas=float(np.mean(np.abs(zp - zm) > 2)),
        rank_pas=float(np.mean(np.abs(rankdata(rp) / len(rp) -
                                      rankdata(rm) / len(rm)) > 0.5)),
    ))
d = pd.DataFrame(rows).sort_values("auroc", ascending=False)
d.to_csv(os.path.join(RES, "coupling_per_pair_binary.csv"), index=False)
summary = dict(
    n_pairs=len(d), median_accuracy=float(d.accuracy.median()),
    median_sensitivity=float(d.sensitivity.median()),
    median_specificity=float(d.specificity.median()),
    median_precision=float(d.precision.median()),
    median_f1=float(d.f1.median()), median_auroc=float(d.auroc.median()),
    median_pas=float(d.pas.median()), median_rank_pas=float(d.rank_pas.median()),
    frac_auroc_gt_07=float((d.auroc > 0.7).mean()))
print(d.round(3).to_string(index=False))
print(summary)
import json
with open(os.path.join(RES, "coupling_binary_summary.json"), "w") as fh:
    json.dump(summary, fh, indent=2)
