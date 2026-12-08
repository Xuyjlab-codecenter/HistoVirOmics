#!/usr/bin/env python3
"""Recompute patient-level S0/S1/S2 at Loki tumor thresholds 0.5-0.9.

Uses the existing per-spot score tables (no model rerun).  S0/S1 are medians of
AUCell scores over STPath spots whose nearest Loki spot has tumor > threshold.
S2 is the median of the nearest ROSIE Ki67 patch value over the same spots.
This is a sensitivity analysis; the locked primary remains threshold 0.5 and
the official patch-union S2.
"""
import os
import pandas as pd
import numpy as np

ROOT = "/path/to/histoviriomics/analysis/R2.5_validation/production_200"
SCORES = os.path.join(ROOT, "scores")
SEL = os.path.join(ROOT, "leftmost_crops/leftmost_selection.csv")
CLIN = "/path/to/histoviriomics/analysis/R2.5_validation/stats/input_200.csv"
BULK = "/path/to/histoviriomics/analysis/R2.5_validation/bulk_rna/bulk_scores_200.csv"
OUT = "/path/to/histoviriomics/analysis/R2.5_validation/threshold_sweep"
os.makedirs(OUT, exist_ok=True)

thresholds = [0.5, 0.6, 0.7, 0.8, 0.9]
rows = []
for _, r in pd.read_csv(SEL).iterrows():
    sid = r["slide_submitter_id"]
    case = r["case_submitter_id"]
    p = os.path.join(SCORES, sid, "per_spot_scores.csv")
    if not os.path.exists(p):
        print("missing", p)
        continue
    d = pd.read_csv(p, usecols=[
        "aucell_G2M", "aucell_SteroidBiosynthesis", "aucell_NitrogenMetabolism",
        "loki_tumor", "rosie_Ki67_nearest",
    ])
    d = d.dropna(subset=["aucell_G2M", "loki_tumor"])
    for th in thresholds:
        m = d["loki_tumor"] > th
        n = int(m.sum())
        if n == 0:
            s0 = s1 = s2 = np.nan
        else:
            sub = d.loc[m]
            s0 = float(np.nanmedian(sub["aucell_G2M"]))
            per_spot_s1 = (sub["aucell_SteroidBiosynthesis"] +
                           sub["aucell_NitrogenMetabolism"]) / 2.0
            s1 = float(np.nanmedian(per_spot_s1))
            s2 = float(np.nanmedian(sub["rosie_Ki67_nearest"]))
        rows.append(dict(case_submitter_id=case, slide_submitter_id=sid,
                         threshold=th, n_spots=n, S0=s0, S1=s1, S2=s2))

out = pd.DataFrame(rows)
out.to_csv(os.path.join(OUT, "patient_scores_by_threshold.csv"), index=False)

# merge clinical + bulk
clin = pd.read_csv(CLIN)
bulk = pd.read_csv(BULK)
keep = ["case_submitter_id", "MKI67_log2TPM", "G2M_z", "S1_z"]
bulk = bulk[[c for c in keep if c in bulk.columns]]
m = out.merge(clin, on="case_submitter_id", how="left").merge(
    bulk, on="case_submitter_id", how="left")
m.to_csv(os.path.join(OUT, "threshold_sweep_input.csv"), index=False)

# correlations with bulk at each threshold
from scipy.stats import spearmanr
corr = []
for th in thresholds:
    x = m[m.threshold == th]
    for sc, bc in [("S0", "G2M_z"), ("S1", "S1_z"), ("S2", "MKI67_log2TPM")]:
        if sc in x and bc in x:
            ok = x[[sc, bc]].dropna()
            if len(ok) > 5:
                rho, p = spearmanr(ok[sc], ok[bc])
                corr.append(dict(threshold=th, score=sc, bulk=bc,
                                 n=len(ok), spearman=rho, p=p))
pd.DataFrame(corr).to_csv(os.path.join(OUT, "bulk_correlations_by_threshold.csv"),
                          index=False)
print("wrote", OUT)
print(out.groupby("threshold")["n_spots"].describe().to_string())
print(pd.DataFrame(corr).to_string(index=False))
