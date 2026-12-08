#!/usr/bin/env python3
"""Optional sensitivity: patient-specific profile concordance after removing
cohort-level feature baselines (z-score each gene/channel across the 80 patients).

Raw per-patient profile correlations (the pre-specified analysis) include the
shared between-gene baseline expression structure.  Z-scoring each feature
across patients asks whether the model also reproduces patient-specific
deviations from the cohort mean.
"""
import os
import numpy as np
import pandas as pd
from scipy import stats

BASE = "/path/to/histoviriomics/analysis/R1.10_pancancer"
OUT = os.path.join(BASE, "analysis")
CACHE = os.path.join(BASE, "work", "cross_validation", "predicted_slide_medians.npz")
CANCER_ORDER = ["BRCA", "COAD", "KIRC", "LGG", "LUAD", "SKCM", "STAD", "UCEC"]
CHANNELS = ["ATM", "BCL2", "CD20", "CD31", "CD38", "CD4", "CD44", "CD45",
            "GATA3", "PCNA", "PDL1"]

z = np.load(CACHE, allow_pickle=True)
slide_ids = z["slide_ids"].tolist()
genes = z["genes"].tolist()
proteins = z["proteins"].tolist()
rna_med = z["rna_medians"]
prot_med = z["protein_medians"]

cohort = pd.read_csv(os.path.join(BASE, "cohort", "cohort_80_adapter.csv"))
meta = cohort.set_index("slide_submitter_id").loc[slide_ids]
bulk_df = pd.read_csv(os.path.join(BASE, "reference", "bulk_rna_80.csv")).set_index(
    "slide_submitter_id").loc[slide_ids]
rppa_df = pd.read_csv(os.path.join(BASE, "reference", "rppa_80.csv")).set_index(
    "slide_submitter_id").loc[slide_ids]
bulk_genes = bulk_df.columns[2:].tolist()
overlap = [g for g in genes if g in set(bulk_genes)]
gidx = np.array([genes.index(g) for g in overlap])
bidx = np.array([bulk_genes.index(g) for g in overlap])
P = rna_med[:, gidx].astype(np.float64)
B = bulk_df.iloc[:, 2:].to_numpy(dtype=np.float64)[:, bidx]
Pz = (P - P.mean(0)) / P.std(0)
Bz = (B - B.mean(0)) / B.std(0)

pidx = np.array([proteins.index(c) for c in CHANNELS])
Pp = prot_med[:, pidx].astype(np.float64)
R = rppa_df[CHANNELS].to_numpy(dtype=np.float64)
Ppz = (Pp - Pp.mean(0)) / Pp.std(0)
Rz = np.full_like(R, np.nan)
for j in range(R.shape[1]):
    v = R[:, j]
    ok = np.isfinite(v)
    Rz[ok, j] = (v[ok] - v[ok].mean()) / v[ok].std()


def sp(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.ptp(x[ok]) == 0 or np.ptp(y[ok]) == 0:
        return np.nan, int(ok.sum())
    return float(stats.spearmanr(x[ok], y[ok])[0]), int(ok.sum())


rows = []
for i, sid in enumerate(slide_ids):
    r, _ = sp(P[i], B[i])
    rz, _ = sp(Pz[i], Bz[i])
    p, n = sp(Pp[i], R[i])
    pz, _ = sp(Ppz[i], Rz[i])
    rows.append(dict(slide_submitter_id=sid,
                     case_submitter_id=meta.iloc[i]["case_submitter_id"],
                     project=meta.iloc[i]["project"],
                     cancer_type=meta.iloc[i]["project"].replace("TCGA-", ""),
                     rna_profile_rho_raw=r, rna_profile_rho_gene_z=rz,
                     protein_profile_rho_raw=p, protein_profile_rho_channel_z=pz,
                     protein_n_channels=n))
d = pd.DataFrame(rows)
d.to_csv(os.path.join(OUT, "profile_zscore_sensitivity.csv"), index=False)
print("Per-cancer medians (raw -> z-scored):")
for c in CANCER_ORDER:
    s = d[d.cancer_type == c]
    print(f"{c}: RNA {s.rna_profile_rho_raw.median():.3f} -> "
          f"{s.rna_profile_rho_gene_z.median():.3f} | protein "
          f"{s.protein_profile_rho_raw.median():.3f} -> "
          f"{s.protein_profile_rho_channel_z.median():.3f}")
