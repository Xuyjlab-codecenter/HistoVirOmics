#!/usr/bin/env python3
"""Does coupling sensitivity depend on cell density (cells per spot)?"""
import os
import glob
import subprocess
import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
from scipy.stats import spearmanr

ROOT = "/path/to/histoviriomics/analysis/R1.3_sensitivity"
SLICES = "/path/to/histoviriomics/slices"
OUT = os.path.join(ROOT, "cell_density")
os.makedirs(OUT, exist_ok=True)
os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)


def count_lines(path):
    try:
        out = subprocess.check_output(["wc", "-l", path], text=True)
        return int(out.split()[0])
    except Exception:
        return np.nan


def sample_density(s):
    files = glob.glob(os.path.join(SLICES, s, "cell", "*_measurements.txt"))
    if not files:
        return s, np.nan, np.nan, np.nan
    n_cells = count_lines(files[0]) - 1
    csv = os.path.join(SLICES, s, "lixue", "mechanical_pressure_scores.csv")
    n_spots = count_lines(csv) - 1 if os.path.exists(csv) else np.nan
    return s, n_cells, n_spots, (n_cells / n_spots if n_spots and n_spots > 0 else np.nan)


samples = sorted(d for d in os.listdir(SLICES)
                 if os.path.isdir(os.path.join(SLICES, d)))
with ThreadPoolExecutor(max_workers=16) as ex:
    dens = pd.DataFrame(list(ex.map(sample_density, samples)),
                        columns=["sample", "n_cells", "n_spots", "cells_per_spot"])
dens.to_csv(os.path.join(OUT, "sample_cell_density.csv"), index=False)

k = pd.read_csv(os.path.join(ROOT, "k_sweep/results/per_sample_metrics.csv"))
k = k[k.k.isin([5, 15, 25])][
    ["sample", "k", "pair_pearson_median", "label_agreement",
     "majority_agreement"]].copy()
kp = k.pivot(index="sample", columns="k")
kp.columns = [f"{a}_k{b}" for a, b in kp.columns]
r = pd.read_csv(os.path.join(ROOT, "r_threshold/results/per_sample_threshold_metrics.csv"))
r = r[r.threshold.isin([0.15, 0.20])][
    ["sample", "threshold", "majority_change_3c", "majority_change_5c"]].copy()
rp = r.pivot(index="sample", columns="threshold")
rp.columns = [f"{a}_t{b}" for a, b in rp.columns]
df = dens.set_index("sample").join(kp).join(rp).dropna(subset=["cells_per_spot"])
df.to_csv(os.path.join(OUT, "density_vs_sensitivity.csv"))

metrics = [c for c in df.columns if c != "cells_per_spot"]
rows = []
for c in metrics:
    d = df[["cells_per_spot", c]].dropna()
    if len(d) < 20:
        continue
    rho, p = spearmanr(d.cells_per_spot, d[c])
    rows.append(dict(metric=c, n=len(d), spearman_rho=rho, p=p))
cor = pd.DataFrame(rows).sort_values("spearman_rho")
cor.to_csv(os.path.join(OUT, "density_correlations.csv"), index=False)

# quartile summary for selected metrics
sel = ["pair_pearson_median_k15", "pair_pearson_median_k25",
       "label_agreement_k15", "label_agreement_k25",
       "majority_change_3c_t0.15", "majority_change_3c_t0.2"]
df["density_quartile"] = pd.qcut(df.cells_per_spot, 4,
                                 labels=["Q1 low", "Q2", "Q3", "Q4 high"])
qs = df.groupby("density_quartile")[sel].median()
qs.to_csv(os.path.join(OUT, "density_quartile_summary.csv"))
print(cor.round(3).to_string(index=False))
print(qs.round(3).to_string())
