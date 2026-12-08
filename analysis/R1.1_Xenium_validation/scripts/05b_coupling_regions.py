#!/usr/bin/env python3
"""R1.1 step 5b: region-stratified coupling concordance.

For each protein-gene pair, compute predicted-vs-measured local coupling
concordance (Spearman of local r values) inside each 4x4 spatial bin, and
summarise the median across bins. This tests whether coupling recovery is
region-dependent rather than globally absent.
"""
import os
import glob
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = "/path/to/histoviriomics/analysis/R1.1_Xenium_validation"
RES = os.path.join(ROOT, "results")
arr = np.load(os.path.join(RES, "rna_plot_arrays.npz"), allow_pickle=True)
bins = arr["bins"]
rows = []
for f in sorted(glob.glob(os.path.join(RES, "coupling_*_*.npz"))):
    base = os.path.basename(f)[len("coupling_"):-len(".npz")]
    if "_" not in base:
        continue
    prot, gene = base.split("_", 1)
    z = np.load(f, allow_pickle=True)
    rp, rm = z["r_pred"], z["r_meas"]
    ok = np.isfinite(rp) & np.isfinite(rm)
    if ok.sum() < 100:
        continue
    rec = {"protein": prot, "gene": gene,
           "global_spearman": float(spearmanr(rp[ok], rm[ok])[0])}
    per_bin = []
    for b in range(16):
        sel = ok & (bins == b)
        if sel.sum() < 30 or rp[sel].std() < 1e-9 or rm[sel].std() < 1e-9:
            continue
        per_bin.append(float(spearmanr(rp[sel], rm[sel])[0]))
    rec["n_bins"] = len(per_bin)
    rec["bin_spearman_median"] = float(np.median(per_bin)) if per_bin else np.nan
    rec["bin_spearman_q25"] = float(np.quantile(per_bin, .25)) if per_bin else np.nan
    rec["bin_spearman_q75"] = float(np.quantile(per_bin, .75)) if per_bin else np.nan
    rec["bin_spearman_max"] = float(np.max(per_bin)) if per_bin else np.nan
    rows.append(rec)
d = pd.DataFrame(rows).sort_values("global_spearman", ascending=False)
d.to_csv(os.path.join(RES, "coupling_region_concordance.csv"), index=False)
print(d.round(3).to_string(index=False))
print("median global", d.global_spearman.median(),
      "median bin-median", d.bin_spearman_median.median(),
      "pairs bin-median>0.1", int((d.bin_spearman_median > 0.1).sum()), "/", len(d))
