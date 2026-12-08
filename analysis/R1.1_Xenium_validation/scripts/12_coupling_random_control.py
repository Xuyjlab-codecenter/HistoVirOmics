#!/usr/bin/env python3
"""R1.1 diagnostic: measured coupling is real (true pairs vs random genes).

For each of the 24 protein-gene mappings, compute local k=9 coupling with its
cognate gene and with 20 randomly chosen genes from the same 324-gene set.
"""
import json
import os
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import rankdata

ROOT = "/path/to/histoviriomics/analysis/R1.1_Xenium_validation"
DATA = os.path.join(ROOT, "data")
RES = os.path.join(ROOT, "results")
PAIRS = [("CD45", "PTPRC"), ("CD68", "CD68"), ("PD1", "PDCD1"),
         ("CD8", "CD8A"), ("HLA-DR", "HLA-DRA"), ("HLA-DR", "HLA-DRB1"),
         ("PanCK", "KRT8"), ("PanCK", "KRT18"), ("CD3e", "CD3E"),
         ("CD4", "CD4"), ("aSMA", "ACTA2"), ("CD31", "PECAM1"),
         ("Vimentin", "VIM"), ("CD45RO", "PTPRC"), ("Ki67", "MKI67"),
         ("CD20", "MS4A1"), ("CD11c", "ITGAX"), ("PDL1", "CD274"),
         ("GranzymeB", "GZMB"), ("CD163", "CD163"), ("LAG3", "LAG3"),
         ("ECad", "CDH1"), ("VISTA", "VSIR"), ("PCNA", "PCNA")]
MNAME = {"CD45": "CD45", "CD68": "CD68", "PD1": "PD-1", "CD8": "CD8A",
         "HLA-DR": "HLA-DR", "PanCK": "PanCK", "CD3e": "CD3E", "CD4": "CD4",
         "aSMA": "alphaSMA", "CD31": "CD31", "Vimentin": "Vimentin",
         "CD45RO": "CD45RO", "Ki67": "Ki-67", "CD20": "CD20",
         "CD11c": "CD11c", "PDL1": "PD-L1", "GranzymeB": "GranzymeB",
         "CD163": "CD163", "LAG3": "LAG-3", "ECad": "E-Cadherin",
         "VISTA": "VISTA", "PCNA": "PCNA"}
RNG = np.random.default_rng(20261116)
N_RANDOM = 20

def local_corr(X, Y, nb):
    A = X[nb]; B = Y[nb]
    ra = rankdata(A, axis=1); rb = rankdata(B, axis=1)
    ra = ra - ra.mean(1, keepdims=True); rb = rb - rb.mean(1, keepdims=True)
    num = (ra * rb).sum(1)
    den = np.sqrt((ra * ra).sum(1) * (rb * rb).sum(1))
    out = np.full(len(nb), np.nan)
    ok = den > 1e-12
    out[ok] = num[ok] / den[ok]
    return out

def main():
    z = np.load(os.path.join(DATA, "measured_pseudospot_rna.npz"), allow_pickle=True)
    genes = z["genes"].astype(str); logcpm = z["logcpm_spot"]; nc = z["n_cells"]
    off = np.load(os.path.join(DATA, "measured_pseudospot_protein_official.npz"),
                  allow_pickle=True)
    onames = [str(x) for x in off["proteins"]]; Mp = off["mean"].T
    spots = pd.read_csv(os.path.join(DATA, "spots_mapped.csv"))
    valid = (nc >= 5) & spots.inside_measured_bbox.to_numpy()
    xy = spots.loc[valid, ["x_um", "y_um"]].to_numpy()
    nb = cKDTree(xy).query(xy, k=9)[1]
    gidx = {g: i for i, g in enumerate(genes)}
    rows = []
    for prot, cognate in PAIRS:
        mname = MNAME[prot]
        if mname not in onames or cognate not in gidx:
            continue
        yp = Mp[onames.index(mname)][valid].astype(np.float64)
        if yp.std() < 1e-9:
            continue
        yt = logcpm[:, gidx[cognate]][valid].astype(np.float64)
        if yt.std() > 1e-9:
            r = local_corr(yt, yp, nb)
            ok = np.isfinite(r)
            rows.append(dict(protein=prot, gene=cognate, mapping_gene=cognate,
                             type="cognate",
                             frac_positive=float(np.mean(r[ok] > 0.1)),
                             median_r=float(np.median(r[ok])), n=int(ok.sum())))
        used = {cognate}
        for k in range(N_RANDOM):
            for _ in range(100):
                j = int(RNG.integers(0, len(genes)))
                if genes[j] not in used and logcpm[:, j][valid].std() > 1e-9:
                    used.add(genes[j]); break
            else:
                continue
            yt = logcpm[:, j][valid].astype(np.float64)
            r = local_corr(yt, yp, nb)
            ok = np.isfinite(r)
            rows.append(dict(protein=prot, gene=genes[j], mapping_gene=cognate,
                             type="random",
                             frac_positive=float(np.mean(r[ok] > 0.1)),
                             median_r=float(np.median(r[ok])), n=int(ok.sum())))
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(RES, "coupling_random_control.csv"), index=False)
    s = (d.groupby("type")[["frac_positive", "median_r"]]
         .agg(["median", "mean", "count"]).round(3))
    print(s.to_string())
    summary = {
        "n_cognate": int((d.type == "cognate").sum()),
        "n_random": int((d.type == "random").sum()),
        "cognate_frac_positive_median": float(d[d.type == "cognate"].frac_positive.median()),
        "random_frac_positive_median": float(d[d.type == "random"].frac_positive.median()),
        "cognate_median_r_median": float(d[d.type == "cognate"].median_r.median()),
        "random_median_r_median": float(d[d.type == "random"].median_r.median()),
    }
    with open(os.path.join(RES, "coupling_random_control_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
