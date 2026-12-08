#!/usr/bin/env python
"""Quantify the uint16 wraparound bug in the production lixue Gaussian map.

The production `gaussian_spatial_smooth` subtracts uint16 coordinates, so any
neighbour with a smaller x or y wraps to ~65536 and gets weight ~0.  Compare the
stored Gauss_pressure with the same smoothing done in float64.
"""
import glob
import json
import os
import sys

import anndata as ad
import numpy as np
import pandas as pd
from scipy.spatial import KDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wa_common as wc
from run_lixue_wa import normalize

SLICES = "/path/to/histoviriomics/slices"


def smooth(coords, values, sigma=40, max_distance=224):
    tree = KDTree(coords)
    out = np.zeros(len(coords), dtype=np.float64)
    for i in range(len(coords)):
        idx = tree.query_ball_point(coords[i], r=max_distance)
        d = np.linalg.norm(coords[idx].astype(np.float64) - coords[i].astype(np.float64), axis=1)
        w = np.exp(-(d ** 2) / (2 * sigma ** 2))
        w /= w.sum()
        out[i] = np.sum(values[idx] * w)
    return out


def main(sample, out_json):
    p = os.path.join(SLICES, sample)
    adata = ad.read_zarr(os.path.join(p, "gene_daixiepathway", "output_adata.zarr"))
    lower = [g.lower().strip() for g in adata.var_names.tolist()]
    target = {g: (adata.var_names[lower.index(g)] if g in lower else None) for g in ["piezo1", "yap1", "wwtr1"]}
    spots = adata.obs_names.tolist()
    df_cell = wc.read_cell_measures(glob.glob(os.path.join(p, "cell", "*_measurements.txt"))[0])
    df_cell = wc.assign_cells_to_spots(df_cell, adata.obsm["spatial"], spots)
    df_spot = df_cell.groupby("spot").agg(cell_count=("cell_area", "count"),
                                          area_mean=("cell_area", "mean"),
                                          perim_mean=("cell_perim", "mean"),
                                          ecc_mean=("cell_ecc", "mean"))
    df_prot = pd.read_csv(os.path.join(p, "MIF", "MIF_expression_dynamic_radius.csv"), index_col=0).T
    df_prot = df_prot[[x for x in ["Vimentin", "aSMA", "CollagenIV"] if x in df_prot.columns]]
    common = adata.obs_names.intersection(df_spot.index).intersection(df_prot.index)
    adata = adata[common]
    df_spot = df_spot.loc[common]
    df_prot = df_prot.loc[common]
    spatial = adata.obsm["spatial"]
    score = pd.DataFrame(index=common)
    score["cell_density"] = df_spot["cell_count"] / df_spot["area_mean"]
    score["compactness"] = df_spot["area_mean"] / (df_spot["perim_mean"] ** 2)
    score["eccentricity"] = df_spot["ecc_mean"]
    for k, g in target.items():
        score[k.capitalize()] = adata[:, g].X.ravel() if g else 0
    for c in df_prot.columns:
        score[c] = df_prot[c]
    score = score.fillna(0)
    feats = ["cell_density", "eccentricity", "compactness", "Piezo1", "Yap1", "Wwtr1"] + list(df_prot.columns)
    vals = {}
    for c in feats:
        vals[c] = smooth(np.asarray(spatial, dtype=np.float64), score[c].values)

    def gauss_sum(mode):
        terms = []
        for c in feats:
            x = vals[c]
            if c == "compactness":
                terms.append(1 - normalize(x))
            else:
                terms.append(normalize(x))
        return np.sum(terms, axis=0) / len(feats)

    corrected = gauss_sum("float")
    stored = ad.read_zarr(os.path.join(p, "lixue", "lixue.zarr"))
    gp = np.asarray(stored.X)[:, 1].astype(np.float64)
    assert stored.obs_names.equals(pd.Index(common))
    # reproduce the buggy version: uint16 subtraction in the same loop
    tree = KDTree(spatial)
    nbrs = [tree.query_ball_point(spatial[i], r=224) for i in range(len(common))]
    buggy_vals = {}
    for c in feats:
        sm = np.zeros(len(common), dtype=np.float32)
        v = score[c].values
        for i in range(len(common)):
            idx = nbrs[i]
            d = np.linalg.norm(spatial[idx] - spatial[i], axis=1)  # uint16 wrap
            w = np.exp(-(d ** 2) / (2 * 40 ** 2))
            w = w / w.sum()
            sm[i] = np.sum(v[idx] * w)
        buggy_vals[c] = sm
    terms = []
    for c in feats:
        x = buggy_vals[c].astype(np.float64)
        terms.append((1 - normalize(x)) if c == "compactness" else normalize(x))
    buggy = np.sum(terms, axis=0) / len(feats)
    out = {"sample": sample, "n_spots": len(common),
           "stored_vs_buggy_maxdiff": float(np.abs(gp - buggy).max()),
           "stored_vs_corrected_maxdiff": float(np.abs(gp - corrected).max()),
           "stored_vs_corrected_pearson": float(np.corrcoef(gp, corrected)[0, 1]),
           "stored_vs_corrected_spearman": float(pd.Series(gp).corr(pd.Series(corrected), method="spearman")),
           "mean_abs_stored_minus_corrected": float(np.mean(np.abs(gp - corrected)))}
    print(json.dumps(out, indent=1))
    json.dump(out, open(out_json, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
