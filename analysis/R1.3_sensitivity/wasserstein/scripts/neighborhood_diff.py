#!/usr/bin/env python
"""Compare Wasserstein k=9 neighbourhoods against Euclidean k=9 (medium/small).

Reports how many of the Euclidean 8 nearest spots survive in the Wasserstein
neighbourhood, and the Euclidean distance distribution of the selected spots.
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

SLICES = "/path/to/histoviriomics/slices"


def main(sample, out_json):
    p = os.path.join(SLICES, sample)
    gene = ad.read_zarr(os.path.join(p, "gene_daixiepathway", "output_adata.zarr"))
    coords = np.asarray(gene.obsm["spatial"], dtype=np.float64)
    names = gene.obs_names.tolist()
    mif = pd.read_csv(os.path.join(p, "MIF", "MIF_expression_dynamic_radius.csv"), index_col=0)
    common = gene.obs_names.intersection(mif.columns)
    df_cell = wc.read_cell_measures(glob.glob(os.path.join(p, "cell", "*_measurements.txt"))[0])
    df_cell = wc.assign_cells_to_spots(df_cell, gene.obsm["spatial"], names)
    dists = wc.build_distributions(df_cell, names)

    pos = {n: i for i, n in enumerate(gene.obs_names)}
    idx = np.array([pos[str(s)] for s in common])
    coords_c = coords[idx]
    distributions = [dists.get(str(s)) for s in common]
    valid = np.array([d is not None for d in distributions])
    vidx = np.where(valid)[0]
    i_idx, j_idx, d, _ = wc.wasserstein_pairs(coords_c[vidx], [distributions[i] for i in vidx], radius=wc.RADIUS)
    wneigh = wc.knn_from_pairs(len(vidx), i_idx, j_idx, d, k=9)
    euc = wc.euclid_knn(coords_c[vidx], k=9)

    overlaps, dsel, dsel_all = [], [], []
    n0 = 0
    for a, (wi, wd) in enumerate(wneigh):
        ei = set(euc[a][0].tolist()) - {a}
        ws = set(wi.tolist()) - {a}
        inter = len(ei & ws)
        overlaps.append(inter)
        if inter == 0:
            n0 += 1
        for j, dij in zip(wi, wd):
            if j == a:
                continue
            dsel_all.append(np.linalg.norm(coords_c[vidx][a] - coords_c[vidx][j]))
    overlaps = np.array(overlaps)
    dsel_all = np.array(dsel_all)
    out = {
        "sample": sample, "n_spots": int(len(common)), "n_valid": int(valid.sum()),
        "n_zero_cell": int((~valid).sum()),
        "overlap_with_euclid8_mean": float(overlaps.mean()),
        "overlap_median": float(np.median(overlaps)),
        "n_zero_overlap": int(n0),
        "frac_zero_overlap": float(n0 / len(vidx)),
        "selected_euclid_dist_mean": float(dsel_all.mean()),
        "selected_euclid_dist_median": float(np.median(dsel_all)),
        "selected_frac_within_158": float((dsel_all <= 160).mean()),
        "selected_frac_at_224": float((dsel_all > 220).mean()),
        "k_eff_lt_k": int(sum(1 for w in wneigh if len(w[0]) < 9)),
        "k_eff_min": int(min(len(w[0]) for w in wneigh)),
    }
    print(json.dumps(out, indent=1))
    if out_json:
        with open(out_json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
