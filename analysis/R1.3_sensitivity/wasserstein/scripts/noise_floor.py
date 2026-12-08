#!/usr/bin/env python
"""Is the Wasserstein spot-spot distance driven by signal or by cell sampling noise?

Split each spot's cells into two random halves and compute the Wasserstein
distance between the halves (within-spot noise floor).  Compare with the
between-spot median.  Also correlates Wasserstein distance with Euclidean
distance across candidate pairs.
"""
import glob
import json
import os
import sys

import anndata as ad
import numpy as np
import pandas as pd
from scipy.spatial import KDTree
from scipy.stats import wasserstein_distance

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wa_common as wc

SLICES = "/path/to/histoviriomics/slices"


def main(sample, out_json):
    p = os.path.join(SLICES, sample)
    gene = ad.read_zarr(os.path.join(p, "gene_daixiepathway", "output_adata.zarr"))
    names = gene.obs_names.tolist()
    coords = np.asarray(gene.obsm["spatial"], dtype=np.float64)
    df_cell = wc.read_cell_measures(glob.glob(os.path.join(p, "cell", "*_measurements.txt"))[0])
    df_cell = wc.assign_cells_to_spots(df_cell, gene.obsm["spatial"], names)
    dists = wc.build_distributions(df_cell, names)
    rng = np.random.default_rng(0)

    noise, n_used = [], 0
    for d in dists.values():
        n = len(d)
        if n < 10:
            continue
        perm = rng.permutation(n)
        a = d[perm[: n // 2]]
        b = d[perm[n // 2: 2 * (n // 2)]]
        noise.append(np.mean([wasserstein_distance(a[:, f], b[:, f]) for f in range(3)]))
        n_used += 1
    noise = np.array(noise)

    # between-spot W vs Euclidean for candidate pairs (subsample pairs for speed)
    pos = {n: i for i, n in enumerate(names)}
    mif = pd.read_csv(os.path.join(p, "MIF", "MIF_expression_dynamic_radius.csv"), index_col=0)
    common = gene.obs_names.intersection(mif.columns)
    idx = np.array([pos[str(s)] for s in common])
    valid = np.array([dists.get(str(s)) is not None for s in common])
    vidx = np.where(valid)[0]
    vcoords = coords[idx][vidx]
    vd = [dists[str(common[i])] for i in vidx]
    tree = KDTree(vcoords)
    pairs = tree.query_pairs(r=wc.RADIUS, output_type="ndarray")
    sel = rng.choice(len(pairs), size=min(5000, len(pairs)), replace=False)
    wd, ed = [], []
    for k in sel:
        a, b = pairs[k]
        wd.append(np.mean([wasserstein_distance(vd[a][:, f], vd[b][:, f]) for f in range(3)]))
        ed.append(np.linalg.norm(vcoords[a] - vcoords[b]))
    wd, ed = np.array(wd), np.array(ed)
    out = {
        "sample": sample,
        "n_spots_with_cells": len(dists),
        "n_split_spots": int(n_used),
        "within_spot_split_median": float(np.median(noise)),
        "within_spot_split_p90": float(np.percentile(noise, 90)),
        "between_spot_median_all_pairs": float(np.median(wd)),
        "noise_to_signal_ratio": float(np.median(noise) / np.median(wd)),
        "n_candidate_pairs": int(len(pairs)),
        "spearman_w_vs_euclid": float(pd.Series(wd).corr(pd.Series(ed), method="spearman")),
        "pearson_w_vs_euclid": float(np.corrcoef(wd, ed)[0, 1]),
        "euclid_range_sampled": [float(ed.min()), float(ed.max())],
    }
    print(json.dumps(out, indent=1))
    if out_json:
        with open(out_json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
