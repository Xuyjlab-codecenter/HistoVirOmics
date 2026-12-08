#!/usr/bin/env python
"""Profile a sample for the Wasserstein pilot: cells per spot, candidate density."""
import glob
import os
import sys

import anndata as ad
import numpy as np
import pandas as pd
from scipy.spatial import KDTree

SLICES = "/path/to/histoviriomics/slices"


def main(sample):
    p = os.path.join(SLICES, sample)
    gene = ad.read_zarr(os.path.join(p, "gene_daixiepathway", "output_adata.zarr"))
    coords = np.asarray(gene.obsm["spatial"])
    cell_file = glob.glob(os.path.join(p, "cell", "*_measurements.txt"))[0]
    usecols = ["Centroid X (pixels)", "Centroid Y (pixels)", "Cell: Area", "Cell: Perimeter", "Cell: Eccentricity"]
    df = pd.read_csv(cell_file, sep="\t", usecols=usecols)
    df.columns = ["x", "y", "area", "perim", "ecc"]
    df = df.dropna()
    kd = KDTree(coords)
    _, idx = kd.query(df[["x", "y"]].values, k=1)
    counts = np.bincount(idx, minlength=len(coords))
    print(f"sample={sample} spots={len(coords)} cells={len(df)}")
    print(f"cells/spot: min={counts.min()} max={counts.max()} mean={counts.mean():.1f} median={np.median(counts):.0f}")
    print(f"spots with 0 cells: {(counts==0).sum()} ({(counts==0).mean()*100:.2f}%)")
    print(f"spots with 1 cell: {(counts==1).sum()}; 2-4: {((counts>=2)&(counts<=4)).sum()}; >=5: {(counts>=5).sum()}")
    # candidate density within 224 px
    pairs = kd.query_pairs(r=224, output_type="ndarray")
    nn = np.bincount(pairs[:, 0], minlength=len(coords)) + np.bincount(pairs[:, 1], minlength=len(coords))
    nn = nn + 1  # self
    print(f"candidates within 224px incl self: min={nn.min()} median={np.median(nn):.0f} mean={nn.mean():.1f} max={nn.max()}")
    print(f"spots with <9 candidates: {(nn<9).sum()}; with <3: {(nn<3).sum()}")
    # pairwise euclid dist within radius
    d = np.linalg.norm(coords[pairs[:, 0]] - coords[pairs[:, 1]], axis=1)
    print(f"n_pairs={len(pairs)} euclid median={np.median(d):.1f} p90={np.percentile(d,90):.1f}")
    # protein overlap
    mif = pd.read_csv(os.path.join(p, "MIF", "MIF_expression_dynamic_radius.csv"), index_col=0)
    print(f"MIF shape={mif.shape} gene∩prot={len(gene.obs_names.intersection(mif.columns))}")
    print(f"gene var={gene.n_vars}")


if __name__ == "__main__":
    main(sys.argv[1])
