#!/usr/bin/env python3
"""R1.1 step 1b: official measured protein pseudospots.

The 10x cell_feature_matrix.h5 contains 27 'Protein Expression' features per
cell (PD-1, VISTA, PD-L1, ..., E-Cadherin). We aggregate these across the
cells assigned to each STPath spot, giving an official measured protein
matrix at exactly the same spots as the RNA pseudospots.
"""
import os
import numpy as np
import pandas as pd
import h5py
from scipy.sparse import csc_matrix, csr_matrix
from scipy.spatial import cKDTree

ROOT = "/path/to/histoviriomics/analysis/R1.1_Xenium_validation"
DATA = os.path.join(ROOT, "data")
RAW = "/path/to/data/dierpi/raw/extracted"
MEAS = "/path/to/data/dierpi/test/zhenshi"

def main():
    spots = pd.read_csv(os.path.join(DATA, "spots_mapped.csv"))
    cells = pd.read_csv(os.path.join(RAW, "cells.csv.gz"))
    # raw barcodes order must match cells.csv
    with h5py.File(os.path.join(RAW, "cell_feature_matrix.h5"), "r") as f:
        m = f["matrix"]
        barcodes = np.array([x.decode() for x in m["barcodes"][:]])
        names = np.array([x.decode() for x in m["features"]["name"][:]])
        types = np.array([x.decode() for x in m["features"]["feature_type"][:]])
        shape = tuple(m["shape"][:])
        data = m["data"][:]
        indices = m["indices"][:]
        indptr = m["indptr"][:]
    assert np.array_equal(barcodes, cells.cell_id.astype(str).to_numpy()), "cell order mismatch"
    prot_idx = np.where(types == "Protein Expression")[0]
    prot_names = names[prot_idx]
    print("protein features", len(prot_names), list(prot_names), flush=True)
    X = csc_matrix((data, indices, indptr), shape=shape)  # features x cells
    P = X[prot_idx, :].T.toarray().astype(np.float32)     # cells x proteins
    print("protein matrix", P.shape, "nonzero per cell", (P > 0).sum(1).mean(), flush=True)

    # spot-cell membership: identical to step 01
    tree_c = cKDTree(cells[["x_centroid", "y_centroid"]].to_numpy())
    dnn, _ = cKDTree(spots[["x_um", "y_um"]].to_numpy()).query(
        spots[["x_um", "y_um"]].to_numpy(), k=2)
    radius = float(np.median(dnn[:, 1]) / 2.0)
    lists = tree_c.query_ball_point(spots[["x_um", "y_um"]].to_numpy(), r=radius)
    rows, cols = [], []
    n_cells = np.zeros(len(spots), dtype=np.int32)
    for i, lst in enumerate(lists):
        n_cells[i] = len(lst)
        if lst:
            rows.extend([i] * len(lst)); cols.extend(lst)
    M = csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                   shape=(len(spots), len(cells)))
    print("nnz", M.nnz, "radius", radius, flush=True)
    sums = M @ P
    means = np.divide(sums, np.maximum(n_cells, 1)[:, None])
    np.savez_compressed(os.path.join(DATA, "measured_pseudospot_protein_official.npz"),
                        proteins=prot_names,
                        spot_ids=spots.spot_id.to_numpy(),
                        n_cells=n_cells,
                        sum=sums.astype(np.float32),
                        mean=means.astype(np.float32))
    # also save gene pseudospot sums for reference / detection
    gene_idx = np.where(types == "Gene Expression")[0]
    gene_names = names[gene_idx]
    G = X[gene_idx, :].T.toarray().astype(np.float32)
    gsums = M @ G
    np.savez_compressed(os.path.join(DATA, "measured_pseudospot_rna_official.npz"),
                        genes=gene_names, spot_ids=spots.spot_id.to_numpy(),
                        n_cells=n_cells, counts=gsums.astype(np.float32))
    print("saved official RNA/protein pseudospots", flush=True)

if __name__ == "__main__":
    main()
