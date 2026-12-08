#!/usr/bin/env python3
"""R1.1 step 1: map STPath predicted spots to the Xenium kidney section
(measured coordinates in micrometres), assign measured cells to spots,
and build measured pseudospot RNA matrices.

Alignment chain (validated by SIFT registration of ROSIE virtual DAPI to
the measured DAPI image; 152 inlier matches):
  predicted coords are in the local H&E image (12048 x 30340 px, 0.54754 um/px)
  -> ROSIE level-2 frame (H&E / 4, 3012 x 7585) via np.rot90(k=1)
  -> 1200-px-wide thumbnail used for SIFT
  -> real DAPI downsample-8 frame (0.2125*8 = 1.7 um/px)
  -> micrometres
"""
import json
import os
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix

ROOT = "/path/to/histoviriomics/analysis/R1.1_Xenium_validation"
DATA = os.path.join(ROOT, "data")
PRED = "/path/to/models/cz_test1/out/stpath/Xenium_V1_Human_Kidney_FFPE_Protein_updated_he_image"
MEAS = "/path/to/data/dierpi/test/zhenshi"
M = np.load("/tmp/hvo_align/sift_M.npy")
SA = 1200.0 / 7585.0   # ROSIE level-2 rotated width -> 1200
SB = 1200.0 / 6751.0   # DAPI ds8 width -> 1200
DAPI_DS8_UM = 0.2125 * 8.0

def map_spots():
    p = pd.read_csv(os.path.join(PRED, "pred_coords.csv"), index_col=0)
    # H&E local px -> ROSIE level-2 px
    x4 = p["x"].to_numpy() / 4.0
    y4 = p["y"].to_numpy() / 4.0
    # np.rot90(k=1): R[y, x] = A[x, W-1-y] -> x_r = y, y_r = W-1-x
    xr = y4
    yr = 3011.0 - x4
    # thumbnail for SIFT
    xa = xr * SA
    ya = yr * SA
    # affine to real-DAPI thumbnail
    xb = M[0, 0] * xa + M[0, 1] * ya + M[0, 2]
    yb = M[1, 0] * xa + M[1, 1] * ya + M[1, 2]
    # thumbnail -> ds8 -> um
    xum = xb / SB * DAPI_DS8_UM
    yum = yb / SB * DAPI_DS8_UM
    out = pd.DataFrame({
        "spot_id": p.index,
        "he_x": p["x"].to_numpy(),
        "he_y": p["y"].to_numpy(),
        "x_um": xum,
        "y_um": yum,
    })
    return out

def main():
    os.makedirs(DATA, exist_ok=True)
    spots = map_spots()
    cells = pd.read_csv(os.path.join(MEAS, "Xenium_coords.csv"))
    print("spots", spots.shape, "cells", cells.shape, flush=True)
    print("spot um ranges", spots.x_um.min(), spots.x_um.max(),
          spots.y_um.min(), spots.y_um.max(), flush=True)
    print("cell um ranges", cells.x.min(), cells.x.max(),
          cells.y.min(), cells.y.max(), flush=True)

    # expected spot spacing
    tree_sp = cKDTree(spots[["x_um", "y_um"]].to_numpy())
    dnn, _ = tree_sp.query(spots[["x_um", "y_um"]].to_numpy(), k=2)
    np.save(os.path.join(DATA, "spot_nn_distance_um.npy"), dnn[:, 1])
    print("spot NN distance um percentiles", np.percentile(dnn[:, 1], [1, 5, 50, 95, 99]), flush=True)

    # assign each cell to the nearest spot; keep cells within 0.5*spacing
    tree_c = cKDTree(cells[["x", "y"]].to_numpy())
    dist, idx = tree_c.query(spots[["x_um", "y_um"]].to_numpy(), k=1)
    # better: cells per spot radius = half of median spot spacing
    radius = float(np.median(dnn[:, 1]) / 2.0)
    print("assignment radius um", radius, flush=True)

    # Build sparse spot x cell membership: cell belongs to nearest spot if within radius
    lists = tree_c.query_ball_point(spots[["x_um", "y_um"]].to_numpy(), r=radius)
    rows, cols = [], []
    n_cells = np.zeros(len(spots), dtype=np.int32)
    for i, lst in enumerate(lists):
        n_cells[i] = len(lst)
        if lst:
            rows.extend([i] * len(lst))
            cols.extend(lst)
    Msc = csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                     shape=(len(spots), len(cells)))
    print("membership nnz", Msc.nnz, "spots with cells", (n_cells > 0).sum(),
          ">=5 cells", (n_cells >= 5).sum(), flush=True)
    spots["n_cells_in_radius"] = n_cells
    spots["nearest_cell_um"] = dist
    spots["inside_measured_bbox"] = (
        (spots.x_um >= cells.x.min()) & (spots.x_um <= cells.x.max()) &
        (spots.y_um >= cells.y.min()) & (spots.y_um <= cells.y.max())
    )
    spots.to_csv(os.path.join(DATA, "spots_mapped.csv"), index=False)

    # measured counts
    expr = pd.read_csv(os.path.join(MEAS, "Xenium_matrix.csv"), index_col=0)
    genes = expr.columns.to_numpy()
    counts = expr.to_numpy(dtype=np.float32)
    print("measured matrix", counts.shape, flush=True)
    totals = counts.sum(axis=1)
    logcpm_cell = np.log1p(counts / np.maximum(totals, 1)[:, None] * 1e4)
    # pseudospot sum
    sums = Msc @ counts                      # spots x genes
    pseudototal = sums.sum(axis=1)
    logcpm_spot = np.log1p(sums / np.maximum(pseudototal, 1)[:, None] * 1e4)
    # mean of per-cell logcpm
    mean_logcpm = (Msc @ logcpm_cell) / np.maximum(n_cells, 1)[:, None]
    np.savez_compressed(
        os.path.join(DATA, "measured_pseudospot_rna.npz"),
        genes=genes,
        spot_ids=spots.spot_id.to_numpy(),
        n_cells=n_cells,
        pseudototal=pseudototal.astype(np.float32),
        logcpm_spot=logcpm_spot.astype(np.float32),
        mean_logcpm=mean_logcpm.astype(np.float32),
    )
    meta = {
        "radius_um": radius,
        "n_spots": int(len(spots)),
        "n_spots_with_cells": int((n_cells > 0).sum()),
        "n_spots_ge5": int((n_cells >= 5).sum()),
        "n_measured_cells": int(len(cells)),
        "n_measured_genes": int(len(genes)),
        "transform_M_1200px": M.tolist(),
        "scale_rosie_l2_to_1200": SA,
        "scale_dapi_ds8_to_1200": SB,
        "dapi_ds8_um": DAPI_DS8_UM,
    }
    with open(os.path.join(DATA, "mapping_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2), flush=True)

if __name__ == "__main__":
    main()
