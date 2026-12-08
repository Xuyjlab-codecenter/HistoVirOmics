#!/usr/bin/env python
"""Shared Wasserstein-neighbourhood utilities for the Plan-A pilot.

Design (Plan A, see R1.3_sensitivity/README.md):
  * cells -> nearest spot (KDTree on spot spatial coords), exactly as
    lixue_gaosipinghua.py;
  * per spot, empirical distributions of Cell: Area / Perimeter / Eccentricity
    over the assigned cells;
  * spot-spot distance = mean of the three 1-D Wasserstein distances
    (scipy.stats.wasserstein_distance);
  * candidate neighbours restricted to Euclidean radius 224 px;
  * select the k=9 smallest Wasserstein distances including self.

Important data facts encoded here:
  * gene_daixiepathway spatial coordinates are uint16 (regular 112-px grid).
    KDTree needs float; naive uint16 subtraction wraps modulo 65536.
  * spots without assigned cells have no distribution.  They are excluded from
    the Wasserstein graph; see fallback_neighbors_euclid().
  * a small number of spots have fewer than k candidates inside 224 px; the
    neighbourhood is then truncated to the available candidates (k_eff), which
    is logged per sample.
"""
import numpy as np
import pandas as pd
from scipy.spatial import KDTree
from scipy.stats import wasserstein_distance

RADIUS = 224.0
K = 9
FEATURES = ("area", "perim", "ecc")


def read_cell_measures(cell_measure_path):
    """Read the QuPath cell measurement table exactly as lixue does."""
    usecols = [
        "Centroid X (pixels)",
        "Centroid Y (pixels)",
        "Cell: Area",
        "Cell: Perimeter",
        "Cell: Eccentricity",
    ]
    df = pd.read_csv(cell_measure_path, sep="\t", usecols=usecols)
    df.columns = ["cell_x", "cell_y", "cell_area", "cell_perim", "cell_ecc"]
    return df.dropna()


def assign_cells_to_spots(df_cell, spot_coords, spot_names):
    """Nearest-spot assignment, identical to lixue_gaosipinghua.py."""
    tree = KDTree(np.asarray(spot_coords, dtype=np.float64))
    _, idx = tree.query(df_cell[["cell_x", "cell_y"]].values, k=1)
    df_cell = df_cell.copy()
    df_cell["spot"] = [spot_names[i] for i in idx]
    return df_cell


def build_distributions(df_cell, spot_names):
    """dict spot_name -> (n_cells, 3) float64 array of area/perim/ecc."""
    dists = {}
    cols = ["cell_area", "cell_perim", "cell_ecc"]
    for spot, sub in df_cell.groupby("spot", sort=False):
        dists[spot] = sub[cols].to_numpy(dtype=np.float64, copy=True)
    return dists


def wasserstein_pairs(coords, distributions, radius=RADIUS, log=None):
    """All unique spot pairs within `radius` with Wasserstein distance.

    coords: (n,2) float64, row i corresponds to distributions[i].
    distributions: list of (n_cells_i, 3) arrays (all non-empty).
    Returns (i_idx, j_idx, dist, per_feature) with i<j and dist <= ... (radius
    is applied on Euclidean coordinates, not on Wasserstein distance).
    """
    coords = np.asarray(coords, dtype=np.float64)
    tree = KDTree(coords)
    pairs = tree.query_pairs(r=radius, output_type="ndarray")
    if len(pairs) == 0:
        return (np.empty(0, np.int64), np.empty(0, np.int64),
                np.empty(0, np.float64), np.empty((0, 3), np.float64))
    d = np.empty(len(pairs), dtype=np.float64)
    per = np.empty((len(pairs), 3), dtype=np.float64)
    for p, (i, j) in enumerate(pairs):
        di, dj = distributions[i], distributions[j]
        for f in range(3):
            per[p, f] = wasserstein_distance(di[:, f], dj[:, f])
        d[p] = per[p].mean()
    if log is not None:
        log["n_candidate_pairs"] = int(len(pairs))
        log["wasserstein_median"] = float(np.median(d))
        log["wasserstein_mean"] = float(np.mean(d))
        log["wasserstein_p01"] = float(np.percentile(d, 1))
        log["wasserstein_p99"] = float(np.percentile(d, 99))
        log["feature_median"] = {f: float(np.median(per[:, fi])) for fi, f in enumerate(FEATURES)}
        log["feature_mean_share"] = {
            f: float(per[:, fi].mean() / per.mean()) for fi, f in enumerate(FEATURES)
        }
    return np.asarray(pairs[:, 0], np.int64), np.asarray(pairs[:, 1], np.int64), d, per


def knn_from_pairs(n, i_idx, j_idx, dist, k=K):
    """Select the k smallest distances per row, self included (d=0).

    Returns a list of length n; each entry is (neighbor_indices, distances)
    sorted by distance.  For rows with fewer than k-1 candidates the list is
    truncated (k_eff).  Every entry contains the row itself first.
    """
    cand = [[] for _ in range(n)]
    for i, j, d in zip(i_idx, j_idx, dist):
        cand[i].append((j, d))
        cand[j].append((i, d))
    neigh = []
    for i in range(n):
        c = cand[i]
        c.sort(key=lambda t: t[1])
        c = c[: max(k - 1, 0)]
        idx = np.array([i] + [t[0] for t in c], dtype=np.int64)
        dd = np.array([0.0] + [t[1] for t in c], dtype=np.float64)
        # stable re-sort: self (0) stays first
        order = np.argsort(dd, kind="stable")
        neigh.append((idx[order], dd[order]))
    return neigh


def euclid_knn(coords, k=K):
    """Original Euclidean KDTree kNN (used for validation and fallback)."""
    coords = np.asarray(coords, dtype=np.float64)
    tree = KDTree(coords)
    d, idx = tree.query(coords, k=min(k, len(coords)))
    if idx.ndim == 1:
        idx = idx[:, None]
        d = d[:, None]
    return [(idx[i], d[i].astype(np.float64)) for i in range(len(coords))]


def fallback_neighbors_euclid(coords, valid_mask, k=K):
    """Neighbourhood for spots that have no cell distribution.

    Query spots keep themselves plus the k-1 nearest *cell-bearing* spots by
    Euclidean distance.  Rows with a distribution get their Wasserstein
    neighbourhood elsewhere.  `valid_mask` marks cell-bearing rows.
    """
    coords = np.asarray(coords, dtype=np.float64)
    valid_idx = np.where(valid_mask)[0]
    valid_tree = KDTree(coords[valid_idx])
    out = []
    for i in range(len(coords)):
        if valid_mask[i]:
            out.append(None)
            continue
        take = min(k - 1, len(valid_idx))
        d, pos = valid_tree.query(coords[i], k=take)
        if take == 1:
            pos, d = np.array([pos]), np.array([d])
        js = valid_idx[np.atleast_1d(pos)]
        idx = np.concatenate([[i], js]).astype(np.int64)
        dd = np.concatenate([[0.0], np.atleast_1d(d)]).astype(np.float64)
        out.append((idx, dd))
    return out


def sigma_from_pairs(dist):
    """Median pairwise Wasserstein distance used as the Gaussian bandwidth."""
    if len(dist) == 0:
        return 1.0
    s = float(np.median(dist))
    return s if s > 0 else 1.0


def neighbor_mean(values, neighbours):
    """Unweighted mean of `values` over each neighbourhood."""
    values = np.asarray(values)
    out = np.empty(len(neighbours), dtype=np.float64)
    for i, (idx, _) in enumerate(neighbours):
        out[i] = np.mean(values[idx], dtype=np.float64)
    return out


def wasserstein_weighted_mean(values, neighbours, sigma):
    """exp(-d^2 / (2 sigma^2)) weighted mean over the neighbourhood."""
    values = np.asarray(values)
    out = np.empty(len(neighbours), dtype=np.float64)
    for i, (idx, d) in enumerate(neighbours):
        w = np.exp(-(d ** 2) / (2.0 * sigma ** 2))
        w = w / w.sum()
        out[i] = np.sum(values[idx] * w, dtype=np.float64)
    return out
