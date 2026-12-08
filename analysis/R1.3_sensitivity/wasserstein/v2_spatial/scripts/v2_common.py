#!/usr/bin/env python
"""Shared utilities for Plan-A v2: spatial point-cloud Wasserstein neighbourhood.

Idea
----
Every spot owns a point cloud of its assigned cell centroids, expressed
relative to the spot centre: (cell_x - spot_x, cell_y - spot_y).  The
spot-spot distance is the 2-D Wasserstein-1 distance between the two point
clouds (uniform masses, Euclidean ground cost), computed exactly by
`scipy.stats.wasserstein_distance_nd` (LP via HiGHS).  A closed-form
Gaussian/Bures W2 approximation is provided as a fast alternative.

Neighbourhood definition
------------------------
* candidate set: the `CAND=25` nearest Euclidean spots (restricted to spots
  that carry cells, because a cloud is required to evaluate W);
* select the `K=9` smallest Wasserstein distances including self.

Reused from the morphology-W pilot (`../scripts/wa_common.py`):
cell->spot assignment, cell table reading, Euclidean kNN/fallback, neighbour
means and Gaussian weighting.  Everything else is new here.
"""
import os
import sys

sys.dont_write_bytecode = True  # never pollute the read-only pilot scripts dir

import numpy as np
from scipy.spatial import KDTree
from scipy.stats import wasserstein_distance_nd

K = 9
CAND = 25

_HERE = os.path.dirname(os.path.abspath(__file__))
_PILOT_SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(_HERE)), "scripts")
if _PILOT_SCRIPTS not in sys.path:
    sys.path.insert(0, _PILOT_SCRIPTS)
import wa_common as wc  # noqa: E402


# --------------------------------------------------------------------------
# point clouds
# --------------------------------------------------------------------------
def build_clouds(df_cell, spot_names, spot_coords, scale=None):
    """dict spot_name -> (n_cells, 2) float64 cloud centred on the spot.

    spot_coords[i] is the spatial coordinate of spot_names[i].  `scale` is an
    optional (2,) per-axis divisor applied to the centred coordinates.
    """
    name_to_pos = {str(n): i for i, n in enumerate(spot_names)}
    coords = np.asarray(spot_coords, dtype=np.float64)
    scale = None if scale is None else np.asarray(scale, dtype=np.float64)
    clouds = {}
    for spot, sub in df_cell.groupby("spot", sort=False):
        key = str(spot)
        i = name_to_pos.get(key)
        if i is None:
            continue
        cx, cy = coords[i]
        c = np.column_stack([sub["cell_x"].to_numpy(np.float64) - cx,
                             sub["cell_y"].to_numpy(np.float64) - cy])
        if scale is not None:
            c = c / scale
        clouds[key] = np.ascontiguousarray(c)
    return clouds


def global_axis_scale(clouds):
    """Global per-axis standard deviation of the centred clouds' coordinates.

    Used for the optional `standardize` variant.  A single isotropic scalar
    would leave exact-W1 rankings unchanged, so we standardize per axis.
    """
    if not clouds:
        return np.ones(2)
    allc = np.vstack(list(clouds.values()))
    sd = allc.std(axis=0)
    sd[~np.isfinite(sd) | (sd <= 0)] = 1.0
    return sd


# --------------------------------------------------------------------------
# candidate graph: 25 nearest Euclidean spots
# --------------------------------------------------------------------------
def candidate_graph(coords, m=CAND):
    """Directed m-NN candidate graph plus unique undirected pair list.

    Returns
    -------
    cand_idx : (n, m) int    neighbour row indices (self excluded)
    cand_euc : (n, m) float  Euclidean distances to those neighbours
    pair_i, pair_j : (p,)    unique undirected pairs (i < j)
    pair_of : (n, m) int     index into the pair arrays for each directed edge
    """
    coords = np.asarray(coords, dtype=np.float64)
    n = len(coords)
    m_eff = min(m, n - 1)
    tree = KDTree(coords)
    dist, idx = tree.query(coords, k=m_eff + 1)
    if idx.ndim == 1:
        idx = idx[:, None]
        dist = dist[:, None]
    # scipy puts the query point itself first (distance 0); enforce it.
    self_col = idx[:, 0] == np.arange(n)
    if not np.all(self_col):
        rows = np.arange(n)
        order = np.argsort(idx != rows[:, None], axis=1, kind="stable")
        idx = np.take_along_axis(idx, order, axis=1)
        dist = np.take_along_axis(dist, order, axis=1)
    cand_idx = idx[:, 1:].astype(np.int64)
    cand_euc = dist[:, 1:].astype(np.float64)

    pair_set = set()
    for i in range(n):
        for j in cand_idx[i]:
            j = int(j)
            pair_set.add((i, j) if i < j else (j, i))
    pairs = sorted(pair_set)
    pair_i = np.fromiter((p[0] for p in pairs), dtype=np.int64, count=len(pairs))
    pair_j = np.fromiter((p[1] for p in pairs), dtype=np.int64, count=len(pairs))
    lookup = {p: k for k, p in enumerate(pairs)}
    pair_of = np.empty(cand_idx.shape, dtype=np.int64)
    for i in range(n):
        for r, j in enumerate(cand_idx[i]):
            j = int(j)
            pair_of[i, r] = lookup[(i, j) if i < j else (j, i)]
    return cand_idx, cand_euc, pair_i, pair_j, pair_of


# --------------------------------------------------------------------------
# exact 2-D W1
# --------------------------------------------------------------------------
_W1_GLOBAL = {}


def _w1_init(clouds):
    _W1_GLOBAL["clouds"] = clouds


def _w1_chunk(payload):
    clouds = _W1_GLOBAL["clouds"]
    ci, cj = payload
    out = np.empty(len(ci), dtype=np.float64)
    for t in range(len(ci)):
        out[t] = wasserstein_distance_nd(clouds[int(ci[t])], clouds[int(cj[t])])
    return out


def exact_w1_pair_distances(clouds, pair_i, pair_j, jobs=1):
    """Exact 2-D W1 for every pair, uniform masses, Euclidean ground cost."""
    pair_i = np.asarray(pair_i, dtype=np.int64)
    pair_j = np.asarray(pair_j, dtype=np.int64)
    n_pairs = len(pair_i)
    if n_pairs == 0:
        return np.empty(0, np.float64)
    if jobs <= 1:
        out = np.empty(n_pairs, dtype=np.float64)
        for t in range(n_pairs):
            out[t] = wasserstein_distance_nd(clouds[int(pair_i[t])],
                                             clouds[int(pair_j[t])])
        return out
    import multiprocessing as mp
    n_chunks = max(1, jobs * 8)
    chunks = np.array_split(np.arange(n_pairs), min(n_chunks, n_pairs))
    payload = [(pair_i[c], pair_j[c]) for c in chunks]
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=jobs, initializer=_w1_init, initargs=(clouds,)) as pool:
        parts = pool.map(_w1_chunk, payload)
    return np.concatenate(parts)


def single_w1(u, v):
    return float(wasserstein_distance_nd(np.asarray(u, np.float64),
                                         np.asarray(v, np.float64)))


# --------------------------------------------------------------------------
# Gaussian / Bures W2 approximation
# --------------------------------------------------------------------------
def gaussian_stats(clouds):
    """Per-cloud mean (n,2) and MLE covariance (n,2,2)."""
    n = len(clouds)
    mu = np.zeros((n, 2), dtype=np.float64)
    cov = np.zeros((n, 2, 2), dtype=np.float64)
    for i, c in enumerate(clouds):
        mu[i] = c.mean(axis=0)
        d = c - mu[i]
        cov[i] = (d.T @ d) / len(c)
    return mu, cov


def bures_from_stats(mu, cov, pair_i, pair_j):
    """Closed-form Bures/W2 distance between fitted 2-D Gaussians.

    W2^2 = ||mu1-mu2||^2 + tr(S1) + tr(S2) - 2*tr((S1^1/2 S2 S1^1/2)^1/2),
    and for 2x2 PSD matrices the last trace equals
    sqrt(tr(S1 S2) + 2*sqrt(det(S1 S2))).
    """
    pair_i = np.asarray(pair_i, np.int64)
    pair_j = np.asarray(pair_j, np.int64)
    m1, m2 = mu[pair_i], mu[pair_j]
    S1, S2 = cov[pair_i], cov[pair_j]
    dm = ((m1 - m2) ** 2).sum(axis=1)
    tr1 = S1[:, 0, 0] + S1[:, 1, 1]
    tr2 = S2[:, 0, 0] + S2[:, 1, 1]
    tr12 = (S1[:, 0, 0] * S2[:, 0, 0] + S1[:, 0, 1] * S2[:, 1, 0]
            + S1[:, 1, 0] * S2[:, 0, 1] + S1[:, 1, 1] * S2[:, 1, 1])
    det1 = S1[:, 0, 0] * S1[:, 1, 1] - S1[:, 0, 1] * S1[:, 1, 0]
    det2 = S2[:, 0, 0] * S2[:, 1, 1] - S2[:, 0, 1] * S2[:, 1, 0]
    det12 = np.maximum(det1 * det2, 0.0)
    term = np.maximum(tr12 + 2.0 * np.sqrt(det12), 0.0)
    d2 = tr1 + tr2 + dm - 2.0 * np.sqrt(term)
    return np.sqrt(np.maximum(d2, 0.0))


# --------------------------------------------------------------------------
# neighbour selection
# --------------------------------------------------------------------------
def select_neighbours(cand_idx, cand_dist, k=K):
    """k smallest distances per row, self included (self distance 0).

    cand_idx (n,m): candidate columns; cand_dist (n,m): their distances.
    Rows with fewer than k-1 candidates are truncated.
    """
    n, m = cand_idx.shape
    out = []
    for i in range(n):
        j = cand_idx[i]
        d = cand_dist[i]
        order = np.argsort(d, kind="stable")
        take = order[: max(k - 1, 0)]
        idx = np.concatenate([[i], j[take]]).astype(np.int64)
        dd = np.concatenate([[0.0], d[take]]).astype(np.float64)
        # self first; stable re-sort keeps it there
        o = np.argsort(dd, kind="stable")
        out.append((idx[o], dd[o]))
    return out


def random_neighbours(cand_idx, k=K, seed=0):
    """Self + k-1 uniformly drawn candidates, same candidate set and k."""
    rng = np.random.default_rng(seed)
    n, m = cand_idx.shape
    out = []
    for i in range(n):
        take = min(k - 1, m)
        pick = rng.choice(m, size=take, replace=False) if take else np.array([], int)
        idx = np.concatenate([[i], cand_idx[i][pick]]).astype(np.int64)
        # random control has no meaningful distance; use rank positions
        dd = np.concatenate([[0.0], np.arange(1, take + 1, dtype=np.float64)])
        out.append((idx, dd))
    return out


def neighbour_overlap(neigh_a, neigh_b, ignore_self=True):
    """Mean |A∩B| minus self per row."""
    vals = []
    for (ia, _), (ib, _) in zip(neigh_a, neigh_b):
        sa, sb = set(ia.tolist()), set(ib.tolist())
        if ignore_self:
            sa.discard(int(ia[0]))
            sb.discard(int(ib[0]))
        vals.append(len(sa & sb))
    return np.asarray(vals, dtype=np.float64)


def selected_euclid_stats(neigh, coords):
    """Euclidean distance of every selected (non-self) neighbour."""
    coords = np.asarray(coords, dtype=np.float64)
    d = []
    for i, (idx, _) in enumerate(neigh):
        for j in idx[1:]:
            d.append(np.linalg.norm(coords[i] - coords[int(j)]))
    return np.asarray(d, dtype=np.float64)
