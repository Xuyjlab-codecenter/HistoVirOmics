#!/usr/bin/env python
"""Shared utilities for the corrected morphology-Wasserstein neighbourhood (Plan A v2).

Design changes tested against the Plan-A pilot (see ../REPORT.md there):

  1. Denoising: the distribution used for a spot is the pool of cells assigned
     to the spot plus its nearest Euclidean spots -- `pool_k=9` reproduces a
     3x3 grid window (self + 8 nearest); `pool_k=25` reproduces a 5x5 window
     (self + 24 nearest) on the full 112-px square grid.
  2. Standardisation: each cell feature (Area, Perimeter, Eccentricity) is
     standardised across all cells of the sample before W1, either z-score or
     robust median/IQR.  The three 1-D W1 distances are then averaged, so no
     feature dominates by raw units (pilot: Area/perimeter shares differed by
     sample).
  3. Candidates: the 25 nearest Euclidean spots including self (no hard 224-px
     radius).  k=9 (self + 8) are selected by Wasserstein distance.
     Boundary = fewer than 25 Euclidean spots exist; truncation = fewer than 9
     Wasserstein candidates exist.  Both are reported.
  4. Zero-cell policy: pooling supplies cells to zero-cell spots.  If a pooled
     window still has <10 cells, the Euclidean window is expanded (next-nearest
     spots) until >=10 cells; only a sample with <10 cells in total falls back
     to a pure Euclidean neighbourhood.  Counts are logged.

The metric is intentionally conservative: arrays are float64, W1 is
scipy.stats.wasserstein_distance, and no rounding occurs before selection.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.spatial import KDTree
from scipy.stats import wasserstein_distance

PILOT_SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "scripts")
if PILOT_SCRIPTS not in sys.path:
    sys.path.insert(0, PILOT_SCRIPTS)
import wa_common as wc  # noqa: E402  (pilot cell reading / assignment, verbatim)

FEATURES = ("area", "perim", "ecc")
CAND_K = 25
SEL_K = 9
MIN_POOL_CELLS = 10


# --------------------------------------------------------------------------
# Data loading and feature standardisation
# --------------------------------------------------------------------------
def standardize_cells(cells_raw, mode="robust"):
    """Fit a per-feature scaler on all cells and return standardised cells.

    cells_raw: (n_cells, 3) float64 array of area/perim/ecc.
    mode: "robust" (median / IQR) or "zscore" (mean / std).
    Returns (cells_std, center, scale).
    """
    x = np.asarray(cells_raw, dtype=np.float64)
    if mode == "robust":
        center = np.median(x, axis=0)
        q25, q75 = np.percentile(x, [25, 75], axis=0)
        scale = q75 - q25
    elif mode == "zscore":
        center = x.mean(axis=0)
        scale = x.std(axis=0)
    else:
        raise ValueError("unknown scaler mode: %s" % mode)
    # Degenerate feature: fall back to std, then 1, so the feature is finite.
    bad = ~np.isfinite(scale) | (scale < 1e-12)
    if bad.any():
        std = x.std(axis=0)
        scale = np.where(bad, np.where(std > 1e-12, std, 1.0), scale)
        center = np.where(np.isfinite(center), center, 0.0)
    return (x - center) / scale, center, scale


def load_sample(sample, scaler_mode="robust", slices="/path/to/histoviriomics/slices"):
    """Load a sample, assign cells to spots, and build raw/standardised per-spot tables.

    Returns a dict with:
      gene, names, coords (float64), df_cell (assigned, reset index),
      cells_std (all cells standardised), spot_cells (list of (n_i,3) arrays,
      raw units), spot_cells_std (same, standardised), scaler (center, scale),
      counts (n_spots,).
    """
    import anndata as ad
    import glob

    p = os.path.join(slices, sample)
    gene = ad.read_zarr(os.path.join(p, "gene_daixiepathway", "output_adata.zarr"))
    names = gene.obs_names.tolist()
    coords = np.asarray(gene.obsm["spatial"], dtype=np.float64)

    cell_measure = glob.glob(os.path.join(p, "cell", "*_measurements.txt"))[0]
    df_cell = wc.read_cell_measures(cell_measure)
    df_cell = wc.assign_cells_to_spots(df_cell, gene.obsm["spatial"], names)
    df_cell = df_cell.reset_index(drop=True)

    raw = df_cell[["cell_area", "cell_perim", "cell_ecc"]].to_numpy(dtype=np.float64)
    cells_std, center, scale = standardize_cells(raw, mode=scaler_mode)

    spot_pos = {n: i for i, n in enumerate(names)}
    spot_cells = [[] for _ in range(len(names))]
    spot_cells_std = [[] for _ in range(len(names))]
    for spot, sub in df_cell.groupby("spot", sort=False):
        i = spot_pos[str(spot)]
        rows = sub.index.to_numpy(dtype=np.int64)
        spot_cells[i] = raw[rows]
        spot_cells_std[i] = cells_std[rows]

    def as_arrays(lst):
        return [np.asarray(a, dtype=np.float64).reshape(-1, 3) if len(a) == 0 else a for a in lst]

    spot_cells = as_arrays(spot_cells)
    spot_cells_std = as_arrays(spot_cells_std)
    counts = np.array([len(a) for a in spot_cells], dtype=np.int64)
    return {
        "sample": sample,
        "gene": gene,
        "names": names,
        "coords": coords,
        "df_cell": df_cell,
        "cells_std": cells_std,
        "spot_cells": spot_cells,
        "spot_cells_std": spot_cells_std,
        "scaler_mode": scaler_mode,
        "center": center,
        "scale": scale,
        "counts": counts,
    }


# --------------------------------------------------------------------------
# Pooled distributions
# --------------------------------------------------------------------------
def build_pooled_windows(spot_cells, coords, pool_k=9, min_cells=MIN_POOL_CELLS,
                         return_indices=False):
    """Pool cells over each spot's nearest Euclidean window.

    spot_cells: list of (n_i, 3) arrays (self cells only).
    coords: (n,2) float64.
    pool_k: self + (pool_k-1) nearest spots (9 = 3x3, 25 = 5x5 on a full grid).
    min_cells: if the pool has fewer cells, expand the Euclidean window
      (next-nearest spots) until at least this many cells are available.
    Returns pooled (list of (N_i,3) float64) and info; with return_indices=True
    also returns pool_idx (list of spot-index arrays actually pooled).
    """
    coords = np.asarray(coords, dtype=np.float64)
    n = len(spot_cells)
    tree = KDTree(coords)
    k0 = min(int(pool_k), n)
    dist, nb = tree.query(coords, k=k0)
    nb = np.atleast_2d(nb)
    if nb.shape[0] != n:
        nb = nb.reshape(n, -1)

    pooled = [None] * n
    pool_idx = [None] * n
    used_k = np.empty(n, dtype=np.int64)
    n_expanded = 0
    n_still_small = 0
    expansion_k = []
    for i in range(n):
        idx = np.atleast_1d(nb[i])
        total = int(sum(len(spot_cells[j]) for j in idx))
        k_used = len(idx)
        if total < min_cells and k_used < n:
            n_expanded += 1
            k = k_used
            while total < min_cells and k < n:
                k = min(n, max(k + 1, k * 2))
                _, nb_i = tree.query(coords[i], k=k)
                idx = np.atleast_1d(nb_i)
                total = int(sum(len(spot_cells[j]) for j in idx))
                k_used = len(idx)
            expansion_k.append(k_used)
        used_k[i] = k_used
        if total < min_cells:
            n_still_small += 1
        parts = [spot_cells[j] for j in idx if len(spot_cells[j])]
        pooled[i] = np.concatenate(parts, axis=0) if parts else np.empty((0, 3), np.float64)
        pool_idx[i] = np.asarray(idx, dtype=np.int64)
    info = {
        "pool_k": int(pool_k),
        "min_pool_cells": int(min_cells),
        "n_spots_expanded": int(n_expanded),
        "n_spots_still_below_min": int(n_still_small),
        "expansion_k_median": float(np.median(expansion_k)) if expansion_k else None,
        "expansion_k_max": int(max(expansion_k)) if expansion_k else None,
        "pool_size_median": float(np.median([len(a) for a in pooled])),
        "pool_size_min": int(min(len(a) for a in pooled)),
        "pool_size_p10": float(np.percentile([len(a) for a in pooled], 10)),
        "pool_size_p90": float(np.percentile([len(a) for a in pooled], 90)),
        "used_k_max": int(used_k.max()),
    }
    if return_indices:
        return pooled, info, pool_idx
    return pooled, info


# --------------------------------------------------------------------------
# Candidate set and Wasserstein distances
# --------------------------------------------------------------------------
def euclidean_candidates(coords, k=CAND_K):
    """25 nearest Euclidean spots including self, sorted by distance."""
    coords = np.asarray(coords, dtype=np.float64)
    n = len(coords)
    tree = KDTree(coords)
    kk = min(int(k), n)
    dist, idx = tree.query(coords, k=kk)
    dist = np.atleast_2d(dist)
    idx = np.atleast_2d(idx)
    if idx.shape[0] != n:
        dist = dist.reshape(n, -1)
        idx = idx.reshape(n, -1)
    return idx.astype(np.int64), dist.astype(np.float64), kk


def unique_candidate_pairs(cand_idx):
    """Unique undirected candidate pairs (i<j)."""
    n, k = cand_idx.shape
    i_rep = np.repeat(np.arange(n, dtype=np.int64), k - 1)
    j_rep = cand_idx[:, 1:].ravel().astype(np.int64)
    lo = np.minimum(i_rep, j_rep)
    hi = np.maximum(i_rep, j_rep)
    keys = np.unique(lo * np.int64(n) + hi)
    return (keys // np.int64(n)).astype(np.int64), (keys % np.int64(n)).astype(np.int64)


def wasserstein_pair_features(pooled, pi, pj, log=None, progress_every=100000):
    """Per-feature and mean 1-D W1 for the given pairs (float64)."""
    n_pairs = len(pi)
    w = np.empty(n_pairs, dtype=np.float64)
    per = np.empty((n_pairs, 3), dtype=np.float64)
    for p in range(n_pairs):
        a = pooled[pi[p]]
        b = pooled[pj[p]]
        wf = [wasserstein_distance(a[:, f], b[:, f]) for f in range(3)]
        per[p] = wf
        w[p] = (wf[0] + wf[1] + wf[2]) / 3.0
        if progress_every and (p + 1) % progress_every == 0:
            print("    pairs %d/%d" % (p + 1, n_pairs), flush=True)
    if log is not None:
        log["n_candidate_pairs"] = int(n_pairs)
        log["w_median"] = float(np.median(w)) if n_pairs else None
        log["w_mean"] = float(np.mean(w)) if n_pairs else None
        log["w_p01"] = float(np.percentile(w, 1)) if n_pairs else None
        log["w_p99"] = float(np.percentile(w, 99)) if n_pairs else None
        log["feature_mean_share"] = (
            {f: float(per[:, fi].mean() / per.mean()) for fi, f in enumerate(FEATURES)}
            if n_pairs and per.mean() > 0 else {f: None for f in FEATURES})
        log["feature_w_median"] = (
            {f: float(np.median(per[:, fi])) for fi, f in enumerate(FEATURES)} if n_pairs else {})
    return w, per


def candidate_weight_matrix(n, cand_idx, pi, pj, w):
    """Dense (n, k) matrix of W aligned with cand_idx (self = 0)."""
    n = int(n)
    pair_w = {}
    for i, j, d in zip(pi, pj, w):
        pair_w[int(i) * n + int(j)] = float(d)
    k = cand_idx.shape[1]
    cw = np.empty((n, k), dtype=np.float64)
    for i in range(n):
        row = cand_idx[i]
        lo = np.minimum(i, row)
        hi = np.maximum(i, row)
        keys = lo * n + hi
        cw[i] = [pair_w.get(int(key), 0.0) for key in keys]
    return cw


def select_w_neighbours(cand_idx, cand_dist, cand_w, k=SEL_K):
    """Select k neighbours per spot by (W, Euclidean) ascending, self included.

    Returns list of (indices, w_distances), sorted by W.  Rows with fewer than
    k candidates are truncated at k_eff.
    """
    n = cand_idx.shape[0]
    out = []
    for i in range(n):
        order = np.lexsort((cand_dist[i], cand_w[i]))
        sel = order[: min(k, len(order))]
        out.append((cand_idx[i][sel].astype(np.int64), cand_w[i][sel].astype(np.float64)))
    return out


def euclid_knn_from_candidates(cand_idx):
    """Self + 8 Euclidean nearest (i.e. columns 0..8 of the 25-NN list)."""
    return cand_idx[:, : min(SEL_K, cand_idx.shape[1])]


# --------------------------------------------------------------------------
# Acceptance diagnostics
# --------------------------------------------------------------------------
def split_half_noise(pooled, min_cells=MIN_POOL_CELLS, seed=0, n_rep=1):
    """Within-spot split-half W1 (mean of the three features).

    Each spot's pooled cells are split at random into two halves; the W1
    between halves estimates sampling noise at half the pooled sample size.
    Returns dict with per-spot values (median over n_rep splits) and counts.
    Per-feature split-half medians are also returned.
    """
    rng = np.random.default_rng(seed)
    n = len(pooled)
    vals = np.full((n, n_rep), np.nan, dtype=np.float64)
    vals_f = np.full((n, n_rep, 3), np.nan, dtype=np.float64)
    for rep in range(n_rep):
        for i, a in enumerate(pooled):
            m = len(a)
            if m < min_cells:
                continue
            perm = rng.permutation(m)
            h = m // 2
            x = a[perm[:h]]
            y = a[perm[h:2 * h]]
            wf = [wasserstein_distance(x[:, f], y[:, f]) for f in range(3)]
            vals_f[i, rep] = wf
            vals[i, rep] = np.mean(wf)
    med = np.nanmedian(vals, axis=1) if n_rep > 1 else vals[:, 0]
    med_f = np.nanmedian(vals_f, axis=1) if n_rep > 1 else vals_f[:, 0]
    ok = np.isfinite(med)
    out = {
        "n_spots_split": int(ok.sum()),
        "n_spots_skipped": int((~ok).sum()),
        "within_split_median": float(np.median(med[ok])) if ok.any() else None,
        "within_split_mean": float(np.mean(med[ok])) if ok.any() else None,
        "within_split_p90": float(np.percentile(med[ok], 90)) if ok.any() else None,
        "within_split_median_by_feature": {
            f: (float(np.nanmedian(med_f[ok, fi])) if ok.any() else None)
            for fi, f in enumerate(FEATURES)},
    }
    return out, med


def global_pair_w(pooled, n, m=20000, seed=1, coords=None, far_threshold=None):
    """Between-spot W1 over a random sample of distinct spot pairs (global variation).

    If coords and far_threshold are given, also reports the median W for pairs
    whose Euclidean distance is >= far_threshold (distant spots whose pooling
    windows overlap little or not at all).
    """
    rng = np.random.default_rng(seed)
    ii = rng.integers(0, n, size=m)
    jj = rng.integers(0, n, size=m)
    ok = ii != jj
    ii, jj = ii[ok], jj[ok]
    keys = np.unique(np.minimum(ii, jj).astype(np.int64) * n + np.maximum(ii, jj))
    ii = (keys // n).astype(np.int64)
    jj = (keys % n).astype(np.int64)
    w = np.empty(len(ii), dtype=np.float64)
    per = np.empty((len(ii), 3), dtype=np.float64)
    for p in range(len(ii)):
        a, b = pooled[ii[p]], pooled[jj[p]]
        wf = [wasserstein_distance(a[:, f], b[:, f]) for f in range(3)]
        per[p] = wf
        w[p] = np.mean(wf)
    out = {
        "n_pairs_sampled": int(len(w)),
        "global_w_median": float(np.median(w)) if len(w) else None,
        "global_w_p25": float(np.percentile(w, 25)) if len(w) else None,
        "global_w_p75": float(np.percentile(w, 75)) if len(w) else None,
        "global_w_mean": float(np.mean(w)) if len(w) else None,
        "global_feature_w_median": {
            f: float(np.median(per[:, fi])) for fi, f in enumerate(FEATURES)} if len(w) else {},
    }
    if coords is not None and far_threshold is not None and len(w):
        ed = np.linalg.norm(np.asarray(coords)[ii] - np.asarray(coords)[jj], axis=1)
        far = ed >= far_threshold
        out.update({
            "far_threshold": float(far_threshold),
            "n_far_pairs": int(far.sum()),
            "far_w_median": float(np.median(w[far])) if far.any() else None,
            "far_w_p25": float(np.percentile(w[far], 25)) if far.any() else None,
            "far_w_p75": float(np.percentile(w[far], 75)) if far.any() else None,
            "global_euclid_median": float(np.median(ed)),
        })
    return out


def bootstrap_pair_noise(spot_cells, pool_idx, pi, pj, n_pairs=2000, n_boot=20, seed=0):
    """Paired bootstrap noise of W_ij that preserves window overlap.

    For each sampled candidate pair (i,j), cells are resampled with replacement
    *within each spot* (so the shared-spot cells are the same draw in both
    windows), the two pooled distributions are rebuilt, and W is recomputed.
    The SD across replicates measures the sampling noise of the pair distance
    without the conservative bias of the unpaired split-half test.
    """
    rng = np.random.default_rng(seed)
    n = len(spot_cells)
    if len(pi) > n_pairs:
        sel = rng.choice(len(pi), size=n_pairs, replace=False)
        pi, pj = pi[sel], pj[sel]
    vals = np.empty((len(pi), n_boot), dtype=np.float64)
    obs = np.empty(len(pi), dtype=np.float64)
    for p in range(len(pi)):
        i, j = int(pi[p]), int(pj[p])
        wi = np.asarray(pool_idx[i], dtype=np.int64)
        wj = np.asarray(pool_idx[j], dtype=np.int64)
        union = np.union1d(wi, wj)
        # observed distance (same window definitions)
        di = np.concatenate([spot_cells[s] for s in wi if len(spot_cells[s])])
        dj = np.concatenate([spot_cells[s] for s in wj if len(spot_cells[s])])
        obs[p] = np.mean([wasserstein_distance(di[:, f], dj[:, f]) for f in range(3)])
        for b in range(n_boot):
            res = {}
            for s in union:
                a = spot_cells[int(s)]
                if len(a):
                    res[int(s)] = a[rng.integers(0, len(a), size=len(a))]
                else:
                    res[int(s)] = a
            bi = np.concatenate([res[s] for s in wi if len(res[s])])
            bj = np.concatenate([res[s] for s in wj if len(res[s])])
            vals[p, b] = np.mean([wasserstein_distance(bi[:, f], bj[:, f]) for f in range(3)])
    sd = vals.std(axis=1, ddof=1)
    mean = vals.mean(axis=1)
    ok = obs > 0
    return {
        "n_pairs": int(len(pi)), "n_boot": int(n_boot),
        "obs_w_median": float(np.median(obs)) if ok.any() else None,
        "boot_mean_w_median": float(np.median(mean)) if ok.any() else None,
        "boot_sd_median": float(np.median(sd)) if ok.any() else None,
        "boot_sd_p90": float(np.percentile(sd, 90)) if ok.any() else None,
        "ratio_sd_to_obs_median": float(np.median(sd[ok] / obs[ok])) if ok.any() else None,
        "ratio_sd_to_obs_p90": float(np.percentile(sd[ok] / obs[ok], 90)) if ok.any() else None,
    }


def neighbour_diagnostics(cand_idx, cand_dist, neighbours, coords, sel_k=SEL_K, euclid_idx=None):
    """Overlap with Euclidean 8 nearest and Euclidean-distance profile of selected neighbours.

    euclid_idx, when given, is a separately queried Euclidean k=9 array (the
    production/pilot call); otherwise the first k columns of cand_idx are used.
    """
    n = len(neighbours)
    kk = cand_idx.shape[1]
    overlaps = np.zeros(n, dtype=np.float64)
    sel_d = []
    ranks = []
    at_boundary = 0
    n_sel_slots = 0
    zero_overlap = 0
    for i in range(n):
        if euclid_idx is not None:
            euc8 = set(np.atleast_1d(euclid_idx[i])[1:sel_k].tolist())
        else:
            euc8 = set(cand_idx[i, 1: min(sel_k, kk)].tolist())
        idx = neighbours[i][0]
        sel = set(int(j) for j in idx if int(j) != i)
        inter = len(euc8 & sel)
        overlaps[i] = inter
        if inter == 0:
            zero_overlap += 1
        for j in idx:
            j = int(j)
            if j == i:
                continue
            dd = float(np.linalg.norm(coords[i] - coords[j]))
            sel_d.append(dd)
            # rank by Euclidean distance among the candidate list (1 = nearest other)
            ranks.append(int(np.where(cand_idx[i, 1:] == j)[0][0]) + 1)
            n_sel_slots += 1
            if kk >= 2 and dd >= cand_dist[i, -1] - 1e-12:
                at_boundary += 1
    sel_d = np.asarray(sel_d, dtype=np.float64)
    ranks = np.asarray(ranks, dtype=np.float64)
    return {
        "overlap_with_euclid8_mean": float(overlaps.mean()) if n else None,
        "overlap_with_euclid8_median": float(np.median(overlaps)) if n else None,
        "overlap_with_euclid8_p10": float(np.percentile(overlaps, 10)) if n else None,
        "overlap_with_euclid8_p90": float(np.percentile(overlaps, 90)) if n else None,
        "frac_zero_overlap": float(zero_overlap / n) if n else None,
        "selected_euclid_dist_mean": float(sel_d.mean()) if len(sel_d) else None,
        "selected_euclid_dist_median": float(np.median(sel_d)) if len(sel_d) else None,
        "selected_euclid_dist_p90": float(np.percentile(sel_d, 90)) if len(sel_d) else None,
        "selected_euclid_dist_max": float(sel_d.max()) if len(sel_d) else None,
        "selected_frac_gt_224": float((sel_d > 224).mean()) if len(sel_d) else None,
        "selected_euclid_rank_mean": float(ranks.mean()) if len(ranks) else None,
        "selected_euclid_rank_median": float(np.median(ranks)) if len(ranks) else None,
        "selected_at_candidate_boundary_frac": float(at_boundary / n_sel_slots) if n_sel_slots else None,
    }
