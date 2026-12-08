#!/usr/bin/env python
"""Acceptance tests for the corrected morphology-Wasserstein metric (Plan A v2).

For one sample and one or more pooling widths (pool_k=9 -> 3x3 window,
pool_k=25 -> 5x5 window) this computes, with robust (median/IQR) or z-score
standardisation of the three cell features:

  * split-half noise: within-spot W1 between random halves of the pooled cells,
    corrected by 1/sqrt(2) for the half sample size, divided by the median
    between-spot W1 over the candidate pairs (target < 0.2);
  * Spearman and Pearson between W and Euclidean distance over all unique
    candidate pairs (25 nearest Euclidean, self included);
  * overlap of the selected 8 neighbours with the Euclidean 8 nearest;
  * candidate boundary / truncation diagnostics (candidate set has no hard
    radius, so boundary means <25 Euclidean spots or a 25th-NN distance far
    above the sample median; truncation means <9 W candidates);
  * feature-contribution shares (should be ~1/3 each after standardisation);
  * stage runtimes.

Usage:
  run_acceptance.py SAMPLE [--pool-k 9,25] [--scaler robust|zscore]
                   [--out work/acceptance_<sample>_<scaler>_k<pool>.json]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import morph_v2_common as mc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_one(sample, pool_k, scaler, seed=0, n_rep=3):
    t_all = time.perf_counter()
    t = time.perf_counter()
    data = mc.load_sample(sample, scaler_mode=scaler)
    t_load = time.perf_counter() - t
    coords = data["coords"]
    n = len(coords)
    counts = data["counts"]
    print("[%s k=%d] n_spots=%d cells=%d zero_cell_spots=%d" %
          (sample, pool_k, n, int(counts.sum()), int((counts == 0).sum())), flush=True)

    t = time.perf_counter()
    pooled, pool_info = mc.build_pooled_windows(data["spot_cells_std"], coords,
                                                pool_k=pool_k, min_cells=mc.MIN_POOL_CELLS)
    t_pool = time.perf_counter() - t

    t = time.perf_counter()
    cand_idx, cand_dist, cand_kk = mc.euclidean_candidates(coords, k=mc.CAND_K)
    pi, pj = mc.unique_candidate_pairs(cand_idx)
    # Euclidean k=9 queried separately (production/pilot call; tie order can
    # differ from slicing a k=25 result).
    from scipy.spatial import KDTree
    k9 = min(mc.SEL_K, n)
    d9, i9 = KDTree(coords).query(coords, k=k9)
    i9 = np.atleast_2d(i9)
    if i9.shape[0] != n:
        i9 = i9.reshape(n, -1)
    t_pairs = time.perf_counter() - t

    t = time.perf_counter()
    wlog = {}
    w, per = mc.wasserstein_pair_features(pooled, pi, pj, log=wlog)
    t_w = time.perf_counter() - t

    t = time.perf_counter()
    cand_w = mc.candidate_weight_matrix(n, cand_idx, pi, pj, w)
    neighbours = mc.select_w_neighbours(cand_idx, cand_dist, cand_w, k=mc.SEL_K)
    t_select = time.perf_counter() - t

    t = time.perf_counter()
    noise, noise_per_spot = mc.split_half_noise(pooled, min_cells=mc.MIN_POOL_CELLS,
                                                seed=seed, n_rep=n_rep)
    t_noise = time.perf_counter() - t

    t = time.perf_counter()
    far_threshold = 2.0 * float(np.median(cand_dist[:, -1]))
    global_w = mc.global_pair_w(pooled, n, m=20000, seed=seed + 101,
                                coords=coords, far_threshold=far_threshold)
    t_global = time.perf_counter() - t

    t = time.perf_counter()
    diag = mc.neighbour_diagnostics(cand_idx, cand_dist, neighbours, coords,
                                    sel_k=mc.SEL_K, euclid_idx=i9)
    t_diag = time.perf_counter() - t

    # candidate boundary and truncation
    kk = cand_idx.shape[1]
    k_eff = np.array([len(nb[0]) for nb in neighbours], dtype=np.int64)
    d25 = cand_dist[:, -1] if kk >= 2 else np.zeros(n)
    boundary_lt25 = n if kk < mc.CAND_K else 0
    sparse_cut = 2.0 * np.median(d25)
    cand_stats = {
        "candidate_k": int(kk),
        "boundary_spots_lt25": boundary_lt25,
        "boundary_frac_lt25": float(boundary_lt25 / n),
        "d25_median": float(np.median(d25)),
        "d25_p90": float(np.percentile(d25, 90)),
        "d25_max": float(np.max(d25)),
        "frac_d25_gt_224": float((d25 > 224).mean()),
        "frac_d25_gt_2x_median": float((d25 > sparse_cut).mean()),
        "truncation_spots_k_lt_9": int((k_eff < mc.SEL_K).sum()),
        "truncation_frac_k_lt_9": float((k_eff < mc.SEL_K).mean()),
        "k_eff_min": int(k_eff.min()),
        "k_eff_median": float(np.median(k_eff)),
    }

    # W vs Euclidean over candidate pairs (Euclidean distance recomputed for each pair)
    ed = np.linalg.norm(coords[pi] - coords[pj], axis=1)
    sp = spearmanr(w, ed)
    pe = float(np.corrcoef(w, ed)[0, 1])
    w_vs_euc = {
        "spearman_w_vs_euclid": float(sp.statistic),
        "spearman_pvalue": float(sp.pvalue),
        "pearson_w_vs_euclid": pe,
        "euclid_min": float(ed.min()), "euclid_median": float(np.median(ed)),
        "euclid_max": float(ed.max()),
        "w_median": float(np.median(w)), "w_iqr": float(np.percentile(w, 75) - np.percentile(w, 25)),
    }

    # noise ratio (1/sqrt(2) correction: halves have half the pooled cells)
    within = noise["within_split_median"]
    between = wlog.get("w_median")
    gbetween = global_w.get("global_w_median")
    noise_ratio_raw = float(within / between) if within and between else None
    noise_ratio_corrected = float((within / np.sqrt(2.0)) / between) if within and between else None
    noise_ratio_global = float((within / np.sqrt(2.0)) / gbetween) if within and gbetween else None
    far_between = global_w.get("far_w_median")
    noise_ratio_far = float((within / np.sqrt(2.0)) / far_between) if within and far_between else None
    per_feature_noise_ratio = {}
    for f in mc.FEATURES:
        wf = noise["within_split_median_by_feature"].get(f)
        bf = wlog.get("feature_w_median", {}).get(f)
        per_feature_noise_ratio[f] = float((wf / np.sqrt(2.0)) / bf) if wf and bf else None

    out = {
        "sample": sample,
        "pool_k": int(pool_k),
        "window": "3x3" if pool_k == 9 else ("5x5" if pool_k == 25 else "k%d" % pool_k),
        "scaler": scaler,
        "n_spots": int(n),
        "n_cells": int(counts.sum()),
        "n_zero_cell_spots": int((counts == 0).sum()),
        "scaler_center": [float(x) for x in data["center"]],
        "scaler_scale": [float(x) for x in data["scale"]],
        "pool": pool_info,
        "candidates": cand_stats,
        "n_unique_candidate_pairs": int(len(pi)),
        "wasserstein": wlog,
        "global_between": global_w,
        "split_half": noise,
        "noise_ratio_raw": noise_ratio_raw,
        "noise_ratio_corrected": noise_ratio_corrected,
        "noise_ratio_global": noise_ratio_global,
        "noise_ratio_far_pairs": noise_ratio_far,
        "per_feature_noise_ratio": per_feature_noise_ratio,
        "w_vs_euclid": w_vs_euc,
        "neighbour_diagnostics": diag,
        "timings_s": {
            "load": t_load, "pool": t_pool, "candidate_pairs": t_pairs,
            "wasserstein": t_w, "selection": t_select,
            "split_half": t_noise, "global_pairs": t_global, "diagnostics": t_diag,
            "total": time.perf_counter() - t_all,
        },
        "seed": seed,
        "n_split_rep": n_rep,
    }
    print(json.dumps({k: out[k] for k in
                      ["pool_k", "window", "split_half", "noise_ratio_raw", "noise_ratio_corrected",
                       "noise_ratio_global", "noise_ratio_far_pairs", "per_feature_noise_ratio",
                       "w_vs_euclid", "neighbour_diagnostics", "candidates"]}, indent=1), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sample")
    ap.add_argument("--pool-k", default="9,25")
    ap.add_argument("--scaler", choices=["robust", "zscore"], default="robust")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-rep", type=int, default=3)
    args = ap.parse_args()
    pools = [int(x) for x in args.pool_k.split(",")]
    results = [run_one(args.sample, k, args.scaler, seed=args.seed, n_rep=args.n_rep) for k in pools]
    tag = args.sample[:8]
    if args.out is None:
        out_path = os.path.join(ROOT, "work", "acceptance_%s_%s.json" % (tag, args.scaler))
    else:
        out_path = args.out
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=1)
    print("WROTE", out_path)


if __name__ == "__main__":
    main()
