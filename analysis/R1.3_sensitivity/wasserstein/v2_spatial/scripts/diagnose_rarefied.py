#!/usr/bin/env python
"""Count-matched diagnostic: does the spatial-W failure survive equal cell counts?

For every spot with >= C cells, draw a fixed-size C-cell subsample and compute
the same 2-D W1 acceptance tests on the resulting equal-size clouds.  This
removes the W ~ (1/sqrt(n_i) + 1/sqrt(n_j)) sampling-count bias: all pairs then
have exactly the same number of points.

The split-half noise here draws two disjoint C-cell subsets from the full cloud
and compares W(C,C) with the between-spot median W(C,C); no sqrt(2) correction
is needed.

Usage:
  diagnose_rarefied.py SAMPLE OUT_JSON [--cells 10] [--jobs 8] [--max-pairs N]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v2_common as vc
import wa_common as wc
from diagnose_spatial import load_sample_clouds, quantiles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sample")
    ap.add_argument("out_json")
    ap.add_argument("--cells", type=int, default=10)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--max-pairs", type=int, default=None)
    args = ap.parse_args()
    C = args.cells

    t0 = time.perf_counter()
    data = load_sample_clouds(args.sample)
    coords = data["coords"][data["valid"]]
    clouds = data["clouds"]
    counts = data["counts"]

    keep = np.where(counts >= C)[0]
    coords_k = coords[keep]
    clouds_full = [clouds[i] for i in keep]
    rng = np.random.default_rng(0)
    clouds_k = []
    for c in clouds_full:
        sel = rng.choice(len(c), C, replace=False)
        clouds_k.append(np.ascontiguousarray(c[np.sort(sel)]))

    out = {"sample": args.sample, "cells_per_cloud": C,
           "n_spots_total": int(len(clouds)), "n_spots_kept": int(len(keep)),
           "n_spots_dropped_low_count": int(len(clouds) - len(keep)),
           "kept_count_range": [C, int(counts[keep].max())]}

    cand_idx, cand_euc, pair_i, pair_j, pair_of = vc.candidate_graph(coords_k, vc.CAND)
    if args.max_pairs is not None and len(pair_i) > args.max_pairs:
        sel = np.sort(rng.choice(len(pair_i), args.max_pairs, replace=False))
        pair_i, pair_j = pair_i[sel], pair_j[sel]
        pair_of = np.full_like(pair_of, -1)
        lut = {(int(a), int(b)): t for t, (a, b) in enumerate(zip(pair_i, pair_j))}
        for i in range(len(cand_idx)):
            for r, j in enumerate(cand_idx[i]):
                j = int(j)
                pair_of[i, r] = lut.get((i, j) if i < j else (j, i), -1)

    t = time.perf_counter()
    d_w1 = vc.exact_w1_pair_distances(clouds_k, pair_i, pair_j, jobs=args.jobs)
    t_w1 = time.perf_counter() - t
    euc = np.linalg.norm(coords_k[pair_i] - coords_k[pair_j], axis=1)
    mu, cov = vc.gaussian_stats(clouds_k)
    d_bur = vc.bures_from_stats(mu, cov, pair_i, pair_j)

    # split-half at matched size C vs C (requires >= 2C cells, disjoint subsets)
    split_w1, split_bur = [], []
    for pos, i in enumerate(keep):
        c = clouds[i]
        if len(c) < 2 * C:
            continue
        perm = rng.permutation(len(c))
        a = c[perm[:C]]
        b = c[perm[C:2 * C]]
        split_w1.append(vc.single_w1(a, b))
        mmu, mcov = vc.gaussian_stats([a, b])
        split_bur.append(float(vc.bures_from_stats(mmu, mcov, [0], [1])[0]))
    split_w1 = np.array(split_w1)
    split_bur = np.array(split_bur)
    med_between_w1 = float(np.median(d_w1))
    med_between_bur = float(np.median(d_bur))

    nbr_w1 = vc.select_neighbours(cand_idx, d_w1[pair_of], k=vc.K)
    nbr_bur = vc.select_neighbours(cand_idx, d_bur[pair_of], k=vc.K)
    nbr_euc = wc.euclid_knn(coords_k, k=vc.K)
    ov = vc.neighbour_overlap(nbr_w1, nbr_euc)
    ovb = vc.neighbour_overlap(nbr_bur, nbr_euc)

    out.update({
        "n_pairs": int(len(d_w1)),
        "candidate_euclid_dist": quantiles(cand_euc.ravel()),
        "w1_distance": quantiles(d_w1),
        "bures_distance": quantiles(d_bur),
        "w_vs_euclid": {
            "pearson_w1": float(np.corrcoef(d_w1, euc)[0, 1]),
            "spearman_w1": float(spearmanr(d_w1, euc).statistic),
            "pearson_bures": float(np.corrcoef(d_bur, euc)[0, 1]),
            "spearman_bures": float(spearmanr(d_bur, euc).statistic),
        },
        "split_half_matched": {
            "n_spots_used": int(len(split_w1)),
            "w1": quantiles(split_w1),
            "bures": quantiles(split_bur),
            "between_median_w1": med_between_w1,
            "between_median_bures": med_between_bur,
            "ratio_w1": float(np.median(split_w1) / med_between_w1),
            "ratio_bures": float(np.median(split_bur) / med_between_bur),
        },
        "neighbourhood": {
            "overlap_with_euclid8_mean_w1": float(ov.mean()),
            "overlap_with_euclid8_mean_bures": float(ovb.mean()),
            "random_expected_overlap": float((vc.K - 1) ** 2 / cand_idx.shape[1]),
            "k_eff_lt_k": int(sum(1 for n in nbr_w1 if len(n[0]) < vc.K)),
            "selected_frac_within_160": float((vc.selected_euclid_stats(nbr_w1, coords_k) <= 160).mean()),
        },
        "exact_w1_seconds": t_w1,
        "ms_per_pair": 1e3 * t_w1 / max(len(d_w1), 1),
        "total_seconds": time.perf_counter() - t0,
    })
    print(json.dumps(out, indent=1))
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
