#!/usr/bin/env python
"""Build and cache the v2 spatial-W candidate graph for one sample.

Cache contents (npz):
  names_all, valid, names_valid, coords_valid, counts,
  cand_idx, cand_euc, pair_i, pair_j, pair_of, d_w1, d_bures.

Candidate set: 25 nearest Euclidean cell-bearing spots.  Distances: exact 2-D
W1 (scipy.stats.wasserstein_distance_nd) and closed-form Gaussian/Bures W2.
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v2_common as vc
from diagnose_spatial import load_sample_clouds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sample")
    ap.add_argument("out_npz")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--standardize", action="store_true")
    ap.add_argument("--max-pairs", type=int, default=None)
    args = ap.parse_args()

    t0 = time.perf_counter()
    data = load_sample_clouds(args.sample, standardize=args.standardize)
    valid = data["valid"]
    names = data["names"]
    clouds = data["clouds"]
    counts = data["counts"]
    coords_v = data["coords"][valid]
    names_v = [n for n, ok in zip(names, valid) if ok]

    cand_idx, cand_euc, pair_i, pair_j, pair_of = vc.candidate_graph(coords_v, vc.CAND)
    if args.max_pairs is not None and len(pair_i) > args.max_pairs:
        rng = np.random.default_rng(0)
        sel = np.sort(rng.choice(len(pair_i), args.max_pairs, replace=False))
        pair_i, pair_j = pair_i[sel], pair_j[sel]
        pair_of = np.full_like(pair_of, -1)
        lut = {(int(a), int(b)): t for t, (a, b) in enumerate(zip(pair_i, pair_j))}
        for i in range(len(cand_idx)):
            for r, j in enumerate(cand_idx[i]):
                j = int(j)
                pair_of[i, r] = lut.get((i, j) if i < j else (j, i), -1)

    t = time.perf_counter()
    d_w1 = vc.exact_w1_pair_distances(clouds, pair_i, pair_j, jobs=args.jobs)
    t_w1 = time.perf_counter() - t
    mu, cov = vc.gaussian_stats(clouds)
    d_bures = vc.bures_from_stats(mu, cov, pair_i, pair_j)

    np.savez_compressed(
        args.out_npz,
        names_all=np.array(names, dtype=object),
        valid=valid,
        names_valid=np.array(names_v, dtype=object),
        coords_valid=coords_v.astype(np.float64),
        counts=counts.astype(np.int64),
        cand_idx=cand_idx,
        cand_euc=cand_euc,
        pair_i=pair_i, pair_j=pair_j, pair_of=pair_of,
        d_w1=d_w1.astype(np.float64),
        d_bures=d_bures.astype(np.float64),
        scale=np.array(data["scale"] if data["scale"] is not None else [1.0, 1.0]),
    )
    print(f"{args.sample}: n_valid={len(clouds)} pairs={len(pair_i)} "
          f"w1={t_w1:.1f}s ({1e3*t_w1/max(len(pair_i),1):.2f} ms/pair) "
          f"total={time.perf_counter()-t0:.1f}s -> {args.out_npz}")


if __name__ == "__main__":
    main()
