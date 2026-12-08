#!/usr/bin/env python
"""Supplementary paired-bootstrap noise for W_ij, preserving window overlap.

The pre-registered split-half test splits a pooled window into disjoint halves,
which overstates the noise of W between two overlapping windows.  This script
resamples cells within spots (shared spots use the same draw in both windows)
and reports the coefficient of variation of W_ij.  It does not replace the
pre-registered gate; it explains it.

Usage:
  run_bootstrap_noise.py SAMPLE --pool-k 9 --scaler robust [--n-pairs 2000] [--n-boot 20]
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import morph_v2_common as mc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sample")
    ap.add_argument("--pool-k", type=int, default=9)
    ap.add_argument("--scaler", choices=["robust", "zscore"], default="robust")
    ap.add_argument("--n-pairs", type=int, default=2000)
    ap.add_argument("--n-boot", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    data = mc.load_sample(args.sample, scaler_mode=args.scaler)
    coords = data["coords"]
    pooled, pool_info, pool_idx = mc.build_pooled_windows(
        data["spot_cells_std"], coords, pool_k=args.pool_k,
        min_cells=mc.MIN_POOL_CELLS, return_indices=True)
    cand_idx, cand_dist, _ = mc.euclidean_candidates(coords, k=mc.CAND_K)
    pi, pj = mc.unique_candidate_pairs(cand_idx)
    out = mc.bootstrap_pair_noise(data["spot_cells_std"], pool_idx, pi, pj,
                                  n_pairs=args.n_pairs, n_boot=args.n_boot,
                                  seed=args.seed)
    out.update({
        "sample": args.sample, "pool_k": args.pool_k,
        "window": "3x3" if args.pool_k == 9 else ("5x5" if args.pool_k == 25 else "k%d" % args.pool_k),
        "scaler": args.scaler, "pool": pool_info,
        "note": ("paired bootstrap: cells resampled within spots; shared spots use the "
                 "same draw in both windows; SD is the sampling noise of W_ij"),
    })
    tag = args.sample[:8] if args.sample != "TENX174" else "TENX174"
    path = os.path.join(ROOT, "work", "bootstrap_noise_%s_k%d_%s.json" %
                        (tag, args.pool_k, args.scaler))
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))
    print("WROTE", path)


if __name__ == "__main__":
    main()
