#!/usr/bin/env python
"""Acceptance diagnostics for the spatial point-cloud Wasserstein neighbourhood.

Tests, mirroring the morphology-W pilot:
  1. split-half noise floor vs between-spot W;
  2. Wasserstein-vs-Euclidean correlation across candidate pairs;
  3. overlap of the selected k=9 with the Euclidean k=9 neighbourhood;
  4. random-neighbour baseline (metric level);
  5. runtime and cell-count confound checks.

Usage:
  diagnose_spatial.py SAMPLE OUT_JSON [--jobs N] [--standardize]
                     [--max-split N] [--max-pairs N]
"""
import argparse
import glob
import json
import os
import sys
import time

import anndata as ad
import numpy as np
import pandas as pd
from scipy.spatial import KDTree
from scipy.stats import rankdata, spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v2_common as vc
import wa_common as wc

SLICES = "/path/to/histoviriomics/slices"


def load_sample_clouds(sample, standardize=False):
    p = os.path.join(SLICES, sample)
    gene = ad.read_zarr(os.path.join(p, "gene_daixiepathway", "output_adata.zarr"))
    names = gene.obs_names.tolist()
    coords_all = np.asarray(gene.obsm["spatial"], dtype=np.float64)
    mif = pd.read_csv(os.path.join(p, "MIF", "MIF_expression_dynamic_radius.csv"), index_col=0)
    common = gene.obs_names.intersection(mif.columns)
    pos = {n: i for i, n in enumerate(names)}
    idx = np.array([pos[str(s)] for s in common], dtype=np.int64)
    coords = coords_all[idx]
    df_cell = wc.read_cell_measures(glob.glob(os.path.join(p, "cell", "*_measurements.txt"))[0])
    df_cell = wc.assign_cells_to_spots(df_cell, gene.obsm["spatial"], names)
    clouds_all = vc.build_clouds(df_cell, names, coords_all)
    names_common = [str(s) for s in common]
    valid = np.array([n in clouds_all for n in names_common], dtype=bool)
    clouds = [clouds_all[n] for n in names_common if n in clouds_all]
    scale = None
    if standardize:
        scale = vc.global_axis_scale(clouds_all)
        clouds = [c / scale for c in clouds]
    counts = np.array([len(c) for c in clouds], dtype=np.int64)
    return {"sample": sample, "names": names_common, "coords": coords,
            "valid": valid, "clouds": clouds, "counts": counts,
            "n_all": len(names_common), "scale": None if scale is None else scale.tolist()}


def quantiles(x):
    x = np.asarray(x, dtype=np.float64)
    return {
        "n": int(len(x)),
        "mean": float(x.mean()),
        "median": float(np.median(x)),
        "p10": float(np.percentile(x, 10)),
        "p90": float(np.percentile(x, 90)),
        "p99": float(np.percentile(x, 99)),
        "min": float(x.min()),
        "max": float(x.max()),
    }


def split_half_noise(clouds, counts, rng, max_split=None, min_cells=10):
    """W1 and Bures between two random halves of the same spot's cloud."""
    order = np.argsort(-counts, kind="stable")
    if max_split is not None:
        order = order[:max_split]
    w1, bur = [], []
    for i in order:
        c = clouds[i]
        n = len(c)
        if n < min_cells:
            continue
        perm = rng.permutation(n)
        a = c[perm[: n // 2]]
        b = c[perm[n // 2: 2 * (n // 2)]]
        w1.append(vc.single_w1(a, b))
        mu, cov = vc.gaussian_stats([a, b])
        bur.append(float(vc.bures_from_stats(mu, cov, [0], [1])[0]))
    return np.array(w1), np.array(bur)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sample")
    ap.add_argument("out_json")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--standardize", action="store_true")
    ap.add_argument("--max-split", type=int, default=None)
    ap.add_argument("--max-pairs", type=int, default=None)
    ap.add_argument("--graph-cache", default=None,
                    help="optional graph_*.npz from build_graph_cache.py")
    args = ap.parse_args()

    t_all = time.perf_counter()
    data = load_sample_clouds(args.sample, standardize=args.standardize)
    coords_v = data["coords"][data["valid"]]
    clouds = data["clouds"]
    counts = data["counts"]
    nv = len(clouds)
    rng = np.random.default_rng(0)
    out = {"sample": args.sample, "standardize": bool(args.standardize),
           "n_common_spots": data["n_all"], "n_valid": nv,
           "n_zero_cell": int((~data["valid"]).sum()),
           "cells_total": int(counts.sum()),
           "cells_per_spot": quantiles(counts)}

    # ---- candidate graph (25 nearest Euclidean valid spots) ----
    use_cache = args.graph_cache is not None and os.path.exists(args.graph_cache)
    if use_cache:
        z = np.load(args.graph_cache, allow_pickle=True)
        cache_names = [str(x) for x in z["names_valid"]]
        assert cache_names == [n for n, ok in zip(data["names"], data["valid"]) if ok], \
            "graph cache spot order does not match"
        cand_idx, cand_euc = z["cand_idx"], z["cand_euc"]
        pair_i, pair_j, pair_of = z["pair_i"], z["pair_j"], z["pair_of"]
        d_w1 = z["d_w1"]
        out["candidate_graph"] = {
            "m": int(cand_idx.shape[1]), "n_pairs": int(len(pair_i)),
            "euclid_dist": quantiles(cand_euc.ravel()), "from_cache": True,
        }
        out["exact_w1"] = {
            "n_pairs": int(len(d_w1)), "total_seconds": 0.0, "ms_per_pair": None,
            "distance": quantiles(d_w1), "from_cache": True,
        }
        t_graph = 0.0
        t_w1 = 0.0
    else:
        t = time.perf_counter()
        cand_idx, cand_euc, pair_i, pair_j, pair_of = vc.candidate_graph(coords_v, vc.CAND)
        t_graph = time.perf_counter() - t
        out["candidate_graph"] = {
            "m": int(cand_idx.shape[1]), "n_pairs": int(len(pair_i)),
            "euclid_dist": quantiles(cand_euc.ravel()),
            "build_seconds": t_graph,
        }
        if args.max_pairs is not None and len(pair_i) > args.max_pairs:
            sel = np.sort(rng.choice(len(pair_i), args.max_pairs, replace=False))
            pair_i, pair_j = pair_i[sel], pair_j[sel]
            out["candidate_graph"]["subsampled_pairs"] = int(args.max_pairs)
        # ---- exact W1 ----
        t = time.perf_counter()
        d_w1 = vc.exact_w1_pair_distances(clouds, pair_i, pair_j, jobs=args.jobs)
        t_w1 = time.perf_counter() - t
        out["exact_w1"] = {
            "n_pairs": int(len(d_w1)), "total_seconds": t_w1,
            "ms_per_pair": 1e3 * t_w1 / max(len(d_w1), 1),
            "distance": quantiles(d_w1),
        }

    # ---- Bures approximation ----
    t = time.perf_counter()
    mu, cov = vc.gaussian_stats(clouds)
    d_bur = vc.bures_from_stats(mu, cov, pair_i, pair_j)
    t_bur = time.perf_counter() - t
    out["bures"] = {
        "n_pairs": int(len(d_bur)), "total_seconds": t_bur,
        "us_per_pair": 1e6 * t_bur / max(len(d_bur), 1),
        "distance": quantiles(d_bur),
        "pearson_with_w1": float(np.corrcoef(d_w1, d_bur)[0, 1]),
        "spearman_with_w1": float(spearmanr(d_w1, d_bur).statistic),
    }
    out["cloud_centroid_offset"] = quantiles(np.linalg.norm(mu, axis=1))

    # ---- W vs Euclidean correlation ----
    euc = np.linalg.norm(coords_v[pair_i] - coords_v[pair_j], axis=1)
    dn = np.abs(counts[pair_i] - counts[pair_j])
    mn = np.minimum(counts[pair_i], counts[pair_j])
    out["w_vs_euclid"] = {
        "pearson_w1": float(np.corrcoef(d_w1, euc)[0, 1]),
        "spearman_w1": float(spearmanr(d_w1, euc).statistic),
        "pearson_bures": float(np.corrcoef(d_bur, euc)[0, 1]),
        "spearman_bures": float(spearmanr(d_bur, euc).statistic),
        "pearson_w1_vs_abs_cellcount_diff": float(np.corrcoef(d_w1, dn)[0, 1]),
        "spearman_w1_vs_abs_cellcount_diff": float(spearmanr(d_w1, dn).statistic),
        "pearson_w1_vs_min_cellcount": float(np.corrcoef(d_w1, mn)[0, 1]),
        "spearman_w1_vs_min_cellcount": float(spearmanr(d_w1, mn).statistic),
        "euclid_range": [float(euc.min()), float(euc.max())],
    }
    # partial: W1 vs Euclid controlling for |delta n| via residual regression
    A = np.column_stack([np.ones(len(dn)), dn.astype(np.float64)])
    rw = d_w1 - A @ np.linalg.lstsq(A, d_w1, rcond=None)[0]
    re = euc - A @ np.linalg.lstsq(A, euc, rcond=None)[0]
    out["w_vs_euclid"]["partial_pearson_controlling_abs_cellcount_diff"] = float(
        np.corrcoef(rw, re)[0, 1])
    # restricted to pairs with matched cell counts
    matched = np.abs(counts[pair_i] - counts[pair_j]) <= 5
    if matched.sum() > 100:
        out["w_vs_euclid"]["matched_counts_pearson_w1"] = float(
            np.corrcoef(d_w1[matched], euc[matched])[0, 1])
        out["w_vs_euclid"]["matched_counts_spearman_w1"] = float(
            spearmanr(d_w1[matched], euc[matched]).statistic)
        out["w_vs_euclid"]["n_matched_pairs"] = int(matched.sum())

    # ---- split-half noise ----
    t = time.perf_counter()
    split_w1, split_bur = split_half_noise(clouds, counts, rng, args.max_split)
    t_split = time.perf_counter() - t
    med_between_w1 = float(np.median(d_w1))
    med_between_bur = float(np.median(d_bur))
    out["split_half"] = {
        "seconds": t_split,
        "n_spots_used": int(len(split_w1)),
        "w1": quantiles(split_w1),
        "bures": quantiles(split_bur),
        "between_median_w1": med_between_w1,
        "between_median_bures": med_between_bur,
        "ratio_raw_w1": float(np.median(split_w1) / med_between_w1),
        "ratio_sqrt2_corrected_w1": float(np.median(split_w1) / np.sqrt(2) / med_between_w1),
        "ratio_raw_bures": float(np.median(split_bur) / med_between_bur),
        "ratio_sqrt2_corrected_bures": float(np.median(split_bur) / np.sqrt(2) / med_between_bur),
    }

    # ---- neighbour selection ----
    nbr_w1 = vc.select_neighbours(cand_idx, d_w1[pair_of], k=vc.K)
    nbr_bur = vc.select_neighbours(cand_idx, d_bur[pair_of], k=vc.K)
    nbr_euc = wc.euclid_knn(coords_v, k=vc.K)
    nbr_rand = vc.random_neighbours(cand_idx, k=vc.K, seed=0)
    ov_e = vc.neighbour_overlap(nbr_w1, nbr_euc)
    ov_b = vc.neighbour_overlap(nbr_bur, nbr_euc)
    ov_wb = vc.neighbour_overlap(nbr_w1, nbr_bur)
    ov_r = vc.neighbour_overlap(nbr_rand, nbr_euc)
    sel_d = vc.selected_euclid_stats(nbr_w1, coords_v)
    sel_d_e = vc.selected_euclid_stats(nbr_euc, coords_v)
    k_eff = np.array([len(n[0]) for n in nbr_w1])
    # metric-level random control: mean W inside the selected set
    global _PAIR_LOOKUP, _PAIR_D
    _PAIR_LOOKUP = {(int(a), int(b)): t for t, (a, b) in enumerate(zip(pair_i, pair_j))}
    _PAIR_D = d_w1

    def _pair_w(a, b):
        if a == b:
            return 0.0
        key = (int(min(a, b)), int(max(a, b)))
        t = _PAIR_LOOKUP.get(key)
        return float(_PAIR_D[t]) if t is not None else np.nan

    def mean_internal_w_fast(neigh):
        vals = []
        for (idx, _) in neigh:
            ii = [int(a) for a in idx]
            if len(ii) < 2:
                continue
            w = [_pair_w(ii[a], ii[b]) for a in range(len(ii)) for b in range(a + 1, len(ii))]
            w = [x for x in w if np.isfinite(x)]
            if w:
                vals.append(np.mean(w))
        return np.asarray(vals)

    mw_w1 = mean_internal_w_fast(nbr_w1)
    mw_e = mean_internal_w_fast(nbr_euc)
    mw_r = mean_internal_w_fast(nbr_rand)
    out["neighbourhood"] = {
        "k": vc.K,
        "k_eff_lt_k": int((k_eff < vc.K).sum()),
        "k_eff_min": int(k_eff.min()),
        "k_eff_median": float(np.median(k_eff)),
        "overlap_with_euclid8_mean_w1": float(ov_e.mean()),
        "overlap_with_euclid8_median_w1": float(np.median(ov_e)),
        "overlap_with_euclid8_mean_bures": float(ov_b.mean()),
        "overlap_w1_vs_bures_mean": float(ov_wb.mean()),
        "overlap_random_with_euclid8_mean": float(ov_r.mean()),
        "random_expected_overlap": float((vc.K - 1) * (vc.K - 1) / cand_idx.shape[1]),
        "n_zero_overlap_w1": int((ov_e == 0).sum()),
        "selected_euclid_dist": quantiles(sel_d),
        "euclid8_dist": quantiles(sel_d_e),
        "selected_frac_within_160": float((sel_d <= 160).mean()),
        "selected_frac_over_220": float((sel_d > 220).mean()),
        "mean_internal_w1_selected": float(np.nanmean(mw_w1)),
        "mean_internal_w1_euclid8": float(np.nanmean(mw_e)),
        "mean_internal_w1_random8": float(np.nanmean(mw_r)),
        "internal_w1_ratio_selected_vs_random": float(np.nanmean(mw_w1) / np.nanmean(mw_r)),
        "internal_w1_ratio_euclid_vs_random": float(np.nanmean(mw_e) / np.nanmean(mw_r)),
    }

    out["runtime"] = {"total_seconds": time.perf_counter() - t_all,
                      "exact_w1_seconds": t_w1,
                      "candidate_graph_seconds": t_graph}
    print(json.dumps(out, indent=1))
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
