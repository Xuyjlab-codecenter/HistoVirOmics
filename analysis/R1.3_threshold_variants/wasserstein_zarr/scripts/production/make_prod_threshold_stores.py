#!/usr/bin/env python
"""Create the four threshold-specific EXPLORATORY geneXprotein_wa stores.

Production adaptation of ../../scripts/make_threshold_stores.py.  The base
store already has X = v2 morphology-W local r, the t=0.1 labels and downstream
PCA/UMAP/neighbors/clusters.  This script copies the base store four times and
patches only the 53 label columns and majority_class with the README rule:

  r >  t + 1e-6   -> Positive correlation
  r < -t - 1e-6   -> directional subclass from the t=0.1 labels
  otherwise       -> Null correlation

The four stores are written into a temporary directory and renamed into
  /path/to/histoviriomics/slices_wa_staging/<sample>/geneXprotein_wa/
only after all four stores, threshold_stats.json and EXPLORATORY.txt exist, so
a present output directory is a complete one.

Usage:
  make_prod_threshold_stores.py SAMPLE
"""
import argparse
import json
import os
import shutil
import sys
import time

import numpy as np
import pandas as pd
import zarr

import prod_common as pc
import v2_common as vc


def read_base_store(base_store):
    root = zarr.open_group(base_store, mode="r")
    X = np.asarray(root["X"][:], dtype=np.float64)
    var_names = [str(x) for x in root["var/_index"][:]]
    label_cols = [v.replace("*", "_star_") for v in var_names]
    base_labels = np.column_stack([
        np.asarray(root["obs/" + c][:], dtype=object) for c in label_cols])
    base_majority = np.asarray(root["obs/majority_class"][:], dtype=object)
    return X, var_names, label_cols, base_labels, base_majority


def write_exploratory_note(path, sample, n_spots):
    with open(path, "w") as f:
        f.write(
            "EXPLORATORY ONLY - DO NOT USE AS A CONFIRMATORY RESULT\n"
            "=====================================================\n"
            "Sample: %s (%d spots)\n\n"
            "These four gene_protein_correlations_wa_{0.1,0.3,0.5,0.7}.zarr stores\n"
            "are the requested exploratory Wasserstein variant, built over the full\n"
            "1,007-sample cohort.  The underlying Plan-A v2 morphology-W\n"
            "neighbourhood FAILED its pre-registered reliability gate (G1 split-half\n"
            "noise: corrected ratios 0.63-0.99 vs target <0.20; distance-rank-matched\n"
            "control matches or beats W on all downstream metrics).  See:\n"
            "  /path/to/histoviriomics/analysis/R1.3_sensitivity/wasserstein/v2_DECISION.md\n"
            "  /path/to/histoviriomics/analysis/R1.3_sensitivity/wasserstein/v2_morphology/work/final_summary.json\n"
            "  /path/to/histoviriomics/slices_wa_staging/COHORT_STATUS.json\n\n"
            "Store contents: X = v2 morphology-W neighbourhood local Spearman r\n"
            "(n,53) float32; labels recomputed at each threshold with the\n"
            "R1.3_threshold_variants/README.md rule (1e-6 tolerance); PCA/UMAP/\n"
            "neighbors/clusters computed from this X at t=0.1 and shared by all\n"
            "four threshold stores.  The v2 metric is exploratory, not confirmatory.\n"
            % (sample, n_spots))


def make_stores(sample, force=False):
    t_all = time.perf_counter()
    base = pc.base_store(sample)
    if not os.path.isdir(base):
        raise RuntimeError("missing base store: %s" % base)
    with open(os.path.join(pc.base_dir(sample), "run_stats.json")) as f:
        base_stats = json.load(f)
    max_str_len = int(base_stats["max_str_len"])

    X, var_names, label_cols, base_labels, base_majority = read_base_store(base)
    n, p = X.shape
    base_codes = vc.encode_labels(base_labels)
    if (base_codes < 0).any():
        raise RuntimeError("unknown base label")
    dir_codes = base_codes.copy()
    if not np.all(np.isin(dir_codes[base_codes >= 2], [2, 3, 4])):
        raise RuntimeError("unexpected directional code")

    final_dir = pc.out_dir(sample)
    parent = os.path.dirname(final_dir)
    os.makedirs(parent, exist_ok=True)
    tmp_dir = os.path.join(parent, ".tmp_geneXprotein_wa_%d_%d" % (
        os.getpid(), int(time.time() * 1000)))
    pc.remove_tree(tmp_dir)
    os.makedirs(tmp_dir)

    stats_all = {
        "sample": sample,
        "status": "EXPLORATORY - v2 morphology-W failed the pre-registered reliability gate",
        "base_store": base,
        "rule": "r > t+1e-6 -> Positive; r < -t-1e-6 -> t=0.1 directional subclass; else Null",
        "eps": vc.EPS,
        "n_spots": int(n),
        "n_pairs": int(p),
        "missing_pair": vc.MISSING_PAIR,
        "thresholds": {},
    }
    labels01 = None
    majority01 = None
    timings = {}

    try:
        for t in pc.THRESHOLDS:
            tt = time.perf_counter()
            codes = np.full((n, p), 1, dtype=np.int8)  # Null
            pos = X > (t + vc.EPS)
            neg = X < (-t - vc.EPS)
            codes[pos] = 0
            if neg.any():
                neg_codes = base_codes[neg]
                if not np.all(np.isin(neg_codes, [2, 3, 4])):
                    raise RuntimeError(
                        "t=%s: %d negative pairs have no t=0.1 directional label"
                        % (t, int((~np.isin(neg_codes, [2, 3, 4])).sum())))
                codes[neg] = neg_codes
            labels = np.empty((n, p), dtype=object)
            for i, c in enumerate(vc.CLASSES5):
                labels[codes == i] = c

            class_df = pd.DataFrame(labels, columns=var_names)
            majority = vc.majority_vote(class_df)

            if abs(t - 0.1) < 1e-12:
                labels01 = labels.copy()
                majority01 = majority.copy()
                mismatch_vs_base = int((labels != base_labels).sum())
                majority_mismatch_vs_base = int((majority != base_majority).sum())
                if mismatch_vs_base != 0 or majority_mismatch_vs_base != 0:
                    raise RuntimeError(
                        "t=0.1 store does not reproduce base labels (labels %d, majority %d)"
                        % (mismatch_vs_base, majority_mismatch_vs_base))
            else:
                mismatch_vs_base = None
                majority_mismatch_vs_base = None

            if labels01 is not None:
                pair_agreement_t01 = float((labels == labels01).mean())
                majority_agreement_t01 = float((majority == majority01).mean())
            else:
                pair_agreement_t01 = None
                majority_agreement_t01 = None

            pos_count = int((codes == 0).sum())
            neg_count = int((codes >= 2).sum())
            null_count = int((codes == 1).sum())

            target = os.path.join(tmp_dir, pc.STORE_TMPL % ("%g" % t))
            tcopy = time.perf_counter()
            shutil.copytree(base, target)
            column_values = {label_cols[j]: labels[:, j] for j in range(p)}
            column_values["majority_class"] = majority
            patched = vc.patch_obs_columns(target, column_values)
            timings["threshold_%g_s" % t] = time.perf_counter() - tt
            timings["threshold_%g_copy_patch_s" % t] = time.perf_counter() - tcopy

            stats_all["thresholds"]["%g" % t] = {
                "threshold": float(t),
                "store": os.path.join(final_dir, pc.STORE_TMPL % ("%g" % t)),
                "store_bytes": pc.store_bytes(target),
                "label_stats": vc.label_stats(labels, var_names),
                "majority_stats": vc.majority_stats(majority),
                "pair_label_agreement_vs_t01": pair_agreement_t01,
                "majority_agreement_vs_t01": majority_agreement_t01,
                "label_mismatch_vs_base_t01": mismatch_vs_base,
                "majority_mismatch_vs_base_t01": majority_mismatch_vs_base,
                "monotonic": {
                    "positive_pairs": pos_count,
                    "directional_negative_pairs": neg_count,
                    "null_pairs": null_count,
                },
                "n_patched_columns": len(patched),
                "patched_max_str_len": max_str_len,
            }
            print("[%s] t=%g pos=%d neg=%d null=%d"
                  % (sample, t, pos_count, neg_count, null_count), flush=True)

        pos_seq = [stats_all["thresholds"]["%g" % t]["monotonic"]["positive_pairs"]
                   for t in pc.THRESHOLDS]
        null_seq = [stats_all["thresholds"]["%g" % t]["monotonic"]["null_pairs"]
                    for t in pc.THRESHOLDS]
        stats_all["checks"] = {
            "positive_pairs_non_increasing": bool(all(
                pos_seq[i] >= pos_seq[i + 1] for i in range(len(pos_seq) - 1))),
            "null_pairs_non_decreasing": bool(all(
                null_seq[i] <= null_seq[i + 1] for i in range(len(null_seq) - 1))),
            "all_t01_labels_match_base": bool(
                stats_all["thresholds"]["0.1"]["label_mismatch_vs_base_t01"] == 0),
        }
        stats_all["timings_s"] = timings
        stats_all["total_s"] = time.perf_counter() - t_all

        with open(os.path.join(tmp_dir, "threshold_stats.json"), "w") as f:
            json.dump(vc.to_py(stats_all), f, indent=1)
        write_exploratory_note(os.path.join(tmp_dir, "EXPLORATORY.txt"), sample, n)

        # All four stores + stats + note exist: atomically publish the directory.
        if os.path.isdir(final_dir):
            pc.remove_tree(final_dir)
        os.rename(tmp_dir, final_dir)
    except Exception:
        pc.remove_tree(tmp_dir)
        raise

    stats_all["store_dir"] = final_dir
    print("[%s] WROTE %s" % (sample, final_dir), flush=True)
    return stats_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sample")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    make_stores(args.sample, force=args.force)


if __name__ == "__main__":
    main()
