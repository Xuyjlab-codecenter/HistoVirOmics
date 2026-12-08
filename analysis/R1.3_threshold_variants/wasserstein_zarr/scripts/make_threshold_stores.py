#!/usr/bin/env python
"""Create the four threshold-specific exploratory geneXprotein_wa stores.

The X matrix is threshold-independent.  The base store (built by
build_v2_base.py) already has the v2 Wasserstein local r, the t=0.1 labels and
downstream PCA/UMAP/neighbors recomputed from that X.  This script copies the
base store four times and patches only the 53 label columns and majority_class
using the rule in R1.3_threshold_variants/README.md:

  r >  t + 1e-6   -> Positive correlation
  r < -t - 1e-6   -> directional subclass from the t=0.1 labels
  otherwise       -> Null correlation

Output:
  pilot/<sample>/geneXprotein_wa/gene_protein_correlations_wa_{0.1,0.3,0.5,0.7}.zarr
  pilot/<sample>/geneXprotein_wa/threshold_stats.json
  pilot/<sample>/geneXprotein_wa/EXPLORATORY.txt

Usage:
  make_threshold_stores.py SAMPLE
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v2_common as vc

WORKSPACE = vc.WORKSPACE


def read_base_store(base_store):
    root = zarr.open_group(base_store, mode="r")
    X = np.asarray(root["X"][:], dtype=np.float64)
    var_names = [str(x) for x in root["var/_index"][:]]
    label_cols = [v.replace("*", "_star_") for v in var_names]
    base_labels = np.column_stack([
        np.asarray(root["obs/" + c][:], dtype=object) for c in label_cols])
    base_majority = np.asarray(root["obs/majority_class"][:], dtype=object)
    return X, var_names, label_cols, base_labels, base_majority


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sample")
    args = ap.parse_args()
    sample = args.sample

    t_all = time.perf_counter()
    work_dir = os.path.join(WORKSPACE, "work", sample)
    base_store = os.path.join(work_dir, "base", "gene_protein_correlations.zarr")
    if not os.path.exists(base_store):
        raise SystemExit("missing base store: %s" % base_store)
    with open(os.path.join(work_dir, "base", "run_stats.json")) as f:
        base_stats = json.load(f)
    max_str_len = int(base_stats["max_str_len"])

    X, var_names, label_cols, base_labels, base_majority = read_base_store(base_store)
    n, p = X.shape
    base_codes = vc.encode_labels(base_labels)
    if (base_codes < 0).any():
        raise RuntimeError("unknown base label")
    # Directional codes come from the t=0.1 labels; they are valid for every
    # pair that crosses -t for any t >= 0.1.
    dir_codes = base_codes.copy()
    if not np.all(np.isin(dir_codes[base_codes >= 2], [2, 3, 4])):
        raise RuntimeError("unexpected directional code")

    out_dir = os.path.join(WORKSPACE, "pilot", sample, "geneXprotein_wa")
    os.makedirs(out_dir, exist_ok=True)

    thresholds = list(vc.THRESHOLDS)
    stats_all = {
        "sample": sample,
        "status": "EXPLORATORY - v2 morphology-W failed the pre-registered reliability gate",
        "base_store": base_store,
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

    for t in thresholds:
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

        # exact consistency with the base store at t=0.1
        if abs(t - 0.1) < 1e-12:
            labels01 = labels.copy()
            majority01 = majority.copy()
            mismatch_vs_base = int((labels != base_labels).sum())
            majority_mismatch_vs_base = int((majority != base_majority).sum())
        else:
            mismatch_vs_base = None
            majority_mismatch_vs_base = None

        if labels01 is not None:
            pair_agreement_t01 = float((labels == labels01).mean())
            majority_agreement_t01 = float((majority == majority01).mean())
        else:
            pair_agreement_t01 = None
            majority_agreement_t01 = None

        # monotonicity diagnostics
        pos_count = int((codes == 0).sum())
        neg_count = int((codes >= 2).sum())
        null_count = int((codes == 1).sum())

        target = os.path.join(
            out_dir, "gene_protein_correlations_wa_%s.zarr" % ("%g" % t))
        if os.path.exists(target):
            shutil.rmtree(target)
        tcopy = time.perf_counter()
        shutil.copytree(base_store, target)
        column_values = {label_cols[j]: labels[:, j] for j in range(p)}
        column_values["majority_class"] = majority
        patched = vc.patch_obs_columns(target, column_values)
        timings["threshold_%g_s" % t] = time.perf_counter() - tt
        timings["threshold_%g_copy_patch_s" % t] = time.perf_counter() - tcopy

        stats_all["thresholds"]["%g" % t] = {
            "threshold": float(t),
            "store": target,
            "store_bytes": vc.store_bytes(target),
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
        print("[%s] t=%g pos=%d neg=%d null=%d -> %s"
              % (sample, t, pos_count, neg_count, null_count, target), flush=True)

    # monotonic checks across thresholds
    pos_seq = [stats_all["thresholds"]["%g" % t]["monotonic"]["positive_pairs"]
               for t in thresholds]
    null_seq = [stats_all["thresholds"]["%g" % t]["monotonic"]["null_pairs"]
                for t in thresholds]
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

    with open(os.path.join(out_dir, "threshold_stats.json"), "w") as f:
        json.dump(vc.to_py(stats_all), f, indent=1)

    with open(os.path.join(out_dir, "EXPLORATORY.txt"), "w") as f:
        f.write(
            "EXPLORATORY ONLY - DO NOT USE AS A CONFIRMATORY RESULT\n"
            "=====================================================\n"
            "These four gene_protein_correlations_wa_{0.1,0.3,0.5,0.7}.zarr stores\n"
            "were requested as an exploratory Wasserstein variant.  The underlying\n"
            "Plan-A v2 morphology-W neighbourhood FAILED its pre-registered\n"
            "reliability gate (G1 split-half noise: corrected ratios 0.63-0.99 vs\n"
            "target <0.20; distance-rank-matched control matches or beats W on all\n"
            "downstream metrics).  See:\n"
            "  /path/to/histoviriomics/analysis/R1.3_sensitivity/wasserstein/v2_DECISION.md\n"
            "  /path/to/histoviriomics/analysis/R1.3_sensitivity/wasserstein/v2_morphology/work/final_summary.json\n"
            "No full 1,007-sample batch was run.\n\n"
            "Store contents: X = v2 morphology-W neighbourhood local Spearman r\n"
            "(n,53) float32; labels recomputed at each threshold with the\n"
            "R1.3_threshold_variants/README.md rule (1e-6 tolerance); PCA/UMAP/\n"
            "neighbors/clusters computed from this X at t=0.1 and shared by all\n"
            "four threshold stores.\n")

    print(json.dumps(vc.to_py({
        "sample": sample,
        "checks": stats_all["checks"],
        "thresholds": {k: {
            "majority_fractions": v["majority_stats"]["fractions"],
            "fractions_valid52": v["label_stats"]["fractions_valid52"],
            "store_bytes": v["store_bytes"],
            "pair_label_agreement_vs_t01": v["pair_label_agreement_vs_t01"],
            "majority_agreement_vs_t01": v["majority_agreement_vs_t01"],
        } for k, v in stats_all["thresholds"].items()},
        "timings_s": timings,
    }), indent=1))
    print("WROTE", out_dir)


if __name__ == "__main__":
    main()
