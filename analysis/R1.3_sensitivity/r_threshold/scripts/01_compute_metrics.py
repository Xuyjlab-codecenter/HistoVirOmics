#!/usr/bin/env python
"""R1.3 correlation-threshold (r) sensitivity analysis.

Reads, for every sample, the local Spearman-r matrix at k=9 and the
materialised five-class labels at t=0.10, then recomputes 3-class labels at
t in {0.05, 0.10, 0.15, 0.20, 0.30} and five-class labels at t >= 0.10.

Five-class rule (t >= 0.10), per the task:
    r >  t              -> Positive correlation
    r < -t              -> copy the stored t=0.10 negative-side label
                           (Negative correlation (other) / mRNA+ protein- /
                            mRNA- protein+)
    |r| <= t            -> Null correlation
At t=0.10 this is verified to agree exactly with the stored labels.

PanCK*KRT19 is kept at its original column index but excluded from the
"valid" (biological) pair set because KRT19 is absent (all r = 0, all labels
Null); metrics are reported both over the 52 valid pairs and over all 53.

Usage:
    python 01_compute_metrics.py [--workers 12] [--limit N]
"""
import argparse
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import zarr

BASE = "/path/to/histoviriomics/slices"
ROOT = "/path/to/histoviriomics/analysis/R1.3_sensitivity/r_threshold"
RESULTS = os.path.join(ROOT, "results")
LOGS = os.path.join(ROOT, "logs")

THRESHOLDS = [0.05, 0.10, 0.15, 0.20, 0.30]
BASELINE = 0.10

CLASSES5 = [
    "Positive correlation",
    "Negative correlation (other)",
    "Null correlation",
    "mRNA+ protein-",
    "mRNA- protein+",
]
POS5, NEGOTHER5, NULL5, MRPP5, MRNP5 = 0, 1, 2, 3, 4
CLASSES3 = ["Positive", "Negative", "Null"]
POS3, NEG3, NULL3 = 0, 1, 2

MISSING_PAIR = "PanCK*KRT19"


def encode_labels(arr, classes):
    """Encode a fixed-width unicode label array into small int codes."""
    out = np.full(arr.shape, -1, dtype=np.int8)
    for k, c in enumerate(classes):
        out[arr == c] = k
    return out


def majority_codes(codes, n_classes):
    """Plurality class per row with pandas value_counts().idxmax() tie-break.

    Ties are broken by the first appearance of the tied class in the row
    (column order = var order, which is the AnnData obs column order).
    Returns (majority_code, tied_flag).
    """
    n, p = codes.shape
    cnt = np.empty((n, n_classes), dtype=np.int32)
    first = np.empty((n, n_classes), dtype=np.int32)
    for k in range(n_classes):
        isk = codes == k
        cnt[:, k] = isk.sum(axis=1)
        has = isk.any(axis=1)
        first[:, k] = np.where(has, isk.argmax(axis=1), p)
    top = cnt.max(axis=1)
    tied = (cnt == top[:, None]).sum(axis=1) > 1
    # lexicographic: count primary, earlier first appearance secondary
    score = cnt.astype(np.int64) * (p + 1) + (p - first.astype(np.int64))
    return score.argmax(axis=1).astype(np.int8), tied


def process_sample(sample):
    """Compute all threshold metrics for one sample."""
    path = os.path.join(BASE, sample, "geneXprotein", "gene_protein_correlations.zarr")
    try:
        g = zarr.open_group(path, mode="r")
        X = np.asarray(g["X"][:], dtype=np.float64)
        var = [str(v) for v in g["var"]["_index"][:]]
        obs = g["obs"]
        n, p = X.shape

        # Stored five-class labels at t=0.10, encoded as int8.
        codes = np.empty((n, p), dtype=np.int8)
        for j, v in enumerate(var):
            col = v.replace("*", "_star_")
            raw = np.asarray(obs[col][:])
            codes[:, j] = encode_labels(raw, CLASSES5)
        if (codes < 0).any():
            raise ValueError("unknown five-class label encountered")

        stored_maj_raw = np.asarray(obs["majority_class"][:])
        stored_maj = encode_labels(stored_maj_raw, CLASSES5)
        if (stored_maj < 0).any():
            raise ValueError("unknown majority_class label encountered")

        if MISSING_PAIR in var:
            krt19_idx = var.index(MISSING_PAIR)
        else:
            krt19_idx = -1
        valid = np.ones(p, dtype=bool)
        if krt19_idx >= 0:
            valid[krt19_idx] = False
        n_valid = int(valid.sum())

        # ---- validation at the materialised threshold t=0.10 ----
        c3_base = np.full((n, p), NULL3, dtype=np.int8)
        c3_base[X > BASELINE] = POS3
        c3_base[X < -BASELINE] = NEG3

        # five-class derivation at t=0.10, using X and the stored labels
        d5 = np.full((n, p), NULL5, dtype=np.int8)
        d5[X > BASELINE] = POS5
        negmask = X < -BASELINE
        d5[negmask] = codes[negmask]
        t01_mismatch = int((d5 != codes).sum())
        pos_side_nonpos = int(((X > BASELINE) & (codes != POS5)).sum())
        null_side_nonnull = int(((np.abs(X) <= BASELINE) & (codes != NULL5)).sum())
        neg_side_nonneg = int((negmask & ~np.isin(codes, [NEGOTHER5, MRPP5, MRNP5])).sum())
        stored3 = np.full((n, p), NEG3, dtype=np.int8)
        stored3[codes == POS5] = POS3
        stored3[codes == NULL5] = NULL3
        t01_stored3_mismatch = int((stored3 != c3_base).sum())

        maj5_base, tie5_base = majority_codes(codes, 5)
        maj5_base_match = float((maj5_base == stored_maj).mean())

        krt19_all_zero = bool(krt19_idx >= 0 and np.all(X[:, krt19_idx] == 0.0))
        krt19_all_null = bool(krt19_idx >= 0 and np.all(codes[:, krt19_idx] == NULL5))

        maj3_base, tie3_base = majority_codes(c3_base, 3)

        # ---- boundary-convention robustness variant ----
        # 88% of r values sit on the exact 1/120 Spearman grid and every
        # threshold is a grid point; float32 storage rounds such values a few
        # 1e-8 above/below the threshold, so exact float64 comparison labels
        # them non-Null.  The materialised t=0.10 labels use exactly that
        # convention (verified above), so it is our primary analysis.  The
        # tolerance variant (|r - t| < 1e-6 -> Null) quantifies sensitivity.
        EPS = 1e-6
        c3_base_tol = np.full((n, p), NULL3, dtype=np.int8)
        c3_base_tol[X > BASELINE + EPS] = POS3
        c3_base_tol[X < -BASELINE - EPS] = NEG3
        maj3_base_tol, _ = majority_codes(c3_base_tol, 3)

        c5_base_tol = np.full((n, p), NULL5, dtype=np.int8)
        c5_base_tol[X > BASELINE + EPS] = POS5
        negtol = X < -BASELINE - EPS
        c5_base_tol[negtol] = codes[negtol]

        rows = []
        pair_ag3 = np.full((len(THRESHOLDS), p), np.nan, dtype=np.float32)
        pair_ag5 = np.full((len(THRESHOLDS), p), np.nan, dtype=np.float32)
        pair_frac3 = np.full((len(THRESHOLDS), p, 3), np.nan, dtype=np.float32)
        pair_frac5 = np.full((len(THRESHOLDS), p, 5), np.nan, dtype=np.float32)

        for ti, t in enumerate(THRESHOLDS):
            five_available = t >= BASELINE - 1e-12

            c3 = np.full((n, p), NULL3, dtype=np.int8)
            c3[X > t] = POS3
            c3[X < -t] = NEG3

            c3_tol = np.full((n, p), NULL3, dtype=np.int8)
            c3_tol[X > t + EPS] = POS3
            c3_tol[X < -t - EPS] = NEG3

            if five_available:
                if t == BASELINE:
                    c5 = codes
                else:
                    c5 = np.full((n, p), NULL5, dtype=np.int8)
                    c5[X > t] = POS5
                    negt = X < -t
                    c5[negt] = codes[negt]
                c5_tol = np.full((n, p), NULL5, dtype=np.int8)
                c5_tol[X > t + EPS] = POS5
                negtol_t = X < -t - EPS
                c5_tol[negtol_t] = codes[negtol_t]

            # ---- class fractions (valid 52 pairs; all 53 for 3-class) ----
            fr3 = np.array(
                [(c3[:, valid] == k).sum() / (n * n_valid) for k in range(3)],
                dtype=np.float64,
            )
            fr3_all = np.array(
                [(c3 == k).sum() / (n * p) for k in range(3)], dtype=np.float64
            )
            fr3_tol = np.array(
                [(c3_tol[:, valid] == k).sum() / (n * n_valid) for k in range(3)],
                dtype=np.float64,
            )
            if five_available:
                fr5 = np.array(
                    [(c5[:, valid] == k).sum() / (n * n_valid) for k in range(5)],
                    dtype=np.float64,
                )
                fr5_all_null = float((c5 == NULL5).sum() / (n * p))
                fr5_tol = np.array(
                    [(c5_tol[:, valid] == k).sum() / (n * n_valid) for k in range(5)],
                    dtype=np.float64,
                )
            else:
                fr5 = np.full(5, np.nan)
                fr5_all_null = np.nan
                fr5_tol = np.full(5, np.nan)

            # ---- majority class ----
            maj3, tie3 = majority_codes(c3, 3)
            maj3_change = float((maj3 != maj3_base).mean())
            tie3_rate = float(tie3.mean())
            maj3_tol, _ = majority_codes(c3_tol, 3)
            maj3_change_tol = float((maj3_tol != maj3_base_tol).mean())
            if five_available:
                maj5, tie5 = majority_codes(c5, 5)
                maj5_change = float((maj5 != maj5_base).mean())
                maj5_change_stored = float((maj5 != stored_maj).mean())
                tie5_rate = float(tie5.mean())
            else:
                maj5_change = np.nan
                maj5_change_stored = np.nan
                tie5_rate = np.nan

            # ---- pair-cell label agreement vs t=0.10 ----
            ag3 = c3[:, valid] == c3_base[:, valid]
            pair_ag3[ti, :] = (c3 == c3_base).mean(axis=0)
            pair_cell_change3 = 1.0 - float(ag3.mean())
            mean_pair_ag3 = float(pair_ag3[ti, valid].mean())
            pair_cell_change3_tol = 1.0 - float((c3_tol[:, valid] == c3_base_tol[:, valid]).mean())

            # retention of the baseline 3-class call
            base_pos = c3_base[:, valid] == POS3
            base_neg = c3_base[:, valid] == NEG3
            base_null = c3_base[:, valid] == NULL3
            ret_pos3 = float((c3[:, valid][base_pos] == POS3).mean()) if base_pos.any() else np.nan
            ret_neg3 = float((c3[:, valid][base_neg] == NEG3).mean()) if base_neg.any() else np.nan
            ret_null3 = float((c3[:, valid][base_null] == NULL3).mean()) if base_null.any() else np.nan

            if five_available:
                ag5 = c5[:, valid] == codes[:, valid]
                pair_ag5[ti, :] = (c5 == codes).mean(axis=0)
                pair_cell_change5 = 1.0 - float(ag5.mean())
                mean_pair_ag5 = float(pair_ag5[ti, valid].mean())
                pair_cell_change5_tol = 1.0 - float(
                    (c5_tol[:, valid] == c5_base_tol[:, valid]).mean()
                )
                ret5 = []
                for k in range(5):
                    bk = codes[:, valid] == k
                    ret5.append(
                        float((c5[:, valid][bk] == k).mean()) if bk.any() else np.nan
                    )
            else:
                pair_cell_change5 = np.nan
                mean_pair_ag5 = np.nan
                pair_cell_change5_tol = np.nan
                ret5 = [np.nan] * 5

            # per-pair class fractions (all 53 pairs, for heatmaps)
            for k in range(3):
                pair_frac3[ti, :, k] = (c3 == k).mean(axis=0)
            if five_available:
                for k in range(5):
                    pair_frac5[ti, :, k] = (c5 == k).mean(axis=0)

            n_exact = int((np.abs(X) == t).sum())
            n_near = int((np.abs(np.abs(X) - t) < 1e-6).sum())

            rows.append(
                {
                    "sample": sample,
                    "n_spots": n,
                    "n_pairs_total": p,
                    "n_pairs_valid": n_valid,
                    "threshold": t,
                    "role": (
                        "baseline"
                        if t == BASELINE
                        else ("below_materialised" if t < BASELINE else "above_materialised")
                    ),
                    "five_class_available": five_available,
                    # 3-class fractions, valid 52 pairs
                    "frac_pos_3c": fr3[POS3],
                    "frac_neg_3c": fr3[NEG3],
                    "frac_null_3c": fr3[NULL3],
                    # 3-class fractions, all 53 pairs (as materialised)
                    "frac_pos_3c_all53": fr3_all[POS3],
                    "frac_neg_3c_all53": fr3_all[NEG3],
                    "frac_null_3c_all53": fr3_all[NULL3],
                    # 5-class fractions, valid 52 pairs
                    "frac_pos_5c": fr5[POS5],
                    "frac_negother_5c": fr5[NEGOTHER5],
                    "frac_mrnaP_protN_5c": fr5[MRPP5],
                    "frac_mrnaN_protP_5c": fr5[MRNP5],
                    "frac_null_5c": fr5[NULL5],
                    "frac_null_5c_all53": fr5_all_null,
                    # boundary-convention robustness (tolerance 1e-6)
                    "frac_pos_3c_tol": fr3_tol[POS3],
                    "frac_neg_3c_tol": fr3_tol[NEG3],
                    "frac_null_3c_tol": fr3_tol[NULL3],
                    "frac_pos_5c_tol": fr5_tol[POS5],
                    "frac_neg_5c_tol": fr5_tol[NEGOTHER5] + fr5_tol[MRPP5] + fr5_tol[MRNP5],
                    "frac_null_5c_tol": fr5_tol[NULL5],
                    # majority-class changes vs recomputed t=0.10 baseline
                    "majority_change_3c": maj3_change,
                    "majority_change_5c": maj5_change,
                    "majority_change_5c_vs_stored": maj5_change_stored,
                    "majority_change_3c_tol": maj3_change_tol,
                    "majority_tie_rate_3c": tie3_rate,
                    "majority_tie_rate_5c": tie5_rate,
                    # pair-cell changes and per-pair agreement
                    "pair_cell_change_3c": pair_cell_change3,
                    "pair_cell_change_3c_tol": pair_cell_change3_tol,
                    "mean_pair_agreement_3c": mean_pair_ag3,
                    "min_pair_agreement_3c": float(np.min(pair_ag3[ti, valid])),
                    "pair_cell_change_5c": pair_cell_change5,
                    "pair_cell_change_5c_tol": pair_cell_change5_tol,
                    "mean_pair_agreement_5c": mean_pair_ag5,
                    "min_pair_agreement_5c": (
                        float(np.min(pair_ag5[ti, valid])) if five_available else np.nan
                    ),
                    # retention of baseline calls (3-class)
                    "retention_pos_3c": ret_pos3,
                    "retention_neg_3c": ret_neg3,
                    "retention_null_3c": ret_null3,
                    # retention of baseline calls (5-class)
                    "retention_pos_5c": ret5[POS5],
                    "retention_negother_5c": ret5[NEGOTHER5],
                    "retention_mrnaP_protN_5c": ret5[MRPP5],
                    "retention_mrnaN_protP_5c": ret5[MRNP5],
                    "retention_null_5c": ret5[NULL5],
                    # boundary bookkeeping
                    "n_exact_boundary": n_exact,
                    "n_near_boundary": n_near,
                }
            )

        val = {
            "sample": sample,
            "n_spots": n,
            "n_pairs_total": p,
            "n_pairs_valid": n_valid,
            "krt19_index": krt19_idx,
            "krt19_all_zero": krt19_all_zero,
            "krt19_all_null": krt19_all_null,
            "t01_label_mismatch_cells": t01_mismatch,
            "t01_label_mismatch_frac": t01_mismatch / (n * p),
            "t01_pos_side_nonpos_cells": pos_side_nonpos,
            "t01_null_side_nonnull_cells": null_side_nonnull,
            "t01_neg_side_nonneg_cells": neg_side_nonneg,
            "t01_stored3_vs_X_mismatch_cells": t01_stored3_mismatch,
            "maj5_baseline_match_frac": maj5_base_match,
            "maj5_baseline_tie_rate": float(tie5_base.mean()),
            "maj3_baseline_tie_rate": float(tie3_base.mean()),
        }

        return {
            "sample": sample,
            "rows": rows,
            "val": val,
            "pair_ag3": pair_ag3,
            "pair_ag5": pair_ag5,
            "pair_frac3": pair_frac3,
            "pair_frac5": pair_frac5,
        }
    except Exception:
        return {
            "sample": sample,
            "error": traceback.format_exc(),
            "rows": [],
            "val": None,
            "pair_ag3": None,
            "pair_ag5": None,
            "pair_frac3": None,
            "pair_frac5": None,
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0, help="process only first N samples (testing)")
    args = ap.parse_args()

    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(LOGS, exist_ok=True)

    samples = sorted(
        s
        for s in os.listdir(BASE)
        if os.path.isdir(os.path.join(BASE, s, "geneXprotein"))
    )
    if args.limit:
        samples = samples[: args.limit]
    print(f"[{time.strftime('%H:%M:%S')}] samples: {len(samples)}", flush=True)

    t0 = time.time()
    all_rows = []
    all_val = []
    per_sample_arrays = {}
    errors = []

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, res in enumerate(ex.map(process_sample, samples, chunksize=4), 1):
            if res.get("error"):
                errors.append((res["sample"], res["error"]))
                print(f"ERROR {res['sample']}:\n{res['error']}", file=sys.stderr, flush=True)
            else:
                all_rows.extend(res["rows"])
                all_val.append(res["val"])
                per_sample_arrays[res["sample"]] = (
                    res["pair_ag3"],
                    res["pair_ag5"],
                    res["pair_frac3"],
                    res["pair_frac5"],
                )
            if i % 100 == 0 or i == len(samples):
                print(
                    f"[{time.strftime('%H:%M:%S')}] {i}/{len(samples)} samples "
                    f"({time.time()-t0:.1f}s)",
                    flush=True,
                )

    if errors:
        with open(os.path.join(LOGS, "compute_errors.txt"), "w") as fh:
            for s, tb in errors:
                fh.write(f"=== {s} ===\n{tb}\n")
        print(f"{len(errors)} samples failed; see logs/compute_errors.txt", file=sys.stderr)

    metrics = pd.DataFrame(all_rows)
    metrics.to_csv(os.path.join(RESULTS, "per_sample_threshold_metrics.csv"), index=False)
    print("wrote per_sample_threshold_metrics.csv", metrics.shape, flush=True)

    val = pd.DataFrame(all_val)
    val.to_csv(os.path.join(RESULTS, "validation_checks.csv"), index=False)
    print("wrote validation_checks.csv", val.shape, flush=True)

    if not per_sample_arrays:
        raise SystemExit("no samples processed successfully")

    # ---- stack per-pair/per-sample arrays in a stable sample order ----
    ok_samples = [s for s in samples if s in per_sample_arrays]
    stack_ag3 = np.stack([per_sample_arrays[s][0] for s in ok_samples]).astype(np.float32)
    stack_ag5 = np.stack([per_sample_arrays[s][1] for s in ok_samples]).astype(np.float32)
    stack_fr3 = np.stack([per_sample_arrays[s][2] for s in ok_samples]).astype(np.float32)
    stack_fr5 = np.stack([per_sample_arrays[s][3] for s in ok_samples]).astype(np.float32)

    # pair names from the first successful sample
    g0 = zarr.open_group(
        os.path.join(BASE, ok_samples[0], "geneXprotein", "gene_protein_correlations.zarr"),
        mode="r",
    )
    var = np.array([str(v) for v in g0["var"]["_index"][:]])
    np.savez_compressed(
        os.path.join(RESULTS, "per_pair_arrays.npz"),
        samples=np.array(ok_samples),
        pairs=var,
        thresholds=np.array(THRESHOLDS),
        agreement_3c=stack_ag3,
        agreement_5c=stack_ag5,
        frac_3c=stack_fr3,
        frac_5c=stack_fr5,
    )
    print("wrote per_pair_arrays.npz", flush=True)

    # ---- per-sample per-pair long table (gzipped) ----
    ns = len(ok_samples)
    nt = len(THRESHOLDS)
    npairs = len(var)
    is_valid = np.array([p != MISSING_PAIR for p in var])
    df = pd.DataFrame(
        {
            "sample": np.repeat(ok_samples, nt * npairs),
            "threshold": np.tile(np.repeat(THRESHOLDS, npairs), ns),
            "pair_index": np.tile(np.arange(npairs), ns * nt),
            "pair": np.tile(var, ns * nt),
            "is_valid_pair": np.tile(is_valid, ns * nt),
            "agreement_3c": stack_ag3.reshape(-1),
            "agreement_5c": stack_ag5.reshape(-1),
        }
    )
    df.to_csv(
        os.path.join(RESULTS, "per_sample_per_pair_agreement.csv.gz"),
        index=False,
        compression="gzip",
    )
    print("wrote per_sample_per_pair_agreement.csv.gz", df.shape, flush=True)

    # ---- cohort manifest ----
    val[["sample", "n_spots", "krt19_index", "krt19_all_zero", "krt19_all_null"]].to_csv(
        os.path.join(RESULTS, "cohort_manifest.csv"), index=False
    )

    print(f"[{time.strftime('%H:%M:%S')}] done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
