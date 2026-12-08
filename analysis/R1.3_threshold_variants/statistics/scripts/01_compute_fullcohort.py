#!/usr/bin/env python
"""R1.3 threshold-variant statistics -- full cohort (1,007 samples).

For every sample, read the local Spearman-r matrix X (53 gene*protein pairs)
and the materialised t=0.10 five-class labels from the original
geneXprotein/gene_protein_correlations.zarr store (or geneXprotein_old if the
renaming has already happened), then recompute labels at

    t in {0.1, 0.3, 0.5, 0.7}

using the production label rule:

    X = X.astype(float64)
    r >  t + 1e-6          -> Positive
    r < -t - 1e-6          -> negative side; the directional subclass
                              (mRNA+ protein- / mRNA- protein+ /
                               Negative correlation (other)) is inherited
                              from the materialised t=0.10 labels
    otherwise              -> Null

PanCK*KRT19 is kept at its column but excluded from all biological metrics
(KRT19 is absent from the 15,414-gene panel; r == 0 in every sample).

Outputs (results/):
  per_sample_threshold_metrics.csv   4 rows/sample, all metrics
  validation_checks.csv              per-sample label-convention QC
  per_pair_arrays.npz                per-sample x pair x threshold arrays
  cohort_manifest.csv

Usage:
    python 01_compute_fullcohort.py [--workers 24] [--limit N]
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
ROOT = "/path/to/histoviriomics/analysis/R1.3_threshold_variants/statistics"
RESULTS = os.path.join(ROOT, "results")
LOGS = os.path.join(ROOT, "logs")

THRESHOLDS = [0.10, 0.30, 0.50, 0.70]
BASELINE = 0.10
EPS = 1e-6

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
    out = np.full(arr.shape, -1, dtype=np.int8)
    for k, c in enumerate(classes):
        out[arr == c] = k
    return out


def majority_codes(codes, n_classes):
    """Plurality class per row, tie-break = first appearance (pandas idxmax)."""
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
    score = cnt.astype(np.int64) * (p + 1) + (p - first.astype(np.int64))
    return score.argmax(axis=1).astype(np.int8), tied


def labels3(X, t, eps=EPS):
    c = np.full(X.shape, NULL3, dtype=np.int8)
    c[X > t + eps] = POS3
    c[X < -t - eps] = NEG3
    return c


def labels5(X, t, codes, eps=EPS):
    c = np.full(X.shape, NULL5, dtype=np.int8)
    c[X > t + eps] = POS5
    neg = X < -t - eps
    c[neg] = codes[neg]
    bad = neg & ~np.isin(codes, [NEGOTHER5, MRPP5, MRNP5])
    if bad.any():
        c[bad] = NEGOTHER5
    return c, int(bad.sum())


def labels5_exact(X, t, codes):
    """Old/exact comparison (no tolerance), for QC against stored labels."""
    c = np.full(X.shape, NULL5, dtype=np.int8)
    c[X > t] = POS5
    neg = X < -t
    c[neg] = codes[neg]
    bad = neg & ~np.isin(codes, [NEGOTHER5, MRPP5, MRNP5])
    if bad.any():
        c[bad] = NEGOTHER5
    return c


def find_store(sample):
    for sub in ("geneXprotein_old", "geneXprotein"):
        p = os.path.join(BASE, sample, sub, "gene_protein_correlations.zarr")
        if os.path.isdir(p):
            return p
    p = os.path.join(BASE, sample, "geneXprotein",
                     "gene_protein_correlations_0.1.zarr")
    if os.path.isdir(p):
        return p
    return None


def process_sample(sample):
    try:
        path = find_store(sample)
        if path is None:
            raise FileNotFoundError("no geneXprotein correlation store found")
        g = zarr.open_group(path, mode="r")
        X = np.asarray(g["X"][:], dtype=np.float64)
        var = [str(v) for v in g["var"]["_index"][:]]
        obs = g["obs"]
        n, p = X.shape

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

        krt19_idx = var.index(MISSING_PAIR) if MISSING_PAIR in var else -1
        valid = np.ones(p, dtype=bool)
        if krt19_idx >= 0:
            valid[krt19_idx] = False
        n_valid = int(valid.sum())
        krt19_all_zero = bool(krt19_idx >= 0 and np.all(X[:, krt19_idx] == 0.0))
        krt19_all_null = bool(krt19_idx >= 0 and
                              np.all(codes[:, krt19_idx] == NULL5))

        # ---------------- baseline t = 0.10, same tolerance rule ----------------
        c3_base = labels3(X, BASELINE)
        c5_base, neg_fallback = labels5(X, BASELINE, codes)
        maj3_base, tie3_base = majority_codes(c3_base, 3)
        maj5_base, tie5_base = majority_codes(c5_base, 5)
        stored_maj_match = float((maj5_base == stored_maj).mean())

        # QC: exact (no-tolerance) vs tolerance convention against stored labels
        c5_exact = labels5_exact(X, BASELINE, codes)
        c3_exact = np.full(X.shape, NULL3, dtype=np.int8)
        c3_exact[X > BASELINE] = POS3
        c3_exact[X < -BASELINE] = NEG3
        exact_mismatch = int((c5_exact != codes).sum())
        tol_mismatch = int((c5_base != codes).sum())
        exact_mismatch_frac = exact_mismatch / float(n * p)
        tol_mismatch_frac = tol_mismatch / float(n * p)

        # baseline 3-class labels implied by the stored five-class labels
        stored3 = np.full(X.shape, NEG3, dtype=np.int8)
        stored3[codes == POS5] = POS3
        stored3[codes == NULL5] = NULL3
        exact_mismatch_3 = int((c3_exact != stored3).sum())
        tol_mismatch_3 = int((c3_base != stored3).sum())

        rows = []
        pair_ag3 = np.full((len(THRESHOLDS), p), np.nan, dtype=np.float32)
        pair_ag5 = np.full((len(THRESHOLDS), p), np.nan, dtype=np.float32)
        pair_nonnull3 = np.full((len(THRESHOLDS), p), np.nan, dtype=np.float32)
        pair_nonnull5 = np.full((len(THRESHOLDS), p), np.nan, dtype=np.float32)
        pair_frac3 = np.full((len(THRESHOLDS), p, 3), np.nan, dtype=np.float32)
        pair_frac5 = np.full((len(THRESHOLDS), p, 5), np.nan, dtype=np.float32)

        for ti, t in enumerate(THRESHOLDS):
            c3 = labels3(X, t)
            c5, n_neg_fallback_t = labels5(X, t, codes)

            fr3 = np.array([(c3[:, valid] == k).mean() for k in range(3)])
            fr3_all = np.array([(c3 == k).mean() for k in range(3)])
            fr5 = np.array([(c5[:, valid] == k).mean() for k in range(5)])
            fr5_all_null = float((c5 == NULL5).mean())

            n_nonnull3 = int(((c3[:, valid] == POS3) |
                              (c3[:, valid] == NEG3)).sum())
            n_pos3 = int((c3[:, valid] == POS3).sum())
            n_neg3 = int((c3[:, valid] == NEG3).sum())
            denom = float(n * n_valid)
            n_nonnull5 = int((c5[:, valid] != NULL5).sum())
            n_nonnull5_all = int((c5 != NULL5).sum())

            maj3, tie3 = majority_codes(c3, 3)
            maj5, tie5 = majority_codes(c5, 5)
            maj3_change = float((maj3 != maj3_base).mean())
            maj5_change = float((maj5 != maj5_base).mean())
            maj5_change_stored = float((maj5 != stored_maj).mean())

            ag3 = c3[:, valid] == c3_base[:, valid]
            ag5 = c5[:, valid] == c5_base[:, valid]
            pair_ag3[ti, :] = (c3 == c3_base).mean(axis=0)
            pair_ag5[ti, :] = (c5 == c5_base).mean(axis=0)
            pair_nonnull3[ti, :] = (c3 != NULL3).mean(axis=0)
            pair_nonnull5[ti, :] = (c5 != NULL5).mean(axis=0)
            for k in range(3):
                pair_frac3[ti, :, k] = (c3 == k).mean(axis=0)
            for k in range(5):
                pair_frac5[ti, :, k] = (c5 == k).mean(axis=0)

            pair_cell_change3 = 1.0 - float(ag3.mean())
            mean_pair_ag3 = float(pair_ag3[ti, valid].mean())
            pair_cell_change5 = 1.0 - float(ag5.mean())
            mean_pair_ag5 = float(pair_ag5[ti, valid].mean())

            base_pos = c3_base[:, valid] == POS3
            base_neg = c3_base[:, valid] == NEG3
            base_null = c3_base[:, valid] == NULL3
            ret_pos3 = float((c3[:, valid][base_pos] == POS3).mean())
            ret_neg3 = float((c3[:, valid][base_neg] == NEG3).mean())
            ret_null3 = float((c3[:, valid][base_null] == NULL3).mean())

            ret5 = []
            for k in range(5):
                bk = c5_base[:, valid] == k
                ret5.append(float((c5[:, valid][bk] == k).mean())
                            if bk.any() else np.nan)

            n_exact_boundary = int((np.abs(X) == t).sum())
            n_near_boundary = int((np.abs(np.abs(X) - t) < EPS).sum())

            rows.append(dict(
                sample=sample, store=os.path.relpath(path, os.path.join(BASE, sample)),
                n_spots=n, n_pairs_total=p, n_pairs_valid=n_valid,
                threshold=t, role=("baseline" if t == BASELINE else "above_materialised"),
                five_class_available=True,
                # 3-class fractions (valid 52 pairs)
                frac_pos_3c=fr3[POS3], frac_neg_3c=fr3[NEG3], frac_null_3c=fr3[NULL3],
                # 3-class fractions (all 53 pairs, as materialised)
                frac_pos_3c_all53=fr3_all[POS3],
                frac_neg_3c_all53=fr3_all[NEG3],
                frac_null_3c_all53=fr3_all[NULL3],
                # 5-class fractions (valid 52 pairs)
                frac_pos_5c=fr5[POS5], frac_negother_5c=fr5[NEGOTHER5],
                frac_mrnaP_protN_5c=fr5[MRPP5],
                frac_mrnaN_protP_5c=fr5[MRNP5], frac_null_5c=fr5[NULL5],
                frac_null_5c_all53=fr5_all_null,
                # non-Null pair calls
                n_nonnull_calls_3c=n_nonnull3,
                frac_nonnull_calls_3c=n_nonnull3 / denom,
                n_pos_calls_3c=n_pos3, n_neg_calls_3c=n_neg3,
                n_nonnull_calls_5c=n_nonnull5,
                frac_nonnull_calls_5c=n_nonnull5 / denom,
                n_nonnull_calls_5c_all53=n_nonnull5_all,
                n_nonnull_calls_3c_per_pair_median=float(
                    np.median(pair_nonnull3[ti, valid] * n)),
                # majority class
                majority_change_3c=maj3_change,
                majority_change_5c=maj5_change,
                majority_change_5c_vs_stored=maj5_change_stored,
                majority_tie_rate_3c=float(tie3.mean()),
                majority_tie_rate_5c=float(tie5.mean()),
                stored_maj_match_5c=float((maj5 == stored_maj).mean()),
                # pair-cell and pair-level agreement vs t=0.10
                pair_cell_change_3c=pair_cell_change3,
                mean_pair_agreement_3c=mean_pair_ag3,
                min_pair_agreement_3c=float(np.min(pair_ag3[ti, valid])),
                pair_cell_change_5c=pair_cell_change5,
                mean_pair_agreement_5c=mean_pair_ag5,
                min_pair_agreement_5c=float(np.min(pair_ag5[ti, valid])),
                # retention of baseline calls
                retention_pos_3c=ret_pos3, retention_neg_3c=ret_neg3,
                retention_null_3c=ret_null3,
                retention_pos_5c=ret5[POS5],
                retention_negother_5c=ret5[NEGOTHER5],
                retention_mrnaP_protN_5c=ret5[MRPP5],
                retention_mrnaN_protP_5c=ret5[MRNP5],
                retention_null_5c=ret5[NULL5],
                # boundary bookkeeping
                n_exact_boundary=n_exact_boundary,
                n_near_boundary=n_near_boundary,
                n_neg_label_fallback=n_neg_fallback_t,
            ))

        val = dict(
            sample=sample, store=os.path.relpath(path, os.path.join(BASE, sample)),
            n_spots=n, n_pairs_total=p, n_pairs_valid=n_valid,
            krt19_index=krt19_idx, krt19_all_zero=krt19_all_zero,
            krt19_all_null=krt19_all_null,
            exact_mismatch_vs_stored_cells=exact_mismatch,
            exact_mismatch_vs_stored_frac=exact_mismatch_frac,
            tol_mismatch_vs_stored_cells=tol_mismatch,
            tol_mismatch_vs_stored_frac=tol_mismatch_frac,
            exact_mismatch_3c_vs_stored_cells=exact_mismatch_3,
            tol_mismatch_3c_vs_stored_cells=tol_mismatch_3,
            n_neg_label_fallback_t01=neg_fallback,
            maj5_baseline_match_frac=stored_maj_match,
            maj5_baseline_tie_rate=float(tie5_base.mean()),
            maj3_baseline_tie_rate=float(tie3_base.mean()),
            n_exact_boundary_t01=int((np.abs(X) == BASELINE).sum()),
            n_near_boundary_t01=int((np.abs(np.abs(X) - BASELINE) < EPS).sum()),
            n_exact_boundary_t03=int((np.abs(X) == 0.3).sum()),
            n_near_boundary_t03=int((np.abs(np.abs(X) - 0.3) < EPS).sum()),
            n_exact_boundary_t05=int((np.abs(X) == 0.5).sum()),
            n_near_boundary_t05=int((np.abs(np.abs(X) - 0.5) < EPS).sum()),
            n_exact_boundary_t07=int((np.abs(X) == 0.7).sum()),
            n_near_boundary_t07=int((np.abs(np.abs(X) - 0.7) < EPS).sum()),
        )

        return dict(sample=sample, rows=rows, val=val,
                    pair_ag3=pair_ag3, pair_ag5=pair_ag5,
                    pair_nonnull3=pair_nonnull3,
                    pair_nonnull5=pair_nonnull5,
                    pair_frac3=pair_frac3, pair_frac5=pair_frac5)
    except Exception:
        return dict(sample=sample, error=traceback.format_exc(), rows=[],
                    val=None, pair_ag3=None, pair_ag5=None,
                    pair_nonnull3=None, pair_nonnull5=None,
                    pair_frac3=None, pair_frac5=None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(LOGS, exist_ok=True)

    samples = sorted(
        s for s in os.listdir(BASE)
        if os.path.isdir(os.path.join(BASE, s))
        and find_store(s) is not None
    )
    if args.limit:
        samples = samples[: args.limit]
    print(f"[{time.strftime('%H:%M:%S')}] samples with a correlation store: "
          f"{len(samples)}", flush=True)

    t0 = time.time()
    all_rows, all_val, arrs, errors = [], [], {}, []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, res in enumerate(ex.map(process_sample, samples, chunksize=4), 1):
            if res.get("error"):
                errors.append((res["sample"], res["error"]))
                print(f"ERROR {res['sample']}:\n{res['error']}",
                      file=sys.stderr, flush=True)
            else:
                all_rows.extend(res["rows"])
                all_val.append(res["val"])
                arrs[res["sample"]] = (
                    res["pair_ag3"], res["pair_ag5"],
                    res["pair_nonnull3"], res["pair_nonnull5"],
                    res["pair_frac3"], res["pair_frac5"])
            if i % 50 == 0 or i == len(samples):
                print(f"[{time.strftime('%H:%M:%S')}] {i}/{len(samples)} "
                      f"({time.time()-t0:.1f}s)", flush=True)

    if errors:
        with open(os.path.join(LOGS, "compute_errors.txt"), "w") as fh:
            for s, tb in errors:
                fh.write(f"=== {s} ===\n{tb}\n")
        print(f"{len(errors)} samples failed", file=sys.stderr)

    metrics = pd.DataFrame(all_rows)
    metrics.to_csv(os.path.join(RESULTS, "per_sample_threshold_metrics.csv"),
                   index=False)
    val = pd.DataFrame(all_val)
    val.to_csv(os.path.join(RESULTS, "validation_checks.csv"), index=False)
    print("wrote per_sample_threshold_metrics.csv", metrics.shape,
          "validation_checks.csv", val.shape, flush=True)

    if not arrs:
        raise SystemExit("no samples processed successfully")

    ok = [s for s in samples if s in arrs]
    meta = pd.DataFrame({"sample": ok})
    meta.to_csv(os.path.join(RESULTS, "cohort_manifest.csv"), index=False)

    def stack(i):
        return np.stack([arrs[s][i] for s in ok]).astype(np.float32)

    var = None
    g0 = zarr.open_group(find_store(ok[0]), mode="r")
    var = np.array([str(v) for v in g0["var"]["_index"][:]])

    np.savez_compressed(
        os.path.join(RESULTS, "per_pair_arrays.npz"),
        samples=np.array(ok), pairs=var,
        thresholds=np.array(THRESHOLDS),
        agreement_3c=stack(0), agreement_5c=stack(1),
        nonnull_3c=stack(2), nonnull_5c=stack(3),
        frac_3c=stack(4), frac_5c=stack(5),
    )
    print("wrote per_pair_arrays.npz", flush=True)
    print(f"[{time.strftime('%H:%M:%S')}] done in {time.time()-t0:.1f}s",
          flush=True)


if __name__ == "__main__":
    main()
