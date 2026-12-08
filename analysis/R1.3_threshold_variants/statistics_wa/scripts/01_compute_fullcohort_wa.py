#!/usr/bin/env python
"""R1.3 WA threshold-variant statistics -- full cohort (1,007 samples).

EXPLORATORY ONLY.  The geneXprotein_wa stores implement the Plan-A v2
morphology-Wasserstein (W) neighbourhood local Spearman r.  That metric
failed its pre-registered reliability gate G1 (split-half noise 0.63-0.99 vs
target < 0.20; distance-rank-matched control matches/beats W), so every table
and figure produced here is exploratory and must not be presented as
confirmatory.

For every sample read the four threshold-specific stores

    /path/to/histoviriomics/slices_wa_staging/<sample>/geneXprotein_wa/
        gene_protein_correlations_wa_<t>.zarr        t = 0.1, 0.3, 0.5, 0.7

X is threshold-independent (v2 morphology-W local Spearman r, (n,53) float32);
each store carries the per-pair five-class labels recomputed at its own
threshold with the R1.3 production rule

    r >  t + 1e-6          -> Positive
    r < -t - 1e-6          -> t=0.1 directional subclass
                              (mRNA+ protein- / mRNA- protein+ / Negative other)
    otherwise              -> Null

and the store-level `majority_class` (pandas value_counts idxmax per spot).
PanCK*KRT19 is kept as the 53rd column but excluded from biological metrics
(KRT19 is absent from the 15,414-gene panel; r == 0 in every sample).

All labels are taken from the stores (canonical).  Labels are additionally
recomputed from X + the t=0.1 directional subclasses as a QC check; a
mismatch would indicate a store/threshold inconsistency.

Outputs (results/):
  per_sample_threshold_metrics.csv  4 rows/sample, all metrics
  validation_checks.csv             per-sample store/label QC
  per_pair_arrays.npz               per-sample x pair x threshold arrays
  cohort_manifest.csv               successful samples + spot counts
  majority_transitions.npz          per-sample 3c/5c majority transitions

Usage:
    python 01_compute_fullcohort_wa.py [--workers 24] [--limit N]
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

BASE = "/path/to/histoviriomics/slices_wa_staging"
ROOT = "/path/to/histoviriomics/analysis/R1.3_threshold_variants/statistics_wa"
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
MAP5TO3 = np.array([POS3, NEG3, NULL3, NEG3, NEG3], dtype=np.int8)
MISSING_PAIR = "PanCK*KRT19"

MAJ_CLASS_NAMES = ["Positive", "Negative (other)", "Null",
                   "mRNA+ protein-", "mRNA- protein+"]


def encode_labels(arr, classes):
    out = np.full(arr.shape, -1, dtype=np.int8)
    for k, c in enumerate(classes):
        out[arr == c] = k
    return out


def majority_codes(codes, n_classes):
    """Plurality class per row, tie-break = first appearance in the row."""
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


def labels5(X, t, dir_codes, eps=EPS):
    c = np.full(X.shape, NULL5, dtype=np.int8)
    c[X > t + eps] = POS5
    neg = X < -t - eps
    c[neg] = dir_codes[neg]
    bad = neg & ~np.isin(dir_codes, [NEGOTHER5, MRPP5, MRNP5])
    if bad.any():
        c[bad] = NEGOTHER5
    return c, int(bad.sum())


def store_path(sample, t):
    return os.path.join(BASE, sample, "geneXprotein_wa",
                        "gene_protein_correlations_wa_%g.zarr" % t)


def read_store(sample, t):
    """Read X (float64), var and encoded per-pair + majority labels."""
    path = store_path(sample, t)
    g = zarr.open_group(path, mode="r")
    X = np.asarray(g["X"][:], dtype=np.float64)
    var = [str(v) for v in g["var"]["_index"][:]]
    n, p = X.shape
    codes = np.empty((n, p), dtype=np.int8)
    for j, v in enumerate(var):
        col = v.replace("*", "_star_")
        codes[:, j] = encode_labels(np.asarray(g["obs"][col][:]), CLASSES5)
    if (codes < 0).any():
        raise ValueError("unknown five-class label encountered at t=%g" % t)
    maj = encode_labels(np.asarray(g["obs"]["majority_class"][:]), CLASSES5)
    if (maj < 0).any():
        raise ValueError("unknown majority_class label encountered at t=%g" % t)
    del g
    return X, var, codes, maj


def process_sample(sample):
    try:
        # --------------- read all four stores (X must be shared) -------------
        Xs, codes_all, maj_all, var_ref = [], [], [], None
        for t in THRESHOLDS:
            X, var, codes, maj = read_store(sample, t)
            if var_ref is None:
                var_ref = var
            elif var != var_ref:
                raise ValueError("var index differs between threshold stores")
            Xs.append(X)
            codes_all.append(codes)
            maj_all.append(maj)
        X = Xs[0]
        x_identical = all(np.array_equal(X, Xt) for Xt in Xs[1:])
        x_max_absdiff = max(float(np.max(np.abs(X - Xt))) for Xt in Xs[1:])
        n, p = X.shape

        var = var_ref
        krt19_idx = var.index(MISSING_PAIR) if MISSING_PAIR in var else -1
        valid = np.ones(p, dtype=bool)
        if krt19_idx >= 0:
            valid[krt19_idx] = False
        n_valid = int(valid.sum())
        krt19_all_zero = bool(krt19_idx >= 0 and
                              np.all(X[:, krt19_idx] == 0.0))
        krt19_all_null = bool(krt19_idx >= 0 and
                              np.all(codes_all[0][:, krt19_idx] == NULL5))

        codes01 = codes_all[0]          # canonical t=0.1 labels + subclasses
        maj01 = maj_all[0]              # canonical stored majority
        c3_base = MAP5TO3[codes01]
        maj3_base, tie3_base = majority_codes(c3_base, 3)

        rows = []
        pair_ag3 = np.full((len(THRESHOLDS), p), np.nan, dtype=np.float32)
        pair_ag5 = np.full((len(THRESHOLDS), p), np.nan, dtype=np.float32)
        pair_nonnull3 = np.full((len(THRESHOLDS), p), np.nan, dtype=np.float32)
        pair_nonnull5 = np.full((len(THRESHOLDS), p), np.nan, dtype=np.float32)
        pair_frac3 = np.full((len(THRESHOLDS), p, 3), np.nan, dtype=np.float32)
        pair_frac5 = np.full((len(THRESHOLDS), p, 5), np.nan, dtype=np.float32)
        trans3 = np.zeros((len(THRESHOLDS), 3, 3), dtype=np.int32)
        trans5 = np.zeros((len(THRESHOLDS), 5, 5), dtype=np.int32)

        for ti, t in enumerate(THRESHOLDS):
            c5 = codes_all[ti]          # canonical stored labels
            maj5 = maj_all[ti]          # canonical stored majority_class
            c3 = MAP5TO3[c5]

            # QC: recompute from X + t=0.1 directional subclasses
            c5_re, n_neg_fallback = labels5(X, t, codes01)
            n_label_mismatch = int((c5_re != c5).sum())

            fr3 = np.array([(c3[:, valid] == k).mean() for k in range(3)])
            fr3_all = np.array([(c3 == k).mean() for k in range(3)])
            fr5 = np.array([(c5[:, valid] == k).mean() for k in range(5)])
            fr5_all_null = float((c5 == NULL5).mean())

            n_nonnull3 = int((c3[:, valid] != NULL3).sum())
            n_pos3 = int((c3[:, valid] == POS3).sum())
            n_neg3 = int((c3[:, valid] == NEG3).sum())
            denom = float(n * n_valid)
            n_nonnull5 = int((c5[:, valid] != NULL5).sum())
            n_nonnull5_all = int((c5 != NULL5).sum())

            maj3, tie3 = majority_codes(c3, 3)
            maj5_re, tie5 = majority_codes(c5, 5)
            maj3_change = float((maj3 != maj3_base).mean())
            maj5_change = float((maj5 != maj01).mean())
            maj5_change_re = float((maj5_re != majority_codes(
                codes01, 5)[0]).mean())
            stored_maj_match = float((maj5_re == maj5).mean())

            # stored majority distribution (5-class and 3-class collapsed)
            maj5_counts = np.bincount(maj5, minlength=5) / float(n)
            maj3_counts = np.bincount(MAP5TO3[maj5], minlength=3) / float(n)

            ag3 = c3[:, valid] == c3_base[:, valid]
            ag5 = c5[:, valid] == codes01[:, valid]
            pair_ag3[ti, :] = (c3 == c3_base).mean(axis=0)
            pair_ag5[ti, :] = (c5 == codes01).mean(axis=0)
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
                bk = codes01[:, valid] == k
                ret5.append(float((c5[:, valid][bk] == k).mean())
                            if bk.any() else np.nan)

            n_exact_boundary = int((np.abs(X) == t).sum())
            n_near_boundary = int((np.abs(np.abs(X) - t) < EPS).sum())

            # majority transitions (5-class stored, 3-class from labels)
            trans3[ti] = np.bincount(maj3_base.astype(np.int64) * 3 + maj3,
                                     minlength=9).reshape(3, 3)
            trans5[ti] = np.bincount(maj01.astype(np.int64) * 5 + maj5,
                                     minlength=25).reshape(5, 5)

            rows.append(dict(
                sample=sample,
                store=os.path.relpath(store_path(sample, t),
                                      os.path.join(BASE, sample)),
                n_spots=n, n_pairs_total=p, n_pairs_valid=n_valid,
                threshold=t,
                role=("baseline" if t == BASELINE else "above_materialised"),
                five_class_available=True,
                # 3-class fractions (valid 52 pairs)
                frac_pos_3c=fr3[POS3], frac_neg_3c=fr3[NEG3],
                frac_null_3c=fr3[NULL3],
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
                # stored majority_class distribution (5-class + collapsed)
                maj_frac_pos_5c=maj5_counts[POS5],
                maj_frac_negother_5c=maj5_counts[NEGOTHER5],
                maj_frac_null_5c=maj5_counts[NULL5],
                maj_frac_mrnaP_protN_5c=maj5_counts[MRPP5],
                maj_frac_mrnaN_protP_5c=maj5_counts[MRNP5],
                maj_frac_pos_3c=maj3_counts[POS3],
                maj_frac_neg_3c=maj3_counts[NEG3],
                maj_frac_null_3c=maj3_counts[NULL3],
                # majority change vs t=0.10
                majority_change_3c=maj3_change,
                majority_change_5c=maj5_change,
                majority_change_5c_recomputed=maj5_change_re,
                majority_tie_rate_3c=float(tie3.mean()),
                majority_tie_rate_5c=float(tie5.mean()),
                stored_maj_match_5c=stored_maj_match,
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
                # boundary / QC bookkeeping
                n_exact_boundary=n_exact_boundary,
                n_near_boundary=n_near_boundary,
                n_neg_label_fallback=n_neg_fallback,
                n_label_mismatch_vs_stored=n_label_mismatch,
            ))

        val = dict(
            sample=sample,
            store_dir="geneXprotein_wa",
            n_spots=n, n_pairs_total=p, n_pairs_valid=n_valid,
            all_four_stores_present=True,
            x_identical_across_thresholds=bool(x_identical),
            x_max_absdiff=float(x_max_absdiff),
            krt19_index=krt19_idx,
            krt19_all_zero=krt19_all_zero,
            krt19_all_null=krt19_all_null,
            n_label_mismatch_t01=rows[0]["n_label_mismatch_vs_stored"],
            n_label_mismatch_t03=rows[1]["n_label_mismatch_vs_stored"],
            n_label_mismatch_t05=rows[2]["n_label_mismatch_vs_stored"],
            n_label_mismatch_t07=rows[3]["n_label_mismatch_vs_stored"],
            n_neg_label_fallback_t01=rows[0]["n_neg_label_fallback"],
            n_neg_label_fallback_t03=rows[1]["n_neg_label_fallback"],
            n_neg_label_fallback_t05=rows[2]["n_neg_label_fallback"],
            n_neg_label_fallback_t07=rows[3]["n_neg_label_fallback"],
            maj5_match_t01=rows[0]["stored_maj_match_5c"],
            maj5_match_t03=rows[1]["stored_maj_match_5c"],
            maj5_match_t05=rows[2]["stored_maj_match_5c"],
            maj5_match_t07=rows[3]["stored_maj_match_5c"],
            maj5_tie_rate_t01=rows[0]["majority_tie_rate_5c"],
            maj3_tie_rate_t01=rows[0]["majority_tie_rate_3c"],
            n_exact_boundary_t01=rows[0]["n_exact_boundary"],
            n_exact_boundary_t03=rows[1]["n_exact_boundary"],
            n_exact_boundary_t05=rows[2]["n_exact_boundary"],
            n_exact_boundary_t07=rows[3]["n_exact_boundary"],
            n_near_boundary_t01=rows[0]["n_near_boundary"],
            n_near_boundary_t03=rows[1]["n_near_boundary"],
            n_near_boundary_t05=rows[2]["n_near_boundary"],
            n_near_boundary_t07=rows[3]["n_near_boundary"],
        )

        return dict(sample=sample, rows=rows, val=val,
                    pair_ag3=pair_ag3, pair_ag5=pair_ag5,
                    pair_nonnull3=pair_nonnull3,
                    pair_nonnull5=pair_nonnull5,
                    pair_frac3=pair_frac3, pair_frac5=pair_frac5,
                    trans3=trans3, trans5=trans5)
    except Exception:
        return dict(sample=sample, error=traceback.format_exc(), rows=[],
                    val=None, pair_ag3=None, pair_ag5=None,
                    pair_nonnull3=None, pair_nonnull5=None,
                    pair_frac3=None, pair_frac5=None,
                    trans3=None, trans5=None)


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
        and os.path.isdir(os.path.join(BASE, s, "geneXprotein_wa"))
    )
    if args.limit:
        samples = samples[: args.limit]
    print(f"[{time.strftime('%H:%M:%S')}] samples with a geneXprotein_wa "
          f"directory: {len(samples)}", flush=True)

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
                arrs[res["sample"]] = res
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
    meta = pd.DataFrame({"sample": ok,
                         "n_spots": [arrs[s]["val"]["n_spots"] for s in ok]})
    meta.to_csv(os.path.join(RESULTS, "cohort_manifest.csv"), index=False)

    def stack(i):
        return np.stack([arrs[s][i] for s in ok]).astype(np.float32)

    g0 = zarr.open_group(store_path(ok[0], THRESHOLDS[0]), mode="r")
    var = np.array([str(v) for v in g0["var"]["_index"][:]])
    del g0

    np.savez_compressed(
        os.path.join(RESULTS, "per_pair_arrays.npz"),
        samples=np.array(ok), pairs=var,
        thresholds=np.array(THRESHOLDS),
        agreement_3c=stack("pair_ag3"), agreement_5c=stack("pair_ag5"),
        nonnull_3c=stack("pair_nonnull3"), nonnull_5c=stack("pair_nonnull5"),
        frac_3c=stack("pair_frac3"), frac_5c=stack("pair_frac5"),
    )
    np.savez_compressed(
        os.path.join(RESULTS, "majority_transitions.npz"),
        samples=np.array(ok), thresholds=np.array(THRESHOLDS),
        trans_3c=np.stack([arrs[s]["trans3"] for s in ok]).astype(np.int32),
        trans_5c=np.stack([arrs[s]["trans5"] for s in ok]).astype(np.int32),
    )
    print("wrote per_pair_arrays.npz and majority_transitions.npz", flush=True)
    print(f"[{time.strftime('%H:%M:%S')}] done in {time.time()-t0:.1f}s",
          flush=True)


if __name__ == "__main__":
    main()
