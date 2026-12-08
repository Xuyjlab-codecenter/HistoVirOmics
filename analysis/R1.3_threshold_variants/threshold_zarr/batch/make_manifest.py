#!/usr/bin/env python3
"""Aggregate per-sample verification results into a cohort manifest."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from datetime import datetime, timezone

import numpy as np

THRESHOLDS = ("0.1", "0.3", "0.5", "0.7")
CLASSES = (
    "Positive correlation",
    "mRNA+ protein-",
    "mRNA- protein+",
    "Negative correlation (other)",
    "Null correlation",
)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def du_bytes(path: str, apparent: bool) -> int:
    cmd = ["du", "-sb", path] if apparent else ["du", "-s", "--block-size=1", path]
    out = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return int(out.stdout.split()[0])


def stats(values) -> dict | None:
    a = np.asarray([v for v in values if v is not None], dtype=float)
    if a.size == 0:
        return None
    return {
        "n": int(a.size),
        "min": float(np.min(a)),
        "q1": float(np.percentile(a, 25)),
        "median": float(np.median(a)),
        "q3": float(np.percentile(a, 75)),
        "max": float(np.max(a)),
        "mean": float(np.mean(a)),
    }


def robust_outliers(samples, values, k=5.0):
    pairs = [(s, float(v)) for s, v in zip(samples, values) if v is not None]
    if len(pairs) < 10:
        return []
    vals = np.asarray([v for _s, v in pairs], dtype=float)
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    if mad > 0:
        scale = 1.4826 * mad
    else:
        q1, q3 = np.percentile(vals, [25, 75])
        scale = float(q3 - q1) / 1.349 if q3 > q1 else 0.0
    if scale <= 0:
        return []
    out = []
    for s, v in pairs:
        z = (v - med) / scale
        if abs(z) > k:
            out.append({"sample": s, "value": v, "robust_z": round(z, 3)})
    out.sort(key=lambda r: -abs(r["robust_z"]))
    return out


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-list", required=True)
    ap.add_argument("--sizes-json", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--reports-root", required=True)
    ap.add_argument("--timing-json", required=True)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    with open(args.sample_list) as fh:
        samples = [ln.strip() for ln in fh if ln.strip() and not ln.startswith("#")]
    with open(args.sizes_json) as fh:
        sizes = {r["sample"]: int(r["n_obs"]) for r in json.load(fh)}

    per_dir = os.path.join(args.reports_root, "per_sample")
    raw_dir = os.path.join(args.reports_root, "raw")

    statuses = {}
    missing_status = []
    for s in samples:
        p = os.path.join(per_dir, s + ".json")
        if not os.path.isfile(p):
            missing_status.append(s)
            continue
        try:
            with open(p) as fh:
                statuses[s] = json.load(fh)
        except Exception as exc:
            missing_status.append(s)
            statuses.setdefault("__parse_errors__", []).append(f"{s}: {exc!r}")

    ok_samples = [s for s in samples if s in statuses and statuses[s].get("ok") is True]
    fail_samples = [s for s in samples if s in statuses and statuses[s].get("ok") is not True]

    failures = []
    for s in fail_samples:
        failures.append(
            {
                "sample": s,
                "shard": statuses[s].get("shard"),
                "reasons": statuses[s].get("failures") or ["unspecified"],
            }
        )
    for s in missing_status:
        failures.append({"sample": s, "shard": None, "reasons": ["missing per-sample result"]})

    shard_summaries = []
    skipped_total = 0
    for i in range(64):
        p = os.path.join(args.reports_root, f"shard_{i}_summary.json")
        if not os.path.isfile(p):
            continue
        try:
            with open(p) as fh:
                js = json.load(fh)
            shard_summaries.append(
                {
                    "shard_id": js.get("shard_id"),
                    "n_assigned": js.get("n_assigned"),
                    "n_ok": js.get("n_ok"),
                    "n_failed": js.get("n_failed"),
                    "n_skipped_complete_verified": js.get("n_skipped_complete_verified"),
                    "seconds": js.get("seconds"),
                    "builder_exit": js.get("builder_exit"),
                    "failed": js.get("failed"),
                }
            )
            skipped_total += int(js.get("n_skipped_complete_verified") or 0)
        except Exception:
            pass

    timing = {}
    if os.path.isfile(args.timing_json):
        try:
            with open(args.timing_json) as fh:
                timing = json.load(fh)
        except Exception:
            pass

    # ---- per-threshold cohort aggregates ----
    per_threshold = {}
    for t in THRESHOLDS:
        totals = {c: 0 for c in CLASSES}
        nonnull = 0
        total_cells = 0
        sample_nonnull_fracs = []
        sample_bytes = 0
        sample_class_fracs = []
        for s in ok_samples:
            e = (statuses[s].get("thresholds") or {}).get(t) or {}
            cc = e.get("class_counts") or {}
            n = int(e.get("n_obs") or statuses[s].get("n_obs") or 0)
            cells = n * 53
            total_cells += cells
            for c in CLASSES:
                totals[c] += int(cc.get(c, 0))
            nn = int(e.get("non_null_calls") or 0)
            nonnull += nn
            if cells:
                sample_nonnull_fracs.append(nn / cells)
            if e.get("class_fractions"):
                sample_class_fracs.append(e["class_fractions"])
            sample_bytes += int(e.get("store_apparent_bytes") or 0)
        overall = {c: (totals[c] / total_cells if total_cells else None) for c in CLASSES}
        med_class = {}
        for c in CLASSES:
            vals = [cf.get(c) for cf in sample_class_fracs if cf.get(c) is not None]
            st = stats(vals)
            med_class[c] = (
                {"median": st["median"], "q1": st["q1"], "q3": st["q3"]} if st else None
            )
        per_threshold[t] = {
            "total_non_null_calls": nonnull,
            "total_cells": total_cells,
            "non_null_fraction_overall": (nonnull / total_cells if total_cells else None),
            "class_counts_total": totals,
            "class_fractions_overall": overall,
            "per_sample_class_fraction": med_class,
            "per_sample_non_null_fraction": stats(sample_nonnull_fracs),
            "store_apparent_bytes_total": sample_bytes,
        }

    # ---- t=0.1 vs old ----
    fracs, mc_fracs, mm_abs = [], [], []
    samples_with_frac = []
    for s in ok_samples:
        e = (statuses[s].get("thresholds") or {}).get("0.1") or {}
        f = e.get("t01_label_mismatch_fraction")
        if f is None:
            continue
        samples_with_frac.append(s)
        fracs.append(float(f))
        if e.get("t01_majority_class_mismatch_fraction") is not None:
            mc_fracs.append(float(e["t01_majority_class_mismatch_fraction"]))
        if e.get("t01_max_abs_r_minus_01") is not None:
            mm_abs.append(float(e["t01_max_abs_r_minus_01"]))
    t01 = {
        "n_samples": len(samples_with_frac),
        "label_mismatch_fraction": stats(fracs),
        "majority_class_mismatch_fraction": stats(mc_fracs),
        "max_abs_r_minus_01_max": max(mm_abs) if mm_abs else None,
        "n_zero_label_mismatch": int(sum(1 for v in fracs if v == 0.0)),
        "n_gt_10pct_label_mismatch": int(sum(1 for v in fracs if v > 0.10)),
    }

    # ---- anomalies ----
    flagged = []
    for s in ok_samples:
        a = statuses[s].get("anomalies") or []
        if a:
            flagged.append({"sample": s, "anomalies": a, "n_obs": sizes.get(s)})

    # t=0.1 vs old is bimodal by store-generation convention: 190 old stores
    # already used a float64/tolerance rule (0 mismatches) and 817 used the
    # exact-float32 rule (~2.5% boundary shifts). Only look for outliers inside
    # the nonzero boundary-shift group.
    nz = [(s, v) for s, v in zip(samples_with_frac, fracs) if v > 0]
    nz_samples = [s for s, _v in nz]
    nz_fracs = [v for _s, v in nz]

    # bytes/spot varies with source obsm dimensionality, not with build quality
    bps_pairs = [
        (s, statuses[s].get("store_apparent_bytes_total") / sizes[s])
        for s in ok_samples
        if sizes.get(s)
    ]
    bps_vals = [v for _s, v in bps_pairs]
    bps_stats = stats(bps_vals)

    orphan_path = os.path.join(args.reports_root, "source_orphan_chunks.json")
    orphan_samples = {}
    orphan_summary = None
    if os.path.isfile(orphan_path):
        try:
            with open(orphan_path) as fh:
                oj = json.load(fh)
            orphan_samples = oj.get("samples") or {}
            orphan_summary = {
                "n_samples_with_stale_chunks": oj.get(
                    "n_samples_with_stale_chunks"
                ),
                "total_stale_files_in_source_stores": oj.get("total_stale_files"),
                "total_stale_bytes_in_source_stores": oj.get("total_stale_bytes"),
                "groups_scanned": oj.get("groups_scanned"),
                "note": "Orphan chunk files in the source stores' X/obsm/obsp "
                "arrays (beyond the live ceil(shape/chunks) grid). zarr never "
                "reads them; the builder copies non-label arrays byte-identically, "
                "so all four threshold stores inherit them. Apparent staging size "
                "is therefore ~4x this amount, while reflink shares the physical "
                "extents. Not a build anomaly.",
            }
        except Exception as exc:
            orphan_summary = {"error": repr(exc)}

    obsm_dims = {}
    for s in ok_samples:
        st01 = os.path.join(
            args.out_root, s, "geneXprotein", "gene_protein_correlations_0.1.zarr"
        )
        dims = {}
        for key in ("X_pca", "X_hvg", "spatial", "segmentations"):
            zp = os.path.join(st01, "obsm", key, ".zarray")
            if os.path.isfile(zp):
                try:
                    with open(zp) as fh:
                        zz = json.load(fh)
                    dims[key] = list(zz.get("shape") or [])
                except Exception:
                    pass
        obsm_dims[s] = dims
    top_size = []
    for s, v in sorted(bps_pairs, key=lambda x: -x[1])[:8]:
        d = obsm_dims.get(s) or {}
        orphan = orphan_samples.get(s) or {}
        top_size.append(
            {
                "sample": s,
                "n_obs": sizes.get(s),
                "bytes_per_spot": round(v, 1),
                "n_pcs": (d.get("X_pca") or [None, None])[1],
                "n_hvg": (d.get("X_hvg") or [None, None])[1],
                "source_stale_files": orphan.get("stale_files"),
                "source_stale_bytes": orphan.get("stale_bytes"),
            }
        )

    cohort_outliers = {
        "t01_label_mismatch_fraction_nonzero_group": robust_outliers(
            nz_samples, nz_fracs
        ),
        "non_null_fraction_0.1": robust_outliers(
            ok_samples,
            [
                ((statuses[s].get("thresholds") or {}).get("0.1") or {}).get(
                    "non_null_fraction"
                )
                for s in ok_samples
            ],
        ),
    }
    anomalies_out = {
        "n_samples_with_per_sample_flags": len(flagged),
        "per_sample_flags": flagged,
        "known_store_writer_split": {
            "n_t01_zero_mismatch": t01["n_zero_label_mismatch"],
            "n_t01_nonzero_mismatch": len(nz),
            "note": "Old stores split by writer convention: 190 already used a "
            "float64/1e-6 tolerance rule (0 changes at t=0.1); the other 817 "
            "used exact float32 comparison and shift ~2.1-3.2% of pair cells "
            "at the +/-0.1 float32 boundary. Documented in BATCH_READINESS.md; "
            "not a data anomaly.",
        },
        "store_size_heterogeneity": {
            "bytes_per_spot": bps_stats,
            "top_samples": top_size,
            "source_orphan_chunks": orphan_summary,
            "note": "Four-store apparent bytes per spot varies ~4.6x (5.46-24.9 "
            "KB/spot). The variation is driven by orphan chunk files present in "
            "the source stores' obsm/obsp arrays beyond the live chunk grid "
            "(e.g. MEND10 X_hvg has 32 chunk files for a 4-chunk live grid); zarr "
            "never reads them and the builder copies non-label arrays "
            "byte-identically, so every threshold store inherits them. This is "
            "inherited source-store heterogeneity, not a build anomaly.",
        },
        "cohort_outliers": cohort_outliers,
        "notes": {
            "n_t01_identical_to_old": t01["n_zero_label_mismatch"],
            "n_t01_mismatch_gt_10pct": t01["n_gt_10pct_label_mismatch"],
        },
    }

    # ---- disk ----
    disk = {
        "staging_root": args.out_root,
        "apparent_bytes_du": None,
        "allocated_bytes_du": None,
        "sum_per_store_apparent_bytes": int(
            sum(
                int(statuses[s].get("store_apparent_bytes_total") or 0)
                for s in ok_samples
            )
        ),
        "df_before": timing.get("df_before"),
        "df_after": timing.get("df_after"),
        "df_used_delta_bytes": timing.get("df_used_delta_bytes"),
    }
    try:
        disk["apparent_bytes_du"] = du_bytes(args.out_root, apparent=True)
        disk["allocated_bytes_du"] = du_bytes(args.out_root, apparent=False)
    except Exception as exc:
        disk["du_error"] = repr(exc)

    # ---- environment ----
    env = {"python": sys.version.split()[0]}
    try:
        from importlib.metadata import version

        for pkg in ("anndata", "zarr", "numcodecs", "numpy", "pandas", "scipy"):
            try:
                env[pkg] = version(pkg)
            except Exception:
                pass
    except Exception:
        pass

    # ---- per-sample table ----
    rows = []
    for s in samples:
        st = statuses.get(s) or {}
        e01 = (st.get("thresholds") or {}).get("0.1") or {}
        row = {
            "sample": s,
            "ok": bool(st.get("ok")),
            "shard": st.get("shard"),
            "n_obs": sizes.get(s),
            "spots": sizes.get(s),
            "store_apparent_bytes": st.get("store_apparent_bytes_total"),
            "n_pcs": ((obsm_dims.get(s) or {}).get("X_pca") or [None, None])[1],
            "n_hvg": ((obsm_dims.get(s) or {}).get("X_hvg") or [None, None])[1],
            "t01_label_mismatches": e01.get("t01_label_mismatches"),
            "t01_label_mismatch_fraction": e01.get("t01_label_mismatch_fraction"),
            "t01_majority_class_mismatches": e01.get("t01_majority_class_mismatches"),
            "majority_class_mismatch_fraction": e01.get(
                "t01_majority_class_mismatch_fraction"
            ),
        }
        for t in THRESHOLDS:
            e = (st.get("thresholds") or {}).get(t) or {}
            row[f"non_null_calls_{t}"] = e.get("non_null_calls")
            row[f"non_null_fraction_{t}"] = e.get("non_null_fraction")
        row["n_anomalies"] = len(st.get("anomalies") or [])
        row["failure"] = "; ".join(st.get("failures") or [])
        rows.append(row)
    csv_path = os.path.join(args.reports_root, "cohort_per_sample.csv")
    if rows:
        with open(csv_path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    manifest = {
        "generated_utc": now_iso(),
        "cohort": {
            "n_requested": len(samples),
            "n_ok": len(ok_samples),
            "n_failed": len(failures),
            "n_skipped_complete_verified": skipped_total,
            "n_per_sample_results": len(statuses),
            "n_missing_results": len(missing_status),
            "total_spots_requested": int(sum(sizes.get(s, 0) for s in samples)),
            "total_spots_ok": int(sum(sizes.get(s, 0) for s in ok_samples)),
            "n_stores_expected": len(samples) * 4,
            "n_stores_verified": len(ok_samples) * 4,
        },
        "paths": {
            "source_root": "/path/to/histoviriomics/slices",
            "staging_out_root": args.out_root,
            "reports_root": args.reports_root,
            "per_sample_json": per_dir,
            "raw_verify_json": raw_dir,
            "per_sample_csv": csv_path,
            "builder": os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "scripts",
                "build_threshold_zarr.py",
            ),
            "verifier": os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "scripts",
                "verify_threshold_zarr.py",
            ),
        },
        "environment": env,
        "timing": timing,
        "disk": disk,
        "verification_criteria": [
            "4 stores per sample at thresholds 0.1/0.3/0.5/0.7",
            "zarr v2 node set, shapes, dtypes, chunks, compressors, attrs identical to old",
            "every non-label file SHA-256 identical to old",
            "label .zarray/.zattrs metadata identical to old",
            "labels recomputed from X (float64, 1e-6 rule): 0 mismatches",
            "majority_class recomputed (pandas value_counts idxmax): 0 mismatches",
            "no empty/out-of-vocabulary labels; 0 negative-direction fallbacks",
            "t=0.1 differences vs old confined to float32 +/-0.1 boundary cells, all -> Null",
            "obs/clusters identical; AnnData read_zarr shape/names/X/spatial OK",
            "Vitessce keys present, obsm/spatial finite",
            "t=0.1 non-null calls cross-checked from X",
        ],
        "per_threshold": per_threshold,
        "t01_vs_old": t01,
        "anomalies": anomalies_out,
        "shards": shard_summaries,
        "failures": failures,
        "samples": rows,
    }
    out_path = os.path.join(args.reports_root, "cohort_manifest.json")
    tmp = out_path + f".tmp.{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(manifest, fh, indent=2)
    os.replace(tmp, out_path)
    print(json.dumps(
        {
            "cohort_manifest": out_path,
            "n_requested": len(samples),
            "n_ok": len(ok_samples),
            "n_failed": len(failures),
            "n_skipped": skipped_total,
            "wall_hours": timing.get("wall_hours"),
            "staging_du_apparent_bytes": disk.get("apparent_bytes_du"),
            "staging_du_allocated_bytes": disk.get("allocated_bytes_du"),
            "df_used_delta_bytes": disk.get("df_used_delta_bytes"),
            "n_anomalies": len(flagged),
            "t01_median_mismatch_fraction": (t01.get("label_mismatch_fraction") or {}).get("median"),
        },
        indent=2,
    ))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
