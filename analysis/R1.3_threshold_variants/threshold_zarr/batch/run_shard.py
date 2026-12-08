#!/usr/bin/env python3
"""Run one shard of the 1,007-sample four-threshold build + verification.

Per shard: build all pending samples with build_threshold_zarr.py --sample-list,
then verify each sample with verify_threshold_zarr.py and evaluate the report.

Resume: a sample is skipped when <out-root>/<sample>/geneXprotein has all four
stores AND reports/per_sample/<sample>.json exists with "ok": true.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from eval_lib import apply_x_audit, evaluate_report  # noqa: E402
from orphan_audit import audit_stale_label_chunks  # noqa: E402

THRESHOLDS = ("0.1", "0.3", "0.5", "0.7")
CLASS_NULL = "Null correlation"
PANEL_COL = "PanCK_star_KRT19"


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def stores_complete(out_root: str, sample: str) -> bool:
    d = os.path.join(out_root, sample, "geneXprotein")
    for t in THRESHOLDS:
        p = os.path.join(d, f"gene_protein_correlations_{t}.zarr")
        if not (
            os.path.isdir(p)
            and os.path.isfile(os.path.join(p, ".zgroup"))
            and os.path.isfile(os.path.join(p, "X", ".zarray"))
        ):
            return False
    return True


def complete_verified(out_root: str, per_sample_dir: str, sample: str) -> bool:
    if not stores_complete(out_root, sample):
        return False
    p = os.path.join(per_sample_dir, sample + ".json")
    if not os.path.isfile(p):
        return False
    try:
        with open(p) as fh:
            return json.load(fh).get("ok") is True
    except Exception:
        return False


def dir_apparent_bytes(path: str) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for fn in files:
            try:
                total += os.path.getsize(os.path.join(root, fn))
            except OSError:
                pass
    return total


def audit_t01_store(store_path: str) -> dict:
    """Cross-check t=0.1 labels from X and audit per-column non-null calls.

    Expected: only PanCK_star_KRT19 is all-zero / all-Null.
    """
    import numpy as np
    import zarr

    g = zarr.open_group(store_path, mode="r")
    try:
        cols = list(g["obs"].attrs["column-order"])
        cols = [c for c in cols if c not in ("majority_class", "clusters")]
        X = np.asarray(g["X"][:], dtype=np.float64)
    finally:
        store = getattr(g, "store", None)
        if store is not None and hasattr(store, "close"):
            try:
                store.close()
            except Exception:
                pass
    pos = X > (0.1 + 1e-6)
    neg = X < (-0.1 - 1e-6)
    per_col = (pos.sum(axis=0) + neg.sum(axis=0)).astype(np.int64)
    zero_cols = [c for c, n in zip(cols, per_col) if int(n) == 0]
    return {
        "n_pairs": len(cols),
        "total_non_null": int(per_col.sum()),
        "zero_non_null_columns": zero_cols,
        "pancK_non_null": int(per_col[cols.index(PANEL_COL)]) if PANEL_COL in cols else None,
        "per_column_non_null": {c: int(n) for c, n in zip(cols, per_col)},
    }


def atomic_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + f".tmp.{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=2)
    os.replace(tmp, path)


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-id", type=int, required=True)
    ap.add_argument("--nshards", type=int, required=True)
    ap.add_argument("--sample-list", required=True)
    ap.add_argument("--sizes-json", required=True)
    ap.add_argument("--source-root", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--reports-root", required=True)
    ap.add_argument("--builder", required=True)
    ap.add_argument("--verifier", required=True)
    ap.add_argument("--log-dir", required=True)
    ap.add_argument("--timeout-verify", type=int, default=1800)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(args.reports_root, exist_ok=True)
    raw_dir = os.path.join(args.reports_root, "raw")
    per_dir = os.path.join(args.reports_root, "per_sample")
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(per_dir, exist_ok=True)

    log_path = os.path.join(args.log_dir, f"shard_{args.shard_id}.log")
    lf = open(log_path, "w")

    def log(msg: str) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] shard{args.shard_id}: {msg}"
        print(line, flush=True)
        lf.write(line + "\n")
        lf.flush()

    t_start = time.time()
    started = now_iso()
    ok_list, failed, skipped = [], [], []
    mine = []
    builder_exit = None
    builder_summary_path = None

    try:
        with open(args.sample_list) as fh:
            all_samples = [ln.strip() for ln in fh if ln.strip() and not ln.startswith("#")]
        with open(args.sizes_json) as fh:
            sizes = {r["sample"]: int(r["n_obs"]) for r in json.load(fh)}
        missing_sizes = [s for s in all_samples if s not in sizes]
        if missing_sizes:
            raise RuntimeError(f"missing sizes for {len(missing_sizes)} samples")

        # balance shards: largest samples first, round-robin
        order = sorted(all_samples, key=lambda s: (-sizes[s], s))
        mine = [s for i, s in enumerate(order) if i % args.nshards == args.shard_id]

        for s in mine:
            if complete_verified(args.out_root, per_dir, s):
                skipped.append(s)
        skipped_set = set(skipped)
        pending = [s for s in mine if s not in skipped_set]

        log(
            f"{len(mine)} samples assigned; {len(skipped)} already complete+verified; "
            f"{len(pending)} pending; total spots={sum(sizes[s] for s in mine)}"
        )

        # ---------- build ----------
        build_ok, build_fail = set(), {}
        if pending:
            shard_dir = os.path.join(os.path.dirname(args.sample_list), "shards")
            os.makedirs(shard_dir, exist_ok=True)
            pending_path = os.path.join(shard_dir, f"shard_{args.shard_id}_pending.txt")
            with open(pending_path, "w") as fh:
                fh.write("\n".join(pending) + "\n")
            builder_summary_path = os.path.join(
                args.reports_root, f"build_shard_{args.shard_id}.json"
            )
            cmd = [
                sys.executable,
                args.builder,
                "--sample-list",
                pending_path,
                "--out-root",
                args.out_root,
                "--source-root",
                args.source_root,
                "--summary-json",
                builder_summary_path,
            ]
            log(f"builder start: {len(pending)} samples -> {args.out_root}")
            t_build = time.time()
            builder_exit = subprocess.run(
                cmd, stdout=lf, stderr=subprocess.STDOUT
            ).returncode
            log(
                f"builder done exit={builder_exit} in {time.time() - t_build:.1f}s"
            )
            summary = {}
            if os.path.isfile(builder_summary_path):
                try:
                    with open(builder_summary_path) as fh:
                        summary = json.load(fh)
                except Exception as exc:
                    log(f"WARNING: cannot parse builder summary: {exc!r}")
            else:
                log("WARNING: builder summary missing")
            build_ok = {
                r["sample"] for r in summary.get("samples", []) if isinstance(r, dict)
            }
            build_fail = {
                f["sample"]: str(f.get("error", "unknown"))
                for f in summary.get("failures", [])
                if isinstance(f, dict) and "sample" in f
            }
            log(
                f"builder summary: ok={len(build_ok)} failed={len(build_fail)} "
                f"requested={summary.get('n_samples_requested')}"
            )

        # ---------- verify ----------
        for idx, s in enumerate(mine, 1):
            if s in skipped_set:
                continue
            status = {
                "sample": s,
                "shard": args.shard_id,
                "generated_utc": now_iso(),
                "ok": False,
                "failures": [],
                "anomalies": [],
                "notes": [],
                "n_obs": sizes[s],
                "n_pairs": None,
                "n_thresholds": 0,
                "stores": {},
                "store_apparent_bytes_total": 0,
                "thresholds": {},
                "verify_report": None,
            }
            fail_reason = None
            if s in build_fail:
                fail_reason = f"build failed: {build_fail[s]}"
            elif not stores_complete(args.out_root, s):
                fail_reason = (
                    f"build incomplete: fewer than 4 threshold stores after builder"
                    f" (builder exit={builder_exit})"
                )
            if fail_reason:
                status["failures"] = [fail_reason]
                atomic_json(os.path.join(per_dir, s + ".json"), status)
                failed.append({"sample": s, "reason": fail_reason})
                log(f"[{idx}/{len(mine)}] {s}: FAILED {fail_reason}")
                continue

            new_root = os.path.join(args.out_root, s, "geneXprotein")
            old_store = os.path.join(
                args.source_root, s, "geneXprotein", "gene_protein_correlations.zarr"
            )
            raw_path = os.path.join(raw_dir, s + ".json")
            cmd = [
                sys.executable,
                args.verifier,
                "--sample",
                s,
                "--old",
                old_store,
                "--new-root",
                new_root,
                "--json-out",
                raw_path,
            ]
            t_v = time.time()
            try:
                vrc = subprocess.run(
                    cmd,
                    stdout=lf,
                    stderr=subprocess.STDOUT,
                    timeout=args.timeout_verify,
                ).returncode
            except subprocess.TimeoutExpired:
                vrc = "timeout"
            except Exception as exc:
                vrc = f"spawn-error: {exc!r}"
            vsec = time.time() - t_v

            if vrc != 0 or not os.path.isfile(raw_path):
                fail_reason = f"verifier failed (exit={vrc}, {vsec:.1f}s)"
                status["failures"] = [fail_reason]
                atomic_json(os.path.join(per_dir, s + ".json"), status)
                failed.append({"sample": s, "reason": fail_reason})
                log(f"[{idx}/{len(mine)}] {s}: FAILED {fail_reason}")
                continue

            try:
                with open(raw_path) as fh:
                    report = json.load(fh)
                orphan_audits = {}
                for st in report.get("stores", []):
                    ns = st.get("node_set") or {}
                    if not ns.get("identical") and not ns.get("extra_in_new"):
                        ttag = f"{float(st['threshold']):.1f}"
                        orphan_audits[ttag] = audit_stale_label_chunks(
                            old_store, st.get("new_path")
                        )
                ev = evaluate_report(report, orphan_audits=orphan_audits)
            except Exception as exc:
                fail_reason = f"verifier report unreadable: {exc!r}"
                status["failures"] = [fail_reason]
                atomic_json(os.path.join(per_dir, s + ".json"), status)
                failed.append({"sample": s, "reason": fail_reason})
                log(f"[{idx}/{len(mine)}] {s}: FAILED {fail_reason}")
                continue

            try:
                audit = audit_t01_store(
                    os.path.join(new_root, "gene_protein_correlations_0.1.zarr")
                )
                status["audit"] = {
                    "t01_total_non_null": audit["total_non_null"],
                    "pancK_non_null": audit["pancK_non_null"],
                    "zero_non_null_columns": audit["zero_non_null_columns"],
                    "per_column_non_null": audit["per_column_non_null"],
                }
                apply_x_audit(ev, audit)
            except Exception as exc:
                ev["failures"].append(f"t=0.1 audit failed: {exc!r}")
                ev["ok"] = False
            if orphan_audits:
                status["orphan_chunk_audits"] = orphan_audits

            for t in THRESHOLDS:
                p = os.path.join(new_root, f"gene_protein_correlations_{t}.zarr")
                b = dir_apparent_bytes(p)
                status["stores"][t] = {"apparent_bytes": b}
                if t in (ev["thresholds"] or {}):
                    ev["thresholds"][t]["store_apparent_bytes"] = b
            status["store_apparent_bytes_total"] = sum(
                v["apparent_bytes"] for v in status["stores"].values()
            )
            status["n_pairs"] = (ev["thresholds"].get("0.1") or {}).get("n_pairs", 53)
            status["n_thresholds"] = len(ev["thresholds"])
            status.update(
                ok=bool(ev["ok"]),
                failures=ev["failures"],
                anomalies=ev["anomalies"],
                notes=ev["notes"],
                thresholds=ev["thresholds"],
                verify_report=raw_path,
            )
            atomic_json(os.path.join(per_dir, s + ".json"), status)
            if ev["ok"]:
                ok_list.append(s)
                log(
                    f"[{idx}/{len(mine)}] {s}: OK n_obs={sizes[s]} "
                    f"t01_mm={status['thresholds']['0.1'].get('t01_label_mismatches')} "
                    f"verify={vsec:.1f}s"
                )
            else:
                failed.append({"sample": s, "reason": "verification: " + "; ".join(ev["failures"])})
                log(
                    f"[{idx}/{len(mine)}] {s}: FAILED verification: "
                    + "; ".join(ev["failures"])
                )
    except Exception as exc:
        import traceback

        traceback.print_exc()
        try:
            log(f"FATAL shard error: {exc!r}")
        except Exception:
            pass
        failed.append({"sample": "__shard__", "reason": f"fatal: {exc!r}"})
    finally:
        summary = {
            "shard_id": args.shard_id,
            "nshards": args.nshards,
            "n_assigned": len(mine),
            "n_ok": len(ok_list),
            "n_failed": len(failed),
            "n_skipped_complete_verified": len(skipped),
            "ok": ok_list,
            "failed": failed,
            "skipped": skipped,
            "started_utc": started,
            "finished_utc": now_iso(),
            "seconds": round(time.time() - t_start, 1),
            "builder_exit": builder_exit,
            "builder_summary": builder_summary_path,
            "log": log_path,
        }
        try:
            atomic_json(
                os.path.join(args.reports_root, f"shard_{args.shard_id}_summary.json"),
                summary,
            )
        except Exception:
            pass
        log(
            f"shard done: ok={len(ok_list)} failed={len(failed)} "
            f"skipped={len(skipped)} in {time.time() - t_start:.1f}s"
        )
        lf.close()

    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
