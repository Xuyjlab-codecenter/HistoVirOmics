#!/usr/bin/env python3
"""Launch 4 build/verify shards in parallel and record wall time / disk deltas."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def df_bytes(path: str) -> dict:
    out = subprocess.run(
        ["df", "-B1", path], check=True, capture_output=True, text=True
    ).stdout.strip().splitlines()
    parts = out[-1].split()
    return {
        "filesystem": parts[0],
        "size_bytes": int(parts[1]),
        "used_bytes": int(parts[2]),
        "available_bytes": int(parts[3]),
    }


def cleanup_stale_tmp(out_root: str, samples: list[str]) -> int:
    """Remove builder temp dirs/files left by interrupted runs (staging only)."""
    removed = 0
    for s in samples:
        d = os.path.join(out_root, s, "geneXprotein")
        if not os.path.isdir(d):
            continue
        for entry in os.scandir(d):
            if ".tmp." not in entry.name:
                continue
            try:
                if entry.is_dir(follow_symlinks=False):
                    shutil.rmtree(entry.path, ignore_errors=True)
                else:
                    os.unlink(entry.path)
                removed += 1
            except OSError:
                pass
    return removed


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-list", required=True)
    ap.add_argument("--sizes-json", required=True)
    ap.add_argument("--source-root", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--reports-root", required=True)
    ap.add_argument("--builder", required=True)
    ap.add_argument("--verifier", required=True)
    ap.add_argument("--log-dir", required=True)
    ap.add_argument("--nshards", type=int, default=4)
    ap.add_argument("--timeout-verify", type=int, default=1800)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    os.makedirs(args.out_root, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(args.reports_root, exist_ok=True)
    with open(args.sample_list) as fh:
        samples = [ln.strip() for ln in fh if ln.strip() and not ln.startswith("#")]

    # preflight: every source store must exist
    missing = [
        s
        for s in samples
        if not os.path.isdir(
            os.path.join(
                args.source_root, s, "geneXprotein", "gene_protein_correlations.zarr"
            )
        )
    ]
    if missing:
        print(f"PREFLIGHT FAILED: {len(missing)} source stores missing: {missing[:5]}")
        return 2

    removed = cleanup_stale_tmp(args.out_root, samples)
    df_before = df_bytes(args.out_root)
    if df_before["available_bytes"] < 100 * 1024**3:
        print(f"PREFLIGHT FAILED: only {df_before['available_bytes']/1e9:.1f} GB free")
        return 2
    print(
        f"preflight OK: {len(samples)} samples, stale_tmp_removed={removed}, "
        f"free={df_before['available_bytes']/1e12:.2f} TB",
        flush=True,
    )

    started = now_iso()
    t0 = time.time()
    procs = []
    for i in range(args.nshards):
        cmd = [
            sys.executable,
            os.path.join(HERE, "run_shard.py"),
            "--shard-id",
            str(i),
            "--nshards",
            str(args.nshards),
            "--sample-list",
            args.sample_list,
            "--sizes-json",
            args.sizes_json,
            "--source-root",
            args.source_root,
            "--out-root",
            args.out_root,
            "--reports-root",
            args.reports_root,
            "--builder",
            args.builder,
            "--verifier",
            args.verifier,
            "--log-dir",
            args.log_dir,
            "--timeout-verify",
            str(args.timeout_verify),
        ]
        logf = open(os.path.join(args.log_dir, f"driver_{i}.log"), "w")
        p = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT)
        procs.append((i, p, logf))
        print(f"launched shard {i} pid={p.pid}", flush=True)

    exits = {}
    for i, p, logf in procs:
        rc = p.wait()
        logf.close()
        exits[str(i)] = rc
        print(f"shard {i} exited rc={rc}", flush=True)

    wall = time.time() - t0
    df_after = df_bytes(args.out_root)
    timing = {
        "started_utc": started,
        "finished_utc": now_iso(),
        "wall_seconds": round(wall, 1),
        "wall_hours": round(wall / 3600, 3),
        "nshards": args.nshards,
        "shard_exit_codes": exits,
        "df_before": df_before,
        "df_after": df_after,
        "df_used_delta_bytes": df_after["used_bytes"] - df_before["used_bytes"],
        "stale_tmp_removed": removed,
    }
    os.makedirs(args.reports_root, exist_ok=True)
    with open(os.path.join(args.reports_root, "run_timing.json"), "w") as fh:
        json.dump(timing, fh, indent=2)
    print(
        f"batch finished in {wall/60:.1f} min, used delta="
        f"{timing['df_used_delta_bytes']/1e9:.2f} GB",
        flush=True,
    )
    return 0 if all(rc == 0 for rc in exits.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
