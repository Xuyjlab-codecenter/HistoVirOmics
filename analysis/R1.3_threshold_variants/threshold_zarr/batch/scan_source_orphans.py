#!/usr/bin/env python3
"""Scan source stores for orphan chunk files that zarr never reads.

Read-only. For every array node under X, obsm and obsp, compare the chunk
files present on disk with the live chunk grid implied by .zarray
(ceil(shape/chunks) per dimension). Extra chunk files are stale leftovers.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
from multiprocessing import Pool

GROUPS = ("X", "obsm", "obsp")


def parse_idx(name: str):
    parts = name.split(".")
    if all(p.isdigit() for p in parts):
        return tuple(int(p) for p in parts)
    return None


def scan_store(store: str) -> dict:
    live_files = 0
    stale_files = 0
    stale_bytes = 0
    stale_nodes = []
    for group in GROUPS:
        gdir = os.path.join(store, group)
        if not os.path.isdir(gdir):
            continue
        for dirpath, _dirnames, filenames in os.walk(gdir):
            if ".zarray" not in filenames:
                continue
            try:
                with open(os.path.join(dirpath, ".zarray")) as fh:
                    z = json.load(fh)
                shape = z.get("shape") or []
                chunks = z.get("chunks") or []
                if not shape or not chunks or z.get("dtype") == "|O":
                    continue
                ranges = [
                    range(int(math.ceil(int(s) / int(c))))
                    for s, c in zip(shape, chunks)
                ]
                live = set(itertools.product(*ranges))
            except Exception:
                continue
            node_stale_n = 0
            node_stale_b = 0
            for fn in filenames:
                if fn.startswith("."):
                    continue
                idx = parse_idx(fn)
                if idx is None:
                    continue
                if idx in live:
                    live_files += 1
                else:
                    node_stale_n += 1
                    try:
                        node_stale_b += os.path.getsize(os.path.join(dirpath, fn))
                    except OSError:
                        pass
            if node_stale_n:
                stale_files += node_stale_n
                stale_bytes += node_stale_b
                stale_nodes.append(
                    {
                        "node": os.path.relpath(dirpath, store).replace(os.sep, "/"),
                        "stale_files": node_stale_n,
                        "stale_bytes": node_stale_b,
                    }
                )
    return {
        "live_files": live_files,
        "stale_files": stale_files,
        "stale_bytes": stale_bytes,
        "stale_nodes": sorted(stale_nodes, key=lambda x: -x["stale_bytes"]),
    }


def worker(args):
    sample, source_root = args
    store = os.path.join(
        source_root, sample, "geneXprotein", "gene_protein_correlations.zarr"
    )
    try:
        return sample, scan_store(store)
    except Exception as exc:
        return sample, {"error": repr(exc)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-list", required=True)
    ap.add_argument("--source-root", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--nworkers", type=int, default=8)
    args = ap.parse_args(argv)
    with open(args.sample_list) as fh:
        samples = [ln.strip() for ln in fh if ln.strip() and not ln.startswith("#")]

    results = {}
    with Pool(args.nworkers) as pool:
        for i, (sample, res) in enumerate(
            pool.imap_unordered(worker, [(s, args.source_root) for s in samples]), 1
        ):
            results[sample] = res
            if i % 100 == 0:
                print(f"scanned {i}/{len(samples)}", flush=True)

    n_stale = sum(1 for r in results.values() if r.get("stale_files"))
    out = {
        "n_samples": len(samples),
        "n_samples_with_stale_chunks": n_stale,
        "total_stale_files": sum(r.get("stale_files", 0) for r in results.values()),
        "total_stale_bytes": sum(r.get("stale_bytes", 0) for r in results.values()),
        "groups_scanned": list(GROUPS),
        "samples": results,
    }
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as fh:
        json.dump(out, fh, indent=2)
    print(
        json.dumps(
            {
                "out": args.out_json,
                "n_samples": len(samples),
                "n_samples_with_stale_chunks": n_stale,
                "total_stale_files": out["total_stale_files"],
                "total_stale_bytes": out["total_stale_bytes"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
