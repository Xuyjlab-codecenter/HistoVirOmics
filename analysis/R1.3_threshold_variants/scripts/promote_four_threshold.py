#!/usr/bin/env python3
"""Promote four-threshold geneXprotein (and optional geneXprotein_wa) into production.

Per sample:
  staging/geneXprotein -> <sample>/geneXprotein_new
  <sample>/geneXprotein -> <sample>/geneXprotein_old
  <sample>/geneXprotein_new -> <sample>/geneXprotein
  symlink geneXprotein/gene_protein_correlations.zarr -> ../geneXprotein_old/gene_protein_correlations.zarr
  staging_wa/geneXprotein_wa -> <sample>/geneXprotein_wa  (optional)

The script is resumable and refuses to overwrite an existing _old/_new/wa.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import time
from datetime import datetime

PROD = "/path/to/histoviriomics/slices"
STG = "/path/to/histoviriomics/slices_threshold_staging"
WSTG = "/path/to/histoviriomics/slices_wa_staging"
ROOT = "/path/to/histoviriomics/analysis/R1.3_threshold_variants"
LEDGER = os.path.join(ROOT, "synthesis", "promotion_ledger.csv")
THRESHOLDS = ("0.1", "0.3", "0.5", "0.7")


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def four(root: str) -> list[str]:
    return [os.path.join(root, f"gene_protein_correlations_{t}.zarr") for t in THRESHOLDS]


def four_wa(root: str) -> list[str]:
    return [os.path.join(root, f"gene_protein_correlations_wa_{t}.zarr") for t in THRESHOLDS]


def append_ledger(row: dict) -> None:
    os.makedirs(os.path.dirname(LEDGER), exist_ok=True)
    new = not os.path.exists(LEDGER)
    with open(LEDGER, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            w.writeheader()
        w.writerow(row)


def rollback_nonwa(src: str, sample: str, stage: str) -> None:
    """Best-effort rollback to the pre-promotion state."""
    old = os.path.join(src, "geneXprotein_old")
    new = os.path.join(src, "geneXprotein_new")
    prod = os.path.join(src, "geneXprotein")
    try:
        link = os.path.join(prod, "gene_protein_correlations.zarr")
        if os.path.islink(link):
            os.unlink(link)
    except Exception:
        pass
    try:
        if os.path.isdir(new) and not os.path.isdir(prod):
            os.rename(new, prod)
    except Exception:
        pass
    try:
        if os.path.isdir(old) and not os.path.isdir(prod):
            os.rename(old, prod)
    except Exception:
        pass
    try:
        if os.path.isdir(old) and os.path.isdir(prod):
            # both exist: move the promoted new back to staging, restore old name
            if os.path.isdir(new):
                shutil.rmtree(new)
            os.rename(old, prod)
    except Exception:
        pass


def promote_nonwa(sample: str) -> dict:
    src = os.path.join(PROD, sample)
    stage = os.path.join(STG, sample, "geneXprotein")
    prod = os.path.join(src, "geneXprotein")
    old = os.path.join(src, "geneXprotein_old")
    new = os.path.join(src, "geneXprotein_new")
    if os.path.isdir(prod) and all(os.path.isdir(p) for p in four(prod)) and os.path.isdir(old):
        return {"sample": sample, "module": "geneXprotein", "status": "already_done"}
    if os.path.exists(old) or os.path.exists(new):
        raise RuntimeError(f"{sample}: pre-existing _old/_new")
    if not os.path.isdir(os.path.join(prod, "gene_protein_correlations.zarr")):
        raise RuntimeError(f"{sample}: old single store missing")
    for p in four(stage):
        if not os.path.isdir(p):
            raise RuntimeError(f"{sample}: staging missing {p}")
    t0 = time.time()
    os.rename(stage, new)
    if not all(os.path.isdir(p) for p in four(new)):
        raise RuntimeError(f"{sample}: staged new store incomplete")
    os.rename(prod, old)
    os.rename(new, prod)
    link = os.path.join(prod, "gene_protein_correlations.zarr")
    if not os.path.lexists(link):
        os.symlink("../geneXprotein_old/gene_protein_correlations.zarr", link)
    if not os.path.islink(link) or not os.path.exists(link):
        raise RuntimeError(f"{sample}: legacy symlink invalid")
    if not all(os.path.isdir(p) for p in four(prod)):
        raise RuntimeError(f"{sample}: promoted four stores incomplete")
    return {"sample": sample, "module": "geneXprotein", "status": "promoted",
            "seconds": round(time.time() - t0, 3)}


def promote_wa(sample: str) -> dict:
    src = os.path.join(PROD, sample)
    stage = os.path.join(WSTG, sample, "geneXprotein_wa")
    prod = os.path.join(src, "geneXprotein_wa")
    if os.path.isdir(prod) and all(os.path.isdir(p) for p in four_wa(prod)):
        return {"sample": sample, "module": "geneXprotein_wa", "status": "already_done"}
    if os.path.exists(prod):
        raise RuntimeError(f"{sample}: geneXprotein_wa exists but incomplete")
    for p in four_wa(stage):
        if not os.path.isdir(p):
            raise RuntimeError(f"{sample}: WA staging missing {p}")
    t0 = time.time()
    os.rename(stage, prod)
    if not all(os.path.isdir(p) for p in four_wa(prod)):
        raise RuntimeError(f"{sample}: WA promoted stores incomplete")
    return {"sample": sample, "module": "geneXprotein_wa", "status": "promoted",
            "seconds": round(time.time() - t0, 3)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-list", required=True)
    ap.add_argument("--promote-wa", action="store_true")
    ap.add_argument("--stop-on-error", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    samples = [x.strip() for x in open(args.sample_list) if x.strip()]
    log(f"samples={len(samples)} promote_wa={args.promote_wa} dry_run={args.dry_run}")
    ok = fail = 0
    failures = []
    for i, s in enumerate(samples, 1):
        try:
            if args.dry_run:
                log(f"{i}/{len(samples)} {s}: DRY")
                continue
            r1 = promote_nonwa(s)
            append_ledger({**r1, "run_at": datetime.now().isoformat()})
            rs = [r1]
            if args.promote_wa:
                r2 = promote_wa(s)
                append_ledger({**r2, "run_at": datetime.now().isoformat()})
                rs.append(r2)
            ok += 1
            log(f"{i}/{len(samples)} {s}: " + ", ".join(
                f"{r['module']}={r['status']}" for r in rs))
        except Exception as e:
            fail += 1
            failures.append((s, str(e)))
            log(f"{i}/{len(samples)} {s}: FAILED {e}")
            try:
                rollback_nonwa(os.path.join(PROD, s), s, os.path.join(STG, s, "geneXprotein"))
            except Exception:
                pass
            if args.stop_on_error:
                break
    log(f"done ok={ok} failed={fail}")
    if failures:
        print(json.dumps(failures, indent=2))
        sys.exit(1)


if __name__ == "__main__":
    main()
