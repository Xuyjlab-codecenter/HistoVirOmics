#!/usr/bin/env python3
"""Move verified lixue_wa staging folders into production."""
import csv
import os
import sys
from datetime import datetime

SLICES = "/path/to/histoviriomics/slices"
STG = "/path/to/histoviriomics/slices_lixue_wa_staging"
ROOT = "/path/to/histoviriomics/analysis/R1.3_threshold_variants/lixue_wa"
LEDGER = os.path.join(ROOT, "reports", "promotion_lixue_wa.csv")


def main():
    samples = [x.strip() for x in open(os.path.join(
        os.path.dirname(__file__), "samples.txt")) if x.strip()]
    os.makedirs(os.path.dirname(LEDGER), exist_ok=True)
    new = not os.path.exists(LEDGER)
    ok = fail = 0
    with open(LEDGER, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["sample", "status", "error", "run_at"])
        if new:
            w.writeheader()
        for s in samples:
            src = os.path.join(STG, s, "lixue_wa")
            dst = os.path.join(SLICES, s, "lixue_wa")
            try:
                if os.path.isdir(dst):
                    status, err = "already_done", ""
                elif not os.path.isdir(os.path.join(src, "lixue.zarr")):
                    raise RuntimeError("staging missing lixue.zarr")
                else:
                    os.rename(src, dst)
                    status, err = "promoted", ""
                    ok += 1
            except Exception as e:
                status, err = "failed", str(e)
                fail += 1
            w.writerow({"sample": s, "status": status, "error": err,
                        "run_at": datetime.now().isoformat()})
    print(f"ok={ok} failed={fail}")
    if fail:
        sys.exit(1)


if __name__ == "__main__":
    main()
