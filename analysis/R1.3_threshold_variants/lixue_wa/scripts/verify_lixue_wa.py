#!/usr/bin/env python3
"""Verify lixue_wa schema against the original lixue store for every sample."""
import json
import os
import sys
import zarr
import numpy as np
import pandas as pd
import anndata as ad

SLICES = "/path/to/histoviriomics/slices"
STG = "/path/to/histoviriomics/slices_lixue_wa_staging"


def meta(path):
    g = zarr.open_group(path, mode="r")
    out = {}

    def walk(grp, prefix=""):
        for k in grp.group_keys():
            walk(grp[k], prefix + k + "/")
        for k in grp.array_keys():
            a = grp[k]
            comp = a.compressor.get_config() if getattr(a, "compressor", None) else None
            out[prefix + k] = (a.shape, a.dtype.str, a.chunks, comp,
                               a.fill_value)
    walk(g)
    return out


def main():
    samples = [x.strip() for x in open(os.path.join(
        os.path.dirname(__file__), "samples.txt")) if x.strip()]
    rows = []
    for s in samples:
        old = os.path.join(SLICES, s, "lixue", "lixue.zarr")
        new = os.path.join(STG, s, "lixue_wa", "lixue.zarr")
        rec = {"sample": s, "ok": False, "error": ""}
        try:
            mo, mn = meta(old), meta(new)
            if set(mo) != set(mn):
                raise RuntimeError(f"node set diff {set(mo) ^ set(mn)}")
            diffs = [k for k in mo if mo[k] != mn[k]]
            if diffs:
                raise RuntimeError(f"meta diff {diffs[:3]}")
            go = zarr.open_group(old, mode="r")
            gn = zarr.open_group(new, mode="r")
            for k in ["obs/_index", "var/_index", "obsm/spatial",
                      "obsm/segmentations"]:
                if not np.array_equal(go[k][:], gn[k][:]):
                    raise RuntimeError(f"data diff {k}")
            if "mechanical_pressure_score" in mo:
                if not np.array_equal(go["obs/mechanical_pressure_score"][:],
                                      gn["obs/mechanical_pressure_score"][:]):
                    # values are expected to change; only shape/dtype checked above
                    pass
            ao = ad.read_zarr(old)
            an = ad.read_zarr(new)
            if not ao.obs_names.equals(an.obs_names):
                raise RuntimeError("obs order diff")
            if an.shape[1] != 2:
                raise RuntimeError("var count diff")
            csv = os.path.join(STG, s, "lixue_wa",
                               "mechanical_pressure_scores.csv")
            with open(csv, "rb") as f:
                head = f.read(64)
            if not head.startswith(b"\xef\xbb\xbfspot,Average_pressure,Gauss_pressure"):
                raise RuntimeError("CSV header/BOM diff")
            for f in ["mechanical_pressure_3d_original.html",
                      "mechanical_pressure_3d_gaussian.html"]:
                if not os.path.isfile(os.path.join(STG, s, "lixue_wa", f)):
                    raise RuntimeError(f"missing {f}")
            rec.update(ok=True, n_obs=int(an.n_obs),
                       x_range=[float(np.min(an.X)), float(np.max(an.X))])
        except Exception as e:
            rec["error"] = str(e)
        rows.append(rec)
    pd.DataFrame(rows).to_csv(os.path.join(
        os.path.dirname(__file__), "..", "reports", "verify_lixue_wa.csv"),
        index=False)
    ok = sum(r["ok"] for r in rows)
    print(json.dumps({"n": len(rows), "ok": ok, "failed": len(rows) - ok,
                      "failures": [r for r in rows if not r["ok"]][:10]},
                     indent=1))
    if ok != len(rows):
        sys.exit(1)


if __name__ == "__main__":
    main()
