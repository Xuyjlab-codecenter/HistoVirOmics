#!/usr/bin/env python
"""Diagnose the t=0.10 label-convention mismatch between batches.

For every sample in which the five-class derivation at t=0.10 does not
exactly reproduce the stored labels, verify that every mismatching cell has
|r| exactly at the threshold (float32 representation of 0.1) and that no
mismatch occurs away from the boundary.
"""
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import zarr

BASE = "/path/to/histoviriomics/slices"
ROOT = "/path/to/histoviriomics/analysis/R1.3_sensitivity/r_threshold"
RESULTS = os.path.join(ROOT, "results")

CLASSES5 = [
    "Positive correlation",
    "Negative correlation (other)",
    "Null correlation",
    "mRNA+ protein-",
    "mRNA- protein+",
]
POS5, NULL5 = 0, 2
F32_T = float(np.float32(0.10))


def encode(arr):
    out = np.full(arr.shape, -1, dtype=np.int8)
    for k, c in enumerate(CLASSES5):
        out[arr == c] = k
    return out


def one(sample):
    g = zarr.open_group(
        os.path.join(BASE, sample, "geneXprotein", "gene_protein_correlations.zarr"),
        mode="r",
    )
    X = np.asarray(g["X"][:], dtype=np.float64)
    var = [str(v) for v in g["var"]["_index"][:]]
    codes = np.empty(X.shape, dtype=np.int8)
    for j, v in enumerate(var):
        codes[:, j] = encode(np.asarray(g["obs"][v.replace("*", "_star_")][:]))

    d5 = np.full(X.shape, NULL5, dtype=np.int8)
    d5[X > 0.10] = POS5
    neg = X < -0.10
    d5[neg] = codes[neg]
    mism = d5 != codes
    n = int(mism.sum())
    if n == 0:
        return {
            "sample": sample,
            "n_spots": X.shape[0],
            "n_mismatch": 0,
            "max_abs_absr_minus_0.1": 0.0,
            "min_abs_absr_minus_0.1": 0.0,
            "frac_mismatch_within_1e-7": np.nan,
            "all_mismatch_at_float32_threshold": True,
            "unique_mismatch_abs_r": "",
        }
    vals = np.abs(np.abs(X[mism]) - 0.10)
    uniq = np.unique(np.round(np.abs(X[mism]), 9))
    return {
        "sample": sample,
        "n_spots": X.shape[0],
        "n_mismatch": n,
        "max_abs_absr_minus_0.1": float(vals.max()),
        "min_abs_absr_minus_0.1": float(vals.min()),
        "frac_mismatch_within_1e-7": float((vals < 1e-7).mean()),
        "all_mismatch_at_float32_threshold": bool(vals.max() < 1e-7),
        "unique_mismatch_abs_r": ";".join(f"{u:.9f}" for u in uniq[:5]),
    }


def main():
    val = pd.read_csv(os.path.join(RESULTS, "validation_checks.csv"))
    bad = val[val["t01_label_mismatch_cells"] > 0]["sample"].tolist()
    print(f"samples with mismatch: {len(bad)}")
    with ProcessPoolExecutor(max_workers=10) as ex:
        rows = list(ex.map(one, bad, chunksize=2))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS, "boundary_diagnostic.csv"), index=False)
    summary = {
        "n_samples_with_mismatch": len(df),
        "n_samples_all_mismatch_at_float32_threshold": int(
            df["all_mismatch_at_float32_threshold"].sum()
        ),
        "n_mismatch_cells_total": int(df["n_mismatch"].sum()),
        "max_abs_absr_minus_0.1": float(df["max_abs_absr_minus_0.1"].max()),
        "min_frac_mismatch_within_1e-7": float(df["frac_mismatch_within_1e-7"].min()),
        "distinct_abs_r_values": ";".join(sorted(set(df["unique_mismatch_abs_r"]))),
        "float32_threshold": F32_T,
    }
    pd.DataFrame([summary]).to_csv(
        os.path.join(RESULTS, "boundary_diagnostic_summary.csv"), index=False
    )
    print(pd.DataFrame([summary]).T.to_string())


if __name__ == "__main__":
    main()
