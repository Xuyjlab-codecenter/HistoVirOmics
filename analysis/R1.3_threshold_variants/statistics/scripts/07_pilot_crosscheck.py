#!/usr/bin/env python
"""Cross-check the recomputed threshold labels against the new pilot stores.

Compares, for every sample present in
R1.3_threshold_variants/threshold_zarr/pilot, the per-pair five-class labels
and the majority_class at t = 0.1/0.3/0.5/0.7 with labels recomputed here
from the old geneXprotein X + t=0.1 directional labels using the production
1e-6 tolerance rule.

Writes results/pilot_store_crosscheck.csv.
"""
import glob
import os

import numpy as np
import pandas as pd
import zarr

BASE = "/path/to/histoviriomics/slices"
PILOT = "/path/to/histoviriomics/analysis/R1.3_threshold_variants/threshold_zarr/pilot"
ROOT = "/path/to/histoviriomics/analysis/R1.3_threshold_variants/statistics"
RESULTS = os.path.join(ROOT, "results")

CLASSES5 = ["Positive correlation", "Negative correlation (other)",
            "Null correlation", "mRNA+ protein-", "mRNA- protein+"]
POS5, NEGOTHER5, NULL5, MRPP5, MRNP5 = 0, 1, 2, 3, 4
EPS = 1e-6
THRESHOLDS = [0.1, 0.3, 0.5, 0.7]


def encode(raw):
    enc = np.full(raw.shape, -1, dtype=np.int8)
    for k, c in enumerate(CLASSES5):
        enc[raw == c] = k
    return enc


def main():
    rows = []
    samples = [os.path.basename(os.path.dirname(p))
               for p in glob.glob(os.path.join(PILOT, "*", "geneXprotein"))]
    samples = sorted(set(samples))
    for s in samples:
        old = zarr.open_group(
            os.path.join(BASE, s, "geneXprotein",
                         "gene_protein_correlations.zarr"), mode="r")
        X = np.asarray(old["X"][:], dtype=np.float64)
        var = [str(v) for v in old["var"]["_index"][:]]
        codes = np.empty(X.shape, dtype=np.int8)
        for j, v in enumerate(var):
            codes[:, j] = encode(np.asarray(
                old["obs"][v.replace("*", "_star_")][:]))
        for t in THRESHOLDS:
            new = zarr.open_group(
                os.path.join(PILOT, s, "geneXprotein",
                             f"gene_protein_correlations_{t:g}.zarr"), mode="r")
            Xn = np.asarray(new["X"][:], dtype=np.float64)
            c5 = np.full(X.shape, NULL5, dtype=np.int8)
            c5[X > t + EPS] = POS5
            neg = X < -t - EPS
            c5[neg] = codes[neg]
            mismatch = 0
            for j, v in enumerate(var):
                enc = encode(np.asarray(
                    new["obs"][v.replace("*", "_star_")][:]))
                mismatch += int((enc != c5[:, j]).sum())
            maj_new = encode(np.asarray(new["obs"]["majority_class"][:]))
            n, p = X.shape
            cnt = np.stack([(c5 == k).sum(axis=1) for k in range(5)], 1)
            first = np.stack([
                np.where((c5 == k).any(axis=1), (c5 == k).argmax(axis=1), p)
                for k in range(5)], 1)
            score = (cnt.astype(np.int64) * (p + 1)
                     + (p - first.astype(np.int64)))
            maj_ours = score.argmax(axis=1).astype(np.int8)
            rows.append(dict(
                sample=s, threshold=t, n_spots=n, n_cells=n * p,
                X_equal=bool(np.array_equal(X, Xn)),
                label_mismatch_cells=mismatch,
                label_mismatch_frac=mismatch / float(n * p),
                majority_mismatch_spots=int((maj_ours != maj_new).sum()),
                majority_mismatch_frac=float((maj_ours != maj_new).mean()),
            ))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RESULTS, "pilot_store_crosscheck.csv"), index=False)
    print(out.to_string(index=False))
    if len(out):
        print("max label mismatch frac:", out.label_mismatch_frac.max(),
              "max majority mismatch frac:", out.majority_mismatch_frac.max())


if __name__ == "__main__":
    main()
