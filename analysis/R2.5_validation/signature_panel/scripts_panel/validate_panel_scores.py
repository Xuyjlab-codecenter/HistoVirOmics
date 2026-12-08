#!/usr/bin/env python3
"""Independent recomputation checks for predicted_panel_scores_200.csv."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path("/path/to/histoviriomics/analysis/R2.5_validation")
PROD = BASE / "production_200"
PANEL = BASE / "signature_panel"
CACHE = PANEL / "_cache_panel"


def main() -> int:
    cfg = json.load(open(CACHE / "panel_inputs.json", encoding="utf-8"))
    union = cfg["union"]
    pos = {g: i for i, g in enumerate(union)}
    panels = {"P1": cfg["P1"], "P2": cfg["P2"], "P3": cfg["P3_present"]}
    out = pd.read_csv(PANEL / "predicted_panel_scores_200.csv")

    sel = pd.read_csv(PROD / "leftmost_crops/leftmost_selection.csv")
    assert len(out) == 200, len(out)
    assert out["slide"].tolist() == sel["slide_submitter_id"].tolist()
    assert out["case"].tolist() == sel["case_submitter_id"].tolist()
    assert out["component"].tolist() == sel["selected_component_id"].astype(int).tolist()
    assert not any(c.lower().startswith("os_") for c in out.columns)
    assert out.notna().all().all(), "NaN in output"

    sids = out["slide"].tolist()
    M_t = np.array([np.load(CACHE / "meta" / f"{s}.npz")["tumor_median"] for s in sids])
    M_a = np.array([np.load(CACHE / "meta" / f"{s}.npz")["all_median"] for s in sids])

    def locked(M, genes):
        idx = [pos[g] for g in genes]
        sub = M[:, idx]
        return ((sub - sub.mean(0)) / sub.std(0, ddof=1)).mean(1)

    max_diff = 0.0
    for p, genes in panels.items():
        for tissue, M in (("tumor", M_t), ("all", M_a)):
            ref = locked(M, genes)
            got = out[f"{p}_{tissue}"].to_numpy()
            max_diff = max(max_diff, float(np.abs(ref - got).max()))
            assert int(out[f"n_{p}_genes"].iloc[0]) == len(genes)

    # Spot-level-z sensitivity for the first and last case.
    n_spots = np.array([int(np.load(CACHE / "meta" / f"{s}.npz")["n_spots"]) for s in sids])
    gsum = np.zeros(len(union)); gsumsq = np.zeros(len(union))
    for s in sids:
        z = np.load(CACHE / "meta" / f"{s}.npz")
        gsum += z["gene_sum"]; gsumsq += z["gene_sumsq"]
    N = int(n_spots.sum())
    mu = gsum / N
    sd = np.sqrt(np.maximum((gsumsq - N * mu ** 2) / (N - 1), 0.0))
    spotz_max = 0.0
    for i in (0, len(sids) - 1):
        X = np.load(CACHE / "X" / f"{sids[i]}.X.npy").astype(np.float64)
        tumor = np.load(CACHE / "X" / f"{sids[i]}.tumor.npy")
        Z = (X - mu) / sd
        for p, genes in panels.items():
            per_spot = Z[:, [pos[g] for g in genes]].mean(1)
            ref_t = float(np.median(per_spot[tumor]))
            ref_a = float(np.median(per_spot))
            spotz_max = max(spotz_max, abs(ref_t - out[f"{p}_tumor_spotz"].iloc[i]),
                            abs(ref_a - out[f"{p}_all_spotz"].iloc[i]))
    print(f"rows={len(out)} columns={len(out.columns)}")
    print(f"max |locked recompute - CSV| = {max_diff:.3e}")
    print(f"max |spotz recompute - CSV| (cases 1,200) = {spotz_max:.3e}")
    print("P1/P2/P3 genes:", [len(panels[p]) for p in ("P1", "P2", "P3")])
    print("no OS columns, no NaN, IDs match selection: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
