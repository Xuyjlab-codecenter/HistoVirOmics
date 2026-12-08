#!/usr/bin/env python3
"""S-A3.2: Prentice-weighted per-gene z-score construction for predicted P1/P2/P3.

Reads the locked, outcome-blinded per-slide cache of gene-level patient medians
(computed by the score-lock step) and recomputes each gene's mean and SD with
Prentice weights (1 for events, 892/55 for censored), then forms the same
unweighted mean of weighted per-gene z-scores.

Writes: signature_panel/panel_scores_weightedz_200.csv
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

PANEL = Path("/path/to/histoviriomics/analysis/R2.5_validation/signature_panel")
CACHE = PANEL / "_cache_panel"
PROD = Path("/path/to/histoviriomics/analysis/R2.5_validation/production_200")
STATS = Path("/path/to/histoviriomics/analysis/R2.5_validation/stats")
W_CENSORED = 892.0 / 55.0

cfg = json.load(open(CACHE / "panel_inputs.json", encoding="utf-8"))
union = cfg["union"]
gene_pos = {g: i for i, g in enumerate(union)}
panels = {"P1": cfg["P1"], "P2": cfg["P2"], "P3": cfg["P3_present"]}
panel_idx = {p: [gene_pos[g] for g in genes] for p, genes in panels.items()}

sel = pd.read_csv(PROD / "leftmost_crops/leftmost_selection.csv")
inp = pd.read_csv(STATS / "input_200.csv")
wmap = dict(zip(inp["case_submitter_id"], inp["sampling_weight"].astype(float)))
evmap = dict(zip(inp["case_submitter_id"], inp["os_event"].astype(int)))

case_ids = sel["case_submitter_id"].tolist()
slides = sel["slide_submitter_id"].tolist()
w = np.array([1.0 if evmap[c] == 1 else W_CENSORED for c in case_ids])

def weighted_zscore(M, idx):
    X = M[:, idx].astype(np.float64)
    mu = np.sum(w[:, None] * X, axis=0) / np.sum(w)
    var = np.sum(w[:, None] * (X - mu) ** 2, axis=0) / np.sum(w)
    sd = np.sqrt(var)
    if np.any(~(sd > 0)):
        raise SystemExit("zero/non-finite weighted SD in a panel gene")
    Z = (X - mu) / sd
    return Z.mean(axis=1)

out = pd.DataFrame({"case_submitter_id": case_ids, "slide_submitter_id": slides})
for tissue in ("tumor", "all"):
    M = np.vstack([
        np.load(CACHE / "meta" / f"{sid}.npz")[f"{tissue}_median"]
        for sid in slides
    ]).astype(np.float64)
    if M.shape != (len(slides), len(union)):
        raise SystemExit(f"Unexpected cache matrix shape {M.shape} for {tissue}")
    for p in ("P1", "P2", "P3"):
        out[f"{p}_{tissue}_wz"] = weighted_zscore(M, panel_idx[p])

for p in ("P1", "P2", "P3"):
    out[f"n_{p}_genes"] = len(panels[p])
out.to_csv(PANEL / "panel_scores_weightedz_200.csv", index=False, float_format="%.12g")
print("wrote", PANEL / "panel_scores_weightedz_200.csv", out.shape)
for p in ("P1", "P2", "P3"):
    print(p, "n_genes", len(panels[p]), "tumor_wz mean/sd",
          float(out[f"{p}_tumor_wz"].mean()), float(out[f"{p}_tumor_wz"].std(ddof=1)))
