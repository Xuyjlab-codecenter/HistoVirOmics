#!/usr/bin/env python3
"""S-A3.4: bulk P3 restricted to the 179 genes present in the STPath panel.

Re-reads the same locked STAR tpm_unstranded files as the bulk score-lock step,
restricts the Hallmark G2-M set to the 179 symbols present in the predicted
STPath panel, and recomputes the mean-z score with per-gene mean/SD across the
1,037 eligible cases.

Writes: signature_panel/bulk_P3_179genes_1037.csv
"""
from __future__ import annotations
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

PANEL = Path("/path/to/histoviriomics/analysis/R2.5_validation/signature_panel")
CACHE = PANEL / "_cache_panel"
MAP = Path("/path/to/histoviriomics/analysis/R2.5_validation/bulk_rna/mapping.csv")
OUT = PANEL / "bulk_P3_179genes_1037.csv"

cfg = json.load(open(CACHE / "panel_inputs.json", encoding="utf-8"))
genes = list(cfg["P3_present"])
geneset = set(genes)
mapping = pd.read_csv(MAP)
print("cases", len(mapping), "genes", len(genes))

def read_one(path: str):
    df = pd.read_csv(path, sep="\t", comment="#", usecols=["gene_name", "tpm_unstranded"])
    # One row per gene symbol in the STAR annotation; keep first if duplicated.
    df = df[df["gene_name"].isin(geneset)].drop_duplicates("gene_name", keep="first")
    return dict(zip(df["gene_name"], df["tpm_unstranded"]))

rows = {}
with ProcessPoolExecutor(max_workers=8) as ex:
    futs = {ex.submit(read_one, p): c for c, p in zip(mapping["case_submitter_id"], mapping["rna_absolute_path"])}
    for fut in as_completed(futs):
        rows[futs[fut]] = fut.result()

cases = list(mapping["case_submitter_id"])
mat = pd.DataFrame([{g: rows[c].get(g, np.nan) for g in genes} for c in cases], index=cases, columns=genes)
missing = [g for g in genes if mat[g].isna().any()]
if missing:
    raise SystemExit(f"genes missing in bulk: {missing}")
log2 = np.log2(mat.to_numpy(dtype=np.float64) + 1.0)
mu = log2.mean(axis=0)
sd = log2.std(axis=0, ddof=1)
if np.any(~(sd > 0)):
    raise SystemExit("zero-variance gene in bulk P3-179")
z = (log2 - mu) / sd
score = z.mean(axis=1)
out = pd.DataFrame({
    "case_submitter_id": cases,
    "P3_179": score,
    "P3_179_z": score / score.std(ddof=1),
    "n_P3_179_genes": len(genes),
})
out.to_csv(OUT, index=False, float_format="%.12g")
print("wrote", OUT, out.shape)
print("score mean/sd", float(score.mean()), float(score.std(ddof=1)))
print("n genes", len(genes))
