#!/usr/bin/env python3
"""Build the A3 panel input manifest and extract per-slide panel matrices."""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

BASE = Path("/path/to/histoviriomics/analysis/R2.5_validation")
PROD = BASE / "production_200"
PANEL = BASE / "signature_panel"
GMT = Path("/path/to/resources/genesets/MSigDB_Hallmark_2020.gmt")
PY = "/path/to/software/anaconda3/envs/CEFCON/bin/python"

P1 = ["MKI67", "AURKA", "BIRC5", "CCNB1", "MYBL2"]
P2 = ["ANLN", "BIRC5", "CCNB1", "CDC20", "NUF2", "CEP55", "EXO1", "KIF2C",
      "MKI67", "MYBL2", "ORC6", "PTTG1", "RRM2", "TYMS", "UBE2C"]
P2_ALIASES = {"NUF2": ["CDCA1"], "ORC6": ["ORC6L"]}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_gmt_set(path: Path, name: str) -> list[str]:
    for line in open(path, encoding="utf-8"):
        parts = line.rstrip("\n").split("\t")
        if parts and parts[0] == name:
            return parts[2:]
    raise KeyError(name)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="debug: only first N jobs")
    args = ap.parse_args(argv)

    sel = pd.read_csv(PROD / "leftmost_crops/leftmost_selection.csv")
    scores = pd.read_csv(
        PROD / "scores/patient_scores_all.csv",
        usecols=["slide_submitter_id", "case_submitter_id", "selected_component_id",
                 "status", "n_spots", "n_tumor_spots"],
    )
    if len(sel) != 200 or sel["slide_submitter_id"].duplicated().any():
        raise ValueError("selection table is not 200 unique slides")
    m = sel.merge(scores, on=["slide_submitter_id", "case_submitter_id"],
                  suffixes=("_sel", "_score"), how="left", validate="one_to_one")
    if m["status"].isna().any() or (m["status"] != "ok").any():
        raise ValueError("not all slides have status ok")
    if (m["selected_component_id_sel"] != m["selected_component_id_score"]).any():
        raise ValueError("component id mismatch between selection and scores")
    expected = {
        r.slide_submitter_id: {
            "n_spots": int(r.n_spots),
            "n_tumor_spots": int(r.n_tumor_spots),
            "selected_component_id": int(r.selected_component_id_sel),
        }
        for r in m.itertuples()
    }

    # Gene presence is taken from one locked STPath panel and verified against
    # a second slide; all production slides share the same 15,414-gene panel.
    probe = {}
    for sid in (sel.iloc[0].slide_submitter_id, sel.iloc[len(sel) // 2].slide_submitter_id):
        cid = int(sel.loc[sel.slide_submitter_id == sid, "selected_component_id"].iloc[0])
        a = ad.read_h5ad(
            str(PROD / "stpath/results" / sid / f"comp{cid}" / "pred_gene_expression.h5ad"),
            backed="r",
        )
        probe[sid] = [str(x) for x in a.var_names]
        a.file.close()
    if probe[list(probe)[0]] != probe[list(probe)[1]]:
        raise ValueError("STPath gene panels differ between probe slides")
    var = probe[list(probe)[0]]
    var_set = set(var)
    if len(var_set) != len(var):
        raise ValueError("duplicate symbols in STPath var_names")

    p3_all = read_gmt_set(GMT, "G2-M Checkpoint")
    if len(p3_all) != 200 or len(set(p3_all)) != 200:
        raise ValueError("P3 GMT row is not 200 unique genes")
    p3_present = [g for g in p3_all if g in var_set]
    p3_missing = [g for g in p3_all if g not in var_set]
    if len(p3_present) != 179:
        raise ValueError(f"expected 179 P3 genes in STPath, found {len(p3_present)}")

    for panel, genes in (("P1", P1), ("P2", P2)):
        absent = [g for g in genes if g not in var_set]
        if absent:
            raise ValueError(f"{panel} canonical genes absent: {absent}")
    if "NUF2" not in var_set and "CDCA1" in var_set:
        raise ValueError("alias fallback needed but not implemented in this locked panel")
    if "ORC6" not in var_set and "ORC6L" in var_set:
        raise ValueError("alias fallback needed but not implemented in this locked panel")

    union = sorted(set(P1) | set(P2) | set(p3_present))
    cfg = {
        "P1": P1,
        "P2": P2,
        "P2_aliases": P2_ALIASES,
        "P3_all": p3_all,
        "P3_present": p3_present,
        "P3_missing": p3_missing,
        "union": union,
        "n_union": len(union),
        "stpath_var_hash": hashlib.sha256("\n".join(var).encode()).hexdigest(),
        "stpath_n_vars": len(var),
        "gmt_sha256": sha256_file(GMT),
    }
    cfg_path = PANEL / "_cache_panel/panel_inputs.json"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(cfg, open(cfg_path, "w", encoding="utf-8"), indent=2)
    exp_path = PANEL / "_cache_panel/expected_mapping.json"
    json.dump(expected, open(exp_path, "w", encoding="utf-8"), indent=2)

    print(f"union genes: {len(union)}; P3 present {len(p3_present)}/{len(p3_all)}; "
          f"STPath vars {len(var)} ({cfg['stpath_var_hash'][:12]})")

    cache = PANEL / "_cache_panel"
    logs = cache / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    script = PANEL / "scripts_panel/extract_panel_matrix.py"

    jobs = []
    for r in sel.itertuples():
        sid = r.slide_submitter_id
        done = all([
            (cache / "meta" / f"{sid}.npz").is_file(),
            (cache / "meta" / f"{sid}.json").is_file(),
            (cache / "X" / f"{sid}.X.npy").is_file(),
            (cache / "X" / f"{sid}.tumor.npy").is_file(),
        ])
        if done and not args.force:
            continue
        jobs.append((sid, r.case_submitter_id, int(r.selected_component_id)))
    print(f"extraction jobs: {len(jobs)}")
    if args.limit:
        jobs = jobs[:args.limit]
        print(f"limited to {len(jobs)} job(s)")

    def run(job):
        sid, case, cid = job
        cmd = [
            PY, "-I", str(script),
            "--slide", sid,
            "--case", case,
            "--component", str(cid),
            "--stpath-root", str(PROD / "stpath"),
            "--loki-root", str(PROD / "loki"),
            "--genes-json", str(cfg_path),
            "--outdir", str(cache),
            "--expected-json", str(exp_path),
        ]
        t0 = time.time()
        with open(logs / f"{sid}.log", "w", encoding="utf-8") as fh:
            proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT)
        return sid, proc.returncode, time.time() - t0

    failed = []
    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run, j) for j in jobs]
        for i, fut in enumerate(cf.as_completed(futures), 1):
            sid, rc, dt = fut.result()
            status = "ok" if rc == 0 else f"FAILED rc={rc}"
            print(f"[{i}/{len(jobs)}] {sid} {status} {dt:.1f}s", flush=True)
            if rc != 0:
                failed.append(sid)
    print(f"done in {time.time()-t0:.1f}s; failed={len(failed)}")
    if failed:
        print("failed slides:", failed)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
