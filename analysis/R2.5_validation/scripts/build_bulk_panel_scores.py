#!/usr/bin/env python3
"""Compute the locked A3 published-proliferation panel scores in TCGA-BRCA bulk RNA.

Panels (SAP Amendment A3, locked 2026-11-20):
  P1  Oncotype DX 5-gene proliferation module
  P2  PAM50 15-gene proliferation signature (fixed CDCA1->NUF2, ORC6L->ORC6 map)
  P3  MSigDB Hallmark 2020 exact set "G2-M Checkpoint" (200 genes)

Inputs (all read-only):
  - signature_panel/signature_registry_panel.tsv
  - signature_panel/SAP_A3_published_proliferation_panel.md
  - tcga_pilot/cohort_200_all_eligible.csv (1,037)
  - tcga_pilot/cohort_200_casecohort.csv (200)
  - bulk_rna/mapping.csv (locked case -> primary-tumour RNA mapping)
  - /path/to/tcga/tcga/meta/omics_index_samples.tsv
  - /path/to/tcga/tcga/omics/Gene_Expression_Quantification/*.rna_seq.augmented_star_gene_counts.tsv
  - /path/to/resources/genesets/MSigDB_Hallmark_2020.gmt

Score construction (SAP A3 section 5.1-5.2):
  x_ig = log2(tpm_unstranded + 1)
  z_ig = (x_ig - mean_g) / sd_g   with mean/SD across the 1,037 eligible cases
  Z_i  = mean over genes present of z_ig
  score_z_i = Z_i / SD(Z) across the 1,037 eligible cases

No OS columns are read into the scoring table, no survival analysis is run, and
nothing under /path/to/tcga/tcga is modified.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime

import numpy as np
import pandas as pd

DEFAULT_WORK = "/path/to/histoviriomics/analysis/R2.5_validation"
DEFAULT_COHORT_1037 = f"{DEFAULT_WORK}/tcga_pilot/cohort_200_all_eligible.csv"
DEFAULT_COHORT_200 = f"{DEFAULT_WORK}/tcga_pilot/cohort_200_casecohort.csv"
DEFAULT_REGISTRY = f"{DEFAULT_WORK}/signature_panel/signature_registry_panel.tsv"
DEFAULT_SAP = f"{DEFAULT_WORK}/signature_panel/SAP_A3_published_proliferation_panel.md"
DEFAULT_MAPPING = f"{DEFAULT_WORK}/bulk_rna/mapping.csv"
DEFAULT_INDEX_SAMPLES = "/path/to/tcga/tcga/meta/omics_index_samples.tsv"
DEFAULT_RNA_DIR = "/path/to/tcga/tcga/omics/Gene_Expression_Quantification"
DEFAULT_HALLMARK = "/path/to/resources/genesets/MSigDB_Hallmark_2020.gmt"
DEFAULT_OUTDIR = f"{DEFAULT_WORK}/signature_panel"

G2M_NAME = "G2-M Checkpoint"

# Locked hashes (SAP A3 Appendix C / analysis_provenance_panel.json).
EXPECTED_SHA256 = {
    DEFAULT_SAP: "0229e10ed9ebe52933aa66b5cabba1e73476c6803374c05adeb3d3a92235bd8f",
    DEFAULT_REGISTRY: "65f5eaa9aaa6007ecdf9fda17b25128d00fc9757d6352dde0407f7af6a0962c0",
    DEFAULT_COHORT_1037: "667e09c4692f11ca41428f2824b5fa906a7293111d81955644cb23dae8ddcd1a",
    DEFAULT_COHORT_200: "1cd05e2e092b532b143a217d4cd112360bfee96c66d4b3ed798b6a66943dad68",
    DEFAULT_MAPPING: "0289e58a64c2ef36061698af7297b4c37120b0486dbcd97d7edff472f829e388",
    DEFAULT_HALLMARK: "4275592957a1587652092bb398cf77216fde5b8daa2aedaa0e016f7d10bbdb81",
}

# SAP A3 sections 3.2-3.3 / Appendix A.  The registry is authoritative; these
# constants are a lock-consistency check.
SAP_P1 = ["MKI67", "AURKA", "BIRC5", "CCNB1", "MYBL2"]
SAP_P2 = ["ANLN", "BIRC5", "CCNB1", "CDC20", "NUF2", "CEP55", "EXO1", "KIF2C",
          "MKI67", "MYBL2", "ORC6", "PTTG1", "RRM2", "TYMS", "UBE2C"]
P2_ALIASES = {"NUF2": "CDCA1", "ORC6": "ORC6L"}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_gmt_exact(path: str, wanted: list[str]) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            fields = line.split("\t")
            if fields[0] in wanted:
                found[fields[0]] = [g.strip() for g in fields[2:] if g.strip()]
    missing = [w for w in wanted if w not in found]
    if missing:
        raise SystemExit(f"ERROR: GMT row(s) not found in {path}: {missing}")
    return found


def load_registry(path: str) -> pd.DataFrame:
    reg = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    required = ["signature_id", "genes", "aliases", "status", "locked_at"]
    missing = [c for c in required if c not in reg.columns]
    if missing:
        raise SystemExit(f"ERROR: registry missing columns: {missing}")
    return reg


def extract_star_file(task):
    """Return per-gene tpm_unstranded and annotation presence for one STAR file."""
    path, targets = task
    vals: dict[str, float] = {}
    found: set[str] = set()
    n_rows = 0
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            gi = ti = None
            for line in f:
                if not line or line.startswith("#"):
                    continue
                a = line.rstrip("\n").split("\t")
                if gi is None:
                    if a and a[0] == "gene_id":
                        gi = a.index("gene_name")
                        ti = a.index("tpm_unstranded")
                    continue
                if len(a) <= max(gi, ti):
                    continue
                n_rows += 1
                name = a[gi]
                if name not in targets:
                    continue
                try:
                    v = float(a[ti])
                except (TypeError, ValueError):
                    continue
                if not math.isfinite(v):
                    continue
                found.add(name)
                # Gene symbols are unique in this annotation; sum defensively.
                vals[name] = vals.get(name, 0.0) + v
        return {"path": path, "vals": vals, "found": found, "n_rows": n_rows, "error": ""}
    except Exception as exc:  # noqa: BLE001
        return {"path": path, "vals": {}, "found": set(), "n_rows": 0,
                "error": f"{type(exc).__name__}: {exc}"}


def describe(s: pd.Series) -> dict:
    s = s.dropna()
    return {
        "n": int(s.size),
        "mean": float(s.mean()),
        "sd": float(s.std(ddof=1)),
        "min": float(s.min()),
        "p05": float(s.quantile(0.05)),
        "p25": float(s.quantile(0.25)),
        "median": float(s.median()),
        "p75": float(s.quantile(0.75)),
        "p95": float(s.quantile(0.95)),
        "max": float(s.max()),
        "skew": float(s.skew()),
    }


def fmt(v, nd: int = 4) -> str:
    if v is None:
        return "NA"
    if isinstance(v, float) and not math.isfinite(v):
        return "NA"
    return f"{v:.{nd}f}"


def dist_table(df: pd.DataFrame, cols: list[str]) -> str:
    keys = ["n", "mean", "sd", "min", "p05", "p25", "median", "p75", "p95", "max", "skew"]
    lines = ["| Score | n | Mean | SD | Min | p05 | p25 | Median | p75 | p95 | Max | Skew |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for c in cols:
        d = describe(df[c])
        lines.append("| " + " | ".join([c, str(d["n"])] + [fmt(d[k]) for k in keys[1:]]) + " |")
    return "\n".join(lines)


def corr_table(df: pd.DataFrame, cols: list[str], method: str) -> str:
    corr = df[cols].corr(method=method)
    lines = ["| | " + " | ".join(cols) + " |", "|---|" + "|".join(["---:"] * len(cols)) + "|"]
    for c in cols:
        lines.append(f"| {c} | " + " | ".join(fmt(corr.loc[c, k], 4) for k in cols) + " |")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cohort-1037", default=DEFAULT_COHORT_1037)
    ap.add_argument("--cohort-200", default=DEFAULT_COHORT_200)
    ap.add_argument("--registry", default=DEFAULT_REGISTRY)
    ap.add_argument("--sap", default=DEFAULT_SAP)
    ap.add_argument("--mapping", default=DEFAULT_MAPPING)
    ap.add_argument("--index-samples", default=DEFAULT_INDEX_SAMPLES)
    ap.add_argument("--rna-dir", default=DEFAULT_RNA_DIR)
    ap.add_argument("--hallmark", default=DEFAULT_HALLMARK)
    ap.add_argument("--outdir", default=DEFAULT_OUTDIR)
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    started = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # ---------------------------------------------------------------- inputs
    print("[1/6] Verifying locked inputs", flush=True)
    hash_rows = []
    for p, expected in EXPECTED_SHA256.items():
        actual = sha256_file(p)
        ok = actual == expected
        hash_rows.append((p, actual, expected, ok))
        if not ok:
            raise SystemExit(f"ERROR: sha256 mismatch for {p}: {actual} != {expected}")

    reg = load_registry(args.registry)
    reg = reg.set_index("signature_id")
    for sid in ("P1", "P2", "P3"):
        if sid not in reg.index:
            raise SystemExit(f"ERROR: registry missing {sid}")
        if reg.loc[sid, "status"] != "locked" or reg.loc[sid, "locked_at"] != "2026-11-20":
            raise SystemExit(f"ERROR: registry {sid} is not locked 2026-11-20")
    reg_p1 = [g.strip() for g in reg.loc["P1", "genes"].split(";") if g.strip()]
    reg_p2 = [g.strip() for g in reg.loc["P2", "genes"].split(";") if g.strip()]
    if reg_p1 != SAP_P1:
        raise SystemExit(f"ERROR: registry P1 genes differ from SAP A3: {reg_p1}")
    if reg_p2 != SAP_P2:
        raise SystemExit(f"ERROR: registry P2 genes differ from SAP A3: {reg_p2}")

    gmt = read_gmt_exact(args.hallmark, [G2M_NAME])
    p3_genes = gmt[G2M_NAME]
    if len(p3_genes) != 200:
        raise SystemExit(f"ERROR: {G2M_NAME} has {len(p3_genes)} genes, expected 200")
    if len(set(p3_genes)) != len(p3_genes):
        raise SystemExit("ERROR: duplicate symbols in G2-M Checkpoint GMT row")

    c1037 = pd.read_csv(args.cohort_1037, dtype=str, keep_default_na=False)
    c200 = pd.read_csv(args.cohort_200, dtype=str, keep_default_na=False)
    for name, df in (("1037", c1037), ("200", c200)):
        if df["case_submitter_id"].duplicated().any():
            raise SystemExit(f"ERROR: duplicate cases in cohort {name}")
    if len(c1037) != 1037 or len(c200) != 200:
        raise SystemExit(f"ERROR: cohort sizes {len(c1037)}/{len(c200)} != 1037/200")
    if not set(c200["case_submitter_id"]).issubset(set(c1037["case_submitter_id"])):
        raise SystemExit("ERROR: 200-case cohort is not a subset of the 1,037 eligible cohort")

    mapping = pd.read_csv(args.mapping, dtype=str, keep_default_na=False)
    if len(mapping) != 1037:
        raise SystemExit(f"ERROR: mapping has {len(mapping)} rows, expected 1,037")
    if mapping["case_submitter_id"].duplicated().any():
        raise SystemExit("ERROR: more than one mapping row per case")
    if set(mapping["case_submitter_id"]) != set(c1037["case_submitter_id"]):
        raise SystemExit("ERROR: mapping case set differs from the 1,037 eligible cohort")

    # Independent re-derivation of mapping counts from the RNA sample index.
    idx = pd.read_csv(args.index_samples, sep="\t", dtype=str, keep_default_na=False)
    idx = idx[idx["data_type"] == "Gene Expression Quantification"].copy()
    idx["sample_code"] = idx["sample_submitter_ids"].apply(
        lambda s: s.split("-")[3] if len(s.split("-")) >= 4 else "")
    by_case: dict[str, dict] = {}
    for r in idx.itertuples(index=False):
        d = by_case.setdefault(r.case_submitter_id, {"01A": [], "01B": [], "other01": []})
        code = r.sample_code
        if code == "01A":
            d["01A"].append(r)
        elif code == "01B":
            d["01B"].append(r)
        elif code[:2] == "01":
            d["other01"].append(r)

    map_check_notes = []
    map_fail = []
    for r in mapping.itertuples(index=False):
        d = by_case.get(r.case_submitter_id, {"01A": [], "01B": [], "other01": []})
        n_a, n_b = len(d["01A"]), len(d["01B"])
        if str(n_a) != str(r.n_01A_files) or str(n_b) != str(r.n_01B_files):
            map_fail.append(f"{r.case_submitter_id}: index n_01A/n_01B={n_a}/{n_b} "
                            f"mapping={r.n_01A_files}/{r.n_01B_files}")
        cand = d["01A"] if n_a else d["01B"]
        if not any(c.file_name == r.rna_file_name for c in cand):
            map_fail.append(f"{r.case_submitter_id}: selected file not an eligible index candidate")
        if not os.path.isfile(r.rna_absolute_path):
            map_fail.append(f"{r.case_submitter_id}: selected file absent from disk")
        if r.rna_sample_type_code != "01":
            map_fail.append(f"{r.case_submitter_id}: selected sample is not primary tumour (01)")
        if n_a:
            if r.mapping_rule != "01A_exact":
                map_fail.append(f"{r.case_submitter_id}: 01A exists but rule={r.mapping_rule}")
            if n_a > 1:
                csize = {c.file_name: os.path.getsize(os.path.join(args.rna_dir, c.file_name))
                         for c in d["01A"]}
                maxsize = max(csize.values())
                best_id = min(c.file_id for c in d["01A"] if csize[c.file_name] == maxsize)
                chosen_size = os.path.getsize(r.rna_absolute_path)
                if chosen_size != maxsize or r.rna_file_id != best_id:
                    map_fail.append(f"{r.case_submitter_id}: selected 01A is not the "
                                    "largest/file_id tie-break choice")
        elif n_b:
            if r.mapping_rule != "01B_fallback_no_01A":
                map_fail.append(f"{r.case_submitter_id}: 01B-only but rule={r.mapping_rule}")
            if n_b > 1:
                csize = {c.file_name: os.path.getsize(os.path.join(args.rna_dir, c.file_name))
                         for c in d["01B"]}
                maxsize = max(csize.values())
                best_id = min(c.file_id for c in d["01B"] if csize[c.file_name] == maxsize)
                if (os.path.getsize(r.rna_absolute_path) != maxsize
                        or r.rna_file_id != best_id):
                    map_fail.append(f"{r.case_submitter_id}: selected 01B is not the "
                                    "largest/file_id tie-break choice")
        else:
            map_fail.append(f"{r.case_submitter_id}: no 01A/01B in index but mapping gave a file")
    if map_fail:
        raise SystemExit("ERROR: locked mapping failed independent checks:\n  " + "\n  ".join(map_fail[:20]))
    n_01A = int((mapping["mapping_rule"] == "01A_exact").sum())
    n_01B = int((mapping["mapping_rule"] == "01B_fallback_no_01A").sum())
    n_missing = int(len(mapping) - n_01A - n_01B)
    if (n_01A, n_01B, n_missing) != (1023, 14, 0):
        raise SystemExit(f"ERROR: mapping counts {n_01A}/{n_01B}/{n_missing} != 1023/14/0")

    # ------------------------------------------------------------- extraction
    p1_genes = list(SAP_P1)
    p2_genes = list(SAP_P2)
    legacy_genes = [P2_ALIASES[g] for g in p2_genes if g in P2_ALIASES]
    targets = sorted(set(p1_genes) | set(p2_genes) | set(legacy_genes) | set(p3_genes))
    print(f"[2/6] Reading STAR tpm_unstranded for {len(targets)} target symbols "
          f"across {len(mapping)} files", flush=True)

    tasks = {r.case_submitter_id: (r.rna_absolute_path, set(targets))
             for r in mapping.itertuples(index=False)}
    results = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(extract_star_file, t): case for case, t in tasks.items()}
        done = 0
        for fut in as_completed(futs):
            case = futs[fut]
            results[case] = fut.result()
            done += 1
            if done % 200 == 0 or done == len(futs):
                print(f"      {done}/{len(futs)} files", flush=True)

    errors = {c: r["error"] for c, r in results.items() if r["error"]}
    if errors:
        raise SystemExit(f"ERROR: {len(errors)} STAR files failed to parse: {list(errors)[:5]}")
    all_found: set[str] = set()
    for r in results.values():
        all_found |= r["found"]
    absent_symbols = sorted(set(targets) - all_found)

    cases = list(mapping["case_submitter_id"])
    tpm = pd.DataFrame(
        [{g: results[c]["vals"].get(g, np.nan) for g in targets} for c in cases],
        index=cases, columns=targets,
    )
    n_nonmissing = tpm.notna().sum()
    genes_present = [g for g in targets if int(n_nonmissing[g]) == len(cases)]
    genes_partial = {g: int(n_nonmissing[g]) for g in targets if 0 < int(n_nonmissing[g]) < len(cases)}

    print(f"      annotation symbols absent: {len(absent_symbols)}; "
          f"present in all 1,037 samples: {len(genes_present)}", flush=True)

    # ------------------------------------------------------------- scoring
    print("[3/6] Computing log2(TPM+1), per-gene z-scores, panel means", flush=True)
    log2_tpm = np.log2(tpm + 1.0)

    def panel_genes(definition: list[str], aliases: dict[str, str] | None = None):
        used, missing, alias_used = [], [], []
        for g in definition:
            if g in genes_present:
                used.append(g)
            elif aliases and aliases.get(g) in genes_present:
                used.append(aliases[g])
                alias_used.append((g, aliases[g]))
            else:
                missing.append(g)
        return used, missing, alias_used

    p1_used, p1_missing, _ = panel_genes(p1_genes)
    p2_used, p2_missing, p2_alias_used = panel_genes(p2_genes, P2_ALIASES)
    p3_used, p3_missing, _ = panel_genes(p3_genes)

    # Per-gene mean/SD over the 1,037 eligible cases (ddof=1).
    mu = log2_tpm.mean(axis=0)
    sd = log2_tpm.std(axis=0, ddof=1)
    zero_var = [g for g in targets if g in genes_present and (not np.isfinite(sd[g]) or sd[g] == 0)]

    used_all = sorted(set(p1_used) | set(p2_used) | set(p3_used))
    usable = [g for g in used_all if g not in zero_var]
    z = (log2_tpm[usable] - mu[usable]) / sd[usable]

    scores = pd.DataFrame(index=cases)
    panel_used = {"P1": [g for g in p1_used if g in usable],
                  "P2": [g for g in p2_used if g in usable],
                  "P3": [g for g in p3_used if g in usable]}
    for pid in ("P1", "P2", "P3"):
        scores[pid] = z[panel_used[pid]].mean(axis=1)

    sd_bulk = {pid: float(scores[pid].std(ddof=1)) for pid in ("P1", "P2", "P3")}
    for pid in ("P1", "P2", "P3"):
        scores[f"{pid}_z"] = scores[pid] / sd_bulk[pid]

    if scores.isna().any().any():
        bad = scores.columns[scores.isna().any()].tolist()
        raise SystemExit(f"ERROR: NA panel scores in {bad}")
    for pid in ("P1", "P2", "P3"):
        if not panel_used[pid]:
            raise SystemExit(f"ERROR: no genes usable for {pid}")

    # Gene-level summary (log2 TPM) for QC.
    gene_stats = pd.DataFrame({
        "gene": targets,
        "present_in_all_1037": [g in genes_present for g in targets],
        "n_nonmissing": [int(n_nonmissing[g]) for g in targets],
        "mean_log2TPM": [float(mu[g]) if g in genes_present else np.nan for g in targets],
        "sd_log2TPM": [float(sd[g]) if g in genes_present else np.nan for g in targets],
        "zero_variance": [g in zero_var for g in targets],
    })

    # ------------------------------------------------------------- outputs
    print("[4/6] Writing score tables", flush=True)
    order1037 = list(c1037["case_submitter_id"])
    order200 = list(c200["case_submitter_id"])

    meta_cols = ["case_submitter_id", "case_id", "slide_submitter_id",
                 "rna_sample_submitter_id", "rna_sample_vial", "mapping_rule",
                 "rna_file_name"]
    score_cols = ["P1", "P2", "P3", "P1_z", "P2_z", "P3_z"]
    n_cols = ["n_P1_genes", "n_P2_genes", "n_P3_genes"]

    out = mapping[meta_cols].copy()
    out = out.merge(scores.reset_index().rename(columns={"index": "case_submitter_id"}),
                    on="case_submitter_id", how="left", validate="one_to_one")
    out["n_P1_genes"] = len(panel_used["P1"])
    out["n_P2_genes"] = len(panel_used["P2"])
    out["n_P3_genes"] = len(panel_used["P3"])
    out["z_reference"] = "eligible_1037"
    out["z_reference_n"] = len(cases)
    out["sd_reference_P1"] = sd_bulk["P1"]
    out["sd_reference_P2"] = sd_bulk["P2"]
    out["sd_reference_P3"] = sd_bulk["P3"]

    full_cols = meta_cols + score_cols + n_cols + ["z_reference", "z_reference_n",
                                                   "sd_reference_P1", "sd_reference_P2",
                                                   "sd_reference_P3"]

    df1037 = out.set_index("case_submitter_id").reindex(order1037).reset_index()
    df1037.insert(0, "cohort_order", range(1, len(df1037) + 1))
    df1037 = df1037[["cohort_order"] + full_cols]

    df200 = out.set_index("case_submitter_id").reindex(order200).reset_index()
    df200.insert(0, "cohort_order", range(1, len(df200) + 1))
    df200["in_eligible_1037"] = 1
    df200 = df200[["cohort_order", "in_eligible_1037"] + full_cols]

    for df_out in (df1037, df200):
        for c in score_cols:
            df_out[c] = df_out[c].astype(float).round(6)
        for c in ("sd_reference_P1", "sd_reference_P2", "sd_reference_P3"):
            df_out[c] = df_out[c].astype(float).round(8)

    p1037 = os.path.join(args.outdir, "bulk_panel_scores_1037.csv")
    p200 = os.path.join(args.outdir, "bulk_panel_scores_200.csv")
    df1037.to_csv(p1037, index=False)
    df200.to_csv(p200, index=False)

    # ------------------------------------------------------------- QC checks
    print("[5/6] QC checks", flush=True)
    common = set(order200)
    m = df200.merge(df1037, on="case_submitter_id", suffixes=("_200", "_1037"))
    max_diff_200 = {c: float((m[f"{c}_200"] - m[f"{c}_1037"]).abs().max()) for c in score_cols}
    if max(max_diff_200.values()) > 1e-6:
        raise SystemExit(f"ERROR: 200/1037 score mismatch: {max_diff_200}")

    # Cross-check against the earlier S0 bulk run (G2M_z uses the same mean-z method).
    old_path = f"{DEFAULT_WORK}/bulk_rna/bulk_scores_1037.csv"
    old_check = "not available"
    old_max = float("nan")
    if os.path.isfile(old_path):
        old = pd.read_csv(old_path, dtype={"case_submitter_id": str})
        cmp = df1037[["case_submitter_id", "P3"]].merge(
            old[["case_submitter_id", "G2M_z"]], on="case_submitter_id", how="inner")
        if len(cmp) == len(df1037):
            old_max = float((cmp["P3"] - cmp["G2M_z"]).abs().max())
            old_check = "identical" if old_max <= 1e-5 else f"max abs diff {old_max:.3e}"

    # ------------------------------------------------------------- QC.md
    print("[6/6] Writing QC.md", flush=True)
    hash_by_path = {p: (h, e, ok) for p, h, e, ok in hash_rows}
    fallback = mapping[mapping["mapping_rule"] == "01B_fallback_no_01A"]
    multi01a = mapping[mapping["n_01A_files"].astype(int) > 1]
    missing_cases = mapping[(mapping["mapping_rule"] != "01A_exact") &
                            (mapping["mapping_rule"] != "01B_fallback_no_01A")]

    def overlap(a, b):
        return sorted(set(a) & set(b))

    ov12, ov13, ov23 = overlap(p1_genes, p2_genes), overlap(p1_genes, p3_genes), overlap(p2_genes, p3_genes)
    ov123 = sorted(set(p1_genes) & set(p2_genes) & set(p3_genes))

    # per-panel gene-level SD ranges
    def sd_range(genes):
        vals = [float(sd[g]) for g in genes if g in genes_present]
        return (min(vals), max(vals)) if vals else (float("nan"), float("nan"))

    lines: list[str] = []
    add = lines.append
    add("# Bulk proliferation panel scores (P1/P2/P3) — QC")
    add("")
    add(f"- Generated: {started}")
    add("- Scope: bulk RNA panel scores only. **No OS merge and no survival/Cox analysis were performed.**")
    add("- Cohort: full eligible TCGA-BRCA cohort, 1,037 cases; the 200-case case-cohort is an exact subset.")
    add("- TCGA inputs were opened read-only; no file under `/path/to/tcga/tcga` was modified.")
    add(f"- Script: `{os.path.abspath(__file__)}` (sha256 `{sha256_file(os.path.abspath(__file__))}`)")
    add(f"- Command: `python3 -I {os.path.basename(os.path.abspath(__file__))} --workers {args.workers}`")
    add("- SAP: `SAP_A3_published_proliferation_panel.md` v1.0, locked 2026-11-20, section 5.2 (bulk score).")
    add("")
    add("## 1. Locked input verification")
    add("")
    add("| Input | SHA256 | Expected (SAP A3 lock) | Match |")
    add("|---|---|---|---|")
    for p, h, e, ok in hash_rows:
        add(f"| `{p}` | `{h}` | `{e}` | {'yes' if ok else 'NO'} |")
    add("")
    add("Registry: P1/P2/P3 rows are `status = locked`, `locked_at = 2026-11-20`; "
        "P1 and P2 gene fields match SAP A3 Appendix A exactly. "
        f"`{G2M_NAME}` GMT row has {len(p3_genes)} genes and matches the locked GMT hash.")
    add("")
    add("## 2. Case -> primary-tumour RNA mapping")
    add("")
    add("The locked `bulk_rna/mapping.csv` (sha256 `0289e58a...`) was re-validated row by row "
        "against `omics_index_samples.tsv` and the files on disk: for every case the selected "
        "sample is a primary-tumour (`01`) RNA, is an eligible `01A`/`01B` candidate for that case, "
        "the file exists, and the recorded `n_01A_files`/`n_01B_files` match an independent recount "
        "from the index. Selection rule: `01A` exact; `01B` only when no `01A` exists; when a case "
        "has multiple `01A` files, the largest on-disk file with `file_id` ascending as tie-break.")
    add("")
    add("| Cohort | Cases | Exact `01A` | `01B` fallback | Missing | Scored |")
    add("|---|---:|---:|---:|---:|---:|")
    n200 = len(c200)
    m200 = mapping[mapping["in_casecohort_200"] == "1"]
    add(f"| 1,037 eligible | {len(mapping)} | {n_01A} | {n_01B} | {n_missing} | {len(df1037)} |")
    add(f"| 200-case case-cohort | {n200} | {int((m200['mapping_rule']=='01A_exact').sum())} | "
        f"{int((m200['mapping_rule']=='01B_fallback_no_01A').sum())} | "
        f"{int(len(m200) - (m200['mapping_rule']=='01A_exact').sum() - (m200['mapping_rule']=='01B_fallback_no_01A').sum())} | "
        f"{len(df200)} |")
    add("")
    add(f"- One file per case: {mapping['case_submitter_id'].nunique()} unique cases, "
        f"{mapping['rna_file_name'].nunique()} unique RNA files, 0 duplicate selections.")
    add(f"- Missing cases: {len(missing_cases)}. " +
        ("None." if len(missing_cases) == 0 else ", ".join(missing_cases["case_submitter_id"])))
    add(f"- `01B` fallback cases (no `01A` RNA; {len(fallback)}):")
    add("")
    add("| Case | In 200 | RNA sample | File |")
    add("|---|---:|---|---|")
    for r in fallback.itertuples(index=False):
        add(f"| {r.case_submitter_id} | {r.in_casecohort_200} | `{r.rna_sample_submitter_id}` | `{r.rna_file_name}` |")
    add("")
    add(f"- Cases with more than one `01A` file ({len(multi01a)}; largest selected):")
    add("")
    add("| Case | n `01A` | Selected file |")
    add("|---|---:|---|")
    for r in multi01a.itertuples(index=False):
        add(f"| {r.case_submitter_id} | {r.n_01A_files} | `{r.rna_file_name}` |")
    add("")
    add("Note: the diagnostic WSI barcode uses vial `Z` (`-01Z`) and no RNA sample carries `-01Z`; "
        "\"same sample\" is therefore operationalised as same case + primary-tumour sample type, "
        "with `01A` preferred, per SAP A3 section 4.1.")
    add("")
    add("## 3. Gene coverage and overlaps")
    add("")
    add("| Panel | Definition genes | Present in STAR annotation | Used (G) | Missing |")
    add("|---|---:|---:|---:|---|")
    missing_txt = {
        "P1": ", ".join(p1_missing) if p1_missing else "none",
        "P2": ", ".join(p2_missing) if p2_missing else "none",
        "P3": (f"{len(p3_missing)}: " + ", ".join(p3_missing)) if p3_missing else "none",
    }
    add(f"| P1 Oncotype DX 5-gene | {len(p1_genes)} | {len(p1_used)} | {len(panel_used['P1'])} | {missing_txt['P1']} |")
    add(f"| P2 PAM50 15-gene | {len(p2_genes)} | {len(p2_used)} | {len(panel_used['P2'])} | {missing_txt['P2']} |")
    add(f"| P3 Hallmark G2-M | {len(p3_genes)} | {len(p3_used)} | {len(panel_used['P3'])} | {missing_txt['P3']} |")
    add("")
    alias_lines = []
    for g in p2_genes:
        if g in P2_ALIASES:
            legacy = P2_ALIASES[g]
            if g in genes_present:
                alias_lines.append(f"`{g}` present -> canonical used; legacy `{legacy}` not needed "
                                   f"({'absent from annotation' if legacy in absent_symbols else 'also present, ignored'})")
            elif legacy in genes_present:
                alias_lines.append(f"`{g}` absent -> legacy `{legacy}` used")
            else:
                alias_lines.append(f"`{g}` and `{legacy}` both absent -> missing")
    add("P2 alias handling (SAP A3 section 3.3; applied per matrix, no double counting):")
    add("")
    for x in alias_lines:
        add(f"- {x}")
    add("")
    add(f"- Symbols absent from the STAR annotation ({len(absent_symbols)}): " +
        (", ".join(f"`{g}`" for g in absent_symbols) if absent_symbols else "none") + ".")
    add(f"- Genes present in the annotation but not in all 1,037 samples: "
        + (", ".join(f"`{g}` ({n}/1037)" for g, n in genes_partial.items()) if genes_partial else "none") + ".")
    add(f"- Zero-variance genes across the 1,037 samples: " +
        (", ".join(f"`{g}`" for g in zero_var) if zero_var else "none") + ".")
    add("")
    add("Gene overlaps between panels (definition symbols):")
    add("")
    add("| Pair | n | Genes |")
    add("|---|---:|---|")
    add(f"| P1 ∩ P2 | {len(ov12)} | {', '.join(ov12)} |")
    add(f"| P1 ∩ P3 | {len(ov13)} | {', '.join(ov13)} |")
    add(f"| P2 ∩ P3 | {len(ov23)} | {', '.join(ov23)} |")
    add(f"| P1 ∩ P2 ∩ P3 | {len(ov123)} | {', '.join(ov123)} |")
    add("")
    add("Per-gene log2(TPM+1) SD range across the 1,037 cases:")
    add("")
    add("| Panel | Genes used | Min SD | Max SD |")
    add("|---|---:|---:|---:|")
    for pid, genes in (("P1", p1_genes), ("P2", p2_genes), ("P3", p3_genes)):
        lo, hi = sd_range(genes)
        add(f"| {pid} | {len(panel_used[pid])} | {fmt(lo, 4)} | {fmt(hi, 4)} |")
    add("")
    add("## 4. Score distributions (1,037 eligible cases)")
    add("")
    add("Raw score `P` = unweighted mean of per-gene z-scored log2(TPM+1). "
        "`P_z` = `P / SD(P)` across the 1,037 cases (the HR-per-1-SD scale).")
    add("")
    add(dist_table(df1037, ["P1", "P2", "P3", "P1_z", "P2_z", "P3_z"]))
    add("")
    add("Second-stage SD constants (score-lock values, computed before any outcome merge is allowed):")
    add("")
    add("| Panel | SD of raw score | Mean of raw score |")
    add("|---|---:|---:|")
    for pid in ("P1", "P2", "P3"):
        add(f"| {pid} | {sd_bulk[pid]:.8f} | {df1037[pid].mean():.8f} |")
    add("")
    add("## 5. Correlation among panel scores (1,037 cases)")
    add("")
    add("Pearson:")
    add("")
    add(corr_table(df1037, ["P1", "P2", "P3"], "pearson"))
    add("")
    add("Spearman:")
    add("")
    add(corr_table(df1037, ["P1", "P2", "P3"], "spearman"))
    add("")
    add("## 6. Subset and reproducibility checks")
    add("")
    add(f"- 200-case file: all {len(df200)} cases are present in the 1,037 file; maximum absolute "
        f"difference across P1/P2/P3 raw and z scores: {max(max_diff_200.values()):.2e}. "
        "The 200-case file is a pure subset using the same 1,037-case z-score reference and SD constants.")
    add(f"- Cross-check of P3 against the earlier independent S0 bulk run (`bulk_rna/bulk_scores_1037.csv`, "
        f"column `G2M_z`, same mean-z method and same reference): {old_check}"
        + (f" (max abs diff {old_max:.2e})" if math.isfinite(old_max) else "") + ".")
    add("- All 1,037 STAR files parsed without error; every panel gene used has a non-missing "
        "log2(TPM+1) value in every sample.")
    add("")
    add("## 7. Outputs")
    add("")
    add(f"- `{p1037}` — {len(df1037)} rows, score-lock table (no outcome columns)")
    add(f"- `{p200}` — {len(df200)} rows, exact 200-case subset (no outcome columns)")
    add("")
    add("Output sha256:")
    add("")
    add("| File | SHA256 |")
    add("|---|---|")
    for p in (p1037, p200):
        add(f"| `{p}` | `{sha256_file(p)}` |")
    add("")
    add("## 8. Scope statement")
    add("")
    add("Only P1/P2/P3 scores were computed. `os_event` and `os_time_days` were not merged into any "
        "working table, and no Cox model, log-rank test, C-index, cutoff, subgroup, or outcome "
        "association of any kind was run. The 1,037-case bulk scores are the SAP A3 bulk "
        "positive-control score-lock input; the 200-case file is the matching subset.")
    add("")

    qc_path = os.path.join(args.outdir, "bulk_panel_QC.md")
    with open(qc_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"      wrote {p1037}")
    print(f"      wrote {p200}")
    print(f"      wrote {qc_path}")
    print(f"[done] P1 G={len(panel_used['P1'])}, P2 G={len(panel_used['P2'])}, "
          f"P3 G={len(panel_used['P3'])}; SD={sd_bulk}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
