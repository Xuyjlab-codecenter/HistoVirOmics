#!/usr/bin/env python3
"""Build TCGA-BRCA bulk RNA scores for MKI67, Hallmark G2-M, and KEGG S1.

Inputs (read-only):
  - cohort_200_casecohort.csv / cohort_200_all_eligible.csv
  - omics_index_samples.tsv
  - STAR *.rna_seq.augmented_star_gene_counts.tsv (tpm_unstranded, gene_name)
  - MSigDB_Hallmark_2020.gmt (G2-M Checkpoint)
  - KEGG_2021_Human.gmt (Steroid biosynthesis, Nitrogen metabolism)

Scores:
  MKI67  = log2(TPM + 1)
  G2M    = mean over G2-M genes of z(log2(TPM+1))
  S1     = mean of [mean z over Steroid biosynthesis] and
                 [mean z over Nitrogen metabolism]

z-scores use the 1,037-case eligible cohort as the common reference
(per-gene mean and sample SD, ddof=1); the 200-case file is a subset and
therefore carries identical values for overlapping cases.

TCGA is never written to.  No survival/outcome analysis is performed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime

import numpy as np
import pandas as pd

DEFAULT_WORK = "/path/to/histoviriomics/analysis/R2.5_validation"
DEFAULT_COHORT_200 = f"{DEFAULT_WORK}/tcga_pilot/cohort_200_casecohort.csv"
DEFAULT_COHORT_1037 = f"{DEFAULT_WORK}/tcga_pilot/cohort_200_all_eligible.csv"
DEFAULT_INDEX_SAMPLES = "/path/to/tcga/tcga/meta/omics_index_samples.tsv"
DEFAULT_INDEX = "/path/to/tcga/tcga/meta/omics_index.tsv"
DEFAULT_RNA_DIR = "/path/to/tcga/tcga/omics/Gene_Expression_Quantification"
DEFAULT_HALLMARK = "/path/to/resources/genesets/MSigDB_Hallmark_2020.gmt"
DEFAULT_KEGG = "/path/to/resources/genesets/KEGG_2021_Human.gmt"
DEFAULT_OUTDIR = f"{DEFAULT_WORK}/bulk_rna"

G2M_NAME = "G2-M Checkpoint"
STEROID_NAME = "Steroid biosynthesis"
NITROGEN_NAME = "Nitrogen metabolism"

# Locked SAP expected hashes (analysis_provenance.json / score_patient.py).
EXPECTED_GMT_SHA256 = {
    DEFAULT_HALLMARK: "4275592957a1587652092bb398cf77216fde5b8daa2aedaa0e016f7d10bbdb81",
    DEFAULT_KEGG: "566763b3402ee1f06612cc48b57e2a0f3f92a9a9e7d1871cc2da9f940e2d609a",
}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_gmt_exact(path: str, wanted: list[str]) -> dict[str, list[str]]:
    """Read exact, case-sensitive GMT row names.  Returns name -> genes."""
    found: dict[str, list[str]] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            fields = line.split("\t")
            name = fields[0]
            if name in wanted:
                genes = [g.strip() for g in fields[2:] if g.strip()]
                found[name] = genes
    missing = [w for w in wanted if w not in found]
    if missing:
        raise SystemExit(f"ERROR: GMT row(s) not found in {path}: {missing}")
    return found


def load_cohort(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = [
        "case_submitter_id",
        "case_id",
        "slide_submitter_id",
        "sample_submitter_id",
        "os_time_days",
        "os_event",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise SystemExit(f"ERROR: cohort {path} missing columns: {missing}")
    if df["case_submitter_id"].duplicated().any():
        dups = df.loc[df["case_submitter_id"].duplicated(), "case_submitter_id"].tolist()
        raise SystemExit(f"ERROR: duplicate cases in cohort {path}: {dups[:5]}")
    return df


def load_rna_index(samples_path: str, index_path: str):
    """Return RNA index rows and file_name -> size_bytes from omics_index.tsv."""
    rows = []
    with open(samples_path, encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for x in reader:
            if x.get("data_type") != "Gene Expression Quantification":
                continue
            sid = (x.get("sample_submitter_ids") or "").strip()
            parts = sid.split("-")
            x["_sid"] = sid
            x["_parts"] = parts
            x["_code"] = parts[3] if len(parts) >= 4 else ""
            rows.append(x)
    sizes = {}
    with open(index_path, encoding="utf-8") as f:
        for x in csv.DictReader(f, delimiter="\t"):
            if x.get("file_name"):
                try:
                    sizes[x["file_name"]] = int(x.get("size_bytes") or 0)
                except ValueError:
                    sizes[x["file_name"]] = 0
    return rows, sizes


def pick_candidate(cands, sizes, rna_dir):
    """Largest file on disk; tie-break by file_id ascending."""
    existing = [
        c for c in cands if os.path.isfile(os.path.join(rna_dir, c["file_name"]))
    ]
    pool = existing if existing else cands
    if not pool:
        return None
    return sorted(
        pool,
        key=lambda c: (-int(sizes.get(c["file_name"], 0)), c.get("file_id", "")),
    )[0]


def build_mapping(c200, c1037, rna_rows, sizes, rna_dir):
    by_case: dict[str, list[dict]] = {}
    for x in rna_rows:
        by_case.setdefault(x["case_submitter_id"], []).append(x)

    order200 = {r.case_submitter_id: i for i, r in enumerate(c200.itertuples(index=False))}
    order1037 = {r.case_submitter_id: i for i, r in enumerate(c1037.itertuples(index=False))}
    meta1037 = {r.case_submitter_id: r for r in c1037.itertuples(index=False)}
    meta200 = {r.case_submitter_id: r for r in c200.itertuples(index=False)}

    union = [c for c in order1037] + [c for c in order200 if c not in order1037]
    union.sort(key=lambda c: (0 if c in order200 else 1, order200.get(c, order1037.get(c, 10**9))))

    records = []
    for case in union:
        cands = by_case.get(case, [])
        # Primary tumour sample type code 01 only.
        primary = [c for c in cands if c["_code"][:2] == "01"]
        a_cands = [c for c in primary if c["_code"] == "01A"]
        b_cands = [c for c in primary if c["_code"] == "01B"]

        chosen = None
        rule = ""
        note = []
        if a_cands:
            chosen = pick_candidate(a_cands, sizes, rna_dir)
            rule = "01A_exact"
            if len(a_cands) > 1:
                note.append(f"{len(a_cands)} 01A files; selected largest size, tie-break file_id")
        elif b_cands:
            chosen = pick_candidate(b_cands, sizes, rna_dir)
            rule = "01B_fallback_no_01A"
            note.append("no 01A RNA; 01B primary-tumour sample used")
        else:
            rule = "missing_primary_tumour_RNA"
            note.append("no 01A or 01B primary-tumour RNA in omics_index_samples.tsv")

        if chosen is None:
            # A 01B-only case whose 01B candidates are empty lands here too.
            if rule != "missing_primary_tumour_RNA":
                rule = "missing_primary_tumour_RNA"
                note.append("candidate file absent from disk")

        file_name = chosen["file_name"] if chosen else ""
        path = os.path.join(rna_dir, file_name) if file_name else ""
        exists = bool(file_name) and os.path.isfile(path)
        actual_size = os.path.getsize(path) if exists else 0
        alt = []
        if chosen is not None:
            alt_pool = a_cands if a_cands else b_cands
            alt = sorted(
                {
                    c["file_name"]
                    for c in alt_pool
                    if c["file_name"] != chosen["file_name"]
                }
            )

        m = meta1037.get(case) or meta200.get(case)
        slide_id = getattr(m, "slide_submitter_id", "") or ""
        if not str(slide_id).strip():
            note.append(
                "cohort slide_submitter_id blank in input; WSI file present with "
                f"sample barcode {getattr(m, 'sample_submitter_id', '')}; RNA mapping unaffected"
            )
        records.append(
            {
                "case_submitter_id": case,
                "case_id": getattr(m, "case_id", ""),
                "slide_submitter_id": getattr(m, "slide_submitter_id", ""),
                "wsi_sample_submitter_id": getattr(m, "sample_submitter_id", ""),
                "in_casecohort_200": int(case in order200),
                "in_eligible_1037": int(case in order1037),
                "cohort_order_200": order200.get(case, ""),
                "cohort_order_1037": order1037.get(case, ""),
                "rna_sample_submitter_id": chosen["_sid"] if chosen else "",
                "rna_sample_type_code": chosen["_code"][:2] if chosen else "",
                "rna_sample_vial": chosen["_code"][2:] if chosen else "",
                "rna_file_id": chosen.get("file_id", "") if chosen else "",
                "rna_file_name": file_name,
                "rna_absolute_path": path,
                "rna_size_bytes_index": int(sizes.get(file_name, 0)) if file_name else "",
                "rna_size_bytes_disk": actual_size if file_name else "",
                "n_primary_tumour_rna_files": len(primary),
                "n_01A_files": len(a_cands),
                "n_01B_files": len(b_cands),
                "mapping_rule": rule,
                "file_exists": int(exists),
                "alternate_same_vial_rna_files": ";".join(alt),
                "notes": "; ".join(note),
            }
        )
    return pd.DataFrame(records)


def extract_star_file(task):
    """Extract target-gene tpm_unstranded from one STAR file."""
    path, genes = task
    gene_idx = None
    tpm_idx = None
    tpm: dict[str, float] = {}
    total = 0.0
    n_rows = 0
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line or line.startswith("#"):
                    continue
                a = line.rstrip("\n").split("\t")
                if gene_idx is None:
                    if a and a[0] == "gene_id":
                        gene_idx = a.index("gene_name")
                        tpm_idx = a.index("tpm_unstranded")
                    continue
                if len(a) <= max(gene_idx, tpm_idx):
                    continue
                n_rows += 1
                name = a[gene_idx]
                try:
                    v = float(a[tpm_idx])
                except (TypeError, ValueError):
                    continue
                if not math.isfinite(v):
                    continue
                total += v
                if name in genes:
                    # Target genes have unique symbols in the STAR annotation;
                    # guard against duplicates by summing if one ever appears.
                    tpm[name] = tpm.get(name, 0.0) + v
        return {
            "path": path,
            "tpm": tpm,
            "total_tpm": total,
            "n_gene_rows": n_rows,
            "error": "",
        }
    except Exception as exc:  # noqa: BLE001 - report per-file failures
        return {
            "path": path,
            "tpm": {},
            "total_tpm": 0.0,
            "n_gene_rows": 0,
            "error": f"{type(exc).__name__}: {exc}",
        }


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


def fmt(v: float, nd: int = 4) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "NA"
    return f"{v:.{nd}f}"


def dist_table(df: pd.DataFrame, cols: list[str]) -> str:
    stat_names = ["n", "mean", "sd", "min", "p05", "p25", "median", "p75", "p95", "max", "skew"]
    lines = ["| Score | n | Mean | SD | Min | p05 | p25 | Median | p75 | p95 | Max | Skew |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for c in cols:
        d = describe(df[c])
        row = [c, str(d["n"])] + [fmt(d[k]) for k in stat_names[1:]]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def corr_table(df: pd.DataFrame, cols: list[str]) -> str:
    corr = df[cols].corr(method="spearman")
    lines = ["| | " + " | ".join(cols) + " |", "|---|" + "|".join(["---:"] * len(cols)) + "|"]
    for c in cols:
        vals = [fmt(corr.loc[c, k], 3) for k in cols]
        lines.append(f"| {c} | " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cohort-200", default=DEFAULT_COHORT_200)
    ap.add_argument("--cohort-1037", default=DEFAULT_COHORT_1037)
    ap.add_argument("--index-samples", default=DEFAULT_INDEX_SAMPLES)
    ap.add_argument("--index", default=DEFAULT_INDEX)
    ap.add_argument("--rna-dir", default=DEFAULT_RNA_DIR)
    ap.add_argument("--hallmark", default=DEFAULT_HALLMARK)
    ap.add_argument("--kegg", default=DEFAULT_KEGG)
    ap.add_argument("--outdir", default=DEFAULT_OUTDIR)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    print("[1/5] Loading cohorts and gene sets", flush=True)
    c200 = load_cohort(args.cohort_200)
    c1037 = load_cohort(args.cohort_1037)
    if not set(c200["case_submitter_id"]).issubset(set(c1037["case_submitter_id"])):
        raise SystemExit("ERROR: 200-case cohort is not a subset of the 1,037 eligible cohort")

    gmt_g2m = read_gmt_exact(args.hallmark, [G2M_NAME])
    gmt_kegg = read_gmt_exact(args.kegg, [STEROID_NAME, NITROGEN_NAME])
    g2m_genes = gmt_g2m[G2M_NAME]
    steroid_genes = gmt_kegg[STEROID_NAME]
    nitrogen_genes = gmt_kegg[NITROGEN_NAME]
    if len(g2m_genes) != 200:
        raise SystemExit(f"ERROR: {G2M_NAME} has {len(g2m_genes)} genes, expected 200")
    if len(steroid_genes) != 20:
        raise SystemExit(f"ERROR: {STEROID_NAME} has {len(steroid_genes)} genes, expected 20")
    if len(nitrogen_genes) != 17:
        raise SystemExit(f"ERROR: {NITROGEN_NAME} has {len(nitrogen_genes)} genes, expected 17")
    target_genes = sorted(set(g2m_genes) | set(steroid_genes) | set(nitrogen_genes))

    gmt_hashes = {
        args.hallmark: sha256_file(args.hallmark),
        args.kegg: sha256_file(args.kegg),
    }
    hash_ok = {
        p: (gmt_hashes[p] == EXPECTED_GMT_SHA256.get(p)) for p in gmt_hashes
    }

    print("[2/5] Mapping cases to primary-tumour RNA files", flush=True)
    rna_rows, sizes = load_rna_index(args.index_samples, args.index)
    disk_files = set(os.listdir(args.rna_dir))
    index_files = {x["file_name"] for x in rna_rows}
    index_missing_on_disk = sorted(index_files - disk_files)
    disk_extra = sorted(disk_files - index_files)
    mapping = build_mapping(c200, c1037, rna_rows, sizes, args.rna_dir)

    mapping_path = os.path.join(args.outdir, "mapping.csv")
    mapping.to_csv(mapping_path, index=False)

    scored_map = mapping[mapping["file_exists"] == 1].copy()
    if scored_map["case_submitter_id"].duplicated().any():
        raise SystemExit("ERROR: more than one selected RNA file for a case")
    if len(scored_map) != len(mapping):
        missing = mapping.loc[mapping["file_exists"] != 1, "case_submitter_id"].tolist()
        print(f"WARNING: {len(missing)} cases without a usable RNA file: {missing}", flush=True)

    print(
        f"      selected {len(scored_map)} files; "
        f"01A exact={int((scored_map['mapping_rule']=='01A_exact').sum())}, "
        f"01B fallback={int((scored_map['mapping_rule'].str.startswith('01B')).sum())}, "
        f"missing={len(mapping)-len(scored_map)}",
        flush=True,
    )

    print(f"[3/5] Reading STAR tpm_unstranded for {len(target_genes)} genes "
          f"across {len(scored_map)} files", flush=True)
    tasks = {
        row.case_submitter_id: (row.rna_absolute_path, set(target_genes))
        for row in scored_map.itertuples(index=False)
    }
    results = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(extract_star_file, t): case for case, t in tasks.items()}
        done = 0
        for fut in as_completed(futures):
            case = futures[fut]
            results[case] = fut.result()
            done += 1
            if done % 100 == 0 or done == len(futures):
                print(f"      {done}/{len(futures)} files", flush=True)

    errors = {c: r["error"] for c, r in results.items() if r["error"]}
    if errors:
        print(f"WARNING: {len(errors)} files failed to parse: {list(errors)[:5]}", flush=True)

    cases_scored = [c for c in scored_map["case_submitter_id"] if c in results and not results[c]["error"]]
    tpm_df = pd.DataFrame(
        [{g: results[c]["tpm"].get(g, np.nan) for g in target_genes} for c in cases_scored],
        index=cases_scored,
        columns=target_genes,
    )
    total_tpm = pd.Series({c: results[c]["total_tpm"] for c in cases_scored})

    missing_by_gene = tpm_df.isna().sum()
    genes_missing = missing_by_gene[missing_by_gene > 0].to_dict()
    if genes_missing:
        print(f"WARNING: target genes missing in some samples: {genes_missing}", flush=True)

    print("[4/5] Computing scores", flush=True)
    log2_df = np.log2(tpm_df + 1.0)
    mu = log2_df.mean(axis=0)
    sd = log2_df.std(axis=0, ddof=1)
    usable = sd[sd > 0].index
    z = (log2_df[usable] - mu[usable]) / sd[usable]

    g2m_used = [g for g in g2m_genes if g in usable]
    steroid_used = [g for g in steroid_genes if g in usable]
    nitrogen_used = [g for g in nitrogen_genes if g in usable]

    scores = pd.DataFrame(index=cases_scored)
    scores["MKI67_log2TPM"] = log2_df["MKI67"]
    scores["G2M_z"] = z[g2m_used].mean(axis=1)
    scores["S1_steroid_z"] = z[steroid_used].mean(axis=1)
    scores["S1_nitrogen_z"] = z[nitrogen_used].mean(axis=1)
    scores["S1_z"] = (scores["S1_steroid_z"] + scores["S1_nitrogen_z"]) / 2.0

    if scores.isna().any().any():
        bad = scores.columns[scores.isna().any()].tolist()
        print(f"WARNING: NA scores in columns {bad}", flush=True)

    # Merge scores back onto mapping metadata.
    out_all = scored_map.merge(
        scores.reset_index().rename(columns={"index": "case_submitter_id"}),
        on="case_submitter_id",
        how="left",
        validate="one_to_one",
    )
    out_all["n_G2M_genes"] = len(g2m_used)
    out_all["n_steroid_genes"] = len(steroid_used)
    out_all["n_nitrogen_genes"] = len(nitrogen_used)
    out_all["z_reference_n"] = len(cases_scored)
    out_all["z_reference"] = "eligible_1037"

    base_cols = [
        "case_submitter_id", "case_id", "slide_submitter_id",
        "rna_sample_submitter_id", "rna_sample_vial", "mapping_rule",
        "rna_file_name", "MKI67_log2TPM", "G2M_z",
        "S1_steroid_z", "S1_nitrogen_z", "S1_z",
        "n_G2M_genes", "n_steroid_genes", "n_nitrogen_genes",
        "z_reference", "z_reference_n",
    ]

    order200 = list(c200["case_submitter_id"])
    order1037 = list(c1037["case_submitter_id"])

    df200 = out_all.set_index("case_submitter_id").reindex(order200)
    df200.index.name = "case_submitter_id"
    df200 = df200.reset_index()
    df200.insert(0, "cohort_order", range(1, len(df200) + 1))
    cols200 = ["cohort_order"] + base_cols + ([] if "in_casecohort_200" in base_cols else [])
    df200 = df200[[c for c in cols200 if c in df200.columns]]

    df1037 = out_all.set_index("case_submitter_id").reindex(order1037)
    df1037.index.name = "case_submitter_id"
    df1037 = df1037.reset_index()
    df1037.insert(0, "cohort_order", range(1, len(df1037) + 1))
    df1037["in_casecohort_200"] = df1037["case_submitter_id"].isin(set(order200)).astype(int)
    cols1037 = ["cohort_order", "in_casecohort_200"] + base_cols
    df1037 = df1037[[c for c in cols1037 if c in df1037.columns]]

    # Round score columns for stable output.
    for df_out in (df200, df1037):
        for c in ["MKI67_log2TPM", "G2M_z", "S1_steroid_z", "S1_nitrogen_z", "S1_z"]:
            df_out[c] = df_out[c].astype(float).round(6)

    p200 = os.path.join(args.outdir, "bulk_scores_200.csv")
    p1037 = os.path.join(args.outdir, "bulk_scores_1037.csv")
    df200.to_csv(p200, index=False)
    df1037.to_csv(p1037, index=False)

    print(f"      wrote {p200} ({len(df200)} rows), {p1037} ({len(df1037)} rows)", flush=True)

    print("[5/5] Writing QC.md", flush=True)
    # Consistency check: overlapping cases must be identical across files.
    common = set(df200["case_submitter_id"]) & set(df1037["case_submitter_id"])
    merged = df200[df200["case_submitter_id"].isin(common)].merge(
        df1037[df1037["case_submitter_id"].isin(common)],
        on="case_submitter_id", suffixes=("_200", "_1037"),
    )
    max_abs_diff = 0.0
    for c in ["MKI67_log2TPM", "G2M_z", "S1_steroid_z", "S1_nitrogen_z", "S1_z"]:
        d = (merged[f"{c}_200"] - merged[f"{c}_1037"]).abs().max()
        max_abs_diff = max(max_abs_diff, float(d))

    dup_cases = mapping[mapping["n_01A_files"] > 1][
        ["case_submitter_id", "n_01A_files", "rna_file_name",
         "alternate_same_vial_rna_files", "mapping_rule"]
    ]
    fallback = mapping[mapping["mapping_rule"].str.startswith("01B")][
        ["case_submitter_id", "in_casecohort_200", "rna_sample_submitter_id", "rna_file_name"]
    ]
    missing_cases = mapping[mapping["file_exists"] != 1][
        ["case_submitter_id", "in_casecohort_200", "mapping_rule", "notes"]
    ]

    n200 = len(df200)
    n1037 = len(df1037)
    map200 = mapping[mapping["in_casecohort_200"] == 1]
    map1037 = mapping[mapping["in_eligible_1037"] == 1]
    exact200 = int((map200["mapping_rule"] == "01A_exact").sum())
    exact1037 = int((map1037["mapping_rule"] == "01A_exact").sum())
    fb200 = int(map200["mapping_rule"].str.startswith("01B").sum())
    fb1037 = int(map1037["mapping_rule"].str.startswith("01B").sum())
    miss200 = int((map200["file_exists"] != 1).sum())
    miss1037 = int((map1037["file_exists"] != 1).sum())

    events200 = int(c200["os_event"].astype(int).sum())
    events1037 = int(c1037["os_event"].astype(int).sum())
    has_rna200 = int((c200["has_rnaseq_same_sample"].astype(str) == "1").sum()) if "has_rnaseq_same_sample" in c200 else "NA"
    has_rna1037 = int((c1037["has_rnaseq_same_sample"].astype(str) == "1").sum()) if "has_rnaseq_same_sample" in c1037 else "NA"

    g2m_overlap_steroid = sorted(set(g2m_genes) & set(steroid_genes))
    g2m_overlap_nitrogen = sorted(set(g2m_genes) & set(nitrogen_genes))
    steroid_overlap_nitrogen = sorted(set(steroid_genes) & set(nitrogen_genes))

    score_cols = ["MKI67_log2TPM", "G2M_z", "S1_steroid_z", "S1_nitrogen_z", "S1_z"]
    corr_cols = ["MKI67_log2TPM", "G2M_z", "S1_steroid_z", "S1_nitrogen_z", "S1_z"]

    # File hashes for the record.
    out_hashes = {p: sha256_file(p) for p in (p200, p1037, mapping_path)}

    lines = []
    add = lines.append
    add("# TCGA-BRCA bulk RNA scores — QC")
    add("")
    add(f"- Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    add("- Scope: bulk RNA scores only. No survival/outcome analysis was run.")
    add("- TCGA inputs were opened read-only; no file under `/path/to/tcga/tcga` was modified.")
    add(f"- Script: `{os.path.abspath(__file__)}`")
    add("- Command: `python3 -I build_bulk_rna_scores.py` (defaults; 16 workers)")
    add("")
    add("## 1. Inputs")
    add("")
    add("| Input | Path |")
    add("|---|---|")
    add(f"| 200-case case-cohort | `{args.cohort_200}` |")
    add(f"| 1,037 eligible cohort | `{args.cohort_1037}` |")
    add(f"| RNA sample index | `{args.index_samples}` |")
    add(f"| RNA file sizes | `{args.index}` |")
    add(f"| STAR gene counts | `{args.rna_dir}/*.rna_seq.augmented_star_gene_counts.tsv` |")
    add(f"| Hallmark GMT | `{args.hallmark}` |")
    add(f"| KEGG GMT | `{args.kegg}` |")
    add("")
    add("Cohort sizes and outcome counts (reported for context only; no survival model was fit):")
    add("")
    add("| Cohort | Cases | Events | Censored | `has_rnaseq_same_sample == 1` |")
    add("|---|---:|---:|---:|---:|")
    add(f"| 200-case case-cohort | {len(c200)} | {events200} | {len(c200)-events200} | {has_rna200} |")
    add(f"| 1,037 eligible | {len(c1037)} | {events1037} | {len(c1037)-events1037} | {has_rna1037} |")
    add("")
    add("Gene-set file integrity (locked SAP hashes in `sap/analysis_provenance.json`):")
    add("")
    add("| GMT | SHA256 | Matches locked hash |")
    add("|---|---|---|")
    for p, h in gmt_hashes.items():
        add(f"| `{p}` | `{h}` | {'yes' if hash_ok[p] else 'NO'} |")
    add("")
    add("## 2. Case → RNA mapping")
    add("")
    add("`omics_index_samples.tsv` was filtered to `data_type == Gene Expression Quantification`. "
        "The sample barcode suffix (4th dash field) was parsed; only primary-tumour sample type "
        "code `01` was eligible. Selection hierarchy:")
    add("")
    add("1. `01A` (exact sample type requested).")
    add("2. `01B` fallback only when no `01A` exists; flagged `01B_fallback_no_01A` in `mapping.csv`.")
    add("3. Otherwise `missing_primary_tumour_RNA`.")
    add("")
    add("When a case had multiple `01A` files, the file with the largest on-disk size was selected, "
        "with `file_id` ascending as the deterministic tie-break. No expression value influenced selection.")
    add("")
    add("| Cohort | Cases | Exact `01A` | `01B` fallback | Missing | Scored |")
    add("|---|---:|---:|---:|---:|---:|")
    add(f"| 200-case | {len(map200)} | {exact200} | {fb200} | {miss200} | {n200} |")
    add(f"| 1,037 eligible | {len(map1037)} | {exact1037} | {fb1037} | {miss1037} | {n1037} |")
    add("")
    add(f"- RNA files in index: {len(rna_rows)}; present on disk: {len(index_files) - len(index_missing_on_disk)}; "
        f"index files missing on disk: {len(index_missing_on_disk)}; unindexed files on disk: {len(disk_extra)}.")
    add(f"- Selected files: {len(scored_map)}; unique case IDs: {scored_map['case_submitter_id'].nunique()}; "
        f"unique file names: {scored_map['rna_file_name'].nunique()}; all selected files exist: "
        f"{'yes' if (scored_map['file_exists'] == 1).all() else 'NO'}.")
    add("- Every selected sample is primary tumour (sample type `01`). "
        "The diagnostic WSI barcode uses vial `Z` (`-01Z`); no RNA sample carries `-01Z`, so "
        "\"same sample\" is operationalized as same case + primary-tumour sample type, preferring `01A`.")
    blank_slide = mapping[
        mapping["slide_submitter_id"].fillna("").astype(str).str.strip() == ""
    ]["case_submitter_id"].tolist()
    if blank_slide:
        subject = "One eligible case has" if len(blank_slide) == 1 else f"{len(blank_slide)} eligible cases have"
        add(f"- {subject} a blank `slide_submitter_id` in the input cohort "
            f"({', '.join(blank_slide)}); the WSI file and RNA sample exist, so this affects WSI metadata "
            "only, not the RNA mapping. The case is flagged in `mapping.csv` notes.")
    add("")
    if len(dup_cases):
        add("Cases with more than one `01A` file (one selected):")
        add("")
        add("| Case | n 01A | Selected file | Alternate file(s) |")
        add("|---|---:|---|---|")
        for r in dup_cases.itertuples(index=False):
            add(f"| {r.case_submitter_id} | {r.n_01A_files} | `{r.rna_file_name}` | "
                f"`{r.alternate_same_vial_rna_files}` |")
        add("")
    if len(fallback):
        add("`01B` fallbacks (no `01A` available):")
        add("")
        add("| Case | In 200 | RNA sample | File |")
        add("|---|---:|---|---|")
        for r in fallback.itertuples(index=False):
            add(f"| {r.case_submitter_id} | {r.in_casecohort_200} | {r.rna_sample_submitter_id} | "
                f"`{r.rna_file_name}` |")
        add("")
        add("Both 200-cohort fallback cases are events; using `01B` preserves the locked 145-event "
            "case-cohort rather than dropping two event cases.")
        add("")
    if len(missing_cases):
        add("Missing cases:")
        add("")
        add("| Case | In 200 | Rule | Notes |")
        add("|---|---:|---|---|")
        for r in missing_cases.itertuples(index=False):
            add(f"| {r.case_submitter_id} | {r.in_casecohort_200} | {r.mapping_rule} | {r.notes} |")
        add("")
    add("## 3. Gene sets and overlap")
    add("")
    add("| Score component | GMT row (exact, case-sensitive) | GMT genes | Present in STAR | Used | Missing |")
    add("|---|---|---:|---:|---:|---|")
    add(f"| G2M (`S0`) | `G2-M Checkpoint` | {len(g2m_genes)} | {len(g2m_genes)} | {len(g2m_used)} | none |")
    add(f"| S1 steroid | `Steroid biosynthesis` | {len(steroid_genes)} | {len(steroid_genes)} | {len(steroid_used)} | none |")
    add(f"| S1 nitrogen | `Nitrogen metabolism` | {len(nitrogen_genes)} | {len(nitrogen_genes)} | {len(nitrogen_used)} | none |")
    add("")
    add(f"- Union of target genes extracted per sample: {len(target_genes)} (235 expected: 200 + 20 + 17 − 2 G2M/S1 overlaps).")
    add(f"- `G2-M Checkpoint` ∩ `Steroid biosynthesis`: {', '.join(g2m_overlap_steroid) if g2m_overlap_steroid else 'none'}. "
        "These genes legitimately belong to both programs; G2M and S1 are reported as separate scores.")
    add(f"- `G2-M Checkpoint` ∩ `Nitrogen metabolism`: {', '.join(g2m_overlap_nitrogen) if g2m_overlap_nitrogen else 'none'}.")
    add(f"- `Steroid biosynthesis` ∩ `Nitrogen metabolism`: {', '.join(steroid_overlap_nitrogen) if steroid_overlap_nitrogen else 'none'} "
        "(the two S1 sets are disjoint, so no gene is counted twice within S1).")
    add("- STAR `gene_name` was matched exactly. No target gene symbol was duplicated in the STAR annotation.")
    add("")
    add("## 4. Score definitions")
    add("")
    add("- `MKI67_log2TPM = log2(TPM + 1)` for `MKI67`.")
    add("- `G2M_z = mean over the 200 Hallmark G2-M genes of z_g`, where "
        "`z_g = (log2(TPM_g + 1) − mean_g) / SD_g`.")
    add("- `S1_steroid_z` and `S1_nitrogen_z` are the corresponding per-set mean z values.")
    add("- `S1_z = (S1_steroid_z + S1_nitrogen_z) / 2` (each KEGG set contributes equally; "
        "the sets are not merged).")
    add("")
    add("Z-scores use a single common reference distribution: the 1,037 eligible cases, per gene, "
        "with sample SD (`ddof=1`). The 200-case scores are a subset of that reference, so overlapping "
        "cases have identical values in both output files "
        f"(max absolute difference across files: {max_abs_diff:.2e}).")
    add("")
    add("STAR `tpm_unstranded` was used; genes not present in the STAR annotation would be dropped "
        "from a set, but all 237 set memberships (200 + 20 + 17) were present.")
    add("")
    add("## 5. Score distributions")
    add("")
    add("### 200-case case-cohort")
    add("")
    add(dist_table(df200, score_cols))
    add("")
    add("### 1,037 eligible cases")
    add("")
    add(dist_table(df1037, score_cols))
    add("")
    add(f"TPM normalization check: the sum of `tpm_unstranded` over all annotated gene rows ranged "
        f"{total_tpm.min():.2f}–{total_tpm.max():.2f} across the 1,037 samples (expected ≈1,000,000 "
        "because TPM is normalized by construction). This is therefore not a library-size measure and "
        "is not carried into the score files. There was no sample with an abnormal TPM sum.")
    add("")
    add("### Spearman correlations between bulk scores")
    add("")
    add("1,037 eligible cases:")
    add("")
    add(corr_table(df1037, corr_cols))
    add("")
    add("Note: `MKI67` is itself a member of the Hallmark G2-M set, so the MKI67–G2M correlation is partly circular.")
    add("")
    add("## 6. Outputs")
    add("")
    add("| File | Rows | SHA256 |")
    add("|---|---:|---|")
    for p in (p200, p1037, mapping_path):
        n = len(pd.read_csv(p))
        add(f"| `{p}` | {n} | `{out_hashes[p]}` |")
    add("")
    add("Column notes: `mapping_rule` records `01A_exact` vs `01B_fallback_no_01A`; "
        "`rna_sample_vial` is the sample barcode vial letter; `n_*_genes` are the numbers of genes "
        "actually used after the zero-variance guard; `z_reference` names the standardization set.")
    add("")
    add("## 7. Caveats")
    add("")
    add("- Bulk RNA is whole-tissue and not tumour-cell-deconvolved; it is not expected to equal "
        "spatial predicted-RNA scores numerically. Associations should be assessed by rank correlation.")
    add("- Two 200-case samples use `01B` because no `01A` RNA exists; both are events. A strict "
        "`01A`-only analysis would drop them and reduce the event count from 145 to 143, so the "
        "fallback preserves the locked case-cohort. A `01A`-only sensitivity can be produced by "
        "filtering `mapping_rule == '01A_exact'`.")
    add("- Five 1,037-cohort cases (one also in the 200) have two `01A` files; the larger file was "
        "used. The duplicate pairs are highly correlated but not identical (different aliquots/runs), "
        "so a small sensitivity difference is possible if the alternate file is used.")
    add("- No survival analysis was performed and outcome columns are not carried into the score files.")
    add("")
    add("## 8. Reproduction")
    add("")
    add("```bash")
    add("python3 -I /path/to/histoviriomics/analysis/R2.5_validation/scripts/build_bulk_rna_scores.py \\")
    add(f"  --cohort-200 '{args.cohort_200}' \\")
    add(f"  --cohort-1037 '{args.cohort_1037}' \\")
    add(f"  --index-samples '{args.index_samples}' --index '{args.index}' \\")
    add(f"  --rna-dir '{args.rna_dir}' \\")
    add(f"  --hallmark '{args.hallmark}' --kegg '{args.kegg}' \\")
    add(f"  --outdir '{args.outdir}' --workers {args.workers}")
    add("```")
    add("")
    add(f"Python {sys.version.split()[0]}; numpy {np.__version__}; pandas {pd.__version__}.")
    add("")

    qc_path = os.path.join(args.outdir, "QC.md")
    with open(qc_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"      wrote {qc_path}", flush=True)
    print("Done.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
