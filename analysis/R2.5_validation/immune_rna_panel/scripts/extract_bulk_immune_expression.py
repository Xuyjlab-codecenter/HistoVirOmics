#!/usr/bin/env python3
"""Extract bulk RNA expression for the 36 locked A9 immune-region genes in TCGA-BRCA.

For each of the 1,037 eligible cases, read the STAR gene-count file selected by
bulk_rna/mapping.csv, match the 36 registry genes by exact gene_name, and read
tpm_unstranded.  x_ig = log2(TPM_ig + 1); z_ig = (x_ig - mean_g) / sd_g with the
mean and sample SD (ddof=1) taken across the 1,037 eligible cases.

Outputs (wide, one row per case):
  bulk_immune_rna_1037.csv
  bulk_immune_rna_200.csv          (exact subset; same 1,037-case z reference)
  bulk_immune_rna_QC_by_gene.csv
  bulk_immune_rna_QC.json

No OS/outcome column is read, merged, or written.  TCGA inputs are read-only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime

import numpy as np
import pandas as pd

WORK = "/path/to/histoviriomics/analysis/R2.5_validation"
DEFAULT_REGISTRY = f"{WORK}/immune_rna_panel/immune_rna_registry.tsv"
DEFAULT_SAP = f"{WORK}/immune_rna_panel/SAP_A9_immune_rna_panel.md"
DEFAULT_PROVENANCE = f"{WORK}/immune_rna_panel/analysis_provenance_immune_rna.json"
DEFAULT_MAPPING = f"{WORK}/bulk_rna/mapping.csv"
DEFAULT_COHORT_1037 = f"{WORK}/tcga_pilot/cohort_200_all_eligible.csv"
DEFAULT_COHORT_200 = f"{WORK}/tcga_pilot/cohort_200_casecohort.csv"
DEFAULT_OUTDIR = f"{WORK}/immune_rna_panel"

N_GENES = 36
N_CASES = 1037
N_CASES_200 = 200


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def scan_file(path: str, genes: list[str]) -> dict:
    """Parse one STAR augmented gene-count file.

    Returns tpm_unstranded for the requested gene symbols plus per-file QC.
    Rows with an empty gene_name (N_unmapped/N_multimapping/N_noFeature/
    N_ambiguous) are excluded from gene-row counts and the TPM sum.
    """
    gset = set(genes)
    hits: dict[str, list[float]] = {}
    n_gene_rows = 0
    n_tpm_non_numeric = 0
    n_tpm_negative = 0
    tpm_sum = 0.0
    tpm_idx = None
    name_idx = None
    header_seen = False
    with open(path, "r", encoding="utf-8", newline="") as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if not header_seen:
                if "gene_name" not in parts or "tpm_unstranded" not in parts:
                    raise ValueError(f"{path}: header lacks gene_name/tpm_unstranded")
                name_idx = parts.index("gene_name")
                tpm_idx = parts.index("tpm_unstranded")
                header_seen = True
                continue
            if len(parts) <= max(name_idx, tpm_idx):
                continue
            gene = parts[name_idx]
            if gene == "":
                continue
            n_gene_rows += 1
            raw = parts[tpm_idx]
            try:
                tpm = float(raw)
            except (TypeError, ValueError):
                n_tpm_non_numeric += 1
                tpm = float("nan")
            if math.isfinite(tpm):
                tpm_sum += tpm
                if tpm < 0:
                    n_tpm_negative += 1
            if gene in gset:
                hits.setdefault(gene, []).append(tpm)
    if not header_seen:
        raise ValueError(f"{path}: no header line")
    values = {}
    missing = []
    duplicated = {}
    nonfinite = {}
    for g in genes:
        vals = hits.get(g, [])
        if len(vals) == 0:
            missing.append(g)
            values[g] = float("nan")
            continue
        if len(vals) > 1:
            duplicated[g] = len(vals)
        # Exact-symbol match; keep first finite, non-negative value and surface
        # duplication in QC rather than silently summing.
        finite = [v for v in vals if math.isfinite(v) and v >= 0]
        if not finite:
            nonfinite[g] = len(vals)
            values[g] = float("nan")
        else:
            values[g] = math.log2(finite[0] + 1.0)
    return {
        "path": path,
        "values": values,
        "n_gene_rows": n_gene_rows,
        "n_tpm_non_numeric": n_tpm_non_numeric,
        "n_tpm_negative": n_tpm_negative,
        "tpm_sum": tpm_sum,
        "n_genes_found": len(genes) - len(missing) - len(nonfinite),
        "missing": missing,
        "nonfinite": nonfinite,
        "duplicated": duplicated,
    }


def describe(values: np.ndarray) -> dict:
    s = pd.Series(values, dtype="float64")
    q = s.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
    return {
        "n": int(s.notna().sum()),
        "n_missing": int(s.isna().sum()),
        "mean": float(s.mean()),
        "sd": float(s.std(ddof=1)),
        "min": float(s.min()),
        "p05": float(q.loc[0.05]),
        "p25": float(q.loc[0.25]),
        "median": float(q.loc[0.5]),
        "p75": float(q.loc[0.75]),
        "p95": float(q.loc[0.95]),
        "max": float(s.max()),
        "skew": float(s.skew()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--registry", default=DEFAULT_REGISTRY)
    ap.add_argument("--sap", default=DEFAULT_SAP)
    ap.add_argument("--provenance", default=DEFAULT_PROVENANCE)
    ap.add_argument("--mapping", default=DEFAULT_MAPPING)
    ap.add_argument("--cohort-1037", default=DEFAULT_COHORT_1037)
    ap.add_argument("--cohort-200", default=DEFAULT_COHORT_200)
    ap.add_argument("--outdir", default=DEFAULT_OUTDIR)
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()

    outdir = os.path.abspath(args.outdir)
    os.makedirs(outdir, exist_ok=True)

    # ---- Locked-input verification -------------------------------------
    prov = json.load(open(args.provenance, encoding="utf-8"))
    checks = {
        "sap": (args.sap, prov["hashes"]["sap_sha256"]),
        "registry": (args.registry, prov["hashes"]["registry_sha256"]),
        "mapping": (args.mapping, prov["hashes"]["inputs"]["bulk_mapping"]["sha256"]),
        "cohort_1037": (args.cohort_1037,
                        prov["hashes"]["inputs"]["cohort_200_all_eligible"]["sha256"]),
        "cohort_200": (args.cohort_200,
                       prov["hashes"]["inputs"]["cohort_200_casecohort"]["sha256"]),
    }
    input_hashes = {}
    for key, (path, expected) in checks.items():
        got = sha256_file(path)
        input_hashes[key] = {"path": path, "sha256": got,
                             "expected_sha256": expected, "match": got == expected}
        if got != expected:
            raise SystemExit(f"ERROR: locked input hash mismatch for {key}: {path}")
    print("Locked input hashes verified (SAP, registry, mapping, cohorts).")

    # ---- Registry -------------------------------------------------------
    reg = pd.read_csv(args.registry, sep="\t", dtype=str, keep_default_na=False)
    expected_cols = ["gene", "category", "expected_direction", "aliases", "notes"]
    if list(reg.columns) != expected_cols:
        raise SystemExit(f"ERROR: registry columns {list(reg.columns)} != {expected_cols}")
    genes = reg["gene"].tolist()
    if len(genes) != N_GENES or len(set(genes)) != N_GENES:
        raise SystemExit(f"ERROR: registry has {len(genes)} rows / {len(set(genes))} unique")
    gene_list_hash = hashlib.sha256(("\n".join(genes) + "\n").encode()).hexdigest()
    if gene_list_hash != prov["hashes"]["gene_list_sha256"]:
        raise SystemExit("ERROR: gene-list hash does not match locked provenance")
    print(f"Registry: {len(genes)} unique locked genes; gene-list hash verified.")

    # ---- Mapping --------------------------------------------------------
    mp = pd.read_csv(args.mapping, dtype=str, keep_default_na=False)
    required = ["case_submitter_id", "cohort_order_1037", "cohort_order_200",
                "in_casecohort_200", "in_eligible_1037", "rna_absolute_path",
                "rna_sample_submitter_id", "rna_sample_type_code", "rna_sample_vial",
                "mapping_rule", "rna_file_name", "file_exists", "case_id",
                "slide_submitter_id"]
    missing_cols = [c for c in required if c not in mp.columns]
    if missing_cols:
        raise SystemExit(f"ERROR: mapping missing columns {missing_cols}")
    if len(mp) != N_CASES or mp["case_submitter_id"].duplicated().any():
        raise SystemExit("ERROR: mapping is not 1,037 unique cases")
    if not (mp["in_eligible_1037"] == "1").all():
        raise SystemExit("ERROR: mapping contains a case not in the 1,037 eligible cohort")
    if not (mp["file_exists"] == "1").all():
        raise SystemExit("ERROR: mapping flags a missing RNA file")
    absent = [p for p in mp["rna_absolute_path"] if not os.path.isfile(p)]
    if absent:
        raise SystemExit(f"ERROR: {len(absent)} mapped RNA files absent: {absent[:3]}")
    if (mp["rna_sample_type_code"] != "01").any():
        raise SystemExit("ERROR: non-primary-tumour RNA mapped")

    # Cross-check mapping against the locked cohort files.
    c1037 = pd.read_csv(args.cohort_1037, dtype=str, keep_default_na=False)
    c200 = pd.read_csv(args.cohort_200, dtype=str, keep_default_na=False)
    map_cases = set(mp["case_submitter_id"])
    if map_cases != set(c1037["case_submitter_id"]):
        raise SystemExit("ERROR: mapping cases != 1,037 eligible cohort cases")
    if not set(c200["case_submitter_id"]).issubset(map_cases):
        raise SystemExit("ERROR: 200-case cohort not a subset of the mapping")
    if len(c200) != N_CASES_200:
        raise SystemExit(f"ERROR: 200-case cohort has {len(c200)} rows")
    if set(mp.loc[mp["in_casecohort_200"] == "1", "case_submitter_id"]) != \
            set(c200["case_submitter_id"]):
        raise SystemExit("ERROR: in_casecohort_200 flags != locked 200-case cohort")
    print("Mapping validated against both locked cohort files (1,037 / 200).")

    # ---- Per-file extraction -------------------------------------------
    started = datetime.now()
    rows = list(mp.to_dict("records"))
    results = {}
    errors = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(scan_file, r["rna_absolute_path"], genes): r["case_submitter_id"]
                for r in rows}
        for i, fut in enumerate(as_completed(futs), 1):
            case = futs[fut]
            try:
                results[case] = fut.result()
            except Exception as exc:  # noqa: BLE001
                errors.append((case, repr(exc)))
            if i % 200 == 0 or i == len(futs):
                print(f"  parsed {i}/{len(futs)} STAR files")
    if errors:
        raise SystemExit(f"ERROR: {len(errors)} STAR files failed: {errors[:5]}")

    # ---- Assemble expression matrix ------------------------------------
    mp = mp.sort_values("cohort_order_1037", key=lambda s: s.astype(int)).reset_index(drop=True)
    cases = mp["case_submitter_id"].tolist()
    X = np.array([[results[c]["values"][g] for g in genes] for c in cases], dtype="float64")
    if X.shape != (N_CASES, N_GENES):
        raise SystemExit(f"ERROR: expression matrix shape {X.shape} != (1037, 36)")
    n_missing_cells = int(np.isnan(X).sum())
    n_nonfinite_cells = int((~np.isfinite(X)).sum())

    per_gene = {}
    zero_var = []
    for j, g in enumerate(genes):
        col = X[:, j]
        finite = col[np.isfinite(col)]
        sd = float(np.std(finite, ddof=1)) if finite.size > 1 else float("nan")
        if not math.isfinite(sd) or sd == 0.0:
            zero_var.append(g)
        per_gene[g] = {"mean": float(np.mean(finite)), "sd": sd, "n": int(finite.size)}
    if zero_var:
        raise SystemExit(f"ERROR: zero-variance gene(s) in 1,037 reference: {zero_var}")

    Z = np.empty_like(X)
    for j, g in enumerate(genes):
        Z[:, j] = (X[:, j] - per_gene[g]["mean"]) / per_gene[g]["sd"]

    # Per-gene coverage counters (none expected to be missing).
    missing_by_gene = {g: 0 for g in genes}
    nonfinite_by_gene = {g: 0 for g in genes}
    duplicate_genes = {}
    for c in cases:
        r = results[c]
        for g in r["missing"]:
            missing_by_gene[g] += 1
        for g in r["nonfinite"]:
            nonfinite_by_gene[g] += 1
        for g, k in r["duplicated"].items():
            duplicate_genes.setdefault(g, {})[c] = k

    # ---- Build outputs --------------------------------------------------
    meta = mp[["cohort_order_1037", "cohort_order_200", "in_casecohort_200",
               "case_submitter_id", "case_id", "slide_submitter_id",
               "rna_sample_submitter_id", "rna_sample_type_code", "rna_sample_vial",
               "mapping_rule", "rna_file_name"]].copy()

    def build(meta_part: pd.DataFrame, Xpart: np.ndarray, Zpart: np.ndarray) -> pd.DataFrame:
        # 1-based within-file order, matching bulk_rna/bulk_scores_*.csv and A8.
        out = pd.DataFrame({"cohort_order": np.arange(1, len(meta_part) + 1)})
        out["in_casecohort_200"] = meta_part["in_casecohort_200"].astype(int).values
        for c in ["case_submitter_id", "case_id", "slide_submitter_id",
                  "rna_sample_submitter_id", "rna_sample_type_code",
                  "rna_sample_vial", "mapping_rule", "rna_file_name"]:
            out[c] = meta_part[c].values
        out["n_genes_found"] = np.isfinite(Xpart).sum(axis=1).astype(int)
        out["n_genes_missing"] = len(genes) - out["n_genes_found"]
        for j, g in enumerate(genes):
            out[f"{g}_log2TPM"] = Xpart[:, j]
        for j, g in enumerate(genes):
            out[f"{g}_z"] = Zpart[:, j]
        out["z_reference"] = "eligible_1037"
        out["z_reference_n"] = N_CASES
        return out

    df1037 = build(meta, X, Z)
    m200 = meta["in_casecohort_200"].values == "1"
    idx200 = np.where(m200)[0]
    ord200 = np.argsort(meta.iloc[idx200]["cohort_order_200"].astype(int).values, kind="stable")
    idx200 = idx200[ord200]
    df200 = build(meta.iloc[idx200].reset_index(drop=True), X[idx200], Z[idx200])
    if len(df1037) != N_CASES or len(df200) != N_CASES_200:
        raise SystemExit(f"ERROR: output rows {len(df1037)} / {len(df200)} != 1037 / 200")

    f1037 = os.path.join(outdir, "bulk_immune_rna_1037.csv")
    f200 = os.path.join(outdir, "bulk_immune_rna_200.csv")
    df1037.to_csv(f1037, index=False, float_format="%.6f")
    df200.to_csv(f200, index=False, float_format="%.6f")

    # Exact-subset verification from the written text (shared columns).
    back1037 = pd.read_csv(f1037, dtype=str, keep_default_na=False)
    back200 = pd.read_csv(f200, dtype=str, keep_default_na=False)
    shared = [c for c in back200.columns if c in back1037.columns
              and c not in ("cohort_order", "case_submitter_id")]
    merged = back200[["case_submitter_id"] + shared].merge(
        back1037[["case_submitter_id"] + shared], on="case_submitter_id",
        how="left", suffixes=("_200", "_1037"))
    subset_max_abs_diff = 0.0
    n_mismatch = 0
    text_cols = ("rna_file_name", "mapping_rule", "rna_sample_vial",
                 "rna_sample_type_code", "rna_sample_submitter_id",
                 "case_id", "slide_submitter_id", "z_reference")
    for c in shared:
        if c in text_cols:
            bad = (merged[f"{c}_200"] != merged[f"{c}_1037"]).sum()
            n_mismatch += int(bad)
            continue
        a = pd.to_numeric(merged[f"{c}_200"], errors="coerce")
        b = pd.to_numeric(merged[f"{c}_1037"], errors="coerce")
        diff = float(np.nanmax(np.abs(a.values - b.values))) if len(a) else 0.0
        subset_max_abs_diff = max(subset_max_abs_diff, diff)
    if n_mismatch:
        raise SystemExit(f"ERROR: {n_mismatch} non-numeric subset mismatches")

    # ---- Per-gene QC table ---------------------------------------------
    in_predicted = {g["gene"]: g.get("in_predicted_panel", "")
                    for g in prov["panel"]["genes"]}
    qc_rows = []
    m200_idx = np.where(m200)[0]
    for j, g in enumerate(genes):
        regrow = reg.loc[reg["gene"] == g].iloc[0]
        d = describe(X[:, j])
        d200 = describe(X[m200_idx, j])
        qc_rows.append({
            "gene": g,
            "category": regrow["category"],
            "expected_direction": regrow["expected_direction"],
            "in_predicted_panel": in_predicted.get(g, ""),
            "n_total": d["n"], "n_missing": d["n_missing"],
            "mean_log2TPM": d["mean"], "sd_log2TPM": d["sd"],
            "min_log2TPM": d["min"], "p05_log2TPM": d["p05"],
            "p25_log2TPM": d["p25"], "median_log2TPM": d["median"],
            "p75_log2TPM": d["p75"], "p95_log2TPM": d["p95"],
            "max_log2TPM": d["max"], "skew_log2TPM": d["skew"],
            "mean_z": float(np.mean(Z[:, j])), "sd_z": float(np.std(Z[:, j], ddof=1)),
            "min_z": float(np.min(Z[:, j])), "max_z": float(np.max(Z[:, j])),
            "zero_variance": int(g in zero_var),
            "n_casecohort_200": d200["n"], "n_missing_200": d200["n_missing"],
            "mean_log2TPM_200": d200["mean"], "sd_log2TPM_200": d200["sd"],
            "median_log2TPM_200": d200["median"],
        })
    dfqc = pd.DataFrame(qc_rows)
    fqc = os.path.join(outdir, "bulk_immune_rna_QC_by_gene.csv")
    dfqc.to_csv(fqc, index=False, float_format="%.6f")

    # ---- Gene-gene Pearson correlation (descriptive QC) ----------------
    corr = np.corrcoef(X, rowvar=False)
    fcorr = os.path.join(outdir, "bulk_immune_rna_correlation_1037.csv")
    pd.DataFrame(corr, index=genes, columns=genes).to_csv(
        fcorr, float_format="%.6f")

    # ---- Summary QC JSON ------------------------------------------------
    file_qc = [results[c] for c in cases]
    summary = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "script": os.path.abspath(__file__),
        "script_sha256": sha256_file(os.path.abspath(__file__)),
        "scope": "bulk RNA extraction and z-scoring only; no OS merge, no Cox/survival analysis",
        "inputs": input_hashes,
        "registry": {"path": args.registry, "n_genes": N_GENES,
                     "gene_list_sha256": gene_list_hash},
        "schema": {
            "row_unit": "one row per case",
            "metadata_columns": ["cohort_order", "in_casecohort_200",
                                 "case_submitter_id", "case_id", "slide_submitter_id",
                                 "rna_sample_submitter_id", "rna_sample_type_code",
                                 "rna_sample_vial", "mapping_rule", "rna_file_name",
                                 "n_genes_found", "n_genes_missing"],
            "expression_column_pattern": "{gene}_log2TPM",
            "z_column_pattern": "{gene}_z",
            "genes_in_registry_order": genes,
            "expression_definition": "log2(tpm_unstranded + 1), exact gene_name match",
            "z_definition": "(x - mean_1037) / sd_1037, sample SD ddof=1",
            "z_reference": "1,037 eligible TCGA-BRCA cases",
        },
        "coverage": {
            "cases_expected": N_CASES,
            "cases_scored": len(cases),
            "genes_expected": N_GENES,
            "genes_present_in_all_files": sum(
                1 for g in genes
                if missing_by_gene[g] == 0 and nonfinite_by_gene[g] == 0),
            "genes_missing_in_any_file": sorted(
                g for g, n in missing_by_gene.items() if n),
            "genes_nonfinite_in_any_file": sorted(
                g for g, n in nonfinite_by_gene.items() if n),
            "missing_gene_case_cells": n_missing_cells,
            "nonfinite_gene_case_cells": n_nonfinite_cells,
            "duplicated_gene_observations": duplicate_genes,
            "zero_variance_genes": zero_var,
            "cases_with_all_36_genes": int(
                (np.isfinite(X).sum(axis=1) == N_GENES).sum()),
        },
        "star_file_qc": {
            "n_files_parsed": len(file_qc),
            "gene_rows_min": int(min(r["n_gene_rows"] for r in file_qc)),
            "gene_rows_max": int(max(r["n_gene_rows"] for r in file_qc)),
            "tpm_sum_min": float(min(r["tpm_sum"] for r in file_qc)),
            "tpm_sum_max": float(max(r["tpm_sum"] for r in file_qc)),
            "files_with_non_numeric_tpm": int(
                sum(1 for r in file_qc if r["n_tpm_non_numeric"])),
            "files_with_negative_tpm": int(
                sum(1 for r in file_qc if r["n_tpm_negative"])),
            "negative_tpm_rows_total": int(sum(r["n_tpm_negative"] for r in file_qc)),
        },
        "z_reference": {
            "name": "eligible_1037",
            "n": N_CASES,
            "mean_range": [float(min(v["mean"] for v in per_gene.values())),
                           float(max(v["mean"] for v in per_gene.values()))],
            "sd_range": [float(min(v["sd"] for v in per_gene.values())),
                         float(max(v["sd"] for v in per_gene.values()))],
            "max_abs_mean_z": float(np.max(np.abs(Z.mean(axis=0)))),
            "max_abs_sd_z_minus_1": float(
                np.max(np.abs(Z.std(axis=0, ddof=1) - 1.0))),
        },
        "mapping": {
            "n_01A_exact": int((mp["mapping_rule"] == "01A_exact").sum()),
            "n_01B_fallback": int((mp["mapping_rule"] == "01B_fallback_no_01A").sum()),
            "n_missing": int((mp["mapping_rule"] == "missing_primary_tumour_RNA").sum()),
            "n_casecohort_200": int((mp["in_casecohort_200"] == "1").sum()),
        },
        "expression_ranges": {
            "log2TPM_min": float(np.nanmin(X)), "log2TPM_max": float(np.nanmax(X)),
            "z_min": float(np.nanmin(Z)), "z_max": float(np.nanmax(Z)),
        },
        "subset_check": {
            "n_rows_200": len(df200),
            "max_abs_diff_shared_expression_columns": subset_max_abs_diff,
            "non_numeric_mismatches": n_mismatch,
        },
        "outputs": {},
    }
    for label, path, n in (
            ("bulk_immune_rna_1037.csv", f1037, len(df1037)),
            ("bulk_immune_rna_200.csv", f200, len(df200)),
            ("bulk_immune_rna_QC_by_gene.csv", fqc, len(dfqc)),
            ("bulk_immune_rna_correlation_1037.csv", fcorr, len(genes))):
        summary["outputs"][label] = {"path": path, "rows": n,
                                     "sha256": sha256_file(path),
                                     "size_bytes": os.path.getsize(path)}
    fjson = os.path.join(outdir, "bulk_immune_rna_QC.json")
    with open(fjson, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")
    summary["outputs"]["bulk_immune_rna_QC.json"] = {
        "path": fjson, "sha256": sha256_file(fjson),
        "size_bytes": os.path.getsize(fjson)}

    elapsed = (datetime.now() - started).total_seconds()
    print(f"\nDone in {elapsed:.1f}s")
    print(f"  {f1037}: {len(df1037)} x {len(df1037.columns)}")
    print(f"  {f200}: {len(df200)} x {len(df200.columns)}")
    print(f"  {fqc}: {len(dfqc)} x {len(dfqc.columns)}")
    print(f"  {fcorr}")
    print(f"  {fjson}")
    print(f"Coverage: {summary['coverage']['genes_present_in_all_files']}/36 genes in all "
          f"1,037 files; missing gene-case cells: {n_missing_cells}")
    print(f"TPM sum range: {summary['star_file_qc']['tpm_sum_min']:.2f} - "
          f"{summary['star_file_qc']['tpm_sum_max']:.2f}")
    print(f"log2(TPM+1) range: {summary['expression_ranges']['log2TPM_min']:.4f} - "
          f"{summary['expression_ranges']['log2TPM_max']:.4f}")
    print(f"Subset max abs diff: {subset_max_abs_diff:.3e}; "
          f"non-numeric mismatches: {n_mismatch}")
    for name, rec in summary["outputs"].items():
        print(f"  sha256 {rec['sha256']}  {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
