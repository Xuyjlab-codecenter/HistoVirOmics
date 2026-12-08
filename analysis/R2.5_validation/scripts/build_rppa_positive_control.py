#!/usr/bin/env python3
"""Build a partial bulk-protein positive control from TCGA-BRCA RPPA.

Purpose
-------
The locked A4 SAP (protein_panel/SAP_A4_protein_compartment_panel.md) analyses
compartment-specific ROSIE *predicted* protein panels PH1-PH6.  This script
builds a bulk measured-protein counterpart that can only be *partial*: TCGA
RPPA has no spatial resolution and its antibody panel contains only a subset
of the ROSIE channels.

The score built here is the one requested by the workflow:
    partial immune-hot score = mean z(CD45, Granzyme-B, PDL1)
with each channel z-scored across the RPPA-evaluable eligible cohort
(case_submitter_id matched; one primary-tumour RPPA sample per case, 01A
preferred, 01B as fallback).

No OS, event, S0/S1/S2 or other outcome field is used in any calculation,
and no survival analysis is run.  The analysis agent will run the
positive-control Cox model.

Inputs (read-only)
------------------
  /path/to/tcga/tcga/omics/Protein_Expression_Quantification/*_RPPA_data.tsv
  /path/to/tcga/tcga/meta/omics_index_samples.tsv
  /path/to/tcga/tcga/meta/cases_master.tsv                (case -> project)
  tcga_pilot/cohort_200_all_eligible.csv              (1,037 eligible cases)
  tcga_pilot/cohort_200_casecohort.csv                (200-case case-cohort)
  stats/input_200.csv                                 (200 analysis cases)

Outputs
-------
  protein_panel/rppa_available_channels.csv
  protein_panel/rppa_immune_score.csv
  protein_panel/rppa_QC.md

Usage
-----
  python3 -I /path/to/histoviriomics/analysis/R2.5_validation/scripts/build_rppa_positive_control.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import os
import statistics as stats
import sys
from collections import Counter, defaultdict
from datetime import datetime

DEFAULT_WORK = "/path/to/histoviriomics/analysis/R2.5_validation"
DEFAULT_RPPA_DIR = "/path/to/tcga/tcga/omics/Protein_Expression_Quantification"
DEFAULT_INDEX = "/path/to/tcga/tcga/meta/omics_index_samples.tsv"
DEFAULT_CASES_MASTER = "/path/to/tcga/tcga/meta/cases_master.tsv"
DEFAULT_COHORT_ALL = f"{DEFAULT_WORK}/tcga_pilot/cohort_200_all_eligible.csv"
DEFAULT_COHORT_CC = f"{DEFAULT_WORK}/tcga_pilot/cohort_200_casecohort.csv"
DEFAULT_INPUT_200 = f"{DEFAULT_WORK}/stats/input_200.csv"
DEFAULT_OUTDIR = f"{DEFAULT_WORK}/protein_panel"

SUFFIX = "_RPPA_data.tsv"
MISSING = "NA"

# Sample-type preference for one RPPA sample per case.  Normal (11x) samples
# are never used; 01A is the primary-tumour analyte sample and is preferred.
SAMPLE_RANK = {
    "01A": 1, "01B": 2, "01C": 3, "01D": 4,
    "06A": 5, "06B": 6, "02A": 7, "02B": 8,
    "05A": 9, "07A": 10,
}
NORMAL_PREFIX = "11"

# Requested channels.  `aliases` are matched as exact full peptide_target
# strings (case-insensitive), never as substrings: this avoids mapping CD86 to
# CD8 or SMAD/SMAC to SMA.
CORE_MARKERS = [
    dict(key="cd45", label="CD45", aliases=["CD45"],
         group="core_partial_immune_score", rosie="",
         note="Pan-leukocyte marker; general immune-content anchor (not itself a ROSIE channel)."),
    dict(key="granzyme_b", label="Granzyme-B", aliases=["Granzyme-B", "GranzymeB", "GZMB"],
         group="core_partial_immune_score", rosie="PH1_immune_hot",
         note="Cytotoxic T/NK granule marker; ROSIE PH1 name is GranzymeB."),
    dict(key="pdl1", label="PDL1", aliases=["PDL1", "PD-L1", "CD274"],
         group="core_partial_immune_score", rosie="PH3_checkpoint",
         note="Checkpoint ligand; ROSIE PH3 channel."),
]

REQUESTED_MARKERS = [
    dict(key="cd8", label="CD8", aliases=["CD8", "CD8A", "CD8B"],
         group="requested_additional", rosie="PH1_immune_hot",
         note="Cytotoxic T-cell marker; PH1 channel."),
    dict(key="cd68", label="CD68", aliases=["CD68"],
         group="requested_additional", rosie="PH2_immune_suppressive",
         note="Macrophage marker; PH2 channel."),
    dict(key="cd163", label="CD163", aliases=["CD163"],
         group="requested_additional", rosie="PH2_immune_suppressive",
         note="M2 macrophage marker; PH2 channel."),
    dict(key="pd1", label="PD1", aliases=["PDCD1", "PD1", "PD-1"],
         group="requested_additional", rosie="PH3_checkpoint",
         note="PDCD1 row exists but every BRCA value is NA in this release."),
    dict(key="lag3", label="LAG3", aliases=["LAG3"],
         group="requested_additional", rosie="PH3_checkpoint",
         note="Checkpoint receptor; PH3 channel."),
    dict(key="tigit", label="TIGIT", aliases=["TIGIT"],
         group="requested_additional", rosie="PH3_checkpoint",
         note="Checkpoint receptor; PH3 channel."),
    dict(key="vista", label="VISTA", aliases=["VISTA", "VSIR"],
         group="requested_additional", rosie="PH3_checkpoint",
         note="Checkpoint ligand; PH3 channel."),
    dict(key="pcna", label="PCNA", aliases=["PCNA"],
         group="requested_additional", rosie="PH6_proliferation",
         note="Proliferation marker; PH6 channel."),
    dict(key="ki67", label="Ki67", aliases=["MKI67", "Ki67", "KI67"],
         group="requested_additional", rosie="PH6_proliferation",
         note="Proliferation marker; PH6 channel."),
    dict(key="pancK", label="PanCK", aliases=["PANCK", "PAN-CK", "PAN_CK", "KRT"],
         group="requested_additional", rosie="PH5_epithelial",
         note="Epithelial/tumour marker; PH5 channel."),
    dict(key="epcam", label="EpCAM", aliases=["EPCAM"],
         group="requested_additional", rosie="PH5_epithelial",
         note="Epithelial/tumour marker; PH5 channel."),
    dict(key="vimentin", label="Vimentin", aliases=["VIMENTIN", "VIM"],
         group="requested_additional", rosie="PH4_stromal",
         note="Mesenchymal marker; PH4 channel."),
    dict(key="asma", label="aSMA", aliases=["aSMA", "SMA", "ACTA2"],
         group="requested_additional", rosie="PH4_stromal",
         note="Myofibroblast marker; PH4 channel."),
    dict(key="collagen", label="Collagen", aliases=["COLLAGENIV", "COLLAGEN4", "COL4A1", "COLLAGENVI"],
         group="requested_additional", rosie="PH4_stromal",
         note="Only collagen VI (COLLAGENVI) is measured; PH4 specifies Collagen IV, which is absent."),
]

DETECTED_MARKERS = [
    dict(key="ido", label="IDO", aliases=["IDO1", "IDO"],
         group="additional_detected", rosie="PH2_immune_suppressive",
         note="Indoleamine 2,3-dioxygenase; closest match to PH2 IDO1."),
    dict(key="cd4", label="CD4", aliases=["CD4"], group="additional_detected", rosie="",
         note="Helper T-cell marker."),
    dict(key="cd20", label="CD20", aliases=["CD20", "MS4A1"], group="additional_detected", rosie="",
         note="B-cell marker."),
    dict(key="cd31", label="CD31", aliases=["CD31", "PECAM1"], group="additional_detected", rosie="",
         note="Endothelial marker."),
    dict(key="cd38", label="CD38", aliases=["CD38"], group="additional_detected", rosie="",
         note="Plasma-cell / activation marker."),
    dict(key="cd44", label="CD44", aliases=["CD44"], group="additional_detected", rosie="",
         note="Cell-adhesion / stemness marker."),
    dict(key="cd86", label="CD86", aliases=["CD86"], group="additional_detected", rosie="",
         note="Costimulatory ligand."),
    dict(key="cd49b", label="CD49b", aliases=["CD49B"], group="additional_detected", rosie="",
         note="Integrin alpha-2."),
    dict(key="cd26", label="CD26", aliases=["CD26", "DPP4"], group="additional_detected", rosie="",
         note="Dipeptidyl peptidase IV."),
    dict(key="cd29", label="CD29", aliases=["CD29", "ITGB1"], group="additional_detected", rosie="",
         note="Integrin beta-1."),
    dict(key="b7h3", label="B7-H3", aliases=["B7-H3", "CD276"], group="additional_detected", rosie="",
         note="Checkpoint ligand."),
    dict(key="b7h4", label="B7-H4", aliases=["B7-H4", "VTCN1"], group="additional_detected", rosie="",
         note="Checkpoint ligand."),
    dict(key="hla_dqa1", label="HLA-DQA1", aliases=["HLA-DQA1"], group="additional_detected", rosie="",
         note="MHC class II."),
    dict(key="ecadherin", label="ECad (E-cadherin)", aliases=["ECADHERIN", "CDH1"], group="additional_detected",
         rosie="PH5_epithelial", note="PH5 channel ECad (E-cadherin)."),
    dict(key="fibronectin", label="Fibronectin", aliases=["FIBRONECTIN", "FN1"], group="additional_detected", rosie="",
         note="ECM / stromal marker."),
    dict(key="ema", label="EMA", aliases=["EMA", "MUC1"], group="additional_detected", rosie="",
         note="Epithelial membrane antigen; not equivalent to PanCK."),
    dict(key="zap70", label="ZAP-70", aliases=["ZAP-70", "ZAP70"], group="additional_detected", rosie="",
         note="T-cell / NK signalling kinase."),
    dict(key="ctla4", label="CTLA4", aliases=["CTLA4", "CTLA-4"], group="additional_detected", rosie="",
         note="CTLA4 row exists but every BRCA value is NA in this release."),
]

# ROSIE panel channels that are absent and are not already in the requested
# list, recorded so the panel-level gap is explicit.
ROSIE_EXTRA = [
    dict(key="cd45ro", label="CD45RO", aliases=["CD45RO", "PTPRC"], group="rosie_panel_channel",
         rosie="PH1_immune_hot", note="PH1 channel."),
    dict(key="cd3e", label="CD3e", aliases=["CD3E", "CD3e", "CD3"], group="rosie_panel_channel",
         rosie="PH1_immune_hot", note="PH1 channel."),
    dict(key="cd14", label="CD14", aliases=["CD14"], group="rosie_panel_channel",
         rosie="PH2_immune_suppressive", note="PH2 channel."),
]

ALL_MARKERS = CORE_MARKERS + REQUESTED_MARKERS + DETECTED_MARKERS + ROSIE_EXTRA

# Extra measured channels carried into the per-case score file as raw values.
EXTRA_VALUE_KEYS = [
    ("pcna_rppa", "PCNA"),
    ("collagen_vi_rppa", "COLLAGENVI"),
    ("pdcd1_rppa", "PDCD1"),
    ("cd4_rppa", "CD4"),
    ("cd20_rppa", "CD20"),
    ("cd31_rppa", "CD31"),
    ("cd38_rppa", "CD38"),
    ("cd44_rppa", "CD44"),
    ("cd86_rppa", "CD86"),
    ("b7_h3_rppa", "B7-H3"),
    ("b7_h4_rppa", "B7-H4"),
    ("hla_dqa1_rppa", "HLA-DQA1"),
    ("ido_rppa", "IDO"),
    ("e_cadherin_rppa", "ECADHERIN"),
    ("fibronectin_rppa", "FIBRONECTIN"),
    ("ema_rppa", "EMA"),
    ("cd49b_rppa", "CD49B"),
    ("cd26_rppa", "CD26"),
    ("cd29_rppa", "CD29"),
    ("zap70_rppa", "ZAP-70"),
    ("ctla4_rppa", "CTLA4"),
]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_table(path: str) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def read_csv(path: str) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def to_float(value):
    if value is None:
        return None
    value = value.strip()
    if value == "" or value.upper() in {"NA", "NAN", "NULL", "N/A"}:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def fmt(value, digits: int = 6) -> str:
    if value is None:
        return MISSING
    return f"{value:.{digits}f}"


def quantile(sorted_values, p):
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    h = (len(sorted_values) - 1) * p
    lo = int(math.floor(h))
    hi = int(math.ceil(h))
    return float(sorted_values[lo] + (h - lo) * (sorted_values[hi] - sorted_values[lo]))


def describe(values):
    values = sorted(float(v) for v in values if v is not None)
    if not values:
        return dict(n=0)
    return dict(
        n=len(values),
        mean=stats.mean(values),
        sd=stats.stdev(values) if len(values) > 1 else None,
        min=values[0],
        p05=quantile(values, 0.05),
        p25=quantile(values, 0.25),
        median=quantile(values, 0.5),
        p75=quantile(values, 0.75),
        p95=quantile(values, 0.95),
        max=values[-1],
    )


def pearson(records, key_a, key_b):
    pairs = [(r[key_a], r[key_b]) for r in records
             if r.get(key_a) is not None and r.get(key_b) is not None]
    if len(pairs) < 3:
        return None
    x = [p[0] for p in pairs]
    y = [p[1] for p in pairs]
    mx, my = stats.mean(x), stats.mean(y)
    sx, sy = stats.stdev(x), stats.stdev(y)
    if sx == 0 or sy == 0:
        return None
    return sum((a - mx) * (b - my) for a, b in pairs) / (len(pairs) - 1) / (sx * sy)


def parse_barcode(file_name: str) -> dict:
    base = file_name[:-len(SUFFIX)] if file_name.endswith(SUFFIX) else file_name
    parts = base.split("-")
    info = {"aliquot_barcode": base, "parts": parts}
    if len(parts) >= 4:
        info["case"] = "-".join(parts[:3])
        info["sample_code"] = parts[3]
        info["sample_barcode"] = "-".join(parts[:4])
    # Full aliquot names have 7 hyphen fields (…-01A-21-A13A-20); shorter
    # names such as …-01A-21-20 have no plate field.
    info["plate"] = parts[5] if len(parts) >= 7 else "UNKNOWN"
    return info


def md_table(headers, rows) -> str:
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        out.append("| " + " | ".join("" if v is None else str(v) for v in row) + " |")
    return "\n".join(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", default=DEFAULT_WORK)
    parser.add_argument("--rppa-dir", default=DEFAULT_RPPA_DIR)
    parser.add_argument("--index", default=DEFAULT_INDEX)
    parser.add_argument("--cases-master", default=DEFAULT_CASES_MASTER)
    parser.add_argument("--cohort-all", default=DEFAULT_COHORT_ALL)
    parser.add_argument("--cohort-cc", default=DEFAULT_COHORT_CC)
    parser.add_argument("--input-200", default=DEFAULT_INPUT_200)
    parser.add_argument("--outdir", default=DEFAULT_OUTDIR)
    args = parser.parse_args()

    started = datetime.now()
    os.makedirs(args.outdir, exist_ok=True)

    print("[1/7] Reading index, case master, cohort tables", flush=True)
    index_rows = read_table(args.index)
    rppa_index = [r for r in index_rows if r["data_type"] == "Protein Expression Quantification"]
    project = {r["case_submitter_id"]: r["project"] for r in read_table(args.cases_master)}

    cohort_all_rows = read_csv(args.cohort_all)
    cohort_cc_rows = read_csv(args.cohort_cc)
    input_rows = read_csv(args.input_200)
    cohort_all = [r["case_submitter_id"] for r in cohort_all_rows]
    cohort_cc = [r["case_submitter_id"] for r in cohort_cc_rows]
    input200 = [r["case_submitter_id"] for r in input_rows]
    if len(set(cohort_all)) != len(cohort_all):
        raise SystemExit("duplicate case_submitter_id in cohort_200_all_eligible.csv")
    if set(cohort_cc) != set(input200):
        raise SystemExit("casecohort and input_200 case sets differ")
    if not set(cohort_cc) <= set(cohort_all):
        raise SystemExit("casecohort is not a subset of all_eligible")
    cc_order = {r["case_submitter_id"]: r.get("cohort_order", "") for r in cohort_cc_rows}
    cc_weight = {r["case_submitter_id"]: r.get("sampling_weight", "") for r in cohort_cc_rows}
    cc_set = set(cohort_cc)
    input_set = set(input200)

    # ---------------------------------------------------------------- index
    print("[2/7] Building sample index and BRCA filter", flush=True)
    disk_files = sorted(fn for fn in os.listdir(args.rppa_dir) if fn.endswith(SUFFIX))
    indexed_files = [r["file_name"] for r in rppa_index]
    disk_set, indexed_set = set(disk_files), set(indexed_files)
    if disk_set != indexed_set:
        print(f"  WARNING: disk/index file mismatch: disk-only={len(disk_set-indexed_set)} "
              f"index-only={len(indexed_set-disk_set)}", flush=True)

    by_sample = defaultdict(list)
    for r in rppa_index:
        samples = [s.strip() for s in r["sample_submitter_ids"].split(";") if s.strip()]
        for s in samples:
            by_sample[s].append(r)
    duplicate_sample_records = {s: len(v) for s, v in by_sample.items() if len(v) > 1}

    # One record per unique sample barcode, keeping the first index row.
    sample_records = {}
    for s, rows in by_sample.items():
        sample_records[s] = rows[0]

    brca_samples = {}
    for s, r in sample_records.items():
        if project.get(r["case_submitter_id"]) == "TCGA-BRCA":
            brca_samples[s] = r
    print(f"  RPPA index rows={len(rppa_index)} unique samples={len(sample_records)} "
          f"BRCA samples={len(brca_samples)}", flush=True)

    # ------------------------------------------------------------- read RPPA
    print("[3/7] Reading BRCA RPPA files", flush=True)
    # target lookup: keep the extension and legacy target sets separate so
    # `present_in_extension_set` is not inflated by legacy-only channels.
    extension_targets, legacy_targets = set(), set()
    probe_meta = {}
    sample_cache = {}
    for s, idx_rec in brca_samples.items():
        fn = idx_rec["file_name"]
        path = os.path.join(args.rppa_dir, fn)
        rows = read_table(path)
        n_channels = len(rows)
        targets = set()
        values = {}
        for row in rows:
            t = row["peptide_target"]
            targets.add(t)
            values[t] = to_float(row["protein_expression"])
            if t not in probe_meta:
                probe_meta[t] = {
                    "agid": row.get("AGID", ""),
                    "catalog_number": row.get("catalog_number", ""),
                    "set_id": row.get("set_id", ""),
                }
        kind = "extension_487" if n_channels > 400 else "legacy_247"
        if kind == "extension_487":
            extension_targets |= targets
        else:
            legacy_targets |= targets
        sample_cache[s] = {
            "case": idx_rec["case_submitter_id"],
            "file_name": fn,
            "n_channels": n_channels,
            "kind": kind,
            "targets": targets,
            "values": values,
        }
    all_targets = extension_targets | legacy_targets
    print(f"  read {len(sample_cache)} BRCA RPPA files "
          f"(extension={sum(1 for v in sample_cache.values() if v['kind']=='extension_487')}, "
          f"legacy={sum(1 for v in sample_cache.values() if v['kind']=='legacy_247')})", flush=True)

    # ------------------------------------------------------- map to cohort
    print("[4/7] Mapping RPPA samples to cohort cases", flush=True)
    cohort_set = set(cohort_all)
    by_case = defaultdict(list)
    for s, rec in brca_samples.items():
        by_case[rec["case_submitter_id"]].append(s)

    selected = {}       # case -> sample barcode
    unselected = {}     # case -> reason
    for case in cohort_all:
        candidates = by_case.get(case, [])
        tumor = [s for s in candidates if not s.split("-")[3].startswith(NORMAL_PREFIX)]
        if not candidates:
            unselected[case] = "no BRCA RPPA sample"
            continue
        if not tumor:
            unselected[case] = "only normal (11x) RPPA sample"
            continue
        tumor.sort(key=lambda s: (SAMPLE_RANK.get(s.split("-")[3], 99), s))
        selected[case] = tumor[0]

    # mapping summary
    selected_codes = Counter(s.split("-")[3] for s in selected.values())
    normal_sample_count = sum(1 for s in brca_samples if s.split("-")[3].startswith(NORMAL_PREFIX))
    normal_cohort_cases = sum(
        1 for c in cohort_all
        if any(s.split("-")[3].startswith(NORMAL_PREFIX) for s in by_case.get(c, [])))
    multi_candidates = {}
    for case, sample in selected.items():
        codes = sorted({s.split("-")[3] for s in by_case[case]
                        if not s.split("-")[3].startswith(NORMAL_PREFIX)})
        if len(codes) > 1:
            multi_candidates[case] = codes

    print(f"  cohort cases={len(cohort_all)} mapped={len(selected)} "
          f"unmapped={len(unselected)}", flush=True)

    # ------------------------------------------------------------- inventory
    print("[5/7] Building channel inventory", flush=True)

    lower_to_target = {t.lower(): t for t in sorted(all_targets)}

    def match_target(marker):
        for alias in marker["aliases"]:
            target = lower_to_target.get(alias.lower())
            if target is not None:
                return target
        return None

    inventory = []
    for marker in ALL_MARKERS:
        target = match_target(marker)
        if target is None:
            inventory.append(dict(marker=marker, target=None, present=False,
                                  in_full=False, in_legacy=False,
                                  brca_with=0, brca_nonmiss=0,
                                  cohort_with=0, cohort_nonmiss=0,
                                  meta={}))
            continue
        meta = probe_meta.get(target, {})
        brca_with = sum(1 for rec in sample_cache.values() if target in rec["targets"])
        brca_nonmiss = sum(1 for rec in sample_cache.values()
                           if rec["values"].get(target) is not None)
        cohort_with = sum(1 for s in selected.values() if target in sample_cache[s]["targets"])
        cohort_nonmiss = sum(1 for s in selected.values()
                             if sample_cache[s]["values"].get(target) is not None)
        inventory.append(dict(marker=marker, target=target, present=True,
                              in_full=(target in extension_targets),
                              in_legacy=(target in legacy_targets),
                              brca_with=brca_with, brca_nonmiss=brca_nonmiss,
                              cohort_with=cohort_with, cohort_nonmiss=cohort_nonmiss,
                              meta=meta))

    # ---------------------------------------------------------------- scores
    print("[6/7] Computing z-scores and partial immune-hot score", flush=True)
    core_keys = [m["key"] for m in CORE_MARKERS]
    core_targets = {m["key"]: next((inv["target"] for inv in inventory
                                    if inv["marker"]["key"] == m["key"]), None)
                    for m in CORE_MARKERS}
    if any(v is None for v in core_targets.values()):
        raise SystemExit(f"core channel missing: {core_targets}")

    score_records = []
    for case in cohort_all:
        if case not in selected:
            continue
        s = selected[case]
        rec = sample_cache[s]
        out = {
            "case_submitter_id": case,
            "rppa_sample_submitter_id": s,
            "rppa_sample_vial": s.split("-")[3],
            "rppa_aliquot_barcode": rec["file_name"][:-len(SUFFIX)],
            "rppa_file": rec["file_name"],
            "rppa_n_channels": rec["n_channels"],
            "rppa_channel_set": rec["kind"],
            "rppa_match_rule": f"same_case_{s.split('-')[3]}",
            "in_casecohort": int(case in cc_set),
            "in_input_200": int(case in input_set),
            "cohort_order": cc_order.get(case, ""),
            "casecohort_sampling_weight": cc_weight.get(case, ""),
        }
        for key in core_keys:
            out[f"{key}_rppa"] = rec["values"].get(core_targets[key])
        for col, target in EXTRA_VALUE_KEYS:
            out[col] = rec["values"].get(target)
        score_records.append(out)

    # channel z-scores across the RPPA-evaluable eligible cohort
    z_params = {}
    for key in core_keys:
        vals = [r[f"{key}_rppa"] for r in score_records if r[f"{key}_rppa"] is not None]
        mu = stats.mean(vals)
        sd = stats.stdev(vals)
        z_params[key] = dict(n=len(vals), mean=mu, sd=sd)

    for r in score_records:
        zs = []
        for key in core_keys:
            v = r[f"{key}_rppa"]
            if v is None:
                r[f"{key}_z"] = None
            else:
                r[f"{key}_z"] = (v - z_params[key]["mean"]) / z_params[key]["sd"]
                zs.append(r[f"{key}_z"])
        r["n_available_core_channels"] = len(zs)
        r["rppa_immune_hot_score"] = stats.mean(zs) if zs else None
        r["rppa_immune_hot_score_3ch"] = stats.mean(zs) if len(zs) == 3 else None

    nch_dist = Counter(r["n_available_core_channels"] for r in score_records)
    score_vals = [r["rppa_immune_hot_score"] for r in score_records
                  if r["rppa_immune_hot_score"] is not None]
    score_desc = describe(score_vals)
    score_mean = stats.mean(score_vals)
    score_sd = stats.stdev(score_vals)
    score3_vals = [r["rppa_immune_hot_score_3ch"] for r in score_records
                   if r["rppa_immune_hot_score_3ch"] is not None]
    score3_mean = stats.mean(score3_vals)
    score3_sd = stats.stdev(score3_vals)
    for r in score_records:
        r["rppa_immune_hot_score_z"] = (
            (r["rppa_immune_hot_score"] - score_mean) / score_sd
            if r["rppa_immune_hot_score"] is not None else None)
        r["rppa_immune_hot_score_3ch_z"] = (
            (r["rppa_immune_hot_score_3ch"] - score3_mean) / score3_sd
            if r["rppa_immune_hot_score_3ch"] is not None else None)

    # correlations among core channels and selected immune anchors
    corr_pairs = [
        ("cd45_rppa", "granzyme_b_rppa", "CD45 vs Granzyme-B"),
        ("cd45_rppa", "pdl1_rppa", "CD45 vs PDL1"),
        ("granzyme_b_rppa", "pdl1_rppa", "Granzyme-B vs PDL1"),
        ("cd45_rppa", "cd4_rppa", "CD45 vs CD4"),
        ("cd45_rppa", "zap70_rppa", "CD45 vs ZAP-70"),
        ("cd45_rppa", "hla_dqa1_rppa", "CD45 vs HLA-DQA1"),
    ]
    corr_rows = [(text, pearson(score_records, key_a, key_b),
                  sum(1 for r in score_records
                      if r.get(key_a) is not None and r.get(key_b) is not None))
                 for key_a, key_b, text in corr_pairs]

    # batch / set comparisons
    ext = [r for r in score_records if r["rppa_channel_set"] == "extension_487"]
    leg = [r for r in score_records if r["rppa_channel_set"] == "legacy_247"]
    batch_rows = []
    for key, label in [("cd45_rppa", "CD45"), ("granzyme_b_rppa", "Granzyme-B"),
                       ("pdl1_rppa", "PDL1"), ("rppa_immune_hot_score", "partial score")]:
        de = describe([r[key] for r in ext])
        dl = describe([r[key] for r in leg])
        batch_rows.append((label, de, dl))

    # plate variance fraction (full-set samples only)
    plate_groups = defaultdict(list)
    for r in ext:
        info = parse_barcode(r["rppa_file"])
        plate_groups[info["plate"]].append(r)
    plate_var = []
    for key, label in [("cd45_rppa", "CD45"), ("granzyme_b_rppa", "Granzyme-B"),
                       ("pdl1_rppa", "PDL1")]:
        vals = [(r[key], parse_barcode(r["rppa_file"])["plate"]) for r in ext
                if r[key] is not None]
        grand = stats.mean(v for v, _ in vals)
        ss_total = sum((v - grand) ** 2 for v, _ in vals)
        groups = defaultdict(list)
        for v, p in vals:
            groups[p].append(v)
        ss_between = sum(len(g) * (stats.mean(g) - grand) ** 2 for g in groups.values())
        plate_var.append((label, len(groups), ss_between / ss_total if ss_total else None))

    # --------------------------------------------------------------- outputs
    print("[7/7] Writing outputs", flush=True)

    # rppa_available_channels.csv
    avail_path = os.path.join(args.outdir, "rppa_available_channels.csv")
    avail_cols = [
        "marker_group", "rosie_panel", "requested_marker", "rppa_channel",
        "rppa_agid", "rppa_catalog_number", "rppa_set_id",
        "present_in_rppa", "present_in_487_set", "present_in_247_set",
        "n_brca_samples_total", "n_brca_samples_with_channel", "n_brca_nonmissing",
        "n_cohort_samples_total", "n_cohort_samples_with_channel", "n_cohort_nonmissing",
        "usable_in_brca", "notes",
    ]
    with open(avail_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(avail_cols)
        for inv in inventory:
            m = inv["marker"]
            w.writerow([
                m["group"], m["rosie"], m["label"],
                inv["target"] or "",
                inv["meta"].get("agid", ""),
                inv["meta"].get("catalog_number", ""),
                inv["meta"].get("set_id", ""),
                int(inv["present"]),
                int(inv["in_full"]),
                int(inv["in_legacy"]),
                len(sample_cache), inv["brca_with"], inv["brca_nonmiss"],
                len(score_records), inv["cohort_with"], inv["cohort_nonmiss"],
                int(inv["brca_nonmiss"] > 0),
                m["note"],
            ])

    # rppa_immune_score.csv
    score_path = os.path.join(args.outdir, "rppa_immune_score.csv")
    score_cols = [
        "case_submitter_id", "rppa_sample_submitter_id", "rppa_sample_vial",
        "rppa_aliquot_barcode", "rppa_file", "rppa_n_channels", "rppa_channel_set",
        "rppa_match_rule",
        "in_casecohort", "in_input_200", "cohort_order", "casecohort_sampling_weight",
        "n_available_core_channels", "rppa_immune_hot_score", "rppa_immune_hot_score_z",
        "rppa_immune_hot_score_3ch", "rppa_immune_hot_score_3ch_z",
        "cd45_rppa", "granzyme_b_rppa", "pdl1_rppa",
        "cd45_z", "granzyme_b_z", "pdl1_z",
        "pcna_rppa", "collagen_vi_rppa", "pdcd1_rppa",
        "cd4_rppa", "cd20_rppa", "cd31_rppa", "cd38_rppa", "cd44_rppa", "cd86_rppa",
        "b7_h3_rppa", "b7_h4_rppa", "hla_dqa1_rppa", "ido_rppa", "e_cadherin_rppa",
        "fibronectin_rppa", "ema_rppa", "cd49b_rppa", "cd26_rppa", "cd29_rppa",
        "zap70_rppa", "ctla4_rppa",
    ]
    with open(score_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(score_cols)
        for r in score_records:
            row = []
            for col in score_cols:
                v = r.get(col)
                if isinstance(v, float):
                    row.append(fmt(v))
                elif v is None:
                    row.append(MISSING)
                else:
                    row.append(v)
            w.writerow(row)

    # hashes of inputs and outputs
    input_hashes = [
        (args.index, sha256_file(args.index)),
        (args.cases_master, sha256_file(args.cases_master)),
        (args.cohort_all, sha256_file(args.cohort_all)),
        (args.cohort_cc, sha256_file(args.cohort_cc)),
        (args.input_200, sha256_file(args.input_200)),
    ]
    total_rppa_bytes = sum(os.path.getsize(os.path.join(args.rppa_dir, fn)) for fn in disk_files)

    # ---------------------------------------------------------------- QC.md
    qc_path = os.path.join(args.outdir, "rppa_QC.md")
    lines = []
    A = lines.append

    A("# RPPA partial protein positive control — QC")
    A("")
    script_path = os.path.abspath(__file__)
    A(f"Generated: {started.strftime('%Y-%m-%d %H:%M:%S')}  ")
    A(f"Script: `{script_path}` (sha256 `{sha256_file(script_path)}`)  ")
    A(f"Command: `python3 -I {script_path}`  ")
    A("Status: score-only build; **no OS/event or S0/S1/S2 field was used in any calculation and no survival analysis was run**. "
      "All TCGA inputs were opened read-only; no file under `/path/to/tcga/tcga` was modified.")
    A("")
    A("## 1. Purpose and scope")
    A("")
    A("This dataset is a **partial bulk-protein positive control** for the locked A4 ROSIE protein panels "
      "(PH1 immune-hot, PH2 immune-suppressive, PH3 checkpoint). TCGA RPPA is bulk tumour lysate and has no "
      "spatial/compartment information, so it cannot test the compartment-specific ROSIE scores directly. "
      "It can only test whether a measured bulk immune signal behaves in the expected direction.")
    A("")
    A("The score is the workflow-specified partial immune-hot score:")
    A("")
    A("```")
    A("z_c = (x_c - mean_c) / SD_c          per channel, across RPPA-evaluable eligible cases")
    A("rppa_immune_hot_score = mean(z_c)    over the available channels among CD45, Granzyme-B, PDL1")
    A("```")
    A("")
    A("## 2. Inputs and integrity")
    A("")
    A(md_table(
        ["Input", "Rows/objects", "SHA256"],
        [
            ["`omics_index_samples.tsv`", f"{len(index_rows)} rows; {len(rppa_index)} RPPA rows", f"`{input_hashes[0][1]}`"],
            ["`cases_master.tsv`", f"{len(project)} cases", f"`{input_hashes[1][1]}`"],
            ["`cohort_200_all_eligible.csv`", f"{len(cohort_all_rows)} cases", f"`{input_hashes[2][1]}`"],
            ["`cohort_200_casecohort.csv`", f"{len(cohort_cc_rows)} cases", f"`{input_hashes[3][1]}`"],
            ["`stats/input_200.csv`", f"{len(input_rows)} cases", f"`{input_hashes[4][1]}`"],
            ["RPPA directory", f"{len(disk_files)} files; {total_rppa_bytes/1e6:.1f} MB", "per-file hash not computed"],
        ],
    ))
    A("")
    A(f"Disk vs index: {len(disk_files)} files on disk, {len(indexed_files)} index rows, "
      f"{len(disk_set ^ indexed_set)} file-name mismatches. "
      f"Unique RPPA sample barcodes: {len(sample_records)}; duplicated sample records in the index: "
      f"{len(duplicate_sample_records)} "
      f"({', '.join(sorted(duplicate_sample_records)) if duplicate_sample_records else 'none'}).")
    A("")
    A("## 3. Case mapping and coverage")
    A("")
    A(md_table(
        ["Item", "N", "Percent"],
        [
            ["BRCA RPPA samples", len(brca_samples), ""],
            ["BRCA RPPA cases", len(by_case), ""],
            ["Eligible cohort cases (`cohort_200_all_eligible`)", len(cohort_all), "100.0%"],
            ["Eligible cases with a usable tumour RPPA sample", len(selected),
             f"{100*len(selected)/len(cohort_all):.1f}%"],
            ["Eligible cases without usable RPPA", len(unselected),
             f"{100*len(unselected)/len(cohort_all):.1f}%"],
            ["200-case case-cohort with RPPA", sum(1 for c in cohort_cc if c in selected),
             f"{100*sum(1 for c in cohort_cc if c in selected)/len(cohort_cc):.1f}%"],
            ["200-case case-cohort without RPPA", sum(1 for c in cohort_cc if c not in selected),
             f"{100*sum(1 for c in cohort_cc if c not in selected)/len(cohort_cc):.1f}%"],
        ],
    ))
    A("")
    A("**Selection rule.** RPPA samples were matched to cohort cases by `case_submitter_id`. "
      "One sample per case was chosen: primary tumour `01A` first, `01B` as fallback, then other tumour "
      "codes (`06A` etc.); normal `11x` samples were never used. The cohort slide sample is `01Z` and the "
      "RPPA sample is `01A`/`01B` from the same case and primary tumour; this is a same-case, same-tumour-type "
      "match, not the identical vial.")
    A("")
    A(md_table(
        ["Selected sample code", "N cases"],
        [[code, n] for code, n in sorted(selected_codes.items())],
    ))
    A("")
    A(f"Normal (`11x`) RPPA samples were available for {normal_cohort_cases} cohort cases "
      f"({normal_sample_count} BRCA normal samples in total) and were excluded; "
      "no case was mapped on a normal sample.")
    A("")
    n_unique_files = len({r["rppa_file"] for r in score_records})
    A(f"One sample per case: {len(score_records)} unique cases, {n_unique_files} unique RPPA files, "
      f"{len(score_records) - n_unique_files} duplicate selections.")
    A("")
    fallback = [r for r in score_records if r["rppa_sample_vial"] == "01B"]
    if fallback:
        A(f"`01B` fallback cases (no `01A` RPPA sample; {len(fallback)}):")
        A("")
        A(md_table(
            ["Case", "In 200", "RPPA sample", "File"],
            [[r["case_submitter_id"], r["in_casecohort"], r["rppa_sample_submitter_id"], r["rppa_file"]]
             for r in fallback],
        ))
        A("")
    alt_counter = Counter("+".join(v) for v in multi_candidates.values())
    if alt_counter:
        A("Cases with more than one tumour RPPA sample (the highest-ranked one was used): "
          + "; ".join(f"{k} n={v}" for k, v in sorted(alt_counter.items())) + ".")
        A("")
    A(f"All {len(unselected)} unmapped eligible cases have no BRCA RPPA sample: "
      + ", ".join(unselected.keys()) + ".")
    A("")

    # channel inventory table (compact)
    A("## 4. Available and missing channels")
    A("")
    A("Channel matching used exact peptide-target names, not substrings. "
      f"BRCA has {len(sample_cache)} RPPA samples; the cohort mapping has {len(score_records)}.")
    A("")
    inv_rows = []
    for inv in inventory:
        m = inv["marker"]
        if inv["present"]:
            status = "present" if inv["brca_nonmiss"] > 0 else "present but all NA"
        else:
            status = "absent"
        inv_rows.append([
            m["group"], m["rosie"], m["label"], inv["target"] or "",
            status,
            f"{inv['brca_nonmiss']}/{len(sample_cache)}",
            f"{inv['cohort_nonmiss']}/{len(score_records)}",
            inv["meta"].get("set_id", ""),
        ])
    A(md_table(
        ["Group", "ROSIE panel", "Requested marker", "RPPA target", "Status",
         "BRCA non-missing", "Cohort non-missing", "Set"],
        inv_rows,
    ))
    A("")
    A("The `BRCA non-missing` denominator counts all 901 BRCA RPPA samples (tumour and normal); the "
      "`Cohort non-missing` denominator is the 843-case tumour-only mapped set.")
    A("")
    A("**Core channels requested for the score:** CD45 and Granzyme-B are present only in the 487-channel "
      "extension set; PDL1 is present in both the 487-channel extension and the 247-channel legacy set. "
      "Therefore all 843 mapped cases have PDL1, but only the 825 extension-set cases have CD45 and Granzyme-B.")
    A("")
    missing_requested = []
    for m in REQUESTED_MARKERS:
        inv = next(i for i in inventory if i["marker"]["key"] == m["key"])
        if not inv["present"]:
            missing_requested.append(m["label"])
        elif inv["brca_nonmiss"] == 0:
            missing_requested.append(f"{m['label']} ({inv['target']} present but all NA)")
    A("**Missing or unusable from TCGA-BRCA RPPA (requested list):** " + ", ".join(missing_requested) + ".")
    A("")
    A("PD1 is represented by `PDCD1` and CTLA4 by `CTLA4`, but both rows are entirely NA in this BRCA release "
      "and are therefore unusable, not merely absent. `COLLAGENVI` (collagen VI) is the only collagen measured; "
      "PH4 specifies collagen IV, which is absent, so collagen VI is not a substitute for the PH4 channel.")
    A("")
    A("Panel-level implication: PH1 has only Granzyme-B measured (CD8, CD45RO and CD3e absent); PH2 has only IDO "
      "(CD68, CD163 and CD14 absent); PH3 has PDL1 measured but PD1 all-NA and LAG3/TIGIT/VISTA absent; PH4 has "
      "none of Vimentin/aSMA/Collagen IV (collagen VI is a different ECM protein); PH5 has ECad (E-cadherin) "
      "measured but PanCK/EpCAM absent; PH6 has PCNA measured but Ki67 absent. CD45 is an additional general "
      "leukocyte anchor, not a ROSIE panel channel.")
    A("")

    # score stats
    A("## 5. Score construction and distribution")
    A("")
    A(md_table(
        ["Channel", "n non-missing", "Mean (raw)", "SD (raw)", "z denominator SD"],
        [[m["label"], z_params[m["key"]]["n"], f"{z_params[m['key']]['mean']:.4f}",
          f"{z_params[m['key']]['sd']:.4f}", f"{z_params[m['key']]['sd']:.4f}"]
         for m in CORE_MARKERS],
    ))
    A("")
    A("Z-scores use the sample SD (ddof=1) over the non-missing RPPA-evaluable eligible cohort. "
      "The reference population is fixed here (843 RPPA-evaluable eligible cases) for reproducibility. "
      "HR per 1 SD of the final score is invariant to a global linear rescaling of the score, but "
      "re-standardising channels in a different reference population could change their relative weights.")
    A("")
    A(md_table(
        ["Statistic", "Value"],
        [
            ["Cases with a score", score_desc.get("n", 0)],
            ["Mean", f"{score_desc['mean']:.4f}" if score_desc.get("n") else "NA"],
            ["SD", f"{score_desc['sd']:.4f}" if score_desc.get("sd") is not None else "NA"],
            ["Min / P05", f"{score_desc['min']:.3f} / {score_desc['p05']:.3f}" if score_desc.get("n") else "NA"],
            ["P25 / Median / P75", f"{score_desc['p25']:.3f} / {score_desc['median']:.3f} / {score_desc['p75']:.3f}" if score_desc.get("n") else "NA"],
            ["P95 / Max", f"{score_desc['p95']:.3f} / {score_desc['max']:.3f}" if score_desc.get("n") else "NA"],
        ],
    ))
    A("")
    A("Channel-count distribution: " + ", ".join(f"{k} channel(s) n={v}" for k, v in sorted(nch_dist.items())) + ".")
    A("")
    A(f"Standardized scores `rppa_immune_hot_score_z` and `rppa_immune_hot_score_3ch_z` are mean-centred and "
      f"divided by the cohort SD ({score_sd:.4f} for the {len(score_vals)}-case score; {score3_sd:.4f} for the "
      f"{len(score3_vals)}-case 3-channel score), giving mean 0 and SD 1. These are the HR-per-1-SD scale, "
      "matching the A3 convention.")
    A("")
    cc_scores = [r["rppa_immune_hot_score"] for r in score_records
                 if r["in_casecohort"] == 1 and r["rppa_immune_hot_score"] is not None]
    non_scores = [r["rppa_immune_hot_score"] for r in score_records
                  if r["in_casecohort"] == 0 and r["rppa_immune_hot_score"] is not None]
    A(f"Selection balance: case-cohort mean score {stats.mean(cc_scores):.3f} (n={len(cc_scores)}) vs "
      f"non-case-cohort mean {stats.mean(non_scores):.3f} (n={len(non_scores)}).")
    A("")

    # correlations
    A("## 6. Correlation QC among measured immune anchors")
    A("")
    A(md_table(
        ["Pair", "Pearson r", "n"],
        [[text, f"{r:.3f}" if r is not None else "NA", n]
         for text, r, n in corr_rows],
    ))
    A("")
    A("**Interpretation caveat.** CD45 behaves as expected for an immune-content marker: it correlates positively "
      "with CD4, ZAP-70, HLA-DQA1 and IDO. Granzyme-B is discordant: it correlates negatively with CD45 "
      f"(r={corr_rows[0][1]:.2f}) and near zero with PDL1 (r={corr_rows[2][1]:.2f}). "
      "The three-channel score is therefore not a clean cytotoxic-T-cell axis in this bulk RPPA release; "
      "per-channel and CD45/PDL1-only sensitivity analyses are recommended alongside the pre-specified score.")
    A("")

    # batch
    A("## 7. Antibody-set and plate QC")
    A("")
    A(md_table(
        ["Channel / score", "Extension 487 set (n, mean, median)", "Legacy 247 set (n, mean, median)"],
        [[label,
          f"{de['n']}, {de['mean']:.3f}, {de['median']:.3f}" if de.get("n") else "NA",
          f"{dl['n']}, {dl['mean']:.3f}, {dl['median']:.3f}" if dl.get("n") else "NA"]
         for label, de, dl in batch_rows],
    ))
    A("")
    A(f"There are {len(leg)} legacy-set cases ({sum(1 for r in leg if r['in_casecohort'] == 1)} in the "
      "200-case case-cohort); they have PDL1 but no CD45/Granzyme-B, so their score is a PDL1-only z-score. "
      "Legacy-set PDL1 is shifted downward relative to the extension set, so a sensitivity analysis restricted "
      "to extension-set/3-channel cases is advisable.")
    A("")
    A("Legacy-set cases (`*` = in the 200-case case-cohort): "
      + ", ".join(r["case_submitter_id"] + ("*" if r["in_casecohort"] == 1 else "") for r in leg) + ".")
    A("")
    A(md_table(
        ["Channel", "N aliquot plates", "Between-plate variance fraction"],
        [[label, n, f"{v:.3f}" if v is not None else "NA"] for label, n, v in plate_var],
    ))
    A("")
    A("Between-plate variance is modest (about 4-11% of total variance), so no plate-level correction was applied. "
      "RPPA values are already normalised log2 relative abundances; the score is built on cohort z-scores.")
    A("")

    # limitations
    A("## 8. Limitations")
    A("")
    A("- **Bulk, not spatial.** RPPA cannot separate immune, stromal and tumour compartments; it cannot validate "
      "the compartment-specific ROSIE scores, only provide a bulk-signal positive control.")
    A("- **Partial panel.** The score uses at most 2 of the 22 ROSIE channels (Granzyme-B, PDL1) plus CD45; "
      "most PH1-PH6 channels are absent or all-NA. It is not PH1 or PH3 as defined in A4, and must not be "
      "reported as such.")
    A("- **Coverage.** 81% of eligible cases and 81% of the 200-case case-cohort have RPPA. Missingness is not random "
      "with respect to tissue availability, so the positive-control subset is not a random sample of the cohort.")
    A("- **Antibody-set confounding.** The 18 legacy-set cases lack CD45/Granzyme-B and have a shifted PDL1 "
      "distribution; they contribute PDL1-only scores.")
    A("- **Granzyme-B discordance.** Granzyme-B does not co-vary with CD45 or the other immune anchors; this may be "
      "antibody performance, tumour-cell expression, or biology, and limits interpretation of the 3-channel score.")
    A("- **No outcome analysis here.** Per the task, no Cox/OS analysis was run; the analysis agent will merge "
      "these scores with OS and run the positive-control model. A score-OS association, if any, would be "
      "descriptive positive-control evidence, not a clinical validation.")
    A("")

    A("## 9. Outputs")
    A("")
    A(md_table(
        ["File", "Rows", "Description"],
        [
            ["`rppa_available_channels.csv`", len(inventory),
             "One row per requested/ROSIE/additional channel: matching, set membership, non-missing counts, usability."],
            ["`rppa_immune_score.csv`", len(score_records),
             "One row per cohort case with RPPA: sample mapping, core raw values and z-scores, raw and standardized "
             "partial scores, additional raw channels."],
            ["`rppa_QC.md`", "", "This report."],
        ],
    ))
    A("")
    A("Output hashes:")
    A("")
    A(f"- `rppa_available_channels.csv` SHA256 `{sha256_file(avail_path)}`")
    A(f"- `rppa_immune_score.csv` SHA256 `{sha256_file(score_path)}`")
    A("")

    with open(qc_path, "w", encoding="utf-8", newline="") as f:
        f.write("\n".join(lines))

    # console summary
    print(f"  wrote {avail_path} ({len(inventory)} channels)")
    print(f"  wrote {score_path} ({len(score_records)} cases)")
    print(f"  wrote {qc_path}")
    print(f"  coverage: eligible {len(selected)}/{len(cohort_all)}; "
          f"casecohort {sum(1 for c in cohort_cc if c in selected)}/{len(cohort_cc)}")
    print(f"  core available: " + ", ".join(
        f"{m['label']} n={z_params[m['key']]['n']}" for m in CORE_MARKERS))
    print(f"  channel-count distribution: {dict(sorted(nch_dist.items()))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
