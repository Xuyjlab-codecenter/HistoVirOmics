#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A9 locked immune-region predicted RNA expression, 200-case TCGA-BRCA cohort.

Implements SAP_A9_immune_rna_panel.md sections 4.3-4.5, 5.1, 5.3, 5.4:

  * one A2-selected component per case (leftmost_selection.csv);
  * STPath spot -> nearest same-component Loki spot in source micrometres,
    with lexicographic spot-ID tie-break (SAP 4.4);
  * immune-region spot: nearest Loki spot has immunity > 0.7 (the only A9
    threshold; no 0.5/0.6/0.8/0.9 analysis);
  * >=30 immune-region STPath spots per case, else not estimable (SAP 4.5);
  * patient value = median predicted expression over selected spots;
  * exact canonical gene symbols only, no alias substitution, no imputation,
    no clipping of negative STPath values (SAP 3.4, 5.1, 5.5);
  * z-score across evaluable cases with sample SD (ddof=1) (SAP 5.3).

No clinical outcome (OS) data is read. STPath and Loki outputs are read-only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

import h5py
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

SCRIPT_VERSION = "1.0.0"

IMMUNITY_THRESHOLD = 0.7       # SAP A9 4.4: the only A9 immunity mask
MIN_IMMUNE_SPOTS = 30          # SAP A9 4.5
TIE_RTOL = 1e-9
TIE_ATOL = 1e-9


def eprint(*a, **k):
    print(*a, file=sys.stderr, flush=True, **k)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def jf(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def mpp_pair(value):
    if isinstance(value, (list, tuple)):
        return float(value[0]), float(value[1])
    return float(value), float(value)


def load_genes(registry_path):
    reg = pd.read_csv(registry_path, sep="\t", dtype=str)
    reg["gene"] = reg["gene"].str.strip()
    reg["aliases"] = reg["aliases"].fillna("")
    return reg


def read_gene_list(h5_path):
    with h5py.File(h5_path, "r") as f:
        raw = f["var/_index"][:]
    return np.array([x.decode("utf-8") if isinstance(x, bytes) else str(x)
                     for x in raw], dtype=object)


def read_coords_um(h5_path, metrics):
    """STPath spot coordinates in source micrometres (score_patient.py convention)."""
    with h5py.File(h5_path, "r") as f:
        keys = set(f["obsm"].keys()) if "obsm" in f else set()
        if "coordinates_level0" in keys and metrics.get("level0_mpp") is not None:
            c = np.asarray(f["obsm/coordinates_level0"][:], dtype=np.float64)
            lx, ly = mpp_pair(metrics["level0_mpp"])
            return c * np.array([lx, ly]), "level0_px_x_level0_mpp"
        if "coordinates" in keys and metrics.get("crop_mpp") is not None:
            c = np.asarray(f["obsm/coordinates"][:], dtype=np.float64)
            cx, cy = mpp_pair(metrics["crop_mpp"])
            return c * np.array([cx, cy]), "crop_px_x_crop_mpp"
    raise ValueError("STPath coordinates unavailable")


def read_gene_matrix(h5_path, gene_index, genes_present):
    """Read only the columns for present genes; returns X (n_obs x n_present)."""
    cols = np.array([gene_index[g] for g in genes_present], dtype=np.int64)
    order = np.argsort(cols)
    with h5py.File(h5_path, "r") as f:
        X = np.asarray(f["X"][:, cols[order]], dtype=np.float32)
    inv = np.argsort(order)
    return X[:, inv]


def nearest_with_tiebreak(tree, spot_ids, xy, k=9):
    """Nearest Loki spot with SAP 4.4 lexicographic tie-break.

    Returns (index, distance, n_ties_broken)."""
    n = len(spot_ids)
    kk = int(min(k, n))
    dist, idx = tree.query(xy, k=kk, workers=-1)
    if kk == 1:
        dist = dist[:, None]
        idx = idx[:, None]
    d0 = dist[:, 0]
    tol = np.maximum(TIE_ATOL, np.abs(d0) * TIE_RTOL)
    tie = np.any(np.abs(dist[:, 1:] - d0[:, None]) <= tol[:, None], axis=1) \
        if kk > 1 else np.zeros(len(xy), dtype=bool)
    chosen = idx[:, 0].copy()
    n_ties = 0
    if tie.any():
        for i in np.flatnonzero(tie):
            js = idx[i][np.abs(dist[i] - d0[i]) <= tol[i]]
            if kk > 1 and np.abs(dist[i, -1] - d0[i]) <= tol[i]:
                # more equidistant neighbours than k: robustly gather all
                js = np.asarray(tree.query_ball_point(xy[i], r=d0[i] + tol[i]),
                                dtype=np.int64)
            cand = [str(spot_ids[j]) for j in js]
            chosen[i] = int(js[int(np.argmin(cand))])
            n_ties += 1
    return chosen, d0, n_ties


def process_slide(task):
    """Extract one slide: nearest-Loki immunity mask and per-gene medians."""
    (slide, case, cid, stpath_root, loki_root, genes_all) = task
    comp_dir = os.path.join(stpath_root, "results", slide, f"comp{cid}")
    h5_path = os.path.join(comp_dir, "pred_gene_expression.h5ad")
    metrics_path = os.path.join(comp_dir, "metrics.json")
    loki_csv = os.path.join(loki_root, "per_component",
                            f"{slide}.comp{cid:02d}", "spots_with_coords.csv")
    for p in (h5_path, metrics_path, loki_csv):
        if not os.path.isfile(p):
            raise FileNotFoundError(f"[{slide}] missing input: {p}")

    with open(metrics_path, "r", encoding="utf-8") as fh:
        metrics = json.load(fh)
    metrics_cid = metrics.get("component_id")
    if metrics_cid is not None and int(metrics_cid) != int(cid):
        raise ValueError(f"[{slide}] metrics component_id={metrics_cid} != "
                         f"selected {cid}")

    genes = read_gene_list(h5_path)
    if len(set(genes.tolist())) != len(genes):
        raise ValueError(f"[{slide}] duplicated gene names in var index")
    # provenance convention: newline-joined symbols plus trailing newline
    gene_hash = hashlib.sha256(
        ("\n".join(genes.tolist()) + "\n").encode()).hexdigest()
    gene_index = {g: i for i, g in enumerate(genes.tolist())}
    present = [g for g in genes_all if g in gene_index]
    absent = [g for g in genes_all if g not in gene_index]

    X = read_gene_matrix(h5_path, gene_index, present)
    coords_um, coord_space = read_coords_um(h5_path, metrics)

    loki = pd.read_csv(loki_csv, usecols=["spot", "immunity", "x_um", "y_um"])
    for col in ("immunity", "x_um", "y_um"):
        if not np.isfinite(loki[col].to_numpy(dtype=float)).all():
            raise ValueError(f"[{slide}] non-finite Loki {col}")
    spot_ids = loki["spot"].astype(str).to_numpy()
    tree = cKDTree(loki[["x_um", "y_um"]].to_numpy(dtype=float))
    idx, dist, n_ties = nearest_with_tiebreak(tree, spot_ids, coords_um)
    immunity = loki["immunity"].to_numpy(dtype=float)[idx]

    mask = immunity > IMMUNITY_THRESHOLD
    n_immune = int(mask.sum())
    evaluable_case = n_immune >= MIN_IMMUNE_SPOTS

    records = []  # (gene, n_spots, median, reason)
    for j, g in enumerate(present):
        vals = X[mask, j].astype(np.float64) if n_immune else np.empty(0)
        n_bad = int((~np.isfinite(vals)).sum()) if n_immune else 0
        if not evaluable_case:
            records.append((g, n_immune, np.nan, "case_lt_30_immune_spots"))
        elif n_bad > 0:
            records.append((g, n_immune, np.nan, "non_finite_gene_values"))
        else:
            records.append((g, n_immune, float(np.median(vals)), ""))
    for g in absent:
        records.append((g, n_immune, np.nan, "gene_absent_from_panel"))

    qc = {
        "case": case, "slide": slide, "component": int(cid),
        "n_stpath_spots": int(len(coords_um)), "n_loki_spots": int(len(loki)),
        "n_immune_0.7": n_immune,
        "fraction_immune_0.7": jf(float(n_immune) / len(coords_um)),
        "nearest_median_um": jf(np.median(dist)),
        "nearest_p95_um": jf(np.percentile(dist, 95)),
        "nearest_max_um": jf(dist.max()),
        "n_ties_broken": int(n_ties),
        "coord_space": coord_space,
        "n_genes_present": len(present),
        "evaluable_case": bool(evaluable_case),
    }
    return {
        "case": case, "slide": slide, "component": int(cid),
        "records": records, "qc": qc, "gene_hash": gene_hash,
        "n_genes": int(len(genes)), "n_ties": int(n_ties),
        "dist": np.asarray(dist, dtype=np.float64),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--registry", required=True)
    ap.add_argument("--selection", required=True)
    ap.add_argument("--stpath-root", required=True)
    ap.add_argument("--loki-root", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--sap", default=None, help="SAP file for provenance only")
    ap.add_argument("--provenance", default=None,
                    help="locked analysis_provenance_immune_rna.json for hash checks")
    ap.add_argument("--workers", type=int, default=1,
                    help="parallel slide workers (each opens its own files)")
    ap.add_argument("--limit", type=int, default=None, help="debug: first N slides")
    args = ap.parse_args(argv)

    t0 = time.time()
    reg = load_genes(args.registry)
    genes_all = reg["gene"].tolist()
    if len(genes_all) != 36:
        raise SystemExit(f"expected 36 registry genes, got {len(genes_all)}")
    alias_map = dict(zip(reg["gene"], reg["aliases"]))

    sel = pd.read_csv(args.selection, dtype=str)
    for col in ("slide_submitter_id", "case_submitter_id", "selected_component_id"):
        if col not in sel.columns:
            raise SystemExit(f"selection file missing column {col}")
    if args.limit:
        sel = sel.head(args.limit).copy()
    sel["selected_component_id"] = sel["selected_component_id"].astype(int)
    if len(sel) != 200 and args.limit is None:
        raise SystemExit(f"expected 200 selected slides, got {len(sel)}")

    tasks = [(r.slide_submitter_id, r.case_submitter_id,
              int(r.selected_component_id), args.stpath_root, args.loki_root,
              genes_all) for r in sel.itertuples(index=False)]

    results = []
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for n_done, res in enumerate(ex.map(process_slide, tasks, chunksize=1), 1):
                results.append(res)
                q = res["qc"]
                eprint(f"[{n_done}/{len(tasks)}] {q['slide']} comp{q['component']}: "
                       f"{q['n_stpath_spots']} spots, {q['n_immune_0.7']} immune>0.7, "
                       f"med dist {q['nearest_median_um']:.4f} um, ties={q['n_ties_broken']}")
    else:
        for n_done, task in enumerate(tasks, 1):
            res = process_slide(task)
            results.append(res)
            q = res["qc"]
            eprint(f"[{n_done}/{len(tasks)}] {q['slide']} comp{q['component']}: "
                   f"{q['n_stpath_spots']} spots, {q['n_immune_0.7']} immune>0.7, "
                   f"med dist {q['nearest_median_um']:.4f} um, ties={q['n_ties_broken']}")

    used_gene_hash = {r["gene_hash"] for r in results}
    if len(used_gene_hash) != 1:
        raise SystemExit(f"gene panel differs across slides: {len(used_gene_hash)} hashes")
    n_genes_panel = results[0]["n_genes"]
    all_dist = np.concatenate([r["dist"] for r in results])
    slide_qc = pd.DataFrame([r["qc"] for r in results])

    gene_rank = {g: i for i, g in enumerate(genes_all)}
    record = []
    for r in results:
        for (g, n_spots, median, reason) in sorted(
                r["records"], key=lambda x: gene_rank[x[0]]):
            record.append((r["case"], r["slide"], r["component"], g,
                           n_spots, median, reason))
    expr = pd.DataFrame(record, columns=[
        "case", "slide", "component", "gene", "n_spots", "median", "_reason"])
    if len(expr) != len(sel) * len(genes_all):
        raise SystemExit(f"row count {len(expr)} != {len(sel) * len(genes_all)}")

    # ---- z-scores across evaluable cases (SAP 5.3) -----------------------
    per_gene = []
    for g in genes_all:
        sub = expr[expr["gene"] == g]
        ok = sub["median"].notna().to_numpy()
        vals = sub.loc[ok, "median"].to_numpy(dtype=float)
        rec = {"gene": g, "n_evaluable": int(ok.sum()),
               "mean": None, "sd": None, "zero_variance": False,
               "estimable": False}
        z = np.full(len(sub), np.nan)
        if len(vals) >= 2:
            mean = float(vals.mean())
            sd = float(vals.std(ddof=1))
            rec["mean"], rec["sd"] = jf(mean), jf(sd)
            if math.isfinite(sd) and sd > 0:
                z[ok] = (vals - mean) / sd
                rec["estimable"] = True
            else:
                rec["zero_variance"] = True
        expr.loc[sub.index, "z"] = z
        if not rec["estimable"]:
            expr.loc[sub.index, "median"] = np.nan
            expr.loc[sub.index, "_reason"] = np.where(
                sub["_reason"].to_numpy() == "", "gene_zero_variance_or_n_lt_2",
                sub["_reason"].to_numpy())
        rec["min"] = jf(np.min(vals)) if len(vals) else None
        rec["q1"] = jf(np.percentile(vals, 25)) if len(vals) else None
        rec["median"] = jf(np.median(vals)) if len(vals) else None
        rec["q3"] = jf(np.percentile(vals, 75)) if len(vals) else None
        rec["max"] = jf(np.max(vals)) if len(vals) else None
        per_gene.append(rec)

    expr["estimable"] = np.where(expr["median"].notna(), "yes", "no")

    # ---- outputs ----------------------------------------------------------
    os.makedirs(args.outdir, exist_ok=True)
    out_cols = ["case", "slide", "component", "gene", "n_spots",
                "median", "z", "estimable"]
    out_csv = os.path.join(args.outdir, "predicted_immune_rna_200.csv")
    expr[out_cols].to_csv(out_csv + ".tmp", index=False, float_format="%.10g")
    os.replace(out_csv + ".tmp", out_csv)

    slide_qc_csv = os.path.join(
        args.outdir, "predicted_immune_rna_slide_qc.csv")
    slide_qc.to_csv(slide_qc_csv + ".tmp", index=False, float_format="%.10g")
    os.replace(slide_qc_csv + ".tmp", slide_qc_csv)

    spot_counts = slide_qc["n_immune_0.7"]
    not_est_cases = slide_qc.loc[~slide_qc["evaluable_case"], "case"].tolist()
    zero_cases = slide_qc.loc[spot_counts == 0, "case"].tolist()
    low_cases = slide_qc.loc[(spot_counts >= 1) & (spot_counts < MIN_IMMUNE_SPOTS),
                             "case"].tolist()

    alias_presence = {}
    gene_set = set(read_gene_list(os.path.join(
        args.stpath_root, "results", results[0]["slide"],
        f"comp{results[0]['component']}", "pred_gene_expression.h5ad")).tolist())
    for g in genes_all:
        al = [a.strip() for a in str(alias_map.get(g, "")).split(";") if a.strip()]
        alias_presence[g] = {a: bool(a in gene_set) for a in al}

    absent_panel = [g for g in genes_all
                    if (expr[expr["gene"] == g]["_reason"]
                        == "gene_absent_from_panel").all()]
    not_estimable_genes = [p["gene"] for p in per_gene if not p["estimable"]]

    per_slide_med_dist = slide_qc["nearest_median_um"].to_numpy(dtype=float)
    qc = {
        "script": os.path.abspath(__file__),
        "script_version": SCRIPT_VERSION,
        "generated": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "sap": args.sap,
        "scope": "predicted immune-region RNA extraction and z-scoring only; "
                 "no OS merge, no Cox/survival analysis",
        "parameters": {
            "immunity_threshold": IMMUNITY_THRESHOLD,
            "min_immune_spots": MIN_IMMUNE_SPOTS,
            "immune_rule": "nearest same-component Loki spot; immunity > 0.7",
            "tie_break": "lexicographically smallest Loki spot string",
            "patient_value": "median predicted expression over immune-region STPath spots",
            "gene_matching": "exact canonical symbol; no alias substitution; no imputation",
            "aliases": "documentation only; never substituted (SAP 3.4)",
            "clipping": "none; STPath log1p values used as provided",
            "z_reference": "evaluable cases per gene; sample SD ddof=1",
            "outcome_data": "none read; no OS/Cox",
            "workers": int(args.workers),
        },
        "inputs": {
            "registry": {"path": args.registry, "sha256": sha256_file(args.registry)},
            "selection": {"path": args.selection, "sha256": sha256_file(args.selection)},
            "stpath_root": args.stpath_root,
            "loki_root": args.loki_root,
            "sap_sha256": sha256_file(args.sap) if args.sap and os.path.isfile(args.sap) else None,
        },
        "genes": {
            "n_registry": len(genes_all),
            "n_present_in_panel": len(genes_all) - len(absent_panel),
            "present_in_panel": [g for g in genes_all if g not in absent_panel],
            "absent_from_panel": [{
                "gene": g,
                "aliases": alias_map.get(g, ""),
                "alias_presence_in_panel": alias_presence.get(g, {}),
                "reason": "gene_absent_from_panel",
            } for g in absent_panel],
            "n_estimable": len([p for p in per_gene if p["estimable"]]),
            "estimable": [p["gene"] for p in per_gene if p["estimable"]],
            "not_estimable": not_estimable_genes,
            "alias_presence_all_genes": alias_presence,
        },
        "gene_panel": {
            "n_genes": int(n_genes_panel),
            "n_distinct_gene_list_hashes": len(used_gene_hash),
            "gene_list_sha256": sorted(used_gene_hash)[0],
            "gene_hash_method": "newline-joined symbols plus trailing newline",
            "identical_across_all_slides": True,
        },
        "spot_mapping_qc": {
            "n_slides": int(len(slide_qc)),
            "n_stpath_spots_total": int(slide_qc["n_stpath_spots"].sum()),
            "nearest_median_um_overall": jf(np.median(all_dist)),
            "nearest_median_of_slide_medians_um": jf(np.median(per_slide_med_dist)),
            "nearest_slide_median_range_um": [jf(per_slide_med_dist.min()),
                                              jf(per_slide_med_dist.max())],
            "nearest_p95_um": jf(np.percentile(all_dist, 95)),
            "nearest_max_um": jf(all_dist.max()),
            "n_ties_broken_total": int(slide_qc["n_ties_broken"].sum()),
            "coordinate_space": "level0_px_x_level0_mpp (all slides)",
            "n_spots_gt_15um_from_loki": int((all_dist > 15.0).sum()),
        },
        "immune_spot_counts": {
            "median": jf(spot_counts.median()),
            "q1": jf(spot_counts.quantile(0.25)),
            "q3": jf(spot_counts.quantile(0.75)),
            "min": int(spot_counts.min()),
            "max": int(spot_counts.max()),
            "total_selected_spots": int(spot_counts.sum()),
            "n_cases_ge_30": int((spot_counts >= MIN_IMMUNE_SPOTS).sum()),
            "n_cases_lt_30": int((spot_counts < MIN_IMMUNE_SPOTS).sum()),
            "n_cases_zero": int((spot_counts == 0).sum()),
            "n_cases_1_to_29": int(((spot_counts >= 1) &
                                    (spot_counts < MIN_IMMUNE_SPOTS)).sum()),
            "not_estimable_cases": not_est_cases,
            "zero_selected_spot_cases": zero_cases,
            "one_to_29_selected_spot_cases": low_cases,
        },
        "immune_spot_counts_evaluable": {
            "n_cases": int((spot_counts >= MIN_IMMUNE_SPOTS).sum()),
            "median": jf(spot_counts[spot_counts >= MIN_IMMUNE_SPOTS].median()),
            "q1": jf(spot_counts[spot_counts >= MIN_IMMUNE_SPOTS].quantile(0.25)),
            "q3": jf(spot_counts[spot_counts >= MIN_IMMUNE_SPOTS].quantile(0.75)),
            "min": int(spot_counts[spot_counts >= MIN_IMMUNE_SPOTS].min()),
            "max": int(spot_counts[spot_counts >= MIN_IMMUNE_SPOTS].max()),
        },
        "per_gene": per_gene,
        "not_estimable": {
            "cases": not_est_cases,
            "n_case_gene_rows": int((expr["estimable"] == "no").sum()),
            "by_reason": expr.loc[expr["estimable"] == "no", "_reason"]
                              .value_counts().to_dict(),
        },
        "rows_written": int(len(expr)),
        "runtime_s": jf(time.time() - t0),
    }

    if args.provenance and os.path.isfile(args.provenance):
        with open(args.provenance, "r", encoding="utf-8") as fh:
            prov = json.load(fh)
        ta = prov.get("tissue_availability", {})
        exp = {
            "sap_sha256": prov.get("hashes", {}).get("sap_sha256"),
            "registry_sha256": prov.get("hashes", {}).get("registry_sha256"),
            "selection_sha256": prov.get("hashes", {}).get("inputs", {})
                                  .get("leftmost_selection", {}).get("sha256"),
            "stpath_gene_list_sha256": prov.get("hashes", {}).get("inputs", {})
                                         .get("stpath_gene_list", {}).get("sha256"),
        }
        got = {
            "sap_sha256": qc["inputs"]["sap_sha256"],
            "registry_sha256": qc["inputs"]["registry"]["sha256"],
            "selection_sha256": qc["inputs"]["selection"]["sha256"],
            "stpath_gene_list_sha256": qc["gene_panel"]["gene_list_sha256"],
        }
        # A9 registry-order 36-gene hash (newline-joined + trailing newline)
        a9_gene_hash = hashlib.sha256(
            ("\n".join(genes_all) + "\n").encode()).hexdigest()
        registry_gene_hash_check = {
            "expected": prov.get("hashes", {}).get("gene_list_sha256"),
            "observed": a9_gene_hash,
            "match": bool(prov.get("hashes", {}).get("gene_list_sha256")
                          == a9_gene_hash),
        }
        checks = {}
        if ta:
            checks = {
                "n_zero_selected_spot_cases":
                    [ta.get("n_zero_selected_spot_cases"),
                     qc["immune_spot_counts"]["n_cases_zero"]],
                "n_one_to_29_selected_spot_cases":
                    [ta.get("n_one_to_29_selected_spot_cases"),
                     qc["immune_spot_counts"]["n_cases_1_to_29"]],
                "n_below_30_selected_spot_cases":
                    [ta.get("n_below_30_selected_spot_cases"),
                     qc["immune_spot_counts"]["n_cases_lt_30"]],
                "n_evaluable_at_0_7":
                    [ta.get("n_evaluable_at_0_7"),
                     qc["immune_spot_counts"]["n_cases_ge_30"]],
                "total_selected_spots":
                    [ta.get("total_selected_spots"),
                     qc["immune_spot_counts"]["total_selected_spots"]],
                "median_selected_spots_all":
                    [ta.get("median_selected_spots_all"),
                     qc["immune_spot_counts"]["median"]],
                "selected_spots_iqr_all":
                    [ta.get("selected_spots_iqr_all"),
                     [qc["immune_spot_counts"]["q1"],
                      qc["immune_spot_counts"]["q3"]]],
                "selected_spots_range_all":
                    [ta.get("selected_spots_range_all"),
                     [qc["immune_spot_counts"]["min"],
                      qc["immune_spot_counts"]["max"]]],
                "median_selected_spots_evaluable":
                    [ta.get("median_selected_spots_evaluable"),
                     qc["immune_spot_counts_evaluable"]["median"]],
                "selected_spots_iqr_evaluable":
                    [ta.get("selected_spots_iqr_evaluable"),
                     [qc["immune_spot_counts_evaluable"]["q1"],
                      qc["immune_spot_counts_evaluable"]["q3"]]],
                "selected_spots_range_evaluable":
                    [ta.get("selected_spots_range_evaluable"),
                     [qc["immune_spot_counts_evaluable"]["min"],
                      qc["immune_spot_counts_evaluable"]["max"]]],
                "nearest_loki_median_um":
                    [ta.get("nearest_loki_median_um"),
                     qc["spot_mapping_qc"]["nearest_median_of_slide_medians_um"]],
                "nearest_loki_range_um":
                    [ta.get("nearest_loki_range_um"),
                     qc["spot_mapping_qc"]["nearest_slide_median_range_um"]],
                "n_ties_resolved":
                    [ta.get("n_ties_resolved"),
                     qc["spot_mapping_qc"]["n_ties_broken_total"]],
                "zero_case_list_match":
                    [sorted(ta.get("zero_selected_spot_cases", [])),
                     sorted(qc["immune_spot_counts"]["zero_selected_spot_cases"])],
                "one_to_29_case_list_match":
                    [sorted(ta.get("one_to_29_selected_spot_cases", [])),
                     sorted(qc["immune_spot_counts"]["one_to_29_selected_spot_cases"])],
            }
            def same_value(a, b):
                if isinstance(a, list) and isinstance(b, list):
                    return (len(a) == len(b)
                            and all(same_value(x, y) for x, y in zip(a, b)))
                if isinstance(a, bool) or isinstance(b, bool):
                    return a == b
                if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                    return math.isclose(float(a), float(b),
                                        rel_tol=1e-5, abs_tol=1e-6)
                return a == b

            checks = {k: {"provenance": v[0], "observed": v[1],
                          "match": bool(same_value(v[0], v[1]))}
                      for k, v in checks.items()}
        qc["provenance_check"] = {
            "provenance_path": args.provenance,
            "provenance_sha256": sha256_file(args.provenance),
            "expected": exp,
            "observed": got,
            "all_hash_match": all(exp[k] is not None and exp[k] == got[k]
                                  for k in exp),
            "registry_gene_list_sha256": registry_gene_hash_check,
            "availability_checks": checks,
            "all_availability_match": all(v["match"] for v in checks.values()) if checks else None,
        }
        qc["provenance_check"]["all_hash_match"] = bool(
            qc["provenance_check"]["all_hash_match"]
            and registry_gene_hash_check["match"])

    qc_path = os.path.join(args.outdir, "predicted_immune_rna_QC.json")
    with open(qc_path + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(qc, fh, indent=2, ensure_ascii=False, allow_nan=False)
        fh.write("\n")
    os.replace(qc_path + ".tmp", qc_path)

    eprint(f"[done] {len(expr)} rows -> {out_csv}")
    eprint(f"[done] QC -> {qc_path}")
    eprint(f"[done] runtime {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
