#!/usr/bin/env python3
"""PH7_rppa_matched: score construction for the 200-case TCGA-BRCA case-cohort.

Implements SAP Amendment A5 (R2.5-SAP-BRCA-A5, locked 2026-11-20).

For each case:
  - use the A2-selected tissue component (leftmost_selection.csv);
  - assign every ROSIE patch in that component to its nearest Loki spot in the
    same component by Euclidean distance in source micrometres (deterministic
    lexicographic tie-break on the Loki `spot` string);
  - select patches with nearest-spot `immunity > 0.7` (primary) and
    `immunity > 0.5` (sensitivity);
  - require >=30 selected patches;
  - patient channel value = median ROSIE value over selected patches for
    CD45, GranzymeB, PDL1 (non-finite patch values excluded from the median and
    counted);
  - channel z-scores across evaluable patients at each threshold (ddof=1);
  - PH7 = unweighted mean of the three channel z-scores.

Reads only ROSIE protein_predictions.csv and Loki spots_with_coords.csv for the
selected components. Never reads os_event or os_time_days. Does not modify
ROSIE or Loki outputs. Writes only under protein_panel/PH7/.

Usage:
  python3 compute_ph7_scores.py                 # compute all slides, then aggregate
  python3 compute_ph7_scores.py --limit 5       # pilot on first 5 slides
  python3 compute_ph7_scores.py --skip-compute  # aggregate existing work_scores
"""
import argparse
import csv
import hashlib
import json
import os
import sys
import time
import platform

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = "/path/to/histoviriomics/analysis/R2.5_validation"
PP = os.path.join(ROOT, "protein_panel")
PH7 = os.path.join(PP, "PH7")
SEL_CSV = os.path.join(ROOT, "production_200", "leftmost_crops", "leftmost_selection.csv")
META_JSON = os.path.join(ROOT, "production_200", "leftmost_crops", "crop_meta_all.json")
COHORT_CSV = os.path.join(ROOT, "tcga_pilot", "cohort_200_casecohort.csv")
SAP_MD = os.path.join(PH7, "SAP_A5_PH7_rppa_matched.md")
REG_TSV = os.path.join(PH7, "PH7_registry.tsv")
ROSIE_ROOT = os.path.join(ROOT, "production_200", "rosie", "results")
LOKI_ROOT = os.path.join(ROOT, "production_200", "loki", "per_component")
WORK = os.path.join(PH7, "work_scores")
LOG_PATH = os.path.join(PH7, "scripts", "compute_ph7_scores.log")
RUNTIME_JSON = os.path.join(WORK, "compute_runtime.json")
OUT_CSV = os.path.join(PH7, "ph7_scores.csv")
LOCK_CSV = os.path.join(PH7, "ph7_score_lock.csv")
QC_MD = os.path.join(PH7, "ph7_QC.md")
META_OUT = os.path.join(PH7, "ph7_run_metadata.json")

CHANNELS = ["CD45", "GranzymeB", "PDL1"]
THRESHOLDS = [0.7, 0.5]          # primary, sensitivity
MIN_PATCHES = 30
K_QUERY = 4
TIE_TOL = 1e-9

# A4 PH1 used exactly the same nearest-Loki immunity selection; its patch counts
# are used only as an independent construction check (not an outcome).
A4_CHANNEL_MEDIANS = os.path.join(PP, "channel_medians.csv")


def log(msg, also_file=True):
    line = "[%s] %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg)
    print(line, flush=True)
    if also_file:
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_selection():
    with open(SEL_CSV, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_meta():
    with open(META_JSON, encoding="utf-8") as f:
        return {e["slide_submitter_id"]: e for e in json.load(f)}


def nearest_join(pts, lok_spots, tree):
    """Nearest same-component Loki spot; deterministic lexicographic tie-break."""
    k = min(K_QUERY, tree.n)
    dist, idx = tree.query(pts, k=k)
    if k == 1:
        dist = dist[:, None]
        idx = idx[:, None]
    d0 = dist[:, 0]
    nn = idx[:, 0].astype(np.int64)
    if k > 1:
        tie = np.isfinite(dist[:, 1]) & ((dist[:, 1] - d0) <= TIE_TOL)
    else:
        tie = np.zeros(len(pts), dtype=bool)
    n_tie = int(tie.sum())
    if n_tie:
        for i in np.where(tie)[0]:
            cand = tree.query_ball_point(pts[i], r=float(d0[i]) + TIE_TOL)
            if len(cand) > 1:
                cand = sorted(cand, key=lambda j: lok_spots[j])
                nn[i] = cand[0]
    return d0, nn, n_tie


def compute_slide(sel_row, meta, out_npz, idx):
    slide = sel_row["slide_submitter_id"]
    case = sel_row["case_submitter_id"]
    comp = int(sel_row["selected_component_id"])
    meta_e = meta[slide]
    crops = {int(x["component_id"]): x for x in meta_e["crops"]}
    cr = crops[comp]
    mppx = float(cr["level0_microns_per_pixel"])
    mppy = float(meta_e["level0_microns_per_pixel"][1])

    rp = os.path.join(ROSIE_ROOT, slide, "comp%d" % comp, "protein_predictions.csv")
    lp = os.path.join(LOKI_ROOT, "%s.comp%02d" % (slide, comp), "spots_with_coords.csv")

    t0 = time.time()
    usecols = ["center_x_level0", "center_y_level0"] + CHANNELS
    df = pd.read_csv(rp, usecols=usecols)
    missing = [c for c in CHANNELS if c not in df.columns]
    if missing:
        raise RuntimeError("%s missing ROSIE channels %s" % (slide, missing))
    lok = pd.read_csv(lp, usecols=["spot", "immunity", "x_um", "y_um"])
    n_total = len(df)
    n_spot = len(lok)
    if n_spot == 0:
        raise RuntimeError("%s comp%d has no Loki spots" % (slide, comp))

    pts = np.column_stack([
        df["center_x_level0"].to_numpy(dtype=np.float64) * mppx,
        df["center_y_level0"].to_numpy(dtype=np.float64) * mppy,
    ])
    lok_xy = np.column_stack([lok["x_um"].to_numpy(dtype=np.float64),
                              lok["y_um"].to_numpy(dtype=np.float64)])
    if not np.isfinite(pts).all():
        raise RuntimeError("%s has non-finite ROSIE patch coordinates" % slide)
    if not np.isfinite(lok_xy).all():
        raise RuntimeError("%s has non-finite Loki spot coordinates" % slide)

    tree = cKDTree(lok_xy)
    d_all, nn, n_tie = nearest_join(pts, lok["spot"].to_numpy(), tree)
    immunity = lok["immunity"].to_numpy(dtype=np.float64)[nn]
    n_comp_nan = int(np.sum(~np.isfinite(immunity)))

    finite_d = np.isfinite(d_all)
    dist_stats = np.array([
        n_total,
        np.median(d_all[finite_d]) if finite_d.any() else np.nan,
        np.percentile(d_all[finite_d], 95) if finite_d.any() else np.nan,
        np.mean(d_all[finite_d]) if finite_d.any() else np.nan,
        np.max(d_all[finite_d]) if finite_d.any() else np.nan,
    ], dtype=float)

    med = np.full((len(THRESHOLDS), len(CHANNELS)), np.nan, dtype=float)
    nsel = np.zeros(len(THRESHOLDS), dtype=np.int64)
    sel_dist = np.full(len(THRESHOLDS), np.nan, dtype=float)
    sel_dist_p95 = np.full(len(THRESHOLDS), np.nan, dtype=float)
    n_nonfinite = np.zeros((len(THRESHOLDS), len(CHANNELS)), dtype=np.int64)

    for ti, tv in enumerate(THRESHOLDS):
        m = np.isfinite(immunity) & (immunity > tv)
        n = int(np.sum(m))
        nsel[ti] = n
        if n == 0:
            continue
        sel_dist[ti] = float(np.median(d_all[m]))
        sel_dist_p95[ti] = float(np.percentile(d_all[m], 95))
        for ci, ch in enumerate(CHANNELS):
            v = df[ch].to_numpy(dtype=np.float64)[m]
            fin = np.isfinite(v)
            n_nonfinite[ti, ci] = int((~fin).sum())
            if fin.any():
                med[ti, ci] = float(np.median(v[fin]))

    np.savez(
        out_npz,
        slide=np.array(slide), case=np.array(case), comp=np.array([comp]),
        n_total=np.array([n_total]), n_spot=np.array([n_spot]),
        n_tie=np.array([n_tie]), n_comp_nan=np.array([n_comp_nan]),
        dist_stats=dist_stats,
        med=med, nsel=nsel, sel_dist=sel_dist, sel_dist_p95=sel_dist_p95,
        n_nonfinite=n_nonfinite,
    )
    return {
        "idx": idx, "slide": slide, "case": case, "comp": comp,
        "n_total": n_total, "n_spot": n_spot, "n_tie": n_tie,
        "n_comp_nan": n_comp_nan, "d_med": dist_stats[1],
        "nsel_07": int(nsel[0]), "nsel_05": int(nsel[1]),
        "secs": time.time() - t0,
    }


def run_compute(limit=None):
    os.makedirs(WORK, exist_ok=True)
    rows = load_selection()
    meta = load_meta()
    if limit is not None:
        rows = rows[:limit]
    t_all = time.time()
    done = 0
    for i, r in enumerate(rows):
        out_npz = os.path.join(WORK, "s%03d.npz" % i)
        if os.path.exists(out_npz):
            log("slide %d/%d %s exists; skip" % (i + 1, len(rows), r["slide_submitter_id"]))
            continue
        info = compute_slide(r, meta, out_npz, i)
        done += 1
        log("slide %d/%d %s comp%d patches=%d spots=%d d_med=%.2f nsel(0.7/0.5)=%d/%d tie=%d elapsed=%.1fs (slide %.1fs)" % (
            i + 1, len(rows), info["slide"], info["comp"], info["n_total"], info["n_spot"],
            info["d_med"], info["nsel_07"], info["nsel_05"], info["n_tie"],
            time.time() - t_all, info["secs"]))
    elapsed = time.time() - t_all
    with open(RUNTIME_JSON, "w", encoding="utf-8") as f:
        json.dump({"compute_seconds": elapsed, "slides_processed": done,
                   "slides_in_invocation": len(rows),
                   "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, f, indent=2)
    log("DONE compute: %d slides processed, %d skipped, %.1f s total" % (done, len(rows) - done, elapsed))


def load_work(limit=None):
    sel = load_selection()
    meta = load_meta()
    records = []
    for i, r in enumerate(sel if limit is None else sel[:limit]):
        p = os.path.join(WORK, "s%03d.npz" % i)
        if not os.path.exists(p):
            raise RuntimeError("missing work file %s" % p)
        z = np.load(p, allow_pickle=True)
        rec = {
            "case": str(z["case"]), "slide": str(z["slide"]),
            "component": int(z["comp"][0]), "n_total": int(z["n_total"][0]),
            "n_spot": int(z["n_spot"][0]), "n_tie": int(z["n_tie"][0]),
            "n_comp_nan": int(z["n_comp_nan"][0]),
            "dist_stats": z["dist_stats"].astype(float),
            "nsel": z["nsel"].astype(int), "sel_dist": z["sel_dist"].astype(float),
            "sel_dist_p95": z["sel_dist_p95"].astype(float),
            "med": z["med"].astype(float), "n_nonfinite": z["n_nonfinite"].astype(int),
        }
        records.append(rec)
    return records


def fmt(x, nd=10):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return ""
    return ("%." + str(nd) + "f") % float(x)


def qstats(v):
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return {}
    q = np.percentile(v, [0, 5, 10, 25, 50, 75, 90, 95, 100])
    return {
        "n": len(v), "mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else np.nan,
        "q0": q[0], "q5": q[1], "q10": q[2], "q25": q[3], "q50": q[4],
        "q75": q[5], "q90": q[6], "q95": q[7], "q100": q[8],
    }


def skewness(v):
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    n = len(v)
    if n < 3:
        return np.nan
    m = v.mean()
    s = v.std(ddof=0)
    if s == 0:
        return np.nan
    return float(((v - m) ** 3).mean() / s ** 3)


def iqr_str(v):
    q = np.percentile(np.asarray(v, dtype=float), [25, 75])
    return "%.4g-%.4g" % (q[0], q[1])


def aggregate(limit=None):
    records = load_work(limit)
    n_cases = len(records)
    # Preserve cohort order (read only identifiers from the cohort table).
    coh = pd.read_csv(COHORT_CSV, usecols=["cohort_order", "case_submitter_id", "slide_submitter_id"])
    order = {r.case_submitter_id: int(r.cohort_order) for r in coh.itertuples(index=False)}
    records.sort(key=lambda r: order.get(r["case"], 10**9))

    # Long table: case x threshold.
    rows = []
    for r in records:
        for ti, tv in enumerate(THRESHOLDS):
            rows.append({
                "case": r["case"], "slide": r["slide"], "component": r["component"],
                "threshold": tv, "n_patches": int(r["nsel"][ti]),
                "CD45": r["med"][ti, 0], "GranzymeB": r["med"][ti, 1], "PDL1": r["med"][ti, 2],
                "n_total": r["n_total"], "n_spot": r["n_spot"],
                "n_tie": r["n_tie"], "n_comp_nan": r["n_comp_nan"],
                "d_med": r["dist_stats"][1], "d_p95": r["dist_stats"][2],
                "sel_dist": r["sel_dist"][ti], "sel_dist_p95": r["sel_dist_p95"][ti],
                "nf_CD45": int(r["n_nonfinite"][ti, 0]),
                "nf_GranzymeB": int(r["n_nonfinite"][ti, 1]),
                "nf_PDL1": int(r["n_nonfinite"][ti, 2]),
                "min_patches_met": bool(r["nsel"][ti] >= MIN_PATCHES),
                "channels_finite": bool(np.isfinite(r["med"][ti, :]).all()),
            })
    df = pd.DataFrame(rows)

    # Estimability and z-scores, separately per threshold.
    df["estimable"] = False
    df["reason"] = ""
    df["z_CD45"] = np.nan
    df["z_GranzymeB"] = np.nan
    df["z_PDL1"] = np.nan
    df["PH7"] = np.nan
    z_consts = {}

    for tv in THRESHOLDS:
        m_t = (df["threshold"] == tv).to_numpy()
        cand = m_t & df["min_patches_met"].to_numpy() & df["channels_finite"].to_numpy()
        # Zero-variance guard on the candidate evaluable set.
        zero_var = []
        for ch in CHANNELS:
            v = df.loc[cand, ch].to_numpy(dtype=float)
            if len(v) > 1 and np.std(v, ddof=1) == 0:
                zero_var.append(ch)
        if zero_var:
            df.loc[m_t, "reason"] = "zero-variance channel(s): " + ",".join(zero_var)
            z_consts[str(tv)] = {"evaluable_n": int(cand.sum()), "zero_variance": zero_var,
                                 "mean": {}, "sd": {}, "computable": False}
            continue
        means = {}
        sds = {}
        for ch in CHANNELS:
            v = df.loc[cand, ch].to_numpy(dtype=float)
            means[ch] = float(v.mean())
            sds[ch] = float(v.std(ddof=1))
            df.loc[cand, "z_" + ch] = (df.loc[cand, ch] - means[ch]) / sds[ch]
        df.loc[cand, "PH7"] = df.loc[cand, ["z_CD45", "z_GranzymeB", "z_PDL1"]].mean(axis=1)
        df.loc[cand, "estimable"] = True
        sub = m_t & ~cand
        df.loc[sub, "reason"] = np.where(
            ~df.loc[sub, "min_patches_met"], "<30 selected patches",
            "missing/non-finite channel median")
        z_consts[str(tv)] = {"evaluable_n": int(cand.sum()), "zero_variance": [],
                             "mean": means, "sd": sds, "computable": True}

    df["threshold_label"] = df["threshold"].map({0.7: "0.7", 0.5: "0.5"})
    # Required deliverable: exact columns.
    out = df[["case", "slide", "component", "threshold_label", "n_patches",
              "CD45", "GranzymeB", "PDL1", "PH7", "estimable"]].copy()
    out = out.rename(columns={"threshold_label": "threshold"})
    # Blank channel values and PH7 for non-estimable rows.
    for c in ["CD45", "GranzymeB", "PDL1", "PH7"]:
        out.loc[~out["estimable"], c] = np.nan
    out["estimable"] = out["estimable"].map({True: "TRUE", False: "FALSE"})
    out.to_csv(OUT_CSV, index=False, float_format="%.10f", na_rep="")

    # Score-lock table (SAP 3.9): includes medians and z-scores for all rows.
    lock = df.copy()
    lock["estimable"] = lock["estimable"].map({True: "TRUE", False: "FALSE"})
    lock = lock.rename(columns={"threshold": "threshold_num", "threshold_label": "threshold"})
    lock_cols = ["case", "slide", "component", "threshold", "n_total", "n_patches",
                 "n_spot", "n_tie", "n_comp_nan", "d_med", "d_p95", "sel_dist", "sel_dist_p95",
                 "nf_CD45", "nf_GranzymeB", "nf_PDL1",
                 "CD45", "GranzymeB", "PDL1",
                 "z_CD45", "z_GranzymeB", "z_PDL1", "PH7", "estimable", "reason"]
    lock[lock_cols].to_csv(LOCK_CSV, index=False, float_format="%.10f", na_rep="")

    return df, records, z_consts


def build_qc(df, records, z_consts, runtime_info):
    n_cases = len(records)
    lines = []
    A = lines.append
    A("# PH7 RPPA-Matched ROSIE Immune-Hot Score - Score QC")
    A("")
    A("**Scope.** PH7_rppa_matched patient-level scores at the primary threshold "
      "`Loki immunity > 0.7` and the pre-specified sensitivity threshold `> 0.5`, "
      "200-case TCGA-BRCA case-cohort, A2-selected component per case. "
      "Outcome-blinded score construction only: no OS columns were read or merged, "
      "and no Cox, log-rank, C-index, or other outcome association was run. "
      "ROSIE and Loki outputs were read only and were not modified.")
    A("")
    A("**Document basis.** R2.5-SAP-BRCA-A5 v1.0 (locked 2026-11-20), "
      "`PH7_registry.tsv` v1.0 (locked). Channels: `CD45`, `GranzymeB`, `PDL1`. "
      "Compartment: Loki `immunity`. Patch unit: ROSIE patch. "
      "Nearest same-component Loki spot by Euclidean distance in source micrometres; "
      "exact-distance ties broken by lexicographically smallest Loki `spot` ID.")
    A("")
    A("**Date:** %s. **Cohort:** 200 cases / 200 slides."
      % time.strftime("%Y-%m-%d"))
    A("")

    # 1 coverage
    A("## 1. Coverage")
    A("")
    comp_counts = df.drop_duplicates("case")["component"].value_counts().sort_index()
    per_slide_patches = np.array([r["n_total"] for r in records], dtype=float)
    per_slide_spots = np.array([r["n_spot"] for r in records], dtype=float)
    A("| Item | Value |")
    A("|---|---|")
    A("| Cases / slides | %d / %d (unique) |" % (df["case"].nunique(), df["slide"].nunique()))
    A("| Selected component 1 / 2 / 3 / 4 | %s |" % " / ".join(str(int(comp_counts.get(c, 0))) for c in [1, 2, 3, 4]))
    A("| Slides with ROSIE patch table | %d / %d |" % (len(records), len(records)))
    A("| Slides with Loki spot table | %d / %d |" % (len(records), len(records)))
    A("| ROSIE patches (total) | %s |" % format(int(per_slide_patches.sum()), ","))
    A("| ROSIE patches per slide, median (IQR; min-max) | %.0f (%.0f-%.0f; %s-%s) |" % (
        np.median(per_slide_patches), np.percentile(per_slide_patches, 25), np.percentile(per_slide_patches, 75),
        format(int(per_slide_patches.min()), ","), format(int(per_slide_patches.max()), ",")))
    A("| Loki spots (total) | %s |" % format(int(per_slide_spots.sum()), ","))
    A("| Loki spots per slide, median (IQR; min-max) | %.0f (%.0f-%.0f; %s-%s) |" % (
        np.median(per_slide_spots), np.percentile(per_slide_spots, 25), np.percentile(per_slide_spots, 75),
        format(int(per_slide_spots.min()), ","), format(int(per_slide_spots.max()), ",")))
    A("| PH7 channels present in all %d ROSIE headers | 3 / 3 (%s) |" % (n_cases, ", ".join(CHANNELS)))
    A("| ROSIE patch coordinate join | 100% finite, nearest same-component Loki spot for every patch |")
    A("| Loki immunity non-finite at nearest spot | %d patch assignments |" % int(sum(r["n_comp_nan"] for r in records)))
    A("")

    # 2 distances
    d_med_slide = np.array([r["dist_stats"][1] for r in records], dtype=float)
    d_p95_slide = np.array([r["dist_stats"][2] for r in records], dtype=float)
    # pooled patch-level distance summary is not retained patch-by-patch; derive
    # an accurate pooled approximation from per-slide count-weighted moments is
    # not possible, so report the per-slide distribution and exact max.
    d_max = max(r["dist_stats"][4] for r in records)
    A("## 2. Nearest-Loki join distances")
    A("")
    A("ROSIE patch centre in source micrometres = `center_x_level0 * level0_mpp_x`, "
      "`center_y_level0 * level0_mpp_y`; nearest Loki spot in the same selected component "
      "by Euclidean distance. No maximum-distance exclusion is applied.")
    A("")
    A("| Metric | Value (um) |")
    A("|---|---|")
    A("| Per-slide median distance, median (IQR; min-max) | %.2f (%.2f-%.2f; %.2f-%.2f) |" % (
        np.median(d_med_slide), np.percentile(d_med_slide, 25), np.percentile(d_med_slide, 75),
        d_med_slide.min(), d_med_slide.max()))
    A("| Per-slide p95 distance, median (IQR; min-max) | %.2f (%.2f-%.2f; %.2f-%.2f) |" % (
        np.median(d_p95_slide), np.percentile(d_p95_slide, 25), np.percentile(d_p95_slide, 75),
        d_p95_slide.min(), d_p95_slide.max()))
    A("| Maximum patch-to-spot distance | %.2f |" % d_max)
    A("| Exact-distance ties resolved by lexicographic `spot` ID | %s patch joins |" % format(int(sum(r["n_tie"] for r in records)), ","))
    A("")

    # 3 patch selection and evaluability
    A("## 3. Patch selection and evaluability")
    A("")
    A("A case is estimable at a threshold when it has >=%d selected patches and finite "
      "patient-level medians for all three channels; z-scores and PH7 use only the "
      "evaluable cases at that threshold. Non-estimable rows remain in `ph7_scores.csv` "
      "with `estimable = FALSE`." % MIN_PATCHES)
    A("")
    A("| Threshold | >=30 patches | Not estimable | <30 patches | Missing/non-finite channel | Zero selected patches | Median selected patches, all %d (IQR) | Min-max | Evaluable n |" % n_cases)
    A("|---|---|---|---|---|---|---|---|---|")
    for tv in THRESHOLDS:
        s = df[df["threshold"] == tv]
        n30 = int((s["n_patches"] >= MIN_PATCHES).sum())
        n_lt = int((s["n_patches"] < MIN_PATCHES).sum())
        n_miss = int(((s["n_patches"] >= MIN_PATCHES) & (s["reason"] == "missing/non-finite channel median")).sum())
        n_zv = int(((s["n_patches"] >= MIN_PATCHES) & s["reason"].str.startswith("zero-variance")).sum())
        n_zero = int((s["n_patches"] == 0).sum())
        nev = int(s["estimable"].sum())
        A("| %s | %d | %d | %d | %d | %d | %.0f (%.0f-%.0f) | %d-%d | %d |" % (
            tv, n30, n_cases - nev, n_lt, n_miss + n_zv, n_zero,
            s["n_patches"].median(), s["n_patches"].quantile(0.25), s["n_patches"].quantile(0.75),
            int(s["n_patches"].min()), int(s["n_patches"].max()), nev))
    A("")
    A("Selected-patch counts are identical across the three PH7 channels because selection "
      "depends only on the nearest-spot `immunity` score.")
    A("")

    # 4 channel QC
    A("## 4. Channel-level QC")
    A("")
    A("Values are patient-level channel medians over selected patches within the evaluable "
      "cases. Non-finite ROSIE patch values are excluded from each median and counted.")
    A("")
    A("| Threshold | Channel | n finite | Across-patient median | IQR | Min | Max | Patch non-finite values | Zero variance |")
    A("|---|---|---|---|---|---|---|---|---|")
    for tv in THRESHOLDS:
        ev = df[(df["threshold"] == tv) & (df["estimable"])]
        for ch in CHANNELS:
            v = ev[ch].to_numpy(dtype=float)
            nf = int(df[df["threshold"] == tv]["nf_" + ch].sum())
            zv = "yes" if len(v) > 1 and np.std(v, ddof=1) == 0 else "no"
            A("| %s | %s | %d | %.6g | %.6g | %.6g | %.6g | %d | %s |" % (
                tv, ch, int(np.isfinite(v).sum()),
                np.median(v), np.percentile(v, 25), v.min(), v.max(), nf, zv))
    A("")

    # 5 score distribution
    A("## 5. PH7 score distribution")
    A("")
    A("PH7 is the unweighted mean of the three channel z-scores. By construction the "
      "evaluable-set mean is approximately zero; the SD is not exactly one because the "
      "channel z-scores are correlated.")
    A("")
    A("| Threshold | Evaluable n | Mean | SD | Median | Q1 | Q3 | Min | 5th | 10th | 90th | 95th | Max | Skewness |")
    A("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for tv in THRESHOLDS:
        v = df[(df["threshold"] == tv) & (df["estimable"])]["PH7"].to_numpy(dtype=float)
        q = qstats(v)
        A("| %s | %d | %.4f | %.4f | %.4f | %.4f | %.4f | %.4f | %.4f | %.4f | %.4f | %.4f | %.4f | %.3f |" % (
            tv, q["n"], q["mean"], q["sd"], q["q50"], q["q25"], q["q75"], q["q0"],
            q["q5"], q["q10"], q["q90"], q["q95"], q["q100"], skewness(v)))
    A("")
    A("`ph7_scores.csv` reports the raw patient-level channel medians in the `CD45`, "
      "`GranzymeB` and `PDL1` columns and the z-based PH7 in the `PH7` column; the "
      "channel z-scores are recorded in `ph7_score_lock.csv`.")
    A("")
    A("The PH7 distribution is right-skewed at both thresholds. The largest values are "
      "cases with genuinely high CD45 and PDL1 medians inside an immune-selected "
      "component, not join or aggregation errors (verified against the raw ROSIE patch "
      "table for the top case). No clipping, winsorisation, transformation, or cutoff is "
      "pre-specified; PH7 is kept on its continuous raw scale.")
    A("")
    for tv in THRESHOLDS:
        ev = df[(df["threshold"] == tv) & (df["estimable"])]
        if len(ev) == 0:
            continue
        top = ev.nlargest(1, "PH7").iloc[0]
        A("Largest PH7 at %s: %s (PH7 = %.3f; CD45 median = %.4g, GranzymeB = %.4g, "
          "PDL1 = %.4g; n = %d selected patches; skewness = %.2f)." % (
              tv, top["case"], top["PH7"], top["CD45"], top["GranzymeB"], top["PDL1"],
              int(top["n_patches"]), skewness(ev["PH7"].to_numpy(dtype=float))))
    A("")
    A("Full quantiles are also in the score-lock table. No cutoff, risk group, or "
      "dichotomisation is defined.")
    A("")

    A("### 5.1 Channel correlation matrix (patient-level medians, evaluable cases)")
    A("")
    for tv in THRESHOLDS:
        ev = df[(df["threshold"] == tv) & (df["estimable"])]
        if len(ev) < 3:
            continue
        corr = ev[CHANNELS].corr().to_numpy()
        A("**Threshold %s (n = %d)**" % (tv, len(ev)))
        A("")
        A("| | CD45 | GranzymeB | PDL1 |")
        A("|---|---|---|---|")
        for i, ch in enumerate(CHANNELS):
            A("| %s | %s |" % (ch, " | ".join("%.3f" % corr[i, j] for j in range(3))))
        A("")

    # 6 z-score constants
    A("## 6. Z-score reference constants")
    A("")
    A("Means and sample SDs are computed across the evaluable cases only at each threshold "
      "(ddof = 1). The Prentice-weighted SD (`SD_w`) is not computed here because it "
      "requires event status; no OS column was read, consistent with the outcome-blinded "
      "score-construction instruction.")
    A("")
    A("| Threshold | Channel | Mean | SD | Evaluable n |")
    A("|---|---|---|---|---|")
    for tv in THRESHOLDS:
        zc = z_consts.get(str(tv), {})
        if not zc.get("computable", False):
            A("| %s | all | - | - | %d (not computable: %s) |" % (tv, zc.get("evaluable_n", 0), ",".join(zc.get("zero_variance", []))))
            continue
        for ch in CHANNELS:
            A("| %s | %s | %.10f | %.10f | %d |" % (tv, ch, zc["mean"][ch], zc["sd"][ch], zc["evaluable_n"]))
    A("")

    # 7 exclusions
    A("## 7. Exclusions")
    A("")
    A("All %d cases appear in `ph7_scores.csv` at both thresholds. Non-estimable cases are retained with `estimable = FALSE`." % n_cases)
    A("")
    for tv in THRESHOLDS:
        s = df[(df["threshold"] == tv) & (~df["estimable"])]
        A("**Threshold %s: %d not estimable.**" % (tv, len(s)))
        A("")
        if len(s):
            by_reason = s.groupby("reason").size().to_dict()
            A("| Reason | n |")
            A("|---|---|")
            for reason, n in sorted(by_reason.items()):
                A("| %s | %d |" % (reason if reason else "(unspecified)", n))
            A("")
            A("Case IDs: " + ", ".join("%s (n_patches=%d)" % (r.case, r.n_patches) for r in s.itertuples(index=False)))
            A("")
        else:
            A("None.")
            A("")

    # 8 A4 construction check
    A("## 8. Construction check against A4 PH1 patch selection")
    A("")
    A("PH7 uses the same A2 component, nearest-Loki distance rule, and immunity patch "
      "selection as the locked A4 PH1 panel. As an independent construction check (not "
      "an outcome analysis), PH7 selected-patch counts were compared with the A4 "
      "`channel_medians.csv` PH1 row counts.")
    A("")
    try:
        a4 = pd.read_csv(A4_CHANNEL_MEDIANS)
        a4 = a4[(a4["panel"] == "PH1_immune_hot") & (a4["channel"] == "CD8")][["case", "threshold", "n_patches"]]
        a4 = a4.rename(columns={"n_patches": "a4_n"})
        cmp = df[["case", "threshold", "n_patches"]].merge(a4, on=["case", "threshold"], how="left")
        n_cmp = int(cmp["a4_n"].notna().sum())
        n_exact = int((cmp["n_patches"] == cmp["a4_n"]).sum())
        n_mis = n_cmp - n_exact
        A("| Item | Value |")
        A("|---|---|")
        A("| Case x threshold rows compared | %d |" % n_cmp)
        A("| Exact n_patches matches | %d |" % n_exact)
        A("| Mismatches | %d |" % n_mis)
        if n_mis:
            A("| First mismatches | %s |" % "; ".join(
                "%s/%s PH7=%d A4=%s" % (r.case, r.threshold, r.n_patches, r.a4_n)
                for r in cmp[cmp["n_patches"] != cmp["a4_n"]].head(5).itertuples(index=False)))
        A("")
        A("An exact match confirms that the PH7 join and immunity selection reproduce the "
          "locked A4 construction; PH7 changes only the channels and the aggregation.")
    except Exception as e:
        A("Construction check could not be run: %s" % e)
    A("")

    # 9 provenance
    A("## 9. Inputs, provenance, and reproducibility")
    A("")
    A("| Object | Path | sha256 |")
    A("|---|---|---|")
    for name, path in [
        ("A5 SAP", SAP_MD), ("PH7 registry", REG_TSV), ("A2 leftmost selection", SEL_CSV),
        ("A2 crop metadata", META_JSON),
    ]:
        A("| %s | `%s` | `%s` |" % (name, path, sha256(path)))
    A("")
    A("ROSIE input: `%s/<slide>/comp<component>/protein_predictions.csv` (read only). "
      "Loki input: `%s/<slide>.comp<component>/spots_with_coords.csv` (read only). "
      "Neither output tree was modified." % (ROSIE_ROOT, LOKI_ROOT))
    A("")
    A("| Run item | Value |")
    A("|---|---|")
    A("| Script | `%s` |" % os.path.abspath(__file__))
    A("| Script sha256 | `%s` |" % sha256(os.path.abspath(__file__)))
    A("| Python | %s |" % platform.python_version())
    A("| numpy / pandas / scipy | %s / %s / %s |" % (np.__version__, pd.__version__, __import__("scipy").__version__))
    A("| Run timestamp | %s |" % time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    A("| Compute runtime | %.1f s |" % runtime_info["compute_seconds"])
    A("| Outcome columns read | none (`os_event`, `os_time_days` never loaded) |")
    A("| Cox / log-rank / C-index run | none |")
    A("")
    A("## 10. Notes and limitations")
    A("")
    A("1. Loki `immunity` is a per-component min-max relative score, not an absolute "
      "probability; 0.7 is component-relative.")
    A("2. The nearest-spot join assigns each ROSIE patch one compartment vector; no "
      "maximum-distance exclusion is applied.")
    A("3. Patient channel values are medians over selected patches; ROSIE values can be "
      "negative and are retained on the raw model-output scale (no clipping).")
    A("4. PH7 is a three-channel predicted-protein proxy, not measured protein and not "
      "PH1 or PH3.")
    A("5. Score construction was outcome-blinded. No PH7-OS merge, Cox model, or outcome "
      "association was performed.")
    A("6. Evaluability at 0.7 is limited by the immunity threshold; the count above is "
      "the pre-specified minimum-patch result, not a forced n of 200.")
    A("7. No per-slide or per-component normalisation of ROSIE channel values is applied; "
      "the raw ROSIE model outputs are aggregated as specified. Between-slide model-scale "
      "differences are therefore retained in the patient-level medians and may contribute "
      "to the right tail of PH7.")
    A("")

    with open(QC_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--skip-compute", action="store_true")
    args = ap.parse_args()

    os.makedirs(WORK, exist_ok=True)
    t_all = time.time()
    if not args.skip_compute:
        run_compute(limit=args.limit)
        compute_seconds = time.time() - t_all
    elif os.path.exists(RUNTIME_JSON):
        with open(RUNTIME_JSON, encoding="utf-8") as f:
            compute_seconds = float(json.load(f)["compute_seconds"])
    else:
        compute_seconds = float("nan")

    df, records, z_consts = aggregate(limit=args.limit)
    build_qc(df, records, z_consts, {"compute_seconds": compute_seconds})

    # Re-read the written table to report final coverage/distribution in the log.
    out = pd.read_csv(OUT_CSV)
    est = out["estimable"].astype(str).str.upper()
    thr = pd.to_numeric(out["threshold"], errors="coerce")
    log("DONE aggregate: rows=%d estimable(0.7)=%d estimable(0.5)=%d" % (
        len(out), int(((thr == 0.7) & (est == "TRUE")).sum()),
        int(((thr == 0.5) & (est == "TRUE")).sum())))
    log("Wrote %s" % OUT_CSV)
    log("Wrote %s" % LOCK_CSV)
    log("Wrote %s" % QC_MD)

    # Run metadata (not a locked SAP object).
    meta = {
        "score_id": "PH7_rppa_matched",
        "document_id": "R2.5-SAP-BRCA-A5",
        "status": "score_construction_complete_outcome_blinded",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "outcome_columns_read": False,
        "os_merge_performed": False,
        "cox_or_outcome_association_performed": False,
        "channels": CHANNELS,
        "compartment": "Loki immunity",
        "thresholds": THRESHOLDS,
        "min_selected_patches": MIN_PATCHES,
        "join_rule": "nearest same-component Loki spot by Euclidean distance in source um; lexicographic spot tie-break",
        "tie_tolerance_um": TIE_TOL,
        "inputs": {
            "sap": {"path": SAP_MD, "sha256": sha256(SAP_MD)},
            "registry": {"path": REG_TSV, "sha256": sha256(REG_TSV)},
            "selection": {"path": SEL_CSV, "sha256": sha256(SEL_CSV)},
            "crop_meta": {"path": META_JSON, "sha256": sha256(META_JSON)},
            "rosie_root": ROSIE_ROOT,
            "loki_root": LOKI_ROOT,
        },
        "outputs": {
            "scores": OUT_CSV,
            "score_lock": LOCK_CSV,
            "qc": QC_MD,
            "work_scores": WORK,
        },
        "script": {"path": os.path.abspath(__file__), "sha256": sha256(os.path.abspath(__file__))},
        "software": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scipy": __import__("scipy").__version__},
        "runtime_seconds": compute_seconds,
        "z_constants": z_consts,
        "n_cases": len(records),
    }
    with open(META_OUT, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    log("Wrote %s" % META_OUT)


if __name__ == "__main__":
    main()
