#!/usr/bin/env python3
"""A4 PH1-PH6 compartment-specific ROSIE protein panel: per-slide patch/spot join
and patch-level channel medians.

Reads only ROSIE protein_predictions.csv and Loki spots_with_coords.csv for the
A2-selected component of each of the 200 cases. Does not read or write any OS
column and does not modify ROSIE/Loki outputs.

Writes one npz per slide to work_scores/ for later aggregation.
"""
import os
import sys
import csv
import json
import time
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = "/path/to/histoviriomics/analysis/R2.5_validation"
PP = os.path.join(ROOT, "protein_panel")
SEL_CSV = os.path.join(ROOT, "production_200", "leftmost_crops", "leftmost_selection.csv")
META_JSON = os.path.join(ROOT, "production_200", "leftmost_crops", "crop_meta_all.json")
REG_TSV = os.path.join(PP, "protein_panel_registry.tsv")
ROSIE_ROOT = os.path.join(ROOT, "production_200", "rosie", "results")
LOKI_ROOT = os.path.join(ROOT, "production_200", "loki", "per_component")
WORK = os.path.join(PP, "work_scores")
LOG = os.path.join(PP, "scripts", "compute_panel_scores.log")

THRESHOLDS = [(0.7, "0.7"), (0.5, "0.5")]  # primary, sensitivity
K_QUERY = 4
TIE_TOL = 1e-9
DIST_BIN = 0.5
DIST_MAX = 512.0


def log(msg):
    line = "[%s] %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg)
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def load_panels():
    with open(REG_TSV, newline="", encoding="utf-8") as f:
        reg = list(csv.DictReader(f, delimiter="\t"))
    panels = []
    for r in reg:
        comp = r["compartment"].strip()
        if comp.startswith("Loki "):
            comp = comp[len("Loki "):]
        panels.append({
            "panel": r["panel_id"],
            "channels": [c.strip() for c in r["channels"].split(";") if c.strip()],
            "compartment": comp,
            "t_primary": float(r["threshold_primary"]),
            "t_sensitivity": float(r["threshold_sensitivity"]),
        })
    return panels


def load_meta():
    with open(META_JSON, encoding="utf-8") as f:
        meta = json.load(f)
    return {e["slide_submitter_id"]: e for e in meta}


def nearest_join(pts, lok, tree):
    """Nearest same-component Loki spot with deterministic lexicographic tie-break."""
    dist, idx = tree.query(pts, k=K_QUERY)
    d0 = dist[:, 0]
    nn = idx[:, 0].astype(np.int64)
    tie = np.isfinite(dist[:, 1]) & ((dist[:, 1] - d0) <= TIE_TOL)
    n_tie = int(tie.sum())
    if n_tie:
        spot_ids = lok["spot"].to_numpy()
        for i in np.where(tie)[0]:
            cand = tree.query_ball_point(pts[i], r=d0[i] + TIE_TOL)
            if len(cand) > 1:
                cand = sorted(cand, key=lambda j: spot_ids[j])
                nn[i] = cand[0]
    return d0, nn, n_tie


def main():
    os.makedirs(WORK, exist_ok=True)
    panels = load_panels()
    meta = load_meta()
    with open(SEL_CSV, newline="", encoding="utf-8") as f:
        sel_rows = list(csv.DictReader(f))

    channels = []
    for p in panels:
        for c in p["channels"]:
            if c not in channels:
                channels.append(c)
    ch_index = {c: i for i, c in enumerate(channels)}
    n_panels = len(panels)

    with open(os.path.join(WORK, "panel_layout.json"), "w", encoding="utf-8") as f:
        json.dump({"panels": panels,
                   "thresholds": [{"value": v, "label": lab} for v, lab in THRESHOLDS],
                   "channels": channels}, f, indent=1)

    # distance histogram edges (global, fixed)
    n_bins = int(round(DIST_MAX / DIST_BIN))
    edges = np.linspace(0.0, DIST_MAX, n_bins + 1)

    limit = None
    if len(sys.argv) >= 3 and sys.argv[1] == "--limit":
        limit = int(sys.argv[2])

    t_all = time.time()
    for i, r in enumerate(sel_rows):
        if limit is not None and i >= limit:
            break
        slide = r["slide_submitter_id"]
        case = r["case_submitter_id"]
        comp = int(r["selected_component_id"])
        out_npz = os.path.join(WORK, "s%03d.npz" % i)
        if os.path.exists(out_npz):
            continue
        meta_e = meta[slide]
        crops = {int(x["component_id"]): x for x in meta_e["crops"]}
        cr = crops[comp]
        mppx = float(cr["level0_microns_per_pixel"])
        mppy = float(meta_e["level0_microns_per_pixel"][1])

        rp = os.path.join(ROSIE_ROOT, slide, "comp%d" % comp, "protein_predictions.csv")
        lp = os.path.join(LOKI_ROOT, "%s.comp%02d" % (slide, comp), "spots_with_coords.csv")

        t0 = time.time()
        rosie_cols = ["patch_id", "center_x_level0", "center_y_level0"] + channels
        df = pd.read_csv(rp, usecols=rosie_cols)
        lok = pd.read_csv(lp, usecols=["spot", "tumor", "immunity", "mesenchyme", "x_um", "y_um"])
        n_total = len(df)
        n_spot = len(lok)

        missing_ch = [c for c in channels if c not in df.columns]
        if missing_ch:
            log("ERROR %s missing channels %s" % (slide, missing_ch))
            sys.exit(2)

        pts = np.column_stack([
            df["center_x_level0"].to_numpy(dtype=float) * mppx,
            df["center_y_level0"].to_numpy(dtype=float) * mppy,
        ])
        lok_xy = np.column_stack([lok["x_um"].to_numpy(dtype=float),
                                  lok["y_um"].to_numpy(dtype=float)])
        tree = cKDTree(lok_xy)
        d_all, nn, n_tie = nearest_join(pts, lok, tree)

        finite_dist = np.isfinite(d_all)
        dist_stats = np.array([
            n_total,
            np.median(d_all[finite_dist]) if finite_dist.any() else np.nan,
            np.percentile(d_all[finite_dist], 95) if finite_dist.any() else np.nan,
            np.mean(d_all[finite_dist]) if finite_dist.any() else np.nan,
            np.max(d_all[finite_dist]) if finite_dist.any() else np.nan,
        ], dtype=float)
        hist, _ = np.histogram(d_all[finite_dist], bins=edges)
        n_gt = int(np.sum(d_all[finite_dist] > DIST_MAX))

        comp_vals = {}
        n_comp_nan = {}
        for cf in ("tumor", "immunity", "mesenchyme"):
            v = lok[cf].to_numpy(dtype=float)[nn]
            comp_vals[cf] = v
            n_comp_nan[cf] = int(np.sum(~np.isfinite(v)))

        rows = n_panels * len(THRESHOLDS)
        med = np.full((rows, len(channels)), np.nan, dtype=float)
        nsel = np.zeros(rows, dtype=np.int64)
        sel_dist = np.full(rows, np.nan, dtype=float)
        chan_bad = np.zeros((rows, len(channels)), dtype=bool)  # non-finite patch value present
        total_bad = np.zeros(rows, dtype=bool)
        for pi, p in enumerate(panels):
            cv = comp_vals[p["compartment"]]
            for ti, (tv, tlab) in enumerate(THRESHOLDS):
                ri = pi * len(THRESHOLDS) + ti
                m = cv > tv
                n = int(np.sum(m))
                nsel[ri] = n
                if n == 0:
                    continue
                sel_dist[ri] = np.median(d_all[m])
                for ch in p["channels"]:
                    v = df[ch].to_numpy(dtype=float)[m]
                    if np.isfinite(v).all():
                        med[ri, ch_index[ch]] = np.median(v)
                    else:
                        chan_bad[ri, ch_index[ch]] = True
        np.savez(out_npz,
                 slide=np.array(slide), case=np.array(case), comp=np.array([comp]),
                 n_total=np.array([n_total]), n_spot=np.array([n_spot]),
                 n_tie=np.array([n_tie]), n_comp_nan=np.array([n_comp_nan.get(c, 0) for c in ("tumor", "immunity", "mesenchyme")]),
                 dist_stats=dist_stats, dist_hist=hist, n_gt=np.array([n_gt]),
                 med=med, nsel=nsel, sel_dist=sel_dist, chan_bad=chan_bad)
        if i % 10 == 0 or i == len(sel_rows) - 1:
            log("slide %d/%d %s comp%d patches=%d spots=%d d_med=%.2f nsel(0.7 imm/mes/tum)=%d/%d/%d elapsed=%.1fs (slide %.1fs)" % (
                i + 1, len(sel_rows), slide, comp, n_total, n_spot,
                dist_stats[1], nsel[0], nsel[6], nsel[8], time.time() - t_all, time.time() - t0))

    log("DONE all slides in %.1f s" % (time.time() - t_all))


if __name__ == "__main__":
    main()
