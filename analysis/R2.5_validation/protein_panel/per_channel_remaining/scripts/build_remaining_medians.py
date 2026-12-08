#!/usr/bin/env python3
"""A7 remaining 28 ROSIE channels: patient-level medians at compartment > 0.7.

Outcome-blinded input build (SAP A7 step 2). Replicates the locked A4/A6/PH7
nearest same-component Loki patch join exactly:

  - ROSIE patch centre in level0 pixel coords -> microns using the crop/slide
    level0 microns-per-pixel values used by A4;
  - nearest Loki spot in the same component by Euclidean distance in microns;
  - deterministic tie-break: lexicographically smallest Loki spot ID;
  - no maximum-distance exclusion;
  - a patch is selected when the nearest spot's category compartment score is
    strictly > 0.7 (immunity for A/B/C, mesenchyme for D, tumor for E/DAPI);
  - patient channel value = median ROSIE value over selected patches, computed
    only when all selected patch values for that channel are finite;
  - n_patches >= 30 required for estimability.

Reads only ROSIE protein_predictions.csv and Loki spots_with_coords.csv for the
A2-selected component. Writes one checkpoint npz per slide to work/ (for resume
and assembly). Does not read OS columns and does not modify ROSIE/Loki outputs.

Usage: build_remaining_medians.py [--start N] [--stop M]
"""
import os
import sys
import csv
import json
import time
import argparse
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = "/path/to/histoviriomics/analysis/R2.5_validation"
PP = os.path.join(ROOT, "protein_panel")
PER = os.path.join(PP, "per_channel_remaining")
REG_TSV = os.path.join(PER, "remaining_registry.tsv")
SEL_CSV = os.path.join(ROOT, "production_200", "leftmost_crops", "leftmost_selection.csv")
META_JSON = os.path.join(ROOT, "production_200", "leftmost_crops", "crop_meta_all.json")
LAYOUT_JSON = os.path.join(PP, "work_scores", "panel_layout.json")
ROSIE_ROOT = os.path.join(ROOT, "production_200", "rosie", "results")
LOKI_ROOT = os.path.join(ROOT, "production_200", "loki", "per_component")
WORK = os.path.join(PER, "work")
LOG = os.path.join(PER, "scripts", "build_remaining_medians.log")

THRESHOLD = 0.7
K_QUERY = 4
TIE_TOL = 1e-9
MIN_PATCHES = 30
COMPARTMENTS = ["immunity", "mesenchyme", "tumor"]


def log(msg):
    line = "[%s] %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg)
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def load_registry():
    with open(REG_TSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    return rows


def load_a6_channels():
    with open(LAYOUT_JSON, encoding="utf-8") as f:
        layout = json.load(f)
    a6 = []
    for p in layout["panels"]:
        for c in p["channels"]:
            if c not in a6:
                a6.append(c)
    return a6


def load_meta():
    with open(META_JSON, encoding="utf-8") as f:
        meta = json.load(f)
    return {e["slide_submitter_id"]: e for e in meta}


def nearest_join(pts, spot_ids, tree):
    """Nearest same-component Loki spot with deterministic lexicographic tie-break."""
    dist, idx = tree.query(pts, k=K_QUERY)
    d0 = dist[:, 0]
    nn = idx[:, 0].astype(np.int64)
    tie = np.isfinite(dist[:, 1]) & ((dist[:, 1] - d0) <= TIE_TOL)
    n_tie = int(tie.sum())
    if n_tie:
        for i in np.where(tie)[0]:
            cand = tree.query_ball_point(pts[i], r=d0[i] + TIE_TOL)
            if len(cand) > 1:
                cand = sorted(cand, key=lambda j: spot_ids[j])
                nn[i] = cand[0]
    return d0, nn, n_tie


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, default=None)
    args = ap.parse_args()

    os.makedirs(WORK, exist_ok=True)
    registry = load_registry()
    a7_channels = [r["channel"] for r in registry]
    a6_channels = load_a6_channels()
    overlap = set(a7_channels) & set(a6_channels)
    if overlap:
        raise SystemExit("ERROR registry/A6 channel overlap: %s" % sorted(overlap))
    all_channels = a6_channels + [c for c in a7_channels if c not in a6_channels]
    all_index = {c: i for i, c in enumerate(all_channels)}
    meta = load_meta()

    with open(SEL_CSV, newline="", encoding="utf-8") as f:
        sel_rows = list(csv.DictReader(f))

    stop = len(sel_rows) if args.stop is None else min(args.stop, len(sel_rows))
    t_all = time.time()
    for i in range(args.start, stop):
        r = sel_rows[i]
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
        rosie_cols = ["patch_id", "center_x_level0", "center_y_level0"] + all_channels
        df = pd.read_csv(rp, usecols=rosie_cols)
        lok = pd.read_csv(lp, usecols=["spot", "tumor", "immunity", "mesenchyme", "x_um", "y_um"])
        n_total = len(df)
        n_spot = len(lok)

        missing = [c for c in all_channels if c not in df.columns]
        if missing:
            raise SystemExit("ERROR %s missing channels %s" % (slide, missing))

        pts = np.column_stack([
            df["center_x_level0"].to_numpy(dtype=float) * mppx,
            df["center_y_level0"].to_numpy(dtype=float) * mppy,
        ])
        lok_xy = np.column_stack([lok["x_um"].to_numpy(dtype=float),
                                  lok["y_um"].to_numpy(dtype=float)])
        spot_ids = lok["spot"].to_numpy()
        tree = cKDTree(lok_xy)
        d_all, nn, n_tie = nearest_join(pts, spot_ids, tree)

        finite_dist = np.isfinite(d_all)
        if finite_dist.any():
            dist_stats = np.array([
                np.median(d_all[finite_dist]),
                np.percentile(d_all[finite_dist], 95),
                np.mean(d_all[finite_dist]),
                np.max(d_all[finite_dist]),
            ], dtype=float)
        else:
            dist_stats = np.full(4, np.nan, dtype=float)

        X = df[all_channels].to_numpy(dtype=float)
        comp_vals = {cf: lok[cf].to_numpy(dtype=float)[nn] for cf in COMPARTMENTS}

        nsel = np.zeros(len(COMPARTMENTS), dtype=np.int64)
        sel_dist = np.full(len(COMPARTMENTS), np.nan, dtype=float)
        med_all = np.full((len(COMPARTMENTS), len(all_channels)), np.nan, dtype=float)
        bad_all = np.zeros((len(COMPARTMENTS), len(all_channels)), dtype=bool)

        for ci, cf in enumerate(COMPARTMENTS):
            cv = comp_vals[cf]
            m = cv > THRESHOLD
            n = int(np.sum(m))
            nsel[ci] = n
            if n == 0:
                continue
            sel_dist[ci] = np.median(d_all[m])
            sub = X[m]
            for j in range(len(all_channels)):
                v = sub[:, j]
                if np.isfinite(v).all():
                    med_all[ci, j] = np.median(v)
                else:
                    bad_all[ci, j] = True

        np.savez(
            out_npz,
            slide=np.array(slide), case=np.array(case), comp=np.array([comp]),
            n_total=np.array([n_total]), n_spot=np.array([n_spot]),
            n_tie=np.array([n_tie]), dist_stats=dist_stats,
            nsel=nsel, sel_dist=sel_dist, med_all=med_all, bad_all=bad_all,
        )
        if i % 10 == 0 or i == stop - 1:
            log("slide %d/%d %s comp%d patches=%d spots=%d d_med=%.2f nsel(imm/mes/tum)=%d/%d/%d (%.1fs; %.1fs total)" % (
                i + 1, len(sel_rows), slide, comp, n_total, n_spot,
                dist_stats[0] if np.isfinite(dist_stats[0]) else -1,
                nsel[0], nsel[1], nsel[2], time.time() - t0, time.time() - t_all))

    log("CHUNK DONE rows [%d,%d) in %.1f s" % (args.start, stop, time.time() - t_all))


if __name__ == "__main__":
    main()
