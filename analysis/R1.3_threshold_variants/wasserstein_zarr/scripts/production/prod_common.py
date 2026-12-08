#!/usr/bin/env python
"""Shared helpers for the full 1,007-sample EXPLORATORY v2 geneXprotein_wa run.

This is the production adaptation of the 2-sample pilot in
../../ (scripts/build_v2_base.py, scripts/make_threshold_stores.py).  The v2
metric itself is imported verbatim from v2_common / the reference scripts; only
paths and a column-selective gene loader differ.

Outputs (the ONLY write roots used by the production run):
  /path/to/histoviriomics/slices_wa_staging/<sample>/geneXprotein_wa/
      gene_protein_correlations_wa_{0.1,0.3,0.5,0.7}.zarr
      threshold_stats.json
      EXPLORATORY.txt
  /path/to/histoviriomics/analysis/R1.3_threshold_variants/wasserstein_zarr/{work_prod,
      reports/production, logs/production}

/path/to/histoviriomics/slices is READ-ONLY for this run: nothing is renamed, promoted
or otherwise modified there.
"""
import glob
import json
import os
import shutil
import sys
import time

import numpy as np
import pandas as pd
import zarr

_SCRIPTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)
import v2_common as vc  # noqa: E402

WORKSPACE = vc.WORKSPACE
SLICES = vc.SLICES
STAGING = "/path/to/histoviriomics/slices_wa_staging"
WORK = os.path.join(WORKSPACE, "work_prod")
REPORTS = os.path.join(WORKSPACE, "reports", "production")
LOGS = os.path.join(WORKSPACE, "logs", "production")
PER_SAMPLE_REPORTS = os.path.join(REPORTS, "per_sample")
VERIFICATION_DIR = os.path.join(REPORTS, "verification")

THRESHOLDS = tuple(vc.THRESHOLDS)
STORE_TMPL = "gene_protein_correlations_wa_%s.zarr"
OUT_SUBDIR = "geneXprotein_wa"


# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
def out_dir(sample):
    return os.path.join(STAGING, sample, OUT_SUBDIR)


def store_path(sample, t):
    return os.path.join(out_dir(sample), STORE_TMPL % ("%g" % t))


def work_dir(sample):
    return os.path.join(WORK, sample)


def base_dir(sample):
    return os.path.join(work_dir(sample), "base")


def base_store(sample):
    return os.path.join(base_dir(sample), "gene_protein_correlations.zarr")


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------
def load_sample_prod(sample, scaler_mode="robust"):
    """Load morphometry + spot grid without materialising the 15,414-gene matrix.

    Equivalent to morph_v2_common.load_sample for every array used by the v2
    pipeline (names, coords, assigned cells, standardised cells, counts); the
    gene expression is read separately, only for the 53 mapped genes
    (prepare_pair_matrices_prod).
    """
    p = os.path.join(SLICES, sample)
    root = zarr.open_group(
        os.path.join(p, "gene_daixiepathway", "output_adata.zarr"), mode="r")
    names = [str(x) for x in root["obs/_index"][:]]
    coords = np.asarray(root["obsm/spatial"][:], dtype=np.float64)
    var_names = [str(x) for x in root["var/_index"][:]]

    cell_measure = glob.glob(os.path.join(p, "cell", "*_measurements.txt"))[0]
    df_cell = vc.wc.read_cell_measures(cell_measure)
    df_cell = vc.wc.assign_cells_to_spots(df_cell, coords, names)
    df_cell = df_cell.reset_index(drop=True)

    raw = df_cell[["cell_area", "cell_perim", "cell_ecc"]].to_numpy(dtype=np.float64)
    cells_std, center, scale = vc.mc.standardize_cells(raw, mode=scaler_mode)

    spot_pos = {n: i for i, n in enumerate(names)}
    spot_cells = [[] for _ in range(len(names))]
    spot_cells_std = [[] for _ in range(len(names))]
    for spot, sub in df_cell.groupby("spot", sort=False):
        i = spot_pos[str(spot)]
        rows = sub.index.to_numpy(dtype=np.int64)
        spot_cells[i] = raw[rows]
        spot_cells_std[i] = cells_std[rows]

    def as_arrays(lst):
        return [np.asarray(a, dtype=np.float64).reshape(-1, 3) if len(a) == 0 else a
                for a in lst]

    spot_cells = as_arrays(spot_cells)
    spot_cells_std = as_arrays(spot_cells_std)
    counts = np.array([len(a) for a in spot_cells], dtype=np.int64)
    return {
        "sample": sample,
        "gene_root": root,
        "var_names": var_names,
        "names": names,
        "coords": coords,
        "df_cell": df_cell,
        "cells_std": cells_std,
        "spot_cells": spot_cells,
        "spot_cells_std": spot_cells_std,
        "scaler_mode": scaler_mode,
        "center": center,
        "scale": scale,
        "counts": counts,
    }


def prepare_pair_matrices_prod(data, protein_csv, pairs):
    """Protein/gene matrices on the common spot set (production logic).

    Identical arithmetic to v2_common.prepare_pair_matrices; the gene matrix is
    read column-selectively from the zarr X array for the mapped genes only.
    """
    root = data["gene_root"]
    var_names = data["var_names"]
    df_protein_raw = pd.read_csv(protein_csv, index_col=0).T
    df_protein_raw.columns = [vc.rg.clean_protein(c) for c in df_protein_raw.columns]

    genes = [g for _, g in pairs]
    vpos = {v: i for i, v in enumerate(var_names)}
    needed = sorted(set(g for g in genes if g in vpos), key=lambda g: vpos[g])
    cols_idx = [vpos[g] for g in needed]
    t0 = time.perf_counter()
    if cols_idx:
        Xsel = np.asarray(root["X"][:, cols_idx], dtype=np.float64)
    else:
        Xsel = np.empty((len(data["names"]), 0), dtype=np.float64)
    gene_read_s = time.perf_counter() - t0
    df_gene = pd.DataFrame(Xsel, index=data["names"], columns=needed)

    common = df_protein_raw.index.intersection(df_gene.index)
    df_protein = df_protein_raw.loc[common]
    df_gene = df_gene.loc[common]

    protein_cols = [p for p, _ in pairs]
    gene_cols = [g for _, g in pairs]
    prot_ok = np.array([p in df_protein.columns for p in protein_cols], dtype=bool)
    gene_ok = np.array([g in df_gene.columns for g in gene_cols], dtype=bool)
    both = prot_ok & gene_ok

    n, p = len(common), len(pairs)
    P = np.full((n, p), np.nan, dtype=np.float64)
    G = np.full((n, p), np.nan, dtype=np.float64)
    P[:, prot_ok] = df_protein[list(np.array(protein_cols)[prot_ok])].to_numpy(dtype=np.float64)
    G[:, gene_ok] = df_gene[list(np.array(gene_cols)[gene_ok])].to_numpy(dtype=np.float64)
    return common, P, G, both, prot_ok, gene_ok, gene_read_s


# --------------------------------------------------------------------------
# Cohort helpers
# --------------------------------------------------------------------------
def all_samples(slices=None):
    slices = slices or SLICES
    return sorted(d for d in os.listdir(slices)
                  if os.path.isdir(os.path.join(slices, d)))


def old_store(sample):
    return os.path.join(SLICES, sample, "geneXprotein",
                        "gene_protein_correlations.zarr")


def old_n_spots(sample):
    with open(os.path.join(old_store(sample), "X", ".zarray")) as f:
        return int(json.load(f)["shape"][0])


def store_x_shape(path):
    try:
        with open(os.path.join(path, "X", ".zarray")) as f:
            return [int(x) for x in json.load(f)["shape"]]
    except Exception:
        return None


def store_bytes(path):
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            p = os.path.join(root, f)
            if os.path.isfile(p):
                total += os.path.getsize(p)
    return int(total)


def four_store_bytes(sample):
    return sum(store_bytes(store_path(sample, t)) for t in THRESHOLDS)


def is_complete(sample, check_stats=True):
    """True when all four threshold stores are present and consistent."""
    d = out_dir(sample)
    if not os.path.isdir(d):
        return False, "output dir missing"
    n_old = None
    try:
        n_old = old_n_spots(sample)
    except Exception:
        n_old = None
    for t in THRESHOLDS:
        p = store_path(sample, t)
        if not os.path.isdir(p):
            return False, "missing %s" % os.path.basename(p)
        shp = store_x_shape(p)
        if shp is None or len(shp) != 2:
            return False, "bad X metadata in %s" % os.path.basename(p)
        if n_old is not None and shp[0] != n_old:
            return False, "X rows %d != old %d in %s" % (shp[0], n_old, os.path.basename(p))
    if not os.path.exists(os.path.join(d, "EXPLORATORY.txt")):
        return False, "missing EXPLORATORY.txt"
    if check_stats:
        try:
            with open(os.path.join(d, "threshold_stats.json")) as f:
                st = json.load(f)
            if not all("%g" % t in st.get("thresholds", {}) for t in THRESHOLDS):
                return False, "threshold_stats.json incomplete"
        except Exception:
            return False, "threshold_stats.json unreadable"
    return True, "complete"


def base_is_valid(sample):
    b = base_store(sample)
    if not os.path.isdir(b):
        return False, "base store missing"
    shp = store_x_shape(b)
    if shp is None or len(shp) != 2:
        return False, "base X metadata bad"
    try:
        n_old = old_n_spots(sample)
    except Exception:
        n_old = None
    if n_old is not None and shp[0] != n_old:
        return False, "base X rows %d != old %d" % (shp[0], n_old)
    rs = os.path.join(base_dir(sample), "run_stats.json")
    if not os.path.exists(rs):
        return False, "run_stats.json missing"
    try:
        with open(rs) as f:
            d = json.load(f)
        if d.get("sample") not in (None, sample):
            return False, "run_stats sample mismatch"
    except Exception:
        return False, "run_stats unreadable"
    return True, "ok"


def atomic_write_json(path, payload):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp.%d" % os.getpid()
    with open(tmp, "w") as f:
        json.dump(vc.to_py(payload), f, indent=1)
    os.replace(tmp, path)


def remove_tree(path):
    if os.path.isdir(path):
        shutil.rmtree(path)


def ensure_dirs():
    for d in (STAGING, WORK, REPORTS, LOGS, PER_SAMPLE_REPORTS, VERIFICATION_DIR,
              os.path.join(WORKSPACE, "reports")):
        os.makedirs(d, exist_ok=True)
