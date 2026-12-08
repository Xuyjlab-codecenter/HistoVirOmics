#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""R2.5 patient-level scoring from STPath / Loki / ROSIE outputs.

Implements the locked scores in
``sap/SAP_200_casecohort_amendment.md`` (R2.5-SAP-BRCA-A1) and
``sap/signature_registry.tsv``:

  S0 = median over tumour STPath spots of AUCell(Hallmark ``G2-M Checkpoint``)
  S1 = median over tumour STPath spots of the per-spot mean of
       AUCell(KEGG ``Steroid biosynthesis``) and
       AUCell(KEGG ``Nitrogen metabolism``)
  S2 = median over tumour ROSIE patches of the raw ROSIE ``Ki67`` channel

Tumour spot: nearest Loki spot has ``tumor > 0.5``.
Tumour patch: ROSIE patch centre lies inside the union of Loki patches with
``tumor > 0.5`` (the locked SAP rule, in source micrometres).  The alternative
"nearest Loki spot" rule is also computed and reported for transparency.

All cross-model joins are done in source micrometre coordinates
(x_um, y_um), as required by SAP section 2.5.  Gene sets are restricted to
genes present in the STPath predicted panel, with a minimum of 5 panel genes
per set (SAP section 4.1).  Scores with <30 tumour spots/patches are reported
as not estimable (SAP sections 4.2-4.4).

``--spot-set all`` is a whole-tissue sensitivity mode: it scores every
retained STPath spot and every ROSIE patch of the selected component with no
Loki tumour filter (S0/S1 medians over all spots, S2 over all patches).  The
default ``--spot-set tumor`` reproduces the locked tumour-only scores.

This script NEVER reads clinical outcome (OS) data and never runs survival
models.  It only consumes model outputs listed in --help.

Outputs (per slide, under <outdir>/<slide>/):
  patient_scores.json   S0/S1/S2, components, availability, input paths
  per_spot_scores.csv   per-STPath-spot AUCell scores, Loki labels, QC values
  qc.json               distributions, mapping/clipping/gene-set QC, markers

Exit status is 0 when the run completes (even if some modalities or scores are
unavailable; the JSON ``status`` field says ok/partial/failed).  A fatal error
(no usable input, unwritable output) exits 1.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import resource
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

SCRIPT_VERSION = "1.1.0"
DEFAULT_HALLMARK = "/path/to/resources/genesets/MSigDB_Hallmark_2020.gmt"
DEFAULT_KEGG = "/path/to/resources/genesets/KEGG_2021_Human.gmt"
DEFAULT_OUTDIR = (
    "/path/to/histoviriomics/analysis/R2.5_validation/production_200/scores"
)

# Locked exact GMT names (case-sensitive; no fuzzy matching, SAP 4.2-4.5).
GENE_SET_SPECS = {
    "G2M": {
        "gmt": "hallmark",
        "exact_name": "G2-M Checkpoint",
        "score": "S0",
        "expected_sha256": "4275592957a1587652092bb398cf77216fde5b8daa2aedaa0e016f7d10bbdb81",
    },
    "SteroidBiosynthesis": {
        "gmt": "kegg",
        "exact_name": "Steroid biosynthesis",
        "score": "S1",
        "expected_sha256": "566763b3402ee1f06612cc48b57e2a0f3f92a9a9e7d1871cc2da9f940e2d609a",
    },
    "NitrogenMetabolism": {
        "gmt": "kegg",
        "exact_name": "Nitrogen metabolism",
        "score": "S1",
        "expected_sha256": "566763b3402ee1f06612cc48b57e2a0f3f92a9a9e7d1871cc2da9f940e2d609a",
    },
}

# Marker panels used only for direction-of-effect QC, not for scoring.
MARKER_SETS = {
    "proliferation": ["MKI67", "TOP2A", "CDK1", "CCNB1", "CCNB2", "AURKA", "AURKB"],
    "epithelial": ["EPCAM", "KRT8", "KRT18", "GATA3", "ESR1", "ERBB2"],
    "steroid": ["CYP51A1", "DHCR7", "SQLE", "MSMO1", "LSS", "FDFT1", "EBP", "NSDHL"],
    "nitrogen": ["CA9", "CA12", "CA2", "CA3", "GLUL", "CPS1"],
}

TUMOR_THRESHOLD = 0.5
MIN_TUMOR_DEFAULT = 30
MIN_GENE_OVERLAP_DEFAULT = 5


# ---------------------------------------------------------------------------
# generic helpers
# ---------------------------------------------------------------------------
def now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def eprint(*args, **kwargs):
    print(*args, file=sys.stderr, flush=True, **kwargs)


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def write_json_atomic(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(_py(obj), fh, indent=2, ensure_ascii=False, allow_nan=False)
        fh.write("\n")
    os.replace(tmp, path)


def write_csv_atomic(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def _py(x):
    """Recursively convert numpy/pandas scalars and non-finite floats."""
    if isinstance(x, dict):
        return {(_py(k) if not isinstance(k, str) else k): _py(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_py(v) for v in x]
    if isinstance(x, np.ndarray):
        return [_py(v) for v in x.tolist()]
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return v if math.isfinite(v) else None
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (pd.Timestamp, datetime)):
        return x.isoformat()
    return x


def jf(x):
    """JSON-safe float or None."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def dist_stats(values) -> dict:
    arr = np.asarray(values, dtype=float).ravel()
    n = int(arr.size)
    finite = np.isfinite(arr)
    v = arr[finite]
    out = {"n": n, "n_finite": int(finite.sum())}
    if v.size == 0:
        out.update(
            {
                "min": None,
                "p01": None,
                "p05": None,
                "p25": None,
                "median": None,
                "mean": None,
                "p75": None,
                "p95": None,
                "p99": None,
                "max": None,
                "std": None,
                "fraction_zero": None,
                "fraction_negative": None,
            }
        )
        return out
    q = np.percentile(v, [1, 5, 25, 50, 75, 95, 99])
    out.update(
        {
            "min": jf(v.min()),
            "p01": jf(q[0]),
            "p05": jf(q[1]),
            "p25": jf(q[2]),
            "median": jf(q[3]),
            "mean": jf(v.mean()),
            "p75": jf(q[4]),
            "p95": jf(q[5]),
            "p99": jf(q[6]),
            "max": jf(v.max()),
            "std": jf(v.std(ddof=1)) if v.size > 1 else 0.0,
            "fraction_zero": jf(float((v == 0).mean())),
            "fraction_negative": jf(float((v < 0).mean())),
        }
    )
    return out


def nanmedian_or_none(values, mask):
    arr = np.asarray(values, dtype=float)
    if mask is None:
        sel = arr[np.isfinite(arr)]
    else:
        sel = arr[np.asarray(mask, dtype=bool) & np.isfinite(arr)]
    if sel.size == 0:
        return None, 0
    return float(np.median(sel)), int(sel.size)


def mean_expression(X, genes, gene_index, symbols):
    present = [g for g in symbols if g in gene_index]
    if not present:
        return None, []
    cols = [gene_index[g] for g in present]
    return X[:, cols].mean(axis=1, dtype=np.float64), present


def spearman_check(name, x, y, expected="+", note="", mask=None):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        x = x[mask]
        y = y[mask]
    ok = np.isfinite(x) & np.isfinite(y)
    x = x[ok]
    y = y[ok]
    n = int(x.size)
    rec = {
        "check": name,
        "n": n,
        "rho": None,
        "p": None,
        "expected_direction": expected,
        "direction_ok": None,
        "significant_p05": None,
        "note": note,
    }
    if n < 3 or np.std(x) == 0 or np.std(y) == 0:
        rec["note"] = (note + "; " if note else "") + "insufficient variation or n"
        return rec
    rho, p = spearmanr(x, y)
    rec["rho"] = jf(rho)
    rec["p"] = jf(p)
    rec["direction_ok"] = bool((rho > 0) if expected == "+" else (rho < 0))
    rec["significant_p05"] = bool(np.isfinite(p) and p < 0.05)
    return rec


def geometry_summary(metrics: dict, summary: dict = None) -> dict:
    """Extract crop (w,h) and level-0 offset in a uniform way."""
    summary = summary or {}
    size = metrics.get("crop_size")
    if isinstance(size, (list, tuple)) and len(size) >= 2 and all(
            v is not None for v in size[:2]):
        w, h = float(size[0]), float(size[1])
    elif summary.get("crop_saved_width") is not None:
        w = float(summary["crop_saved_width"])
        h = float(summary["crop_saved_height"])
    elif isinstance(size, (list, tuple)) and len(size) >= 2 and size[0] is not None:
        w, h = float(size[0]), float(size[1])
    else:
        w = h = None
    off = metrics.get("crop_level0_x0y0") or summary.get("wsi_crop_offset_l0_px")
    if isinstance(off, (list, tuple)) and len(off) >= 2:
        x0, y0 = float(off[0]), float(off[1])
    else:
        x0 = y0 = None
    return {"width": w, "height": h, "x0": x0, "y0": y0}


def mpp_xy(metrics: dict):
    """Return level-0 mpp (x,y) and crop mpp (x,y) from a metrics dict."""
    def pair(value):
        if isinstance(value, (list, tuple)):
            return float(value[0]), float(value[1])
        if value is None:
            return None, None
        return float(value), float(value)

    lx, ly = pair(metrics.get("level0_mpp"))
    cx, cy = pair(metrics.get("crop_mpp"))
    return (lx, ly), (cx, cy)


def geometry_score(a: dict, b: dict) -> float:
    """Cheap geometry distance; +inf when fields are missing."""
    if any(a.get(k) is None for k in ("width", "height", "x0", "y0")):
        return math.inf
    if any(b.get(k) is None for k in ("width", "height", "x0", "y0")):
        return math.inf
    return (
        abs(a["width"] - b["width"])
        + abs(a["height"] - b["height"])
        + abs(a["x0"] - b["x0"])
        + abs(a["y0"] - b["y0"])
    )


# ---------------------------------------------------------------------------
# gene sets
# ---------------------------------------------------------------------------
def read_gmt(path) -> dict:
    """Read a GMT file.  Preserves order, drops duplicate genes per set."""
    sets = {}
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.rstrip("\r\n")
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                raise ValueError(f"{path}:{line_no}: expected >=3 GMT columns, got {len(parts)}")
            name = parts[0].strip()
            genes = [g.strip() for g in parts[2:] if g.strip()]
            seen = set()
            uniq = []
            for g in genes:
                if g not in seen:
                    seen.add(g)
                    uniq.append(g)
            if name in sets:
                raise ValueError(f"{path}:{line_no}: duplicate gene-set name {name!r}")
            sets[name] = uniq
    if not sets:
        raise ValueError(f"{path}: no gene sets")
    return sets


def select_exact_set(sets: dict, exact_name: str, gmt_path) -> list:
    """SAP requires exact, case-sensitive GMT row names; no aliases."""
    if exact_name not in sets:
        close = [k for k in sets if same_name_hint(k, exact_name)][:10]
        raise KeyError(
            f"Gene set {exact_name!r} not found in {gmt_path}; "
            f"exact matching is required (similar names: {close})"
        )
    return sets[exact_name]


def same_name_hint(a: str, b: str) -> bool:
    na = "".join(ch.lower() for ch in a if ch.isalnum())
    nb = "".join(ch.lower() for ch in b if ch.isalnum())
    return na in nb or nb in na


# ---------------------------------------------------------------------------
# input path resolution
# ---------------------------------------------------------------------------
def _glob_dirs(root: Path, pattern: str, required: str) -> list:
    out = []
    if not root or not root.is_dir():
        return out
    for d in sorted(root.glob(pattern)):
        if d.is_dir() and (d / required).is_file():
            out.append(d)
    return out


def _component_id_from_dir(d: Path):
    """Parse compNN (or compN) -> int, else None."""
    name = d.name
    if name.startswith("comp") and name[4:].isdigit():
        return int(name[4:])
    return None


def _stpath_entries_in_dir(d: Path):
    """All STPath component outputs directly under one slide directory."""
    out = []
    if not d.is_dir():
        return out
    for sub in sorted(d.glob("comp*")):
        p = sub / "pred_gene_expression.h5ad"
        if sub.is_dir() and p.is_file():
            out.append({"component_id": _component_id_from_dir(sub),
                        "name": sub.name, "path": p})
    if not out:
        p = d / "pred_gene_expression.h5ad"
        if p.is_file():
            out.append({"component_id": None, "name": d.name, "path": p})
    return out


def _filter_component(entries, component_id, label, warnings, errors):
    """Keep only entries with the requested component id.

    Explicit legacy entries with component_id=None are kept only when no
    component filter was requested; otherwise this is a hard error because
    the wrong crop could silently be scored.
    """
    if component_id is None:
        return entries
    kept = [e for e in entries if e.get("component_id") == component_id]
    if entries and not kept:
        msg = (f"{label}: no output for requested component_id={component_id}; "
               f"available={[e.get('component_id') for e in entries]}")
        errors.append({"stage": label.lower(), "error": msg})
        warnings.append(msg)
    return kept


def resolve_stpath(root, slide):
    """Locate all pred_gene_expression.h5ad outputs for a slide.

    New per-component layout (preferred):
      <root>/results/<slide>/comp<component_id>/pred_gene_expression.h5ad
      <root>/<slide>/comp<component_id>/pred_gene_expression.h5ad
    Legacy single-component layout (still accepted when no comp* exists):
      <root>/results/<slide>/pred_gene_expression.h5ad
      <root>/<slide>/pred_gene_expression.h5ad
    Returns (entries, note); each entry has component_id/name/path.
    """
    if not root:
        return [], "no --stpath-root/--stpath given"
    root = Path(root)
    entries, seen = [], set()

    def add(items):
        for e in items:
            key = str(e["path"].resolve())
            if key not in seen:
                seen.add(key)
                entries.append(e)

    for base in (root / "results", root):
        add(_stpath_entries_in_dir(base / slide))
    if not entries:
        # unambiguous substring match (e.g. slide id with/without a suffix)
        for base in (root / "results", root):
            if not base.is_dir():
                continue
            for d in sorted(base.glob(f"*{slide}*")):
                if d.is_dir():
                    add(_stpath_entries_in_dir(d))
    if not entries:
        return [], "pred_gene_expression.h5ad not found"
    names = [e["name"] for e in entries]
    note = None
    if len(set(names)) != len(names):
        note = "ambiguous STPath matches: " + ", ".join(names)
    return entries, note


def resolve_rosie(root, slide):
    """Locate all ROSIE protein_predictions.csv/.npz outputs for a slide.

    New per-component layout (preferred):
      <root>/results/<slide>/comp<component_id>/protein_predictions.{csv,npz}
    Legacy single-component layout (accepted when no comp* exists):
      <root>/results/<slide>/protein_predictions.{csv,npz}
    Returns (entries, note); each entry has component_id/name/csv/npz.
    """
    if not root:
        return [], "no --rosie-root/--rosie given"
    root = Path(root)
    entries, seen = [], set()

    def entry_for(d: Path):
        csv = d / "protein_predictions.csv"
        npz = d / "protein_predictions.npz"
        if not (csv.is_file() or npz.is_file()):
            return None
        return {"component_id": _component_id_from_dir(d),
                "name": d.name,
                "csv": csv if csv.is_file() else None,
                "npz": npz if npz.is_file() else None}

    def add_dir(d: Path):
        out = []
        if not d.is_dir():
            return out
        for sub in sorted(d.glob("comp*")):
            if sub.is_dir():
                e = entry_for(sub)
                if e is not None:
                    out.append(e)
        if not out:
            e = entry_for(d)
            if e is not None:
                out.append(e)
        return out

    def add(items):
        for e in items:
            key = str((e["csv"] or e["npz"]).resolve())
            if key not in seen:
                seen.add(key)
                entries.append(e)

    for base in (root / "results", root):
        add(add_dir(base / slide))
    if not entries:
        for base in (root / "results", root):
            if not base.is_dir():
                continue
            for d in sorted(base.glob(f"*{slide}*")):
                if d.is_dir():
                    add(add_dir(d))
    if not entries:
        return [], "protein_predictions.csv/.npz not found"
    names = [e["name"] for e in entries]
    note = None
    if len(set(names)) != len(names):
        note = f"ambiguous ROSIE matches: {len(entries)}"
    return entries, note


def resolve_loki_components(root, slide, explicit=None):
    """Locate all Loki component outputs for a slide.

    Supports:
      <root>/<slide>.compNN/spots_with_coords.csv              (pilot root)
      <root>/per_component/<slide>.compNN/spots_with_coords.csv (production root)
    An explicit --loki may point to a single CSV or a component directory.
    """
    if explicit:
        p = Path(explicit)
        if p.is_dir():
            p = p / "spots_with_coords.csv"
        if not p.is_file():
            return [], f"explicit Loki file not found: {p}"
        return [{"component_id": None, "name": p.parent.name, "csv": p,
                 "summary": p.parent / "summary.json"}], None

    if not root:
        return [], "no --loki-root/--loki given"
    root = Path(root)
    dirs = []
    for base in (root / "per_component", root):
        if base.is_dir():
            dirs.extend(_glob_dirs(base, f"*{slide}*.comp*", "spots_with_coords.csv"))
    # keep only direct component dirs, deduplicate
    uniq = {}
    for d in dirs:
        uniq[str(d.resolve())] = d
    dirs = [uniq[k] for k in sorted(uniq)]
    if not dirs:
        return [], "no Loki component with spots_with_coords.csv"
    comps = []
    for d in dirs:
        name = d.name
        cid = None
        if ".comp" in name:
            try:
                cid = int(name.rsplit(".comp", 1)[1])
            except ValueError:
                cid = None
        comps.append(
            {
                "component_id": cid,
                "name": name,
                "csv": d / "spots_with_coords.csv",
                "summary": d / "summary.json",
            }
        )
    return comps, None


# ---------------------------------------------------------------------------
# loaders
# ---------------------------------------------------------------------------
def load_stpath(path: Path, clip_negative: bool = True, log=eprint) -> dict:
    """Load STPath h5ad, clip RNA predictions at 0, and return arrays + QC."""
    import anndata as ad
    import scipy.sparse as sp

    t0 = time.time()
    log(f"[stpath] reading {path}")
    adata = ad.read_h5ad(str(path), backed="r")
    n_obs, n_vars = adata.shape
    obs_names = np.asarray([str(x) for x in adata.obs_names])
    genes = np.asarray([str(x) for x in adata.var_names])

    coords_crop = None
    for key in ("coordinates", "spatial", "coordinates_crop"):
        if key in adata.obsm:
            coords_crop = np.asarray(adata.obsm[key], dtype=np.float64)
            break
    coords_level0 = None
    if "coordinates_level0" in adata.obsm:
        coords_level0 = np.asarray(adata.obsm["coordinates_level0"], dtype=np.float64)

    xobj = adata.X
    if sp.issparse(xobj):
        X = xobj.toarray()
    elif hasattr(xobj, "to_memory"):
        mem = xobj.to_memory()
        X = mem.toarray() if sp.issparse(mem) else np.asarray(mem)
    else:
        X = np.asarray(xobj[:] if hasattr(xobj, "shape") else xobj)
    X = np.asarray(X, dtype=np.float32)
    if X.shape != (n_obs, n_vars):
        raise ValueError(f"X shape {X.shape} != AnnData shape {(n_obs, n_vars)}")
    try:
        adata.file.close()
    except Exception:
        pass
    del adata, xobj

    # duplicate gene names: keep the first occurrence
    dup = np.asarray(pd.Index(genes).duplicated())
    n_duplicate = int(dup.sum())
    dup_names = sorted(set(genes[dup].tolist()))[:20] if n_duplicate else []
    if n_duplicate:
        keep = ~dup
        X = X[:, keep]
        genes = genes[keep]
        if coords_crop is not None:
            pass  # coords are per spot, unaffected
        log(f"[stpath] dropped {n_duplicate} duplicated gene columns")

    n_nan = int(np.isnan(X).sum())
    n_posinf = int(np.isposinf(X).sum())
    n_neginf = int(np.isneginf(X).sum())
    n_nonfinite = n_nan + n_posinf + n_neginf
    if n_nonfinite:
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        log(f"[stpath] replaced {n_nonfinite} non-finite values with 0")

    raw_min = float(X.min()) if X.size else None
    raw_max = float(X.max()) if X.size else None
    raw_mean = float(X.mean()) if X.size else None
    n_negative = int((X < 0).sum())
    frac_negative = float(n_negative / X.size) if X.size else None
    clip_applied = False
    if clip_negative and n_negative:
        if not X.flags.writeable:
            X = X.copy()
        np.maximum(X, 0.0, out=X)
        clip_applied = True
    n_zero_after = int((X == 0).sum())

    stats = {
        "n_obs": int(n_obs),
        "n_vars": int(n_vars),
        "n_duplicate_gene_names": n_duplicate,
        "duplicate_gene_names": dup_names,
        "n_nan": n_nan,
        "n_posinf": n_posinf,
        "n_neginf": n_neginf,
        "n_nonfinite": n_nonfinite,
        "clip_requested": bool(clip_negative),
        "clip_applied": bool(clip_applied),
        "n_negative_values": n_negative,
        "fraction_negative_values": jf(frac_negative),
        "raw_min": jf(raw_min),
        "raw_max": jf(raw_max),
        "raw_mean": jf(raw_mean),
        "n_zero_after_clip": n_zero_after,
        "fraction_zero_after_clip": jf(n_zero_after / X.size) if X.size else None,
    }
    log(
        f"[stpath] {n_obs} spots x {n_vars} genes; "
        f"negative={n_negative} ({frac_negative:.4f}); clip_applied={clip_applied}; "
        f"{time.time() - t0:.1f}s"
    )
    return {
        "X": X,
        "genes": genes,
        "obs_names": obs_names,
        "coords_crop": coords_crop,
        "coords_level0": coords_level0,
        "stats": stats,
        "runtime_s": time.time() - t0,
    }


def _read_loki_csv(path: Path, comp: dict, log=eprint) -> pd.DataFrame:
    usecols = None
    header = pd.read_csv(path, nrows=0)
    cols = set(header.columns)
    need = ["spot", "tumor", "immunity", "mesenchyme", "x_crop_px", "y_crop_px"]
    missing = [c for c in need if c not in cols]
    if missing:
        raise ValueError(f"{path}: missing Loki columns {missing}")
    want = need + [c for c in ("x_um", "y_um", "x_wsi_l0_px", "y_wsi_l0_px") if c in cols]
    usecols = want
    df = pd.read_csv(path, usecols=usecols)
    summary = {}
    if comp.get("summary") and Path(comp["summary"]).is_file():
        try:
            summary = read_json(comp["summary"])
        except Exception:
            summary = {}
    if "x_um" not in df.columns or "y_um" not in df.columns:
        # derive source micrometres from level-0 pixels when possible
        lx = summary.get("level0_mpp_x")
        ly = summary.get("level0_mpp_y")
        if lx is None:
            mpp = summary.get("level0_mpp")
            if isinstance(mpp, (list, tuple)):
                lx, ly = mpp[0], mpp[1]
            else:
                lx = ly = mpp
        if "x_wsi_l0_px" not in df.columns or lx is None:
            raise ValueError(f"{path}: no x_um/y_um and cannot derive from level-0")
        df["x_um"] = df["x_wsi_l0_px"].astype(float) * float(lx)
        df["y_um"] = df["y_wsi_l0_px"].astype(float) * float(ly)
    df["component_id"] = comp.get("component_id")
    df["component_name"] = comp.get("name")
    return df


def load_loki(components: list, log=eprint) -> dict:
    """Load and concatenate all Loki component tables (each keeps its own frame)."""
    t0 = time.time()
    frames = []
    comp_meta = []
    for comp in components:
        df = _read_loki_csv(comp["csv"], comp, log=log)
        summary = {}
        if comp.get("summary") and Path(comp["summary"]).is_file():
            try:
                summary = read_json(comp["summary"])
            except Exception:
                summary = {}
        geo = geometry_summary(
            {
                "crop_size": [summary.get("crop_saved_width"), summary.get("crop_saved_height")],
                "crop_level0_x0y0": summary.get("wsi_crop_offset_l0_px"),
            }
        )
        meta = {
            "component_id": comp.get("component_id"),
            "component_name": comp.get("name"),
            "csv": str(comp["csv"]),
            "summary_json": str(comp["summary"]) if comp.get("summary") else None,
            "n_spots": int(len(df)),
            "n_tumor_gt_0_5": int((df["tumor"] > TUMOR_THRESHOLD).sum()),
            "geometry": geo,
            "patch_size_px": summary.get("patch_size_px"),
            "stride_px": summary.get("stride_px"),
            "crop_mpp": summary.get("crop_mpp"),
            "level0_mpp_x": summary.get("level0_mpp_x"),
            "level0_mpp_y": summary.get("level0_mpp_y"),
        }
        comp_meta.append(meta)
        frames.append(df)
        log(f"[loki] {comp['name']}: {len(df)} spots, {meta['n_tumor_gt_0_5']} tumor")
    if not frames:
        raise ValueError("no Loki components loaded")
    all_df = pd.concat(frames, ignore_index=True)
    if all_df["spot"].duplicated().any():
        raise ValueError("duplicated Loki spot IDs across components")
    for col in ("tumor", "immunity", "mesenchyme", "x_crop_px", "y_crop_px", "x_um", "y_um"):
        if not np.isfinite(all_df[col].to_numpy(dtype=float)).all():
            raise ValueError(f"Loki column {col} contains non-finite values")
    log(f"[loki] pooled {len(all_df)} spots from {len(frames)} component(s); {time.time() - t0:.1f}s")
    return {
        "df": all_df,
        "components": comp_meta,
        "stats": {
            "n_spots": int(len(all_df)),
            "n_tumor_gt_0_5": int((all_df["tumor"] > TUMOR_THRESHOLD).sum()),
            "fraction_tumor": jf((all_df["tumor"] > TUMOR_THRESHOLD).mean()),
            "n_components": len(frames),
        },
        "runtime_s": time.time() - t0,
    }


def _find_ki67_channel(proteins):
    """Exact channel name Ki67 (SAP 4.4); return (index, name) or (None, None)."""
    for i, name in enumerate(proteins):
        if name == "Ki67":
            return i, name
    return None, None


def load_rosie(csv_path, npz_path, log=eprint) -> dict:
    """Load ROSIE Ki67 and source-µm coordinates; verify npz/CSV consistency."""
    t0 = time.time()
    if not csv_path and not npz_path:
        raise FileNotFoundError("no ROSIE protein_predictions.csv/.npz")

    metrics = {}
    for cand in [Path(p).parent / "metrics.json" for p in (npz_path, csv_path) if p]:
        if cand.is_file():
            try:
                metrics = read_json(cand)
            except Exception:
                metrics = {}
            break
    (lx, ly), (cx, cy) = mpp_xy(metrics)

    proteins, X, centers_crop, centers_level0 = None, None, None, None
    patch_ids = None
    if npz_path:
        z = np.load(str(npz_path), allow_pickle=True)
        proteins = [str(p) for p in z["proteins"]]
        X = np.asarray(z["X"], dtype=np.float32)
        if "centers_crop" in z.files:
            centers_crop = np.asarray(z["centers_crop"], dtype=np.float64)
        if "centers_level0" in z.files:
            centers_level0 = np.asarray(z["centers_level0"], dtype=np.float64)
    else:
        # header-only read to discover channels
        header = pd.read_csv(csv_path, nrows=0)
        meta_cols = {
            "patch_id", "grid_row", "grid_col", "center_x_crop", "center_y_crop",
            "center_x_level0", "center_y_level0", "patch_tissue_frac", "patch_mean",
            "patch_std", "n_x", "n_y",
        }
        proteins = [c for c in header.columns if c not in meta_cols]

    ki_idx, ki_name = _find_ki67_channel(proteins)
    if ki_idx is None:
        raise ValueError(
            "ROSIE channel 'Ki67' not found by exact name; "
            f"available channels: {proteins}"
        )

    csv_ki67 = None
    if csv_path:
        header = pd.read_csv(csv_path, nrows=0)
        cols = list(header.columns)
        if ki_name not in cols:
            raise ValueError(f"{csv_path}: column {ki_name!r} missing")
        coord_cols = [c for c in ("center_x_crop", "center_y_crop",
                                  "center_x_level0", "center_y_level0") if c in cols]
        use = ["patch_id"] + coord_cols + [ki_name]
        use = list(dict.fromkeys([c for c in use if c in cols]))
        csv_df = pd.read_csv(csv_path, usecols=use)
        csv_ki67 = csv_df[ki_name].to_numpy(dtype=np.float64)
        if len(csv_df) != (X.shape[0] if X is not None else len(csv_df)):
            raise ValueError(f"{csv_path}: row count mismatch")
        patch_ids = csv_df["patch_id"].astype(str).to_numpy()
        if X is None:
            X = csv_df[[ki_name]].to_numpy(dtype=np.float32)
            proteins = [ki_name]
            ki_idx = 0
        if centers_crop is None and "center_x_crop" in csv_df.columns:
            centers_crop = csv_df[["center_x_crop", "center_y_crop"]].to_numpy(dtype=np.float64)
        if centers_level0 is None and "center_x_level0" in csv_df.columns:
            centers_level0 = csv_df[["center_x_level0", "center_y_level0"]].to_numpy(dtype=np.float64)

    ki_values = X[:, ki_idx].astype(np.float64)
    consistency = None
    if csv_ki67 is not None and len(csv_ki67) == len(ki_values):
        diff = np.abs(csv_ki67 - ki_values)
        consistency = {
            "n_compared": int(len(diff)),
            "max_abs_diff": jf(diff.max()),
            "allclose_1e-6": bool(np.allclose(csv_ki67, ki_values, rtol=1e-6, atol=1e-6)),
        }

    # source micrometre coordinates (SAP 2.5)
    if centers_level0 is not None:
        if lx is None or ly is None:
            raise ValueError("ROSIE metrics missing level0_mpp; cannot convert to source µm")
        coords_um = np.column_stack([centers_level0[:, 0] * lx, centers_level0[:, 1] * ly])
        coord_space = "level0_px_x_level0_mpp"
    elif centers_crop is not None:
        if cx is None or cy is None:
            raise ValueError("ROSIE metrics missing crop_mpp; cannot convert to source µm")
        coords_um = np.column_stack([centers_crop[:, 0] * cx, centers_crop[:, 1] * cy])
        coord_space = "crop_px_x_crop_mpp"
    else:
        raise ValueError("ROSIE coordinates unavailable")

    geo = geometry_summary(metrics)
    n_patches = int(len(ki_values))
    if patch_ids is None:
        patch_ids = np.array([f"patch_{i:06d}" for i in range(n_patches)], dtype=object)
    log(
        f"[rosie] {n_patches} patches, {len(proteins)} channels, Ki67 index={ki_idx}; "
        f"coords={coord_space}; {time.time() - t0:.1f}s"
    )
    return {
        "ki67": ki_values,
        "patch_ids": patch_ids,
        "coords_um": coords_um,
        "centers_crop": centers_crop,
        "proteins": proteins,
        "channel_name": ki_name,
        "channel_index": int(ki_idx),
        "n_patches": n_patches,
        "n_channels": int(len(proteins)),
        "metrics": metrics,
        "geometry": geo,
        "csv_ki67_consistency": consistency,
        "coord_space": coord_space,
        "stats": {
            "ki67_min": jf(ki_values.min()),
            "ki67_median": jf(np.median(ki_values)),
            "ki67_mean": jf(ki_values.mean()),
            "ki67_max": jf(ki_values.max()),
            "n_nonfinite_ki67": int((~np.isfinite(ki_values)).sum()),
        },
        "runtime_s": time.time() - t0,
    }


# ---------------------------------------------------------------------------
# coordinates / mapping
# ---------------------------------------------------------------------------
def stpath_coords_um(stpath: dict, metrics: dict):
    """Return STPath spot coordinates in source µm and the coordinate space."""
    (lx, ly), (cx, cy) = mpp_xy(metrics)
    if stpath.get("coords_level0") is not None and lx is not None and ly is not None:
        c = stpath["coords_level0"]
        return np.column_stack([c[:, 0] * lx, c[:, 1] * ly]), "level0_px_x_level0_mpp"
    if stpath.get("coords_crop") is not None and cx is not None and cy is not None:
        c = stpath["coords_crop"]
        return np.column_stack([c[:, 0] * cx, c[:, 1] * cy]), "crop_px_x_crop_mpp"
    if stpath.get("coords_crop") is not None:
        return stpath["coords_crop"].astype(float), "crop_px"
    raise ValueError("STPath coordinates unavailable")


def nearest_map(src_xy, dst_xy):
    tree = cKDTree(np.asarray(dst_xy, dtype=float))
    dist, idx = tree.query(np.asarray(src_xy, dtype=float), k=1, workers=-1)
    return np.asarray(dist, dtype=float), np.asarray(idx, dtype=int)


def union_containment_tumor(src_xy, dst_xy, dst_tumor, half_x, half_y):
    """True where a point lies inside any 112-px Loki patch with tumor > 0.5.

    Each Loki spot is a rectangle of 2*half_x by 2*half_y micrometres centred
    on its coordinate.  Scaling x and y by their half sizes turns the
    rectangle test into a Chebyshev-distance <= 1 test, which cKDTree handles.
    """
    src = np.asarray(src_xy, dtype=float)
    dst = np.asarray(dst_xy, dtype=float)
    if half_x <= 0 or half_y <= 0:
        raise ValueError("invalid half patch size for containment test")
    src_s = np.column_stack([src[:, 0] / half_x, src[:, 1] / half_y])
    dst_s = np.column_stack([dst[:, 0] / half_x, dst[:, 1] / half_y])
    tree = cKDTree(dst_s)
    neighbors = tree.query_ball_point(src_s, r=1.0 + 1e-9, p=np.inf, workers=-1)
    tumor = np.asarray(dst_tumor, dtype=bool)
    out = np.zeros(len(src_s), dtype=bool)
    for i, js in enumerate(neighbors):
        for j in js:
            if tumor[j]:
                out[i] = True
                break
    return out


def select_component(loki: dict, geometry: dict, label: str, log=eprint):
    """Pick the Loki component whose crop geometry matches a model output."""
    comps = loki["components"]
    if len(comps) == 1:
        c = comps[0]
        score = geometry_score(geometry, c["geometry"])
        if math.isfinite(score) and score > 4.0:
            log(f"[{label}] warning: Loki geometry differs from model output (score={score:.1f})")
        return c, None
    scored = [(geometry_score(geometry, c["geometry"]), c) for c in comps]
    scored.sort(key=lambda z: z[0])
    best_score, best = scored[0]
    if math.isfinite(best_score) and best_score <= 4.0:
        return best, None
    second = scored[1][0] if len(scored) > 1 else math.inf
    warn = (
        f"{label}: no exact Loki component geometry match; using {best['name']} "
        f"(score={best_score}, next={second})"
    )
    log("[loki] warning: " + warn)
    return best, warn


def loki_component_for(model_comp: dict, loki: dict, label: str, log=eprint):
    """Match a model output component to its Loki component.

    Exact component_id match wins.  A single Loki component is used as-is
    (legacy single-crop outputs).  Otherwise fall back to crop geometry.
    """
    cid = model_comp.get("component_id")
    comps = loki["components"]
    if cid is not None:
        for c in comps:
            ccid = c.get("component_id")
            if ccid is not None and int(ccid) == int(cid):
                return c, None
    if len(comps) == 1:
        return comps[0], None
    warn = None
    geo = model_comp.get("geometry") or {}
    best, w = select_component(loki, geo, label, log=log)
    if cid is not None:
        warn = (f"{label}: component_id={cid} has no Loki component; "
                f"geometry-matched {best.get('component_name')}")
    return best, (w or warn)


def loki_frame_for(loki: dict, comp: dict) -> pd.DataFrame:
    """Rows of the pooled Loki table belonging to one component."""
    df = loki["df"]
    if comp.get("component_id") is not None:
        sel = df[df["component_id"] == comp["component_id"]]
    else:
        sel = df[df["component_name"] == comp["component_name"]]
    return sel.reset_index(drop=True)


def pool_stpath_stats(stats_list: list) -> dict:
    """Aggregate load_stpath stats across components (pooled panel)."""
    if not stats_list:
        return {}
    if len(stats_list) == 1:
        return dict(stats_list[0])
    out = dict(stats_list[0])
    out["n_obs"] = int(sum(s.get("n_obs", 0) for s in stats_list))
    for key in ("n_duplicate_gene_names", "n_nan", "n_posinf", "n_neginf",
                "n_nonfinite", "n_negative_values", "n_zero_after_clip"):
        out[key] = int(sum(s.get(key, 0) for s in stats_list))
    n_values = out["n_obs"] * int(stats_list[0].get("n_vars", 0))
    out["fraction_negative_values"] = (
        jf(out["n_negative_values"] / n_values) if n_values else None)
    out["fraction_zero_after_clip"] = (
        jf(out["n_zero_after_clip"] / n_values) if n_values else None)
    out["raw_min"] = jf(min(s["raw_min"] for s in stats_list
                            if s.get("raw_min") is not None))
    out["raw_max"] = jf(max(s["raw_max"] for s in stats_list
                            if s.get("raw_max") is not None))
    out["clip_applied"] = bool(any(s.get("clip_applied") for s in stats_list))
    out["raw_mean"] = jf(np.mean([s["raw_mean"] for s in stats_list
                                  if s.get("raw_mean") is not None]))
    return out


# ---------------------------------------------------------------------------
# AUCell
# ---------------------------------------------------------------------------
def compute_aucell(X, genes, obs_names, gmt_sets, auc_threshold, seed,
                   num_workers, min_gene_overlap, log=eprint):
    """AUCell via pyscenic 0.12.1 on signatures restricted to panel genes."""
    from pyscenic.aucell import aucell
    from ctxcore.genesig import GeneSignature

    t0 = time.time()
    gene_index = {}
    for i, g in enumerate(genes):
        gene_index.setdefault(str(g), i)

    infos = {}
    sigs = []
    for key, spec in GENE_SET_SPECS.items():
        source = gmt_sets[spec["gmt"]]
        set_genes = select_exact_set(source["sets"], spec["exact_name"], source["path"])
        present = [g for g in set_genes if g in gene_index]
        missing = [g for g in set_genes if g not in gene_index]
        info = {
            "score": spec["score"],
            "gmt_path": source["path"],
            "gmt_sha256": source["sha256"],
            "gmt_sha256_expected": spec["expected_sha256"],
            "gmt_sha256_matches": bool(source["sha256"] == spec["expected_sha256"]),
            "resolved_name": spec["exact_name"],
            "n_genes_set": int(len(set_genes)),
            "n_present": int(len(present)),
            "n_missing": int(len(missing)),
            "coverage": jf(len(present) / len(set_genes)) if set_genes else None,
            "missing_genes": missing,
            "min_genes_required": int(min_gene_overlap),
            "computed": False,
            "note": "",
        }
        if len(present) < min_gene_overlap:
            info["note"] = (
                f"only {len(present)} panel genes present; "
                f"minimum is {min_gene_overlap}; score not estimable"
            )
        else:
            info["computed"] = True
            info["note"] = (
                "signature restricted to genes present in the STPath panel "
                "(SAP 4.1); no imputation"
            )
            sigs.append(GeneSignature(name=key, gene2weight=present))
        infos[key] = info

    out = {}
    auc_max_rank_ceil = None
    auc_threshold_effective = None
    if sigs:
        n_genes = len(genes)
        auc_max_rank_ceil = int(math.ceil(auc_threshold * n_genes))
        # pyscenic derives its rank cutoff with round(auc_threshold * n_genes).
        # Passing ceil(...)/n_genes makes that round() land exactly on the SAP
        # aucMaxRank = ceiling(0.05 * n_genes) for any panel size.
        auc_threshold_effective = auc_max_rank_ceil / float(n_genes)
        df = pd.DataFrame(X, columns=pd.Index(genes), index=pd.Index(obs_names))
        log(f"[aucell] ranking {df.shape[0]} spots x {df.shape[1]} genes, "
            f"{len(sigs)} signatures, workers={num_workers}; "
            f"aucMaxRank={auc_max_rank_ceil}")
        auc_df = aucell(
            df,
            sigs,
            auc_threshold=auc_threshold_effective,
            noweights=False,
            normalize=False,
            seed=seed,
            num_workers=num_workers,
        )
        for key in infos:
            if infos[key]["computed"] and key in auc_df.columns:
                vals = auc_df[key].to_numpy(dtype=float)
                if not np.isfinite(vals).all():
                    raise ValueError(f"AUCell produced non-finite values for {key}")
                out[key] = vals
        del df, auc_df

    runtime = time.time() - t0
    log(f"[aucell] done in {runtime:.1f}s")
    return out, infos, {
        "implementation": "pyscenic.aucell",
        "pyscenic_version": _package_version("pyscenic"),
        "ctxcore_version": _package_version("ctxcore"),
        "auc_threshold": float(auc_threshold),
        "auc_threshold_effective": jf(auc_threshold_effective),
        "auc_max_rank_ceiling_0.05xn": auc_max_rank_ceil,
        "n_genes_panel": int(len(genes)),
        "seed": int(seed),
        "num_workers": int(num_workers),
        "normalize": False,
        "noweights": False,
        "runtime_s": jf(runtime),
    }


def _package_version(name):
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# main scoring
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="R2.5 patient-level scoring (S0/S1/S2) for one TCGA slide.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--slide-id", required=True,
                    help="slide submitter id (full or unambiguous substring)")
    ap.add_argument("--stpath", default=None, help="explicit pred_gene_expression.h5ad")
    ap.add_argument("--stpath-root", default=None,
                    help="root containing <slide>/ or results/<slide>/ STPath output")
    ap.add_argument("--loki", default=None,
                    help="explicit Loki spots_with_coords.csv or component dir")
    ap.add_argument("--loki-root", default=None,
                    help="root containing <slide>.compNN/ or per_component/<slide>.compNN/")
    ap.add_argument("--rosie-csv", default=None, help="explicit protein_predictions.csv")
    ap.add_argument("--rosie-npz", default=None, help="explicit protein_predictions.npz")
    ap.add_argument("--rosie-root", default=None,
                    help="root containing <slide>/ or results/<slide>/ ROSIE output")
    ap.add_argument("--hallmark-gmt", default=DEFAULT_HALLMARK)
    ap.add_argument("--kegg-gmt", default=DEFAULT_KEGG)
    ap.add_argument("--outdir", default=DEFAULT_OUTDIR)
    ap.add_argument("--auc-threshold", type=float, default=0.05,
                    help="AUCell aucMaxRank fraction (SAP: 0.05)")
    ap.add_argument("--seed", type=int, default=20261117)
    ap.add_argument("--num-workers", type=int, default=3,
                    help="pyscenic AUCell worker processes")
    ap.add_argument("--min-gene-overlap", type=int, default=MIN_GENE_OVERLAP_DEFAULT,
                    help="minimum panel genes retained per gene set (SAP: 5)")
    ap.add_argument("--min-tumor-spots", type=int, default=MIN_TUMOR_DEFAULT,
                    help="minimum tumour spots for S0/S1 (SAP: 30)")
    ap.add_argument("--min-tumor-patches", type=int, default=MIN_TUMOR_DEFAULT,
                    help="minimum tumour patches for S2 (SAP: 30)")
    ap.add_argument("--rosie-tumor-rule", choices=("union", "nearest"), default="union",
                    help="tumour patch rule; SAP locks 'union' (patch centre inside "
                         "union of tumor>0.5 Loki patches); 'nearest' is reported too")
    ap.add_argument("--s1-rule", choices=("sap_per_spot_mean", "mean_of_medians"),
                    default="sap_per_spot_mean",
                    help="S1 primary rule: locked SAP median of per-spot means, or the "
                         "task-text mean of the two per-set medians")
    ap.add_argument("--spot-set", choices=("tumor", "all"), default="tumor",
                    help="which spots/patches define S0/S1/S2: 'tumor' (default) = "
                         "STPath spots whose nearest same-component Loki spot has "
                         "tumor>0.5 and ROSIE patches whose centre lies in the tumour "
                         "union; 'all' = every retained STPath spot and every ROSIE "
                         "patch of the selected component, with no Loki tumour filter "
                         "or minimum tumour count")
    ap.add_argument("--no-clip", action="store_true",
                    help="do not clip negative predicted RNA at 0")
    ap.add_argument("--component-id", type=int, default=None,
                    help="Restrict scoring to one crop component id (leftmost view).")
    ap.add_argument("--no-marker-checks", action="store_true")
    ap.add_argument("--no-per-spot", action="store_true",
                    help="skip per_spot_scores.csv (useful for large production runs)")
    ap.add_argument("--summary-csv", default=None,
                    help="optional cross-slide summary CSV (updated atomically)")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--version", action="version", version=SCRIPT_VERSION)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    t_start = time.time()
    log = (lambda *a, **k: None) if args.quiet else eprint

    warnings = []
    errors = []
    modality_status = {}

    # ---- resolve inputs ---------------------------------------------------
    stpath_entries, stpath_note = [], None
    if args.stpath:
        p = Path(args.stpath)
        if p.is_file():
            stpath_entries = [{"component_id": _component_id_from_dir(p.parent),
                               "name": p.parent.name, "path": p}]
        else:
            stpath_note = f"explicit --stpath not found: {p}"
    else:
        stpath_entries, stpath_note = resolve_stpath(args.stpath_root, args.slide_id)
    stpath_entries = _filter_component(
        stpath_entries, args.component_id, "STPath", warnings, errors)
    if not stpath_entries:
        modality_status["stpath"] = "missing"
        warnings.append(f"STPath: {stpath_note}")
    else:
        modality_status["stpath"] = "loaded"
        if stpath_note:
            warnings.append(f"STPath: {stpath_note}")

    loki_components, loki_note = resolve_loki_components(
        args.loki_root, args.slide_id, explicit=args.loki
    )
    loki_components = _filter_component(
        loki_components, args.component_id, "Loki", warnings, errors)
    if not loki_components:
        modality_status["loki"] = "missing"
        warnings.append(f"Loki: {loki_note}")
    else:
        modality_status["loki"] = "loaded"

    rosie_entries, rosie_note = [], None
    if args.rosie_csv or args.rosie_npz:
        rc = Path(args.rosie_csv) if args.rosie_csv else None
        rn = Path(args.rosie_npz) if args.rosie_npz else None
        if rc and not rc.is_file():
            rc = None
        if rn and not rn.is_file():
            rn = None
        if rc or rn:
            rosie_entries = [{"component_id": _component_id_from_dir((rc or rn).parent),
                              "name": (rc or rn).parent.name,
                              "csv": rc, "npz": rn}]
        else:
            rosie_note = "explicit ROSIE files not found"
    else:
        rosie_entries, rosie_note = resolve_rosie(args.rosie_root, args.slide_id)
    rosie_entries = _filter_component(
        rosie_entries, args.component_id, "ROSIE", warnings, errors)
    if not rosie_entries:
        modality_status["rosie"] = "missing"
        warnings.append(f"ROSIE: {rosie_note}")
    else:
        modality_status["rosie"] = "loaded"
        if rosie_note:
            warnings.append(f"ROSIE: {rosie_note}")

    # canonical slide id (strip a comp<id> directory level if present)
    def _canonical_slide(path: Path) -> str:
        d = path.parent
        return d.parent.name if _component_id_from_dir(d) is not None else d.name

    if stpath_entries:
        canonical = _canonical_slide(stpath_entries[0]["path"])
    elif loki_components:
        canonical = loki_components[0]["name"].split(".comp")[0]
    elif rosie_entries:
        canonical = _canonical_slide(
            rosie_entries[0]["csv"] or rosie_entries[0]["npz"])
    else:
        canonical = args.slide_id
    if canonical != args.slide_id:
        log(f"[slide] resolved {args.slide_id!r} -> {canonical!r}")

    outdir = Path(args.outdir) / canonical
    outdir.mkdir(parents=True, exist_ok=True)

    # ---- load gene sets ---------------------------------------------------
    gmt_sets = {}
    for key, path in (("hallmark", args.hallmark_gmt), ("kegg", args.kegg_gmt)):
        try:
            sets = read_gmt(path)
            gmt_sets[key] = {
                "path": str(path),
                "sha256": sha256_file(path),
                "sets": sets,
            }
            log(f"[gmt] {path}: {len(sets)} sets, sha256={gmt_sets[key]['sha256'][:12]}...")
        except Exception as exc:
            errors.append({"stage": "gmt", "path": str(path), "error": repr(exc),
                           "traceback": traceback.format_exc()})
            gmt_sets[key] = {"path": str(path), "sha256": None, "sets": {}}

    # ---- load STPath (all components) -------------------------------------
    stpath = None
    stpath_parts = []
    stpath_path = stpath_entries[0]["path"] if stpath_entries else None
    metrics = {}
    if stpath_path is not None:
        mpath = stpath_path.parent / "metrics.json"
        if mpath.is_file():
            try:
                metrics = read_json(mpath)
            except Exception:
                metrics = {}
    for idx, e in enumerate(stpath_entries):
        try:
            part = load_stpath(e["path"], clip_negative=not args.no_clip, log=log)
        except Exception as exc:
            modality_status["stpath"] = "error"
            errors.append({"stage": "stpath", "path": str(e["path"]),
                           "component_id": e.get("component_id"),
                           "error": repr(exc), "traceback": traceback.format_exc()})
            log(f"[stpath] ERROR {e['name']}: {exc}")
            continue
        mpath = e["path"].parent / "metrics.json"
        m = {}
        if mpath.is_file():
            try:
                m = read_json(mpath)
            except Exception:
                m = {}
        cid = e.get("component_id")
        if cid is None and m.get("component_id") is not None:
            cid = int(m["component_id"])
        part.update(component_id=(int(cid) if cid is not None else None),
                    name=e["name"], path=e["path"], metrics=m,
                    geometry=geometry_summary(m), index=idx)
        try:
            part["coords_um"], part["coord_space"] = stpath_coords_um(part, m)
        except Exception as exc:
            part["coords_um"], part["coord_space"] = None, None
            warnings.append(f"STPath {e['name']}: coordinates unavailable: {exc}")
        stpath_parts.append(part)
        log(f"[stpath] component_id={part['component_id']} {e['name']}: "
            f"{part['stats']['n_obs']} spots")

    if stpath_parts:
        genes = stpath_parts[0]["genes"]
        for p in stpath_parts[1:]:
            if not np.array_equal(p["genes"], genes):
                raise ValueError("STPath components have different gene panels")
        n_comp = len(stpath_parts)
        obs_names, source_names = [], []
        for p in stpath_parts:
            tag = (f"comp{p['component_id']}" if p["component_id"] is not None
                   else f"part{p['index']}")
            if n_comp > 1:
                obs_names.extend(f"{tag}:{n}" for n in p["obs_names"])
            else:
                obs_names.extend(p["obs_names"])
            source_names.extend(p["obs_names"])
        cc = [p["coords_crop"] for p in stpath_parts]
        cl = [p["coords_level0"] for p in stpath_parts]
        coords_um = [p["coords_um"] for p in stpath_parts]
        stpath = {
            "X": np.vstack([p["X"] for p in stpath_parts]),
            "genes": genes,
            "obs_names": np.asarray(obs_names),
            "source_obs_names": np.asarray(source_names),
            "component_ids": np.asarray(
                [p["component_id"] for p in stpath_parts for _ in range(p["stats"]["n_obs"])],
                dtype=object),
            "coords_crop": np.vstack(cc) if all(c is not None for c in cc) else None,
            "coords_level0": np.vstack(cl) if all(c is not None for c in cl) else None,
            "coords_um": (np.vstack(coords_um)
                          if all(c is not None for c in coords_um) else None),
            "stats": pool_stpath_stats([p["stats"] for p in stpath_parts]),
            "components": stpath_parts,
            "n_components": n_comp,
        }
        log(f"[stpath] pooled {stpath['stats']['n_obs']} spots from {n_comp} component(s)")

    # ---- load Loki --------------------------------------------------------
    loki = None
    if loki_components:
        try:
            loki = load_loki(loki_components, log=log)
        except Exception as exc:
            modality_status["loki"] = "error"
            errors.append({"stage": "loki", "error": repr(exc),
                           "traceback": traceback.format_exc()})
            log(f"[loki] ERROR: {exc}")

    # ---- load ROSIE (all components) --------------------------------------
    rosie = None
    rosie_parts = []
    rosie_csv = rosie_entries[0].get("csv") if rosie_entries else None
    rosie_npz = rosie_entries[0].get("npz") if rosie_entries else None
    for idx, e in enumerate(rosie_entries):
        try:
            part = load_rosie(e.get("csv"), e.get("npz"), log=log)
        except Exception as exc:
            modality_status["rosie"] = "error"
            errors.append({"stage": "rosie", "path": str(e.get("csv") or e.get("npz")),
                           "component_id": e.get("component_id"),
                           "error": repr(exc), "traceback": traceback.format_exc()})
            log(f"[rosie] ERROR {e['name']}: {exc}")
            continue
        cid = e.get("component_id")
        if cid is None and part["metrics"].get("component_id") is not None:
            cid = int(part["metrics"]["component_id"])
        part.update(component_id=(int(cid) if cid is not None else None),
                    name=e["name"], csv=e.get("csv"), npz=e.get("npz"), index=idx)
        rosie_parts.append(part)
        log(f"[rosie] component_id={part['component_id']} {e['name']}: "
            f"{part['n_patches']} patches")

    if rosie_parts:
        n_comp = len(rosie_parts)
        patch_ids = []
        for p in rosie_parts:
            if n_comp > 1:
                tag = (f"comp{p['component_id']}" if p["component_id"] is not None
                       else f"part{p['index']}")
                patch_ids.extend(f"{tag}:{x}" for x in p["patch_ids"])
            else:
                patch_ids.extend(p["patch_ids"])
        all_ki = np.concatenate([p["ki67"] for p in rosie_parts])
        rosie = {
            "ki67": np.concatenate([p["ki67"] for p in rosie_parts]),
            "patch_ids": np.asarray(patch_ids),
            "coords_um": np.vstack([p["coords_um"] for p in rosie_parts]),
            "proteins": rosie_parts[0]["proteins"],
            "channel_name": rosie_parts[0]["channel_name"],
            "channel_index": rosie_parts[0]["channel_index"],
            "n_patches": int(sum(p["n_patches"] for p in rosie_parts)),
            "n_channels": rosie_parts[0]["n_channels"],
            "metrics": rosie_parts[0]["metrics"],
            "geometry": rosie_parts[0]["geometry"],
            "coord_space": rosie_parts[0]["coord_space"],
            "stats": {
                "ki67_min": jf(float(np.min(all_ki))),
                "ki67_median": jf(float(np.median(all_ki))),
                "ki67_mean": jf(float(np.mean(all_ki))),
                "ki67_max": jf(float(np.max(all_ki))),
                "n_nonfinite_ki67": int(sum(p["stats"]["n_nonfinite_ki67"]
                                            for p in rosie_parts)),
            },
            "components": rosie_parts,
            "n_components": n_comp,
        }
        log(f"[rosie] pooled {rosie['n_patches']} patches from {n_comp} component(s)")

    # ---- AUCell -----------------------------------------------------------
    aucell_arrays = {}
    aucell_infos = {}
    aucell_meta = {}
    if stpath is not None and gmt_sets.get("hallmark", {}).get("sets") and gmt_sets.get("kegg", {}).get("sets"):
        try:
            aucell_arrays, aucell_infos, aucell_meta = compute_aucell(
                stpath["X"], stpath["genes"], stpath["obs_names"], gmt_sets,
                args.auc_threshold, args.seed, args.num_workers,
                args.min_gene_overlap, log=log,
            )
        except Exception as exc:
            errors.append({"stage": "aucell", "error": repr(exc),
                           "traceback": traceback.format_exc()})
            log(f"[aucell] ERROR: {exc}")
    elif stpath is not None:
        warnings.append("AUCell skipped: one or both GMT files failed to load")

    # ---- coordinate frames and per-component Loki matching ----------------
    stpath_um = None
    stpath_coord_space = None
    if stpath is not None:
        stpath_um = stpath.get("coords_um")
        spaces = {p["coord_space"] for p in stpath["components"] if p["coord_space"]}
        stpath_coord_space = (spaces.pop() if len(spaces) == 1
                              else ("mixed" if spaces else None))
        if stpath_um is None:
            warnings.append("STPath coordinates unavailable for at least one component")

    stpath_loki_comp = None
    stpath_loki_comps = []
    if loki is not None and stpath is not None:
        for p in stpath["components"]:
            lc, warn = loki_component_for(
                p, loki, f"STPath comp{p['component_id']}", log=log)
            if warn:
                warnings.append(warn)
            p["loki_comp"] = lc
            p["loki_frame"] = loki_frame_for(loki, lc)
            stpath_loki_comps.append(lc)
        stpath_loki_comp = stpath_loki_comps[0] if stpath_loki_comps else None

    rosie_loki_comp = None
    rosie_loki_comps = []
    if loki is not None and rosie is not None:
        for p in rosie["components"]:
            lc, warn = loki_component_for(
                p, loki, f"ROSIE comp{p['component_id']}", log=log)
            if warn:
                warnings.append(warn)
            p["loki_comp"] = lc
            p["loki_frame"] = loki_frame_for(loki, lc)
            rosie_loki_comps.append(lc)
        rosie_loki_comp = rosie_loki_comps[0] if rosie_loki_comps else None
    if stpath_loki_comps and rosie_loki_comps:
        sn = {c.get("component_name") for c in stpath_loki_comps}
        rn = {c.get("component_name") for c in rosie_loki_comps}
        if sn != rn:
            warnings.append(
                "STPath and ROSIE matched different Loki components: "
                f"{sorted(sn)} vs {sorted(rn)}")

    # ---- mapping STPath spots to Loki (source µm, per component) ----------
    mapping = {}
    stpath_is_tumor = None
    stpath_loki_spot = None
    stpath_loki_dist = None
    stpath_loki_tumor = None
    stpath_loki_immunity = None
    stpath_loki_mesenchyme = None

    def _loki_ids(loki):
        return {int(c["component_id"]) for c in loki["components"]
                if c.get("component_id") is not None}

    def _frame_for_mapping(part, loki):
        """Same-component Loki frame, or nearest-overall frame when absent."""
        cid = part.get("component_id")
        if cid is not None and int(cid) in _loki_ids(loki):
            return part["loki_frame"], part["loki_comp"], False
        if len(loki["components"]) == 1:
            return part["loki_frame"], part["loki_comp"], False
        return loki["df"], None, True

    if stpath is not None and loki is not None:
        pooled = {k: [] for k in ("dist", "spot", "tumor", "immunity", "mesenchyme")}
        by_comp = []
        for p in stpath["components"]:
            n = int(p["stats"]["n_obs"])
            frame, _lc, overall = _frame_for_mapping(p, loki)
            if p.get("coords_um") is None or frame is None or len(frame) == 0:
                p["loki_dist"] = np.full(n, np.nan)
                p["loki_spot"] = np.array([""] * n, dtype=object)
                p["loki_tumor"] = np.full(n, np.nan)
                p["loki_immunity"] = np.full(n, np.nan)
                p["loki_mesenchyme"] = np.full(n, np.nan)
                p["is_tumor"] = np.zeros(n, dtype=bool)
                by_comp.append({"component_id": p["component_id"],
                                "matched": "unavailable", "n": n})
            else:
                loki_um = frame[["x_um", "y_um"]].to_numpy(dtype=float)
                dist, idx = nearest_map(p["coords_um"], loki_um)
                p["loki_dist"] = dist
                p["loki_spot"] = frame["spot"].astype(str).to_numpy()[idx]
                p["loki_tumor"] = frame["tumor"].to_numpy(dtype=float)[idx]
                p["loki_immunity"] = frame["immunity"].to_numpy(dtype=float)[idx]
                p["loki_mesenchyme"] = frame["mesenchyme"].to_numpy(dtype=float)[idx]
                p["is_tumor"] = p["loki_tumor"] > TUMOR_THRESHOLD
                matched_ids = frame["component_id"].to_numpy()[idx] if "component_id" in frame else []
                entry = {
                    "component_id": p["component_id"],
                    "matched": ("nearest_overall" if overall
                                else (p["loki_comp"] or {}).get("component_name")),
                    "n": int(len(dist)),
                    "n_within_0.01_um": int((dist <= 0.01).sum()),
                    "n_within_0.25_um": int((dist <= 0.25).sum()),
                    "n_within_1_um": int((dist <= 1.0).sum()),
                    "median_um": jf(np.median(dist)),
                    "p95_um": jf(np.percentile(dist, 95)),
                    "max_um": jf(dist.max()),
                    "n_gt_15_um": int((dist > 15.0).sum()),
                    "n_tumor_spots": int(p["is_tumor"].sum()),
                    "fraction_tumor": jf(float(p["is_tumor"].mean())),
                }
                if overall:
                    vals, counts = np.unique(np.asarray(matched_ids), return_counts=True)
                    entry["nearest_overall_component_ids"] = {
                        str(int(v)) if str(v) != "None" else "None": int(c)
                        for v, c in zip(vals, counts)}
                by_comp.append(entry)
                for k, arr in (("dist", dist), ("spot", p["loki_spot"]),
                               ("tumor", p["loki_tumor"]),
                               ("immunity", p["loki_immunity"]),
                               ("mesenchyme", p["loki_mesenchyme"])):
                    pooled[k].append(arr)
        if pooled["dist"]:
            stpath_loki_dist = np.concatenate(pooled["dist"])
            stpath_loki_spot = np.concatenate(pooled["spot"])
            stpath_loki_tumor = np.concatenate(pooled["tumor"])
            stpath_loki_immunity = np.concatenate(pooled["immunity"])
            stpath_loki_mesenchyme = np.concatenate(pooled["mesenchyme"])
            stpath_is_tumor = stpath_loki_tumor > TUMOR_THRESHOLD
            dist = stpath_loki_dist
            mapping["stpath_to_loki"] = {
                "coordinate_space": stpath_coord_space,
                "n": int(len(dist)),
                "n_within_0.01_um": int(np.nansum(dist <= 0.01)),
                "n_within_0.25_um": int(np.nansum(dist <= 0.25)),
                "n_within_1_um": int(np.nansum(dist <= 1.0)),
                "median_um": jf(np.nanmedian(dist)),
                "p95_um": jf(np.nanpercentile(dist, 95)),
                "max_um": jf(np.nanmax(dist)),
                "n_gt_15_um": int(np.nansum(dist > 15.0)),
            }
            mapping["stpath_to_loki_by_component"] = by_comp
            log(f"[map] STPath->Loki ({len(by_comp)} component(s)): "
                f"median {np.nanmedian(dist):.4f} µm, max {np.nanmax(dist):.3f} µm, "
                f"exact<=0.01µm {int(np.nansum(dist <= 0.01))}/{len(dist)}")

    # ---- mapping STPath spots to ROSIE (for QC / per-spot column) ---------
    rosie_ki_at_stpath = None
    rosie_patch_at_stpath = None
    rosie_dist_at_stpath = None
    if stpath is not None and rosie is not None:
        ki_parts, patch_parts, dist_parts = [], [], []
        rosie_by_cid = {p["component_id"]: p for p in rosie["components"]
                        if p["component_id"] is not None}
        for p in stpath["components"]:
            n = int(p["stats"]["n_obs"])
            if p.get("coords_um") is None:
                ki_parts.append(np.full(n, np.nan))
                patch_parts.append(np.array([""] * n, dtype=object))
                dist_parts.append(np.full(n, np.nan))
                continue
            rp = rosie_by_cid.get(p["component_id"])
            if rp is not None:
                d, i = nearest_map(p["coords_um"], rp["coords_um"])
                ki_parts.append(rp["ki67"][i])
                patch_parts.append(np.asarray(rp["patch_ids"])[i])
            else:
                d, i = nearest_map(p["coords_um"], rosie["coords_um"])
                ki_parts.append(rosie["ki67"][i])
                patch_parts.append(np.asarray(rosie["patch_ids"])[i])
            dist_parts.append(d)
        rosie_ki_at_stpath = np.concatenate(ki_parts)
        rosie_patch_at_stpath = np.concatenate(patch_parts)
        rosie_dist_at_stpath = np.concatenate(dist_parts)

    # ---- mapping ROSIE patches to Loki (source µm, per component) ---------
    rosie_tumor_union = None
    rosie_tumor_nearest = None
    rosie_loki_dist = None
    if rosie is not None and loki is not None:
        pools = {k: [] for k in ("dist", "spot", "union", "nearest")}
        by_comp = []
        for p in rosie["components"]:
            n = int(p["n_patches"])
            frame, matched_comp, overall = _frame_for_mapping(p, loki)
            if frame is None or len(frame) == 0:
                p["loki_dist"] = np.full(n, np.nan)
                p["loki_spot"] = np.array([""] * n, dtype=object)
                p["tumor_union"] = np.zeros(n, dtype=bool)
                p["tumor_nearest"] = np.zeros(n, dtype=bool)
                by_comp.append({"component_id": p["component_id"],
                                "matched": "unavailable", "n": n})
            else:
                loki_um = frame[["x_um", "y_um"]].to_numpy(dtype=float)
                loki_tumor = frame["tumor"].to_numpy(dtype=float) > TUMOR_THRESHOLD
                d, i = nearest_map(p["coords_um"], loki_um)
                p["loki_dist"] = d
                p["loki_spot"] = frame["spot"].astype(str).to_numpy()[i]
                p["tumor_nearest"] = loki_tumor[i]

                patch_px = matched_comp.get("patch_size_px") if matched_comp else None
                if not patch_px:
                    patch_px = 112
                crop_mpp = matched_comp.get("crop_mpp") if matched_comp else None
                if isinstance(crop_mpp, (list, tuple)):
                    cmx, cmy = float(crop_mpp[0]), float(crop_mpp[1])
                elif crop_mpp is not None:
                    cmx = cmy = float(crop_mpp)
                else:
                    _, (cmx, cmy) = mpp_xy(p["metrics"])
                if cmx is None or cmy is None:
                    raise ValueError("cannot determine Loki crop mpp for containment test")
                half_x = float(patch_px) * cmx / 2.0
                half_y = float(patch_px) * cmy / 2.0
                p["tumor_union"] = union_containment_tumor(
                    p["coords_um"], loki_um, loki_tumor, half_x, half_y)
                by_comp.append({
                    "component_id": p["component_id"],
                    "matched": ("nearest_overall" if overall
                                else (matched_comp or {}).get("component_name")),
                    "n": int(len(d)),
                    "median_um": jf(np.median(d)),
                    "p95_um": jf(np.percentile(d, 95)),
                    "max_um": jf(d.max()),
                    "patch_size_px": int(patch_px),
                    "half_patch_um": [jf(half_x), jf(half_y)],
                    "fraction_tumor_union": jf(p["tumor_union"].mean()),
                    "fraction_tumor_nearest": jf(p["tumor_nearest"].mean()),
                    "agreement_union_nearest": jf(
                        (p["tumor_union"] == p["tumor_nearest"]).mean()),
                    "n_tumor_patches_union": int(p["tumor_union"].sum()),
                    "n_tumor_patches_nearest": int(p["tumor_nearest"].sum()),
                })
            for k, arr in (("dist", p["loki_dist"]), ("spot", p["loki_spot"]),
                           ("union", p["tumor_union"]),
                           ("nearest", p["tumor_nearest"])):
                pools[k].append(arr)
        if pools["dist"]:
            rosie_loki_dist = np.concatenate(pools["dist"])
            rosie_tumor_union = np.concatenate(pools["union"])
            rosie_tumor_nearest = np.concatenate(pools["nearest"])
            d = rosie_loki_dist
            mapping["rosie_to_loki"] = {
                "coordinate_space": "source_um",
                "n": int(len(d)),
                "median_um": jf(np.nanmedian(d)),
                "p95_um": jf(np.nanpercentile(d, 95)),
                "max_um": jf(np.nanmax(d)),
                "tumor_rule_primary": args.rosie_tumor_rule,
                "fraction_tumor_union": jf(rosie_tumor_union.mean()),
                "fraction_tumor_nearest": jf(rosie_tumor_nearest.mean()),
                "agreement_union_nearest": jf(
                    (rosie_tumor_union == rosie_tumor_nearest).mean()),
            }
            mapping["rosie_to_loki_by_component"] = by_comp
            log(f"[map] ROSIE->Loki ({len(by_comp)} component(s)): "
                f"median {np.nanmedian(d):.2f} µm; "
                f"tumor union={rosie_tumor_union.mean():.3f}, "
                f"nearest={rosie_tumor_nearest.mean():.3f}")

    # ---- scores -----------------------------------------------------------
    scores = {"S0": None, "S1": None, "S2": None}
    s1_components = {"steroid_median": None, "nitrogen_median": None}
    s1_alt_mean_of_medians = None
    s2_nearest = None
    not_estimable = {"S0": None, "S1": None, "S2": None}
    n_tumor_spots = None
    fraction_tumor = None
    n_tumor_patches_union = None
    n_tumor_patches_nearest = None
    n_spots_used = None
    n_patches_used = None
    use_all_spots = args.spot_set == "all"

    if stpath is not None:
        n_obs = int(stpath["stats"]["n_obs"])
        if stpath_is_tumor is not None:
            n_tumor_spots = int(stpath_is_tumor.sum())
            fraction_tumor = float(n_tumor_spots / len(stpath_is_tumor))

        if use_all_spots:
            # Whole-tissue mode: every retained spot of the selected component,
            # no Loki tumour filter and no minimum tumour count.
            spot_mask = np.ones(n_obs, dtype=bool)
            spot_shortfall = int(spot_mask.sum()) == 0
            spot_shortfall_msg = "no STPath spots available"
        else:
            spot_mask = stpath_is_tumor
            spot_shortfall = (stpath_is_tumor is not None
                              and n_tumor_spots < args.min_tumor_spots)
            spot_shortfall_msg = (f"only {n_tumor_spots} tumour spots; minimum is "
                                  f"{args.min_tumor_spots} (SAP 4.2-4.3)")

        if spot_mask is not None:
            n_spots_used = int(np.asarray(spot_mask, dtype=bool).sum())

        if spot_mask is None:
            not_estimable["S0"] = not_estimable["S1"] = "Loki/stpath mapping unavailable"
        elif spot_shortfall:
            not_estimable["S0"] = spot_shortfall_msg
            not_estimable["S1"] = spot_shortfall_msg
        else:
            g2m = aucell_arrays.get("G2M")
            if g2m is not None:
                val, n_used = nanmedian_or_none(g2m, spot_mask)
                scores["S0"] = val
                scores["S0_n_spots"] = n_used
            else:
                not_estimable["S0"] = "AUCell G2M not computed"

            steroid = aucell_arrays.get("SteroidBiosynthesis")
            nitrogen = aucell_arrays.get("NitrogenMetabolism")
            if steroid is not None and nitrogen is not None:
                st_med, st_n = nanmedian_or_none(steroid, spot_mask)
                ni_med, ni_n = nanmedian_or_none(nitrogen, spot_mask)
                s1_components = {
                    "steroid_median": st_med,
                    "nitrogen_median": ni_med,
                    "steroid_n_spots": st_n,
                    "nitrogen_n_spots": ni_n,
                }
                # locked SAP 4.3: per-spot mean, then median over selected spots.
                # The task-text alternative (mean of the two per-set medians) is
                # available with --s1-rule mean_of_medians and always reported.
                per_spot_mean = (steroid + nitrogen) / 2.0
                s1_per_spot_val, s1_n = nanmedian_or_none(per_spot_mean, spot_mask)
                if st_med is not None and ni_med is not None:
                    s1_alt_mean_of_medians = (st_med + ni_med) / 2.0
                if args.s1_rule == "mean_of_medians":
                    scores["S1"] = s1_alt_mean_of_medians
                    scores["S1_n_spots"] = s1_n
                else:
                    scores["S1"] = s1_per_spot_val
                    scores["S1_n_spots"] = s1_n
                scores["S1_per_spot_mean_median"] = s1_per_spot_val
                scores["S1_mean_of_medians"] = s1_alt_mean_of_medians
            else:
                not_estimable["S1"] = "AUCell Steroid/Nitrogen not computed"
    elif stpath is None:
        not_estimable["S0"] = not_estimable["S1"] = "STPath modality missing"

    if rosie is not None:
        n_rosie_patches = int(rosie["n_patches"])
        if rosie_tumor_union is not None:
            n_tumor_patches_union = int(rosie_tumor_union.sum())
            n_tumor_patches_nearest = int(rosie_tumor_nearest.sum())
        if use_all_spots:
            # Whole-tissue mode: every retained ROSIE patch of the component.
            patch_mask = np.ones(n_rosie_patches, dtype=bool)
        else:
            patch_mask = (rosie_tumor_union if args.rosie_tumor_rule == "union"
                          else rosie_tumor_nearest)
        if patch_mask is not None:
            n_patches_used = int(np.asarray(patch_mask, dtype=bool).sum())

        if patch_mask is None:
            not_estimable["S2"] = "ROSIE/Loki mapping unavailable"
        elif (not use_all_spots
              and n_tumor_patches_union < args.min_tumor_patches
              and args.rosie_tumor_rule == "union"):
            not_estimable["S2"] = (
                f"only {n_tumor_patches_union} tumour patches (union rule); "
                f"minimum is {args.min_tumor_patches} (SAP 4.4)"
            )
        elif not n_patches_used:
            not_estimable["S2"] = "no ROSIE patches available"
        else:
            val, n_used = nanmedian_or_none(rosie["ki67"], patch_mask)
            scores["S2"] = val
            scores["S2_n_patches"] = n_used
        if rosie_tumor_union is not None:
            val_n, n_used_n = nanmedian_or_none(rosie["ki67"], rosie_tumor_nearest)
            s2_nearest = val_n
            scores["S2_nearest_loki_n_patches"] = n_used_n
    elif rosie is None:
        not_estimable["S2"] = "ROSIE modality missing"

    # ---- per-spot table ---------------------------------------------------
    per_spot = None
    if stpath is not None:
        n_obs = int(stpath["stats"]["n_obs"])
        data = {
            "spot_id": stpath["source_obs_names"],
            "component_id": stpath["component_ids"],
            "aucell_G2M": aucell_arrays.get("G2M", np.full(n_obs, np.nan)),
            "aucell_SteroidBiosynthesis": aucell_arrays.get(
                "SteroidBiosynthesis", np.full(n_obs, np.nan)),
            "aucell_NitrogenMetabolism": aucell_arrays.get(
                "NitrogenMetabolism", np.full(n_obs, np.nan)),
        }
        if stpath_um is not None:
            data["x_um"] = stpath_um[:, 0]
            data["y_um"] = stpath_um[:, 1]
            data["coord_space"] = stpath_coord_space
        if stpath.get("coords_crop") is not None:
            data["x_crop_px"] = stpath["coords_crop"][:, 0]
            data["y_crop_px"] = stpath["coords_crop"][:, 1]
        if stpath.get("coords_level0") is not None:
            data["x_level0_px"] = stpath["coords_level0"][:, 0]
            data["y_level0_px"] = stpath["coords_level0"][:, 1]
        if stpath_loki_spot is not None:
            data.update({
                "loki_spot": stpath_loki_spot,
                "loki_dist_um": stpath_loki_dist,
                "loki_tumor": stpath_loki_tumor,
                "loki_immunity": stpath_loki_immunity,
                "loki_mesenchyme": stpath_loki_mesenchyme,
                "is_tumor": stpath_is_tumor.astype(int),
            })
        if rosie_ki_at_stpath is not None:
            data.update({
                "rosie_patch_id": rosie_patch_at_stpath,
                "rosie_dist_um": rosie_dist_at_stpath,
                "rosie_Ki67_nearest": rosie_ki_at_stpath,
            })
        # marker expression columns for QC
        gene_index = {str(g): i for i, g in enumerate(stpath["genes"])}
        for mname, symbols in MARKER_SETS.items():
            vals, present = mean_expression(stpath["X"], stpath["genes"], gene_index, symbols)
            if vals is not None:
                data[f"expr_{mname}_mean"] = vals
        if "MKI67" in gene_index:
            data["expr_MKI67"] = stpath["X"][:, gene_index["MKI67"]].astype(float)
        per_spot = pd.DataFrame(data)

    # ---- marker direction checks -----------------------------------------
    marker_checks = []
    if not args.no_marker_checks and stpath is not None:
        gene_index = {str(g): i for i, g in enumerate(stpath["genes"])}
        expr_prolif, _ = mean_expression(stpath["X"], stpath["genes"], gene_index,
                                         MARKER_SETS["proliferation"])
        expr_epi, _ = mean_expression(stpath["X"], stpath["genes"], gene_index,
                                      MARKER_SETS["epithelial"])
        expr_steroid, _ = mean_expression(stpath["X"], stpath["genes"], gene_index,
                                          MARKER_SETS["steroid"])
        expr_nitrogen, _ = mean_expression(stpath["X"], stpath["genes"], gene_index,
                                           MARKER_SETS["nitrogen"])
        g2m = aucell_arrays.get("G2M")
        steroid = aucell_arrays.get("SteroidBiosynthesis")
        nitrogen = aucell_arrays.get("NitrogenMetabolism")
        mki67 = stpath["X"][:, gene_index["MKI67"]].astype(float) if "MKI67" in gene_index else None

        if g2m is not None and expr_prolif is not None:
            marker_checks.append(spearman_check(
                "AUCell_G2M vs mean(proliferation markers)", g2m, expr_prolif,
                note="MKI67/TOP2A/CDK1/CCNB1/CCNB2/AURKA/AURKB"))
        if g2m is not None and mki67 is not None:
            marker_checks.append(spearman_check(
                "AUCell_G2M vs MKI67 expression", g2m, mki67))
        if steroid is not None and expr_steroid is not None:
            marker_checks.append(spearman_check(
                "AUCell_SteroidBiosynthesis vs mean(steroid biosynthesis markers)",
                steroid, expr_steroid,
                note="marker panel overlaps the gene set; partial circularity"))
        if nitrogen is not None and expr_nitrogen is not None:
            marker_checks.append(spearman_check(
                "AUCell_NitrogenMetabolism vs mean(nitrogen metabolism markers)",
                nitrogen, expr_nitrogen,
                note="marker panel overlaps the gene set; partial circularity"))
        if stpath_is_tumor is not None and expr_epi is not None:
            marker_checks.append(spearman_check(
                "Loki tumor label vs mean(epithelial markers)", stpath_is_tumor.astype(float),
                expr_epi, note="EPCAM/KRT8/KRT18/GATA3/ESR1/ERBB2"))
        if stpath_is_tumor is not None and g2m is not None:
            marker_checks.append(spearman_check(
                "Loki tumor label vs AUCell_G2M", stpath_is_tumor.astype(float), g2m))
        if rosie_ki_at_stpath is not None and g2m is not None:
            marker_checks.append(spearman_check(
                "AUCell_G2M vs nearest ROSIE Ki67", g2m, rosie_ki_at_stpath))
            marker_checks.append(spearman_check(
                "AUCell_G2M vs nearest ROSIE Ki67 (tumour spots only)", g2m,
                rosie_ki_at_stpath, mask=stpath_is_tumor))
        if rosie_ki_at_stpath is not None and mki67 is not None:
            marker_checks.append(spearman_check(
                "MKI67 expression vs nearest ROSIE Ki67", mki67, rosie_ki_at_stpath))
        if rosie_ki_at_stpath is not None and expr_epi is not None:
            marker_checks.append(spearman_check(
                "mean(epithelial markers) vs nearest ROSIE Ki67", expr_epi,
                rosie_ki_at_stpath))

    # ---- per-component QC -------------------------------------------------
    component_qc = []
    if stpath is not None or rosie is not None or loki is not None:
        loki_comps = loki["components"] if loki else []
        loki_by_cid = {c["component_id"]: c for c in loki_comps
                       if c.get("component_id") is not None}
        sp_by = ({p["component_id"]: p for p in stpath["components"]}
                 if stpath else {})
        ro_by = ({p["component_id"]: p for p in rosie["components"]}
                 if rosie else {})
        ordered = []
        for src in (sp_by, ro_by):
            for cid in src:
                if cid not in ordered:
                    ordered.append(cid)
        for c in loki_comps:
            cid = c.get("component_id")
            if cid not in ordered:
                # Legacy single-component model output (component_id None) is
                # already paired with the only Loki component above.
                if cid is not None and None in ordered and len(loki_comps) == 1:
                    continue
                ordered.append(cid)
        for cid in ordered:
            sp, ro = sp_by.get(cid), ro_by.get(cid)
            lk = loki_by_cid.get(cid)
            if lk is None and cid is None and len(loki_comps) == 1:
                lk = loki_comps[0]
            entry = {"component_id": cid}
            if lk is not None:
                n_lk = int(lk["n_spots"])
                entry["loki"] = {
                    "component_name": lk["component_name"],
                    "n_spots": n_lk,
                    "n_tumor_spots": int(lk["n_tumor_gt_0_5"]),
                    "fraction_tumor": jf(lk["n_tumor_gt_0_5"] / n_lk) if n_lk else None,
                }
            if sp is not None:
                n_sp = int(sp["stats"]["n_obs"])
                tumor = sp.get("is_tumor")
                entry["stpath"] = {
                    "name": sp["name"], "path": str(sp["path"]),
                    "n_spots": n_sp,
                    "n_tumor_spots": int(tumor.sum()) if tumor is not None else None,
                    "fraction_tumor": jf(float(tumor.mean()))
                    if tumor is not None else None,
                }
                if tumor is not None and stpath_is_tumor is not None:
                    # SAP 3.5 sensitivity: score each crop separately.
                    cmask = np.asarray(
                        [c == cid for c in stpath["component_ids"]], dtype=bool)
                    tm = cmask & np.asarray(stpath_is_tumor, dtype=bool)
                    g2m = aucell_arrays.get("G2M")
                    steroid = aucell_arrays.get("SteroidBiosynthesis")
                    nitrogen = aucell_arrays.get("NitrogenMetabolism")
                    if g2m is not None:
                        entry["stpath"]["S0_component"] = jf(
                            nanmedian_or_none(g2m, tm)[0])
                    if steroid is not None and nitrogen is not None:
                        entry["stpath"]["S1_component"] = jf(
                            nanmedian_or_none((steroid + nitrogen) / 2.0, tm)[0])
            if ro is not None:
                union = ro.get("tumor_union")
                entry["rosie"] = {
                    "name": ro["name"],
                    "n_patches": int(ro["n_patches"]),
                    "n_tumor_patches_union": int(union.sum()) if union is not None else None,
                    "fraction_tumor_patches_union": jf(float(union.mean()))
                    if union is not None else None,
                }
                if union is not None:
                    entry["rosie"]["S2_component"] = jf(
                        nanmedian_or_none(ro["ki67"], union)[0])
            component_qc.append(entry)

    # ---- distributions ----------------------------------------------------
    marker_summary = {
        "n_checks": len(marker_checks),
        "n_direction_ok": sum(1 for c in marker_checks if c.get("direction_ok") is True),
        "n_direction_fail": sum(1 for c in marker_checks if c.get("direction_ok") is not True),
        "n_significant_p05": sum(1 for c in marker_checks if c.get("significant_p05") is True),
        "all_direction_ok": (all(c.get("direction_ok") is True for c in marker_checks)
                             if marker_checks else None),
    }
    def dist_block(values, mask=None):
        if values is None:
            return dist_stats([])
        arr = np.asarray(values, dtype=float)
        if mask is not None:
            arr = arr[np.asarray(mask, dtype=bool)]
        return dist_stats(arr)

    score_distributions = {}
    if stpath is not None:
        for key in ("G2M", "SteroidBiosynthesis", "NitrogenMetabolism"):
            vals = aucell_arrays.get(key)
            if vals is not None:
                score_distributions[f"AUCell_{key}_all_spots"] = dist_block(vals)
                if stpath_is_tumor is not None:
                    score_distributions[f"AUCell_{key}_tumor_spots"] = dist_block(
                        vals, stpath_is_tumor)
        if ("SteroidBiosynthesis" in aucell_arrays and
                "NitrogenMetabolism" in aucell_arrays):
            per_spot_mean = (aucell_arrays["SteroidBiosynthesis"] +
                             aucell_arrays["NitrogenMetabolism"]) / 2.0
            score_distributions["S1_per_spot_mean_all_spots"] = dist_block(per_spot_mean)
            if stpath_is_tumor is not None:
                score_distributions["S1_per_spot_mean_tumor_spots"] = dist_block(
                    per_spot_mean, stpath_is_tumor)
    if rosie is not None:
        score_distributions["ROSIE_Ki67_all_patches"] = dist_block(rosie["ki67"])
        if rosie_tumor_union is not None:
            score_distributions["ROSIE_Ki67_tumor_patches_union"] = dist_block(
                rosie["ki67"], rosie_tumor_union)
            score_distributions["ROSIE_Ki67_tumor_patches_nearest"] = dist_block(
                rosie["ki67"], rosie_tumor_nearest)
        if rosie_ki_at_stpath is not None:
            score_distributions["ROSIE_Ki67_at_STPath_spots_nearest"] = dist_block(
                rosie_ki_at_stpath)
            if stpath_is_tumor is not None:
                score_distributions["ROSIE_Ki67_at_STPath_tumor_spots_nearest"] = dist_block(
                    rosie_ki_at_stpath, stpath_is_tumor)

    # ---- output -----------------------------------------------------------
    runtime_s = time.time() - t_start
    n_scores = sum(1 for k in ("S0", "S1", "S2") if scores[k] is not None)
    if n_scores == 0:
        status = "failed"
    elif errors:
        status = "partial"
    elif n_scores == 3 and all(v == "loaded" for v in modality_status.values()):
        status = "ok"
    else:
        status = "partial"

    provenance = {
        "script_version": SCRIPT_VERSION,
        "script_path": str(Path(__file__).resolve()),
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": __import__("scipy").__version__,
        "anndata": _package_version("anndata"),
        "pyscenic": _package_version("pyscenic"),
        "ctxcore": _package_version("ctxcore"),
        "aucell_implementation": "pyscenic.aucell 0.12.1",
        "auc_max_rank": "ceiling(0.05 * n_genes_in_predicted_panel)",
        "gene_set_matching": "exact, case-sensitive GMT row names (SAP 4.2-4.5)",
    }

    inputs = {}
    for label, p in (("stpath", stpath_path), ("rosie_csv", rosie_csv),
                     ("rosie_npz", rosie_npz)):
        if p is not None:
            try:
                inputs[label] = {
                    "path": str(p),
                    "size_bytes": int(os.path.getsize(p)),
                    "mtime": datetime.fromtimestamp(os.path.getmtime(p)).isoformat(),
                }
            except OSError:
                inputs[label] = {"path": str(p)}
    if stpath_entries:
        inputs["stpath_components"] = [
            {"component_id": e["component_id"], "path": str(e["path"])}
            for e in stpath_entries]
    if rosie_entries:
        inputs["rosie_components"] = [
            {"component_id": e["component_id"],
             "csv": str(e["csv"]) if e.get("csv") else None,
             "npz": str(e["npz"]) if e.get("npz") else None}
            for e in rosie_entries]
    if loki_components:
        inputs["loki_components"] = [
            {"name": c["name"], "csv": str(c["csv"]),
             "summary": str(c["summary"]) if c.get("summary") else None}
            for c in loki_components
        ]

    patient = {
        "slide_id": canonical,
        "script_version": SCRIPT_VERSION,
        "created_at": now_iso(),
        "status": status,
        "spot_set": args.spot_set,
        "S0": jf(scores["S0"]),
        "S1": jf(scores["S1"]),
        "S2": jf(scores["S2"]),
        "S1_rule": args.s1_rule,
        "S2_rule": args.rosie_tumor_rule,
        "S1_components": {
            "steroid_median": jf(s1_components.get("steroid_median")),
            "nitrogen_median": jf(s1_components.get("nitrogen_median")),
            "steroid_n_spots": s1_components.get("steroid_n_spots"),
            "nitrogen_n_spots": s1_components.get("nitrogen_n_spots"),
        },
        "S1_alt_mean_of_medians": jf(s1_alt_mean_of_medians),
        "S1_per_spot_mean_median": jf(scores.get("S1_per_spot_mean_median")),
        "S2_nearest_loki": jf(s2_nearest),
        "S2_n_patches": scores.get("S2_n_patches"),
        "S2_nearest_loki_n_patches": scores.get("S2_nearest_loki_n_patches"),
        "not_estimable": not_estimable,
        "n_components": len(component_qc),
        "components": component_qc,
        "n_spots": int(stpath["stats"]["n_obs"]) if stpath else None,
        "n_spots_used": n_spots_used,
        "n_tumor_spots": n_tumor_spots,
        "fraction_tumor": jf(fraction_tumor),
        "n_rosie_patches": int(rosie["n_patches"]) if rosie else None,
        "n_patches_used": n_patches_used,
        "n_tumor_patches_union": n_tumor_patches_union,
        "n_tumor_patches_nearest": n_tumor_patches_nearest,
        "modality_status": modality_status,
        "warnings": warnings,
        "runtime_s": jf(runtime_s),
        "inputs": inputs,
        "score_definitions": {
            "spot_set": args.spot_set,
            "S0": ("median over all STPath spots of AUCell Hallmark 'G2-M Checkpoint'"
                   if use_all_spots else
                   "median over tumour STPath spots of AUCell Hallmark 'G2-M Checkpoint'"),
            "S1": ("median over all STPath spots of per-spot mean(AUCell 'Steroid biosynthesis', AUCell 'Nitrogen metabolism')"
                   if use_all_spots else
                   "median over tumour STPath spots of per-spot mean(AUCell 'Steroid biosynthesis', AUCell 'Nitrogen metabolism')"),
            "S1_alt_mean_of_medians": "mean of the two per-set medians (task shorthand; not the locked SAP rule)",
            "S1_rule": args.s1_rule,
            "S2_rule": args.rosie_tumor_rule,
            "S2": ("median ROSIE Ki67 over all ROSIE patches of the selected component"
                   if use_all_spots else
                   "median ROSIE Ki67 over tumour patches (patch centre inside union of Loki tumor>0.5 patches of the same component)"),
            "S2_nearest_loki": "sensitivity: median ROSIE Ki67 over patches whose nearest Loki spot has tumor>0.5",
            "tumour_spot": "used by --spot-set tumor only: nearest Loki spot within the same component has tumor>0.5 (nearest overall if the component has no Loki output)",
            "pooling": "all retained crop components pooled at spot/patch level before the median (SAP 3.2/4)"
        },
    }

    qc = {
        "slide_id": canonical,
        "script_version": SCRIPT_VERSION,
        "created_at": now_iso(),
        "status": status,
        "spot_set": args.spot_set,
        "provenance": provenance,
        "inputs": inputs,
        "modality_status": modality_status,
        "gene_sets": aucell_infos,
        "aucell": aucell_meta,
        "geometry": {
            "stpath_metrics_json": str(stpath_path.parent / "metrics.json") if stpath_path else None,
            "stpath_crop_size": metrics.get("crop_size"),
            "stpath_crop_level0_x0y0": metrics.get("crop_level0_x0y0"),
            "stpath_crop_mpp": metrics.get("crop_mpp"),
            "stpath_level0_mpp": metrics.get("level0_mpp"),
            "stpath_coord_space": stpath_coord_space,
            "stpath_components": [
                {"component_id": p["component_id"],
                 "name": p["name"],
                 "metrics_json": str(p["path"].parent / "metrics.json"),
                 "crop_size": p["metrics"].get("crop_size"),
                 "crop_level0_x0y0": p["metrics"].get("crop_level0_x0y0"),
                 "crop_mpp": p["metrics"].get("crop_mpp")}
                for p in (stpath["components"] if stpath else [])],
            "rosie_components": [
                {"component_id": p["component_id"],
                 "name": p["name"],
                 "crop_size": p["metrics"].get("crop_size"),
                 "crop_mpp": p["metrics"].get("crop_mpp")}
                for p in (rosie["components"] if rosie else [])],
            "loki_components": loki["components"] if loki else [],
            "stpath_loki_component": stpath_loki_comp["component_name"] if stpath_loki_comp else None,
            "rosie_loki_component": rosie_loki_comp["component_name"] if rosie_loki_comp else None,
            "stpath_loki_components": [
                c.get("component_name") for c in stpath_loki_comps],
            "rosie_loki_components": [
                c.get("component_name") for c in rosie_loki_comps],
            "rosie_crop_size": rosie["geometry"] if rosie else None,
            "rosie_coord_space": rosie["coord_space"] if rosie else None,
        },
        "clipping": stpath["stats"] if stpath else None,
        "mapping": mapping,
        "components": component_qc,
        "counts": {
            "spot_set": args.spot_set,
            "n_spots": int(stpath["stats"]["n_obs"]) if stpath else None,
            "n_spots_used": n_spots_used,
            "n_tumor_spots": n_tumor_spots,
            "fraction_tumor": jf(fraction_tumor),
            "n_components": len(component_qc),
            "n_loki_spots_selected": int(sum(
                len(p["loki_frame"]) for p in (stpath["components"] if stpath else [])
                if p.get("loki_frame") is not None)) if stpath else None,
            "n_loki_tumor_selected": int(sum(
                int((p["loki_frame"]["tumor"] > TUMOR_THRESHOLD).sum())
                for p in (stpath["components"] if stpath else [])
                if p.get("loki_frame") is not None)) if stpath else None,
            "n_rosie_patches": int(rosie["n_patches"]) if rosie else None,
            "n_patches_used": n_patches_used,
            "n_tumor_patches_union": n_tumor_patches_union,
            "fraction_tumor_patches_union": jf(rosie_tumor_union.mean())
            if rosie_tumor_union is not None else None,
            "n_tumor_patches_nearest": n_tumor_patches_nearest,
            "fraction_tumor_patches_nearest": jf(rosie_tumor_nearest.mean())
            if rosie_tumor_nearest is not None else None,
        },
        "rosie_channel": {
            "required_exact_name": "Ki67",
            "found": bool(rosie and rosie.get("channel_name") == "Ki67"),
            "channel_name": rosie.get("channel_name") if rosie else None,
            "channel_index": rosie.get("channel_index") if rosie else None,
            "n_channels": rosie.get("n_channels") if rosie else None,
            "all_channels": rosie.get("proteins") if rosie else None,
            "csv_npz_consistency": rosie.get("csv_ki67_consistency") if rosie else None,
        },
        "scores": {
            "spot_set": args.spot_set,
            "S0": jf(scores["S0"]),
            "S1": jf(scores["S1"]),
            "S2": jf(scores["S2"]),
            "S1_rule": args.s1_rule,
            "S2_rule": args.rosie_tumor_rule,
            "S1_components": {
                "steroid_median": jf(s1_components.get("steroid_median")),
                "nitrogen_median": jf(s1_components.get("nitrogen_median")),
            },
            "S1_alt_mean_of_medians": jf(s1_alt_mean_of_medians),
            "S1_per_spot_mean_median": jf(scores.get("S1_per_spot_mean_median")),
            "S2_nearest_loki": jf(s2_nearest),
        },
        "score_distributions": score_distributions,
        "marker_checks": marker_checks,
        "marker_checks_summary": marker_summary,
        "checks": {
            "spot_set": args.spot_set,
            "n_spots_used": n_spots_used,
            "n_patches_used": n_patches_used,
            "all_present_scores_finite": all(
                jf(scores[k]) is not None for k in ("S0", "S1", "S2")
                if scores[k] is not None
            ),
            "S0_estimable": scores["S0"] is not None,
            "S1_estimable": scores["S1"] is not None,
            "S2_estimable": scores["S2"] is not None,
            "min_tumor_spots_met": (
                None if use_all_spots or n_tumor_spots is None
                else bool(n_tumor_spots >= args.min_tumor_spots)
            ),
            "min_tumor_patches_met": (
                None if use_all_spots or n_tumor_patches_union is None
                else bool(n_tumor_patches_union >= args.min_tumor_patches)
            ),
            "gene_set_hashes_match": (
                all(v.get("gmt_sha256_matches") for v in aucell_infos.values())
                if aucell_infos else None
            ),
            "rosie_ki67_channel_found": (
                bool(rosie and rosie.get("channel_name") == "Ki67") if rosie else None
            ),
            "warnings_count": len(warnings),
            "errors_count": len(errors),
        },
        "warnings": warnings,
        "errors": errors,
        "runtime_s": {
            "total": jf(runtime_s),
            "stpath_load": jf(sum(p["runtime_s"] for p in stpath["components"]))
            if stpath else None,
            "loki_load": jf(loki["runtime_s"]) if loki else None,
            "rosie_load": jf(sum(p["runtime_s"] for p in rosie["components"]))
            if rosie else None,
            "aucell": jf(aucell_meta.get("runtime_s")) if aucell_meta else None,
        },
        "peak_rss_gb": jf(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 ** 2)),
    }

    write_json_atomic(outdir / "patient_scores.json", patient)
    write_json_atomic(outdir / "qc.json", qc)
    if per_spot is not None and not args.no_per_spot:
        write_csv_atomic(outdir / "per_spot_scores.csv", per_spot)

    if args.summary_csv:
        row = {
            "slide_id": canonical,
            "status": status,
            "spot_set": args.spot_set,
            "S0": jf(scores["S0"]),
            "S1": jf(scores["S1"]),
            "S2": jf(scores["S2"]),
            "S1_steroid_median": jf(s1_components.get("steroid_median")),
            "S1_nitrogen_median": jf(s1_components.get("nitrogen_median")),
            "S1_alt_mean_of_medians": jf(s1_alt_mean_of_medians),
            "S1_rule": args.s1_rule,
            "S2_rule": args.rosie_tumor_rule,
            "S2_nearest_loki": jf(s2_nearest),
            "n_components": len(component_qc),
            "n_spots": int(stpath["stats"]["n_obs"]) if stpath else None,
            "n_spots_used": n_spots_used,
            "n_tumor_spots": n_tumor_spots,
            "fraction_tumor": jf(fraction_tumor),
            "n_rosie_patches": int(rosie["n_patches"]) if rosie else None,
            "n_patches_used": n_patches_used,
            "n_tumor_patches_union": n_tumor_patches_union,
            "n_tumor_patches_nearest": n_tumor_patches_nearest,
            "runtime_s": jf(runtime_s),
            "patient_json": str(outdir / "patient_scores.json"),
            "qc_json": str(outdir / "qc.json"),
        }
        try:
            update_summary_csv(Path(args.summary_csv), row)
        except Exception as exc:
            warnings.append(f"summary CSV update failed: {exc}")
            eprint(f"[summary] ERROR: {exc}")

    log(f"[done] {canonical}: status={status} S0={scores['S0']} S1={scores['S1']} "
        f"S2={scores['S2']} in {runtime_s:.1f}s")
    print(json.dumps({
        "slide_id": canonical,
        "status": status,
        "S0": jf(scores["S0"]),
        "S1": jf(scores["S1"]),
        "S2": jf(scores["S2"]),
        "outdir": str(outdir),
        "runtime_s": jf(runtime_s),
    }, ensure_ascii=False))
    return 0


def update_summary_csv(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new_row = pd.DataFrame([row])
    if path.is_file():
        df = pd.read_csv(path)
        df = df[df["slide_id"].astype(str) != str(row["slide_id"])]
        new_row = new_row.reindex(columns=df.columns)
    else:
        df = pd.DataFrame()
    import warnings as _warnings
    with _warnings.catch_warnings():
        _warnings.filterwarnings(
            "ignore", category=FutureWarning,
            message="The behavior of DataFrame concatenation.*",
        )
        df = pd.concat([df, new_row], ignore_index=True)
    if "slide_id" in df.columns:
        df = df.sort_values("slide_id", kind="stable").reset_index(drop=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        sys.exit(1)
