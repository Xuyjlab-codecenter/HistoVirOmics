#!/usr/bin/env python3
"""Extract per-slide resource counts for the HistoVirOmics resource-scale figure.

Scans every slide directory under /path/to/histoviriomics/slices (read-only) and writes
data/per_slide_counts.csv with columns:

    slide_id, spots, cells, pixels, spots_source, cells_source, pixels_source, complete

Definitions (per task specification):
  spots  = data rows (line count - 1 header row) of
           <slide>/histo/multi_region_spot_coords.csv;
           fallback <slide>/histo/multi_region_spot_weight.csv if the first
           file is missing or unreadable.
  cells  = data rows (line count - 1 header row) of the first sorted
           <slide>/cell/*_measurements.txt.
  pixels = shape[1] * shape[2] from <slide>/HE/*.zarr/0/.zarray
           (Zarr level-0 metadata; shape = [channels, y, x]).
  complete = TRUE only when spots, cells and pixels are all present and > 0.

A short log of missing/corrupt files is written to data/extract_counts.log.
Summary statistics (n, median, Q1, Q3, min, max, missing) are printed and
saved to results/summary_stats.json.

Nothing under /path/to/histoviriomics/slices is modified.
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = "/path/to/histoviriomics/slices"
WORKDIR = "/path/to/histoviriomics/analysis/resource_scale_density"
OUT_CSV = os.path.join(WORKDIR, "data", "per_slide_counts.csv")
LOG_PATH = os.path.join(WORKDIR, "data", "extract_counts.log")
STATS_PATH = os.path.join(WORKDIR, "results", "summary_stats.json")

EXPECTED_SLIDES = 1007
N_WORKERS = 8
CHUNK = 8 << 20  # 8 MiB binary read chunks for line counting

FIELDNAMES = [
    "slide_id", "spots", "cells", "pixels",
    "spots_source", "cells_source", "pixels_source", "complete",
]


def logical_line_count(path: str) -> int:
    """Count logical lines in a binary file, robust to a missing final newline."""
    n_newlines = 0
    last_byte = b"\n"
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(CHUNK)
            if not chunk:
                break
            n_newlines += chunk.count(b"\n")
            last_byte = chunk[-1:]
    return n_newlines + (0 if last_byte == b"\n" else 1)


def data_rows(path: str) -> int:
    """Data rows = line count minus one header row (never negative)."""
    return max(logical_line_count(path) - 1, 0)


def extract_spots(slide_dir: str, issues: list[tuple[str, str, str]]):
    """Return (count_or_None, source_filename)."""
    for fname in ("multi_region_spot_coords.csv", "multi_region_spot_weight.csv"):
        path = os.path.join(slide_dir, "histo", fname)
        if not os.path.isfile(path):
            issues.append(("MISSING", path, "spot file not found"))
            continue
        try:
            if os.path.getsize(path) == 0:
                issues.append(("CORRUPT", path, "zero-byte file"))
                continue
            n = data_rows(path)
            if n == 0:
                issues.append(("WARN", path, "header only, zero data rows"))
            return n, fname
        except OSError as exc:
            issues.append(("CORRUPT", path, f"unreadable: {exc}"))
    return None, ""


def extract_cells(slide_dir: str, issues: list[tuple[str, str, str]]):
    """Return (count_or_None, source_filename) using the first sorted measurements file."""
    cell_dir = os.path.join(slide_dir, "cell")
    if not os.path.isdir(cell_dir):
        issues.append(("MISSING", cell_dir, "cell directory not found"))
        return None, ""
    try:
        names = sorted(
            n for n in os.listdir(cell_dir)
            if n.endswith("_measurements.txt")
            and os.path.isfile(os.path.join(cell_dir, n))
        )
    except OSError as exc:
        issues.append(("CORRUPT", cell_dir, f"unreadable directory: {exc}"))
        return None, ""
    if not names:
        issues.append(("MISSING", os.path.join(cell_dir, "*_measurements.txt"),
                       "no measurements file"))
        return None, ""
    if len(names) > 1:
        issues.append(("WARN", cell_dir,
                       f"{len(names)} measurements files, using first sorted: {names[0]}"))
    fname = names[0]
    path = os.path.join(cell_dir, fname)
    try:
        if os.path.getsize(path) == 0:
            issues.append(("CORRUPT", path, "zero-byte file"))
            return None, ""
        n = data_rows(path)
        if n == 0:
            issues.append(("WARN", path, "header only, zero data rows"))
        return n, fname
    except OSError as exc:
        issues.append(("CORRUPT", path, f"unreadable: {exc}"))
        return None, ""


def extract_pixels(slide_dir: str, issues: list[tuple[str, str, str]]):
    """Return (pixels_or_None, source_relpath) from HE/*.zarr/0/.zarray."""
    he_dir = os.path.join(slide_dir, "HE")
    if not os.path.isdir(he_dir):
        issues.append(("MISSING", he_dir, "HE directory not found"))
        return None, ""
    try:
        zarrs = sorted(
            n for n in os.listdir(he_dir)
            if n.endswith(".zarr") and os.path.isdir(os.path.join(he_dir, n))
        )
    except OSError as exc:
        issues.append(("CORRUPT", he_dir, f"unreadable directory: {exc}"))
        return None, ""
    if not zarrs:
        issues.append(("MISSING", os.path.join(he_dir, "*.zarr"), "no zarr store"))
        return None, ""
    if len(zarrs) > 1:
        issues.append(("WARN", he_dir,
                       f"{len(zarrs)} zarr stores, using first sorted: {zarrs[0]}"))
    zarray = os.path.join(he_dir, zarrs[0], "0", ".zarray")
    if not os.path.isfile(zarray):
        issues.append(("MISSING", zarray, "level-0 .zarray not found"))
        return None, ""
    try:
        with open(zarray, "r", encoding="utf-8") as fh:
            meta = json.load(fh)
        shape = meta["shape"]
        if not isinstance(shape, list) or len(shape) != 3:
            raise ValueError(f"shape is not [channels, y, x]: {shape!r}")
        y, x = int(shape[1]), int(shape[2])
        if y <= 0 or x <= 0:
            raise ValueError(f"non-positive spatial shape: {shape!r}")
        rel = os.path.relpath(zarray, slide_dir)
        return y * x, rel
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        issues.append(("CORRUPT", zarray, f"unreadable zarray metadata: {exc}"))
        return None, ""


def extract_slide(slide_id: str):
    slide_dir = os.path.join(ROOT, slide_id)
    issues: list[tuple[str, str, str]] = []

    spots, spots_src = extract_spots(slide_dir, issues)
    cells, cells_src = extract_cells(slide_dir, issues)
    pixels, pixels_src = extract_pixels(slide_dir, issues)

    complete = all(v is not None and v > 0 for v in (spots, cells, pixels))
    row = {
        "slide_id": slide_id,
        "spots": spots,
        "cells": cells,
        "pixels": pixels,
        "spots_source": spots_src,
        "cells_source": cells_src,
        "pixels_source": pixels_src,
        "complete": "TRUE" if complete else "FALSE",
    }
    return row, issues


def summarize(rows: list[dict]) -> dict:
    import numpy as np

    stats = {}
    n_total = len(rows)
    for metric in ("spots", "cells", "pixels"):
        vals = [int(r[metric]) for r in rows if r[metric] != ""]
        arr = np.asarray(vals, dtype=np.int64)
        q1, med, q3 = np.percentile(arr, [25, 50, 75], method="linear")
        stats[metric] = {
            "n": int(arr.size),
            "missing": int(n_total - arr.size),
            "median": float(med),
            "q1": float(q1),
            "q3": float(q3),
            "min": int(arr.min()),
            "max": int(arr.max()),
        }
    return stats


def main() -> int:
    t0 = time.time()
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    os.makedirs(os.path.dirname(STATS_PATH), exist_ok=True)

    entries = sorted(os.scandir(ROOT), key=lambda e: e.name)
    slides = [e.name for e in entries if e.is_dir()]
    non_dirs = [e.name for e in entries if not e.is_dir()]

    print(f"Scanning {len(slides)} slide directories under {ROOT}")

    rows: list[dict] = []
    all_issues: list[tuple[str, str, str, str]] = []
    with ThreadPoolExecutor(max_workers=N_WORKERS) as pool:
        for row, issues in pool.map(extract_slide, slides):
            rows.append(row)
            all_issues.extend((row["slide_id"], cat, path, detail)
                              for cat, path, detail in issues)

    # Non-UUID directory labels are real slides in this dataset; note them.
    uuid_like = sum(
        1 for s in slides
        if len(s) == 36 and s[8] == "-" and s[13] == "-" and s[18] == "-" and s[23] == "-"
    )
    non_uuid = [s for s in slides if not (
        len(s) == 36 and s[8] == "-" and s[13] == "-" and s[18] == "-" and s[23] == "-"
    )]

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDNAMES, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            out = dict(row)
            for m in ("spots", "cells", "pixels"):
                out[m] = "" if row[m] is None else row[m]
            writer.writerow(out)

    complete_rows = [r for r in rows if r["complete"] == "TRUE"]
    stats = summarize(rows)

    with open(LOG_PATH, "w", encoding="utf-8") as fh:
        fh.write("HistoVirOmics per-slide count extraction log\n")
        fh.write(f"source_root: {ROOT}\n")
        fh.write(f"slides_scanned: {len(slides)} (expected {EXPECTED_SLIDES})\n")
        fh.write(f"uuid_named_dirs: {uuid_like}; non-uuid_named_dirs: {len(non_uuid)}\n")
        if non_uuid:
            fh.write("note: non-uuid directory labels present (treated as slides): "
                     + ", ".join(non_uuid[:10])
                     + (f" ... (+{len(non_uuid) - 10} more)" if len(non_uuid) > 10 else "")
                     + "\n")
        if non_dirs:
            fh.write("ignored non-directory entries: " + ", ".join(non_dirs) + "\n")
        if len(slides) != EXPECTED_SLIDES:
            fh.write(f"WARNING: found {len(slides)} slide directories, "
                     f"expected {EXPECTED_SLIDES}\n")
        fh.write(f"complete_slides: {len(complete_rows)} / {len(rows)}\n")
        for metric in ("spots", "cells", "pixels"):
            fh.write(f"{metric}_missing: {stats[metric]['missing']}\n")
        fh.write("\n# Missing / corrupt / warning records: slide_id | category | path | detail\n")
        if all_issues:
            for slide_id, cat, path, detail in all_issues:
                fh.write(f"{slide_id}\t{cat}\t{path}\t{detail}\n")
        else:
            fh.write("(none; all input files present and readable)\n")
        fh.write(f"\nelapsed_sec: {time.time() - t0:.1f}\n")

    with open(STATS_PATH, "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2)
        fh.write("\n")

    print(f"Wrote {OUT_CSV} ({len(rows)} rows)")
    print(f"Wrote {LOG_PATH} ({len(all_issues)} issue records)")
    print(f"Complete slides: {len(complete_rows)} / {len(rows)}")
    print(json.dumps(stats, indent=2))
    print(f"Elapsed: {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
