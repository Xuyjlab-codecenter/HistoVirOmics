#!/usr/bin/env python3
"""Audit node-set differences caused by stale orphan chunks in old stores.

The builder deletes label-array chunk files whose index is >= the number of
chunks implied by .zarray (zarr never reads them). Old Xenium-style stores can
carry such orphan chunks (e.g. 16 files for an 8-chunk array). This module
proves that every file present only in the old store is such an orphan, and
that the new store never adds files.
"""

from __future__ import annotations

import json
import math
import os


def walk_files(root: str) -> set[str]:
    out = set()
    for dirpath, _dirnames, filenames in os.walk(root):
        rel_dir = os.path.relpath(dirpath, root)
        for fn in filenames:
            rel = fn if rel_dir == "." else os.path.join(rel_dir, fn)
            out.add(rel.replace(os.sep, "/"))
    return out


def audit_stale_label_chunks(old_store: str, new_store: str) -> dict:
    old_files = walk_files(old_store)
    new_files = walk_files(new_store)
    extra = sorted(new_files - old_files)
    if extra:
        return {
            "ok": False,
            "reason": f"{len(extra)} file(s) exist only in new store: {extra[:5]}",
            "n_extra": len(extra),
        }
    missing = sorted(old_files - new_files)
    if not missing:
        return {"ok": True, "n_missing": 0, "n_stale_removed": 0}

    chunks_cache: dict[str, int] = {}
    bad = []
    for rel in missing:
        parts = rel.split("/")
        if len(parts) != 3 or parts[0] != "obs" or not parts[2].isdigit():
            bad.append((rel, "not an obs/<column>/<chunk> file"))
            continue
        col, idx_s = parts[1], parts[2]
        if col not in chunks_cache:
            zpath = os.path.join(old_store, "obs", col, ".zarray")
            if not os.path.isfile(zpath):
                bad.append((rel, "missing .zarray in old store"))
                continue
            try:
                with open(zpath) as fh:
                    z = json.load(fh)
                shape = z.get("shape") or [0]
                chunks = z.get("chunks") or [1]
                chunks_cache[col] = int(math.ceil(int(shape[0]) / int(chunks[0])))
            except Exception as exc:
                bad.append((rel, f"unreadable .zarray: {exc!r}"))
                continue
        nchunks = chunks_cache.get(col)
        if nchunks is None:
            bad.append((rel, "column metadata unavailable"))
            continue
        if int(idx_s) < nchunks:
            bad.append((rel, f"chunk index < required nchunks={nchunks}"))
    if bad:
        return {
            "ok": False,
            "reason": f"{len(bad)} file(s) missing from new store are required: {bad[:5]}",
            "n_missing": len(missing),
            "n_required_missing": len(bad),
        }
    return {
        "ok": True,
        "n_missing": len(missing),
        "n_stale_removed": len(missing),
        "note": "all files only in old store are label chunks beyond the array's live range",
    }
