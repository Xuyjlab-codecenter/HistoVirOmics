#!/usr/bin/env python
"""Dump a zarr v2 AnnData store schema to JSON for diffing.

Captures every node (group/array), .zattrs, .zarray properties, and checksums of
the obs/var index and selected arrays, plus the top-level directory listing and
any non-zarr side files.
"""
import hashlib
import json
import os
import sys

import numpy as np
import zarr


def node_meta(store_path):
    nodes = {}
    store_path = os.path.abspath(store_path)
    for root, dirs, files in os.walk(store_path):
        rel = os.path.relpath(root, store_path)
        rel = "" if rel == "." else rel.replace(os.sep, "/")
        if ".zarray" in files:
            with open(os.path.join(root, ".zarray")) as f:
                za = json.load(f)
            nodes[rel] = {
                "kind": "array",
                "shape": za.get("shape"),
                "dtype": za.get("dtype"),
                "chunks": za.get("chunks"),
                "compressor": za.get("compressor"),
                "filters": za.get("filters"),
                "fill_value": za.get("fill_value"),
                "order": za.get("order"),
            }
        elif ".zgroup" in files:
            nodes[rel] = {"kind": "group"}
        else:
            continue
        for meta in (".zattrs", ".zgroup"):
            if meta in files:
                with open(os.path.join(root, meta)) as f:
                    nodes[rel][meta] = json.load(f)
    return nodes


def array_digest(store_path, path, max_bytes=None):
    try:
        a = zarr.open_array(os.path.join(store_path, path), mode="r")
        data = a[:]
    except Exception as e:
        return {"error": str(e)}
    flat = np.asarray(data).ravel()
    if flat.dtype == object:
        h = hashlib.md5("\x1f".join(map(str, flat)).encode("utf-8")).hexdigest()
    else:
        h = hashlib.md5(np.ascontiguousarray(flat).tobytes()).hexdigest()
    return {"hash": h, "n": int(flat.size), "dtype": str(flat.dtype)}


def main(store, out_json, side_dir=None):
    info = {
        "store": os.path.abspath(store),
        "nodes": node_meta(store),
        "index": {},
    }
    for p in ["obs/_index", "var/_index"]:
        try:
            a = zarr.open_array(os.path.join(store, p), mode="r")
            vals = [str(x) for x in a[:]]
            info["index"][p] = {
                "hash": hashlib.md5("\x1f".join(vals).encode("utf-8")).hexdigest(),
                "n": len(vals),
                "first5": vals[:5],
                "last5": vals[-5:],
                "sorted": vals == sorted(vals),
            }
        except Exception as e:
            info["index"][p] = {"error": str(e)}
    # digest a few load-bearing arrays
    arrays = {}
    for p in ["X", "obs/clusters", "obsm/spatial", "obsm/segmentations",
              "obsm/X_pca", "obsm/X_umap", "obsm/X_hvg", "var/highly_variable"]:
        if p in info["nodes"]:
            arrays[p] = array_digest(store, p)
    info["array_digests"] = arrays
    if side_dir:
        info["side_files"] = sorted(
            f for f in os.listdir(side_dir) if not f.endswith(".zarr")
        )
    with open(out_json, "w") as f:
        json.dump(info, f, indent=1, sort_keys=True)
    print(f"wrote {out_json}: {len(info['nodes'])} nodes")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
