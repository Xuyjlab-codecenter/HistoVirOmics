#!/usr/bin/env python
"""Schema diff for the Plan-A pilot: original lixue/geneXprotein vs *_wa.

Compares file names, zarr groups/arrays, shapes, dtypes, chunks, .zattrs,
obs/var order, CSV header, and HTML presence.  Value-level checks are reported
separately (X digests) and are expected to differ for the Wasserstein stores.

Usage:
  schema_diff.py STORE_ORIG STORE_NEW LABEL OUT_MD [--orig-side DIR] [--new-side DIR]
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
import zarr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from schema_dump import array_digest, node_meta


def jd(a, b):
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def diff_store(orig, new):
    mo, mn = node_meta(orig), node_meta(new)
    res = {"only_orig": sorted(set(mo) - set(mn)), "only_new": sorted(set(mn) - set(mo)),
           "differences": [], "same_nodes": 0}
    for path in sorted(set(mo) & set(mn)):
        a, b = mo[path], mn[path]
        if a["kind"] != b["kind"]:
            res["differences"].append({"path": path, "field": "kind", "orig": a["kind"], "new": b["kind"]})
            continue
        res["same_nodes"] += 1
        for field in ["shape", "dtype", "chunks", "compressor", "filters", "fill_value", "order"]:
            if field in a or field in b:
                if not jd(a.get(field), b.get(field)):
                    res["differences"].append({"path": path, "field": field,
                                               "orig": a.get(field), "new": b.get(field)})
        for meta in [".zattrs", ".zgroup"]:
            if not jd(a.get(meta), b.get(meta)):
                res["differences"].append({"path": path, "field": meta,
                                           "orig": a.get(meta), "new": b.get(meta)})
    return res


def index_info(store, path):
    a = zarr.open_array(os.path.join(store, path), mode="r")
    vals = [str(x) for x in a[:]]
    return {"n": len(vals),
            "hash": hashlib.md5("\x1f".join(vals).encode()).hexdigest(),
            "first5": vals[:5], "last5": vals[-5:]}


def value_digests(store):
    out = {}
    for p in ["X", "obs/clusters", "obsm/X_pca", "obsm/X_umap", "obsm/spatial", "obsm/segmentations",
              "obsm/X_hvg", "var/highly_variable"]:
        if not os.path.exists(os.path.join(store, p, ".zarray")):
            continue
        try:
            out[p] = array_digest(store, p)
        except Exception:
            pass
    return out


def side_info(side_dir):
    if not side_dir or not os.path.isdir(side_dir):
        return {}
    out = {}
    for f in sorted(os.listdir(side_dir)):
        if f.endswith(".zarr"):
            continue
        p = os.path.join(side_dir, f)
        entry = {"size": os.path.getsize(p)}
        if f.endswith(".csv"):
            with open(p, "rb") as fh:
                raw = fh.read(4096)
            entry["bom"] = raw.startswith(b"\xef\xbb\xbf")
            import pandas as pd
            df = pd.read_csv(p, nrows=3)
            with open(p, encoding="utf-8-sig") as fh:
                header = fh.readline().rstrip("\n").split(",")
            entry["header"] = header
            entry["n_rows"] = sum(1 for _ in open(p, encoding="utf-8-sig")) - 1
        out[f] = entry
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("orig_store")
    ap.add_argument("new_store")
    ap.add_argument("label")
    ap.add_argument("out_md")
    ap.add_argument("--orig-side")
    ap.add_argument("--new-side")
    ap.add_argument("--write-json")
    args = ap.parse_args()

    diff = diff_store(args.orig_store, args.new_store)
    idx = {}
    for p in ["obs/_index", "var/_index"]:
        try:
            idx[p] = {"orig": index_info(args.orig_store, p), "new": index_info(args.new_store, p)}
        except Exception as e:
            idx[p] = {"error": str(e)}
    vals = {"orig": value_digests(args.orig_store), "new": value_digests(args.new_store)}
    vcmp = {}
    for p in vals["orig"]:
        if p in vals["new"]:
            vcmp[p] = {"identical": vals["orig"][p].get("hash") == vals["new"][p].get("hash"),
                       "orig": vals["orig"][p], "new": vals["new"][p]}
    side = {"orig": side_info(args.orig_side), "new": side_info(args.new_side)}

    lines = [f"# Schema diff: {args.label}", ""]
    lines.append(f"- original store: `{args.orig_store}`")
    lines.append(f"- new store: `{args.new_store}`")
    lines.append(f"- nodes compared: {diff['same_nodes']}; only in original: {len(diff['only_orig'])}; only in new: {len(diff['only_new'])}")
    lines.append("")
    lines.append("## Node set")
    lines.append("")
    lines.append(f"- only in original: {diff['only_orig'] if diff['only_orig'] else 'none'}")
    lines.append(f"- only in new: {diff['only_new'] if diff['only_new'] else 'none'}")
    lines.append("")
    lines.append("## Shape/dtype/chunk/attrs differences")
    lines.append("")
    if diff["differences"]:
        lines.append("| path | field | original | new |")
        lines.append("|---|---|---|---|")
        for d in diff["differences"]:
            o = json.dumps(d["orig"]); n = json.dumps(d["new"])
            lines.append(f"| `{d['path']}` | {d['field']} | `{o[:200]}` | `{n[:200]}` |")
    else:
        lines.append("None: every common node matches on shape, dtype, chunks, compressor, filters, fill_value, order and .zattrs.")
    lines.append("")
    lines.append("## obs / var order")
    lines.append("")
    for p, v in idx.items():
        if "error" in v:
            lines.append(f"- `{p}`: error {v['error']}")
            continue
        same = v["orig"]["hash"] == v["new"]["hash"]
        lines.append(f"- `{p}`: n={v['orig']['n']} vs {v['new']['n']}, order identical: **{same}**; "
                     f"first5 orig={v['orig']['first5']} new={v['new']['first5']}")
    lines.append("")
    lines.append("## Value digests (expected to differ for Wasserstein stores)")
    lines.append("")
    if vcmp:
        lines.append("| array | identical |")
        lines.append("|---|---|")
        for p, v in vcmp.items():
            lines.append(f"| `{p}` | {v['identical']} |")
    lines.append("")
    lines.append("## Side files (CSV / HTML)")
    lines.append("")
    for f, v in side["orig"].items():
        nv = side["new"].get(f)
        if nv is None:
            lines.append(f"- `{f}`: present in original, **missing in new**")
        else:
            extra = ""
            if "header" in v:
                extra = f", header identical: {v['header'] == nv.get('header')}, rows {v['n_rows']} vs {nv.get('n_rows')}, BOM {v['bom']} vs {nv.get('bom')}"
            lines.append(f"- `{f}`: size {v['size']} vs {nv['size']}{extra}")
    for f in side["new"]:
        if f not in side["orig"]:
            lines.append(f"- `{f}`: **extra in new**, size {side['new'][f]['size']}")
    lines.append("")
    with open(args.out_md, "w") as fh:
        fh.write("\n".join(lines))

    payload = {"label": args.label, "diff": diff, "index": idx, "values": vcmp, "side": side}
    if args.write_json:
        with open(args.write_json, "w") as fh:
            json.dump(payload, fh, indent=1, default=str)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
