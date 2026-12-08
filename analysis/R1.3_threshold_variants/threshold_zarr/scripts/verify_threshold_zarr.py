#!/usr/bin/env python3
"""Verify threshold-specific geneXprotein zarr stores against the old store.

Checks, per sample and per threshold store:
  * node set / shapes / dtypes / chunks / compressors / attrs (schema diff)
  * byte identity for every file outside the 53 label arrays + majority_class
  * label recomputation from X (float64) using the documented rule
  * majority_class recomputation (pandas value_counts().idxmax())
  * t=0.1 label differences vs the old store (must be float32 boundary cells)
  * class fractions / non-Null calls at 0.3 / 0.5 / 0.7
  * AnnData.read_zarr and Vitessce-required keys

Usage:
  python verify_threshold_zarr.py --sample <uuid> \
      --old <.../geneXprotein/gene_protein_correlations.zarr> \
      --new-root <.../geneXprotein> \
      --json-out <reports/verify_<uuid>.json>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import warnings
from datetime import datetime, timezone

import anndata as ad
import numpy as np
import pandas as pd
import zarr

TOL = 1e-6
CLASS_POS = "Positive correlation"
CLASS_NULL = "Null correlation"
CLASS_NEG_OTHER = "Negative correlation (other)"
NEG_CLASSES = ("mRNA+ protein-", "mRNA- protein+", CLASS_NEG_OTHER)
LABEL_CLASSES = (CLASS_POS, "mRNA+ protein-", "mRNA- protein+", CLASS_NEG_OTHER, CLASS_NULL)
STORE_RE = re.compile(r"^gene_protein_correlations_(\d+\.\d+)\.zarr$")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def walk_files(root: str) -> dict:
    out = {}
    for dirpath, _dirnames, filenames in os.walk(root):
        for fn in filenames:
            full = os.path.join(dirpath, fn)
            rel = os.path.relpath(full, root)
            out[rel] = full
    return out


def read_json(path: str):
    with open(path) as fh:
        return json.load(fh)


def array_nodes(root: str) -> dict:
    nodes = {}
    for dirpath, _dirnames, filenames in os.walk(root):
        if ".zarray" in filenames:
            rel = os.path.relpath(dirpath, root).replace(os.sep, "/")
            rel = "." if rel == "." else rel
            z = read_json(os.path.join(dirpath, ".zarray"))
            attrs_path = os.path.join(dirpath, ".zattrs")
            attrs = read_json(attrs_path) if os.path.exists(attrs_path) else {}
            nodes[rel] = {
                "shape": z.get("shape"),
                "dtype": z.get("dtype"),
                "chunks": z.get("chunks"),
                "compressor": z.get("compressor"),
                "fill_value": z.get("fill_value"),
                "order": z.get("order"),
                "filters": z.get("filters"),
                "zarr_format": z.get("zarr_format"),
                "attrs": attrs,
            }
    return nodes


def group_nodes(root: str) -> dict:
    nodes = {}
    for dirpath, _dirnames, filenames in os.walk(root):
        if ".zgroup" in filenames or ".zattrs" in filenames:
            rel = os.path.relpath(dirpath, root).replace(os.sep, "/")
            rel = "." if rel == "." else rel
            zattrs_path = os.path.join(dirpath, ".zattrs")
            zgroup_path = os.path.join(dirpath, ".zgroup")
            nodes[rel] = {
                "zgroup": read_json(zgroup_path) if os.path.exists(zgroup_path) else None,
                "attrs": read_json(zattrs_path) if os.path.exists(zattrs_path) else {},
            }
    return nodes


def label_chunk_files(files: dict, label_cols, majority=True):
    prefixes = [f"obs/{c}/" for c in label_cols]
    if majority:
        prefixes.append("obs/majority_class/")
    out = {}
    for rel, full in files.items():
        for p in prefixes:
            if rel.startswith(p):
                base = os.path.basename(rel)
                if not base.startswith("."):
                    out[rel] = full
                break
    return out


def label_metadata_files(files: dict, label_cols, majority=True):
    prefixes = [f"obs/{c}/" for c in label_cols]
    if majority:
        prefixes.append("obs/majority_class/")
    out = {}
    for rel, full in files.items():
        for p in prefixes:
            if rel.startswith(p):
                base = os.path.basename(rel)
                if base.startswith("."):
                    out[rel] = full
                break
    return out


def compute_labels(x64: np.ndarray, old_labels: np.ndarray, t: float):
    pos = x64 > (t + TOL)
    neg = x64 < (-t - TOL)
    labels = np.full(x64.shape, CLASS_NULL, dtype="<U29")
    labels[pos] = CLASS_POS
    neg_lab = old_labels[neg]
    invalid = ~np.isin(neg_lab, NEG_CLASSES)
    n_invalid = int(invalid.sum())
    if n_invalid:
        neg_lab = np.where(invalid, CLASS_NEG_OTHER, neg_lab).astype("<U29")
    labels[neg] = neg_lab
    return labels, n_invalid


def majority_class(labels: np.ndarray) -> np.ndarray:
    df = pd.DataFrame(labels, copy=False)
    mc = df.apply(lambda row: row.value_counts().idxmax(), axis=1)
    return np.asarray(mc, dtype="<U29")


def class_counts(arr: np.ndarray) -> dict:
    u, c = np.unique(arr, return_counts=True)
    return {str(k): int(v) for k, v in zip(u, c)}


def frac(counts: dict, total: int) -> dict:
    return {k: (v / total if total else 0.0) for k, v in counts.items()}


def compare_arrays_schema(old_nodes, new_nodes):
    diffs = []
    for node in sorted(set(old_nodes) | set(new_nodes)):
        if node not in old_nodes:
            diffs.append({"node": node, "problem": "missing in old"})
            continue
        if node not in new_nodes:
            diffs.append({"node": node, "problem": "missing in new"})
            continue
        a, b = old_nodes[node], new_nodes[node]
        for key in ("shape", "dtype", "chunks", "compressor", "fill_value", "order", "filters", "zarr_format", "attrs"):
            if a[key] != b[key]:
                diffs.append({"node": node, "field": key, "old": a[key], "new": b[key]})
    return diffs


def verify_store(old_path: str, new_path: str, threshold: float, sample: str):
    res = {"sample": sample, "threshold": threshold, "new_path": new_path}
    go = zarr.open_group(old_path, mode="r")
    gn = zarr.open_group(new_path, mode="r")

    obs_cols = list(gn["obs"].attrs["column-order"])
    label_cols = [c for c in obs_cols if c not in ("majority_class", "clusters")]
    res["n_obs"] = int(gn["X"].shape[0])
    res["n_pairs"] = len(label_cols)

    # ---- 1. node set and file-byte diff ----
    old_files = walk_files(old_path)
    new_files = walk_files(new_path)
    old_set, new_set = set(old_files), set(new_files)
    res["node_set"] = {
        "old_files": len(old_set),
        "new_files": len(new_set),
        "missing_in_new": sorted(old_set - new_set)[:20],
        "extra_in_new": sorted(new_set - old_set)[:20],
        "identical": old_set == new_set,
    }

    old_label_chunks = label_chunk_files(old_files, label_cols)
    new_label_chunks = label_chunk_files(new_files, label_cols)
    old_label_meta = label_metadata_files(old_files, label_cols)
    new_label_meta = label_metadata_files(new_files, label_cols)

    byte_diffs = []
    files_compared = 0
    for rel in sorted((old_set & new_set) - set(old_label_chunks)):
        files_compared += 1
        h1 = sha256_file(old_files[rel])
        h2 = sha256_file(new_files[rel])
        if h1 != h2:
            byte_diffs.append(rel)
    res["nonlabel_byte_comparison"] = {
        "files_compared": files_compared,
        "n_different": len(byte_diffs),
        "different_files": byte_diffs[:20],
        "identical": len(byte_diffs) == 0,
    }

    label_meta_diffs = []
    for rel in sorted(set(old_label_meta) & set(new_label_meta)):
        if sha256_file(old_label_meta[rel]) != sha256_file(new_label_meta[rel]):
            label_meta_diffs.append(rel)
    res["label_metadata_comparison"] = {
        "files_compared": len(set(old_label_meta) & set(new_label_meta)),
        "n_different": len(label_meta_diffs),
        "different_files": label_meta_diffs[:20],
        "identical": len(label_meta_diffs) == 0,
    }
    res["label_chunk_files"] = {
        "old": len(old_label_chunks),
        "new": len(new_label_chunks),
        "changed_bytes": sum(
            1
            for rel in set(old_label_chunks) & set(new_label_chunks)
            if sha256_file(old_label_chunks[rel]) != sha256_file(new_label_chunks[rel])
        ),
    }

    # ---- 2. schema diff (arrays + groups) ----
    old_arrays = array_nodes(old_path)
    new_arrays = array_nodes(new_path)
    array_diffs = compare_arrays_schema(old_arrays, new_arrays)
    old_groups = group_nodes(old_path)
    new_groups = group_nodes(new_path)
    group_diffs = []
    for node in sorted(set(old_groups) | set(new_groups)):
        if old_groups.get(node, {}).get("attrs") != new_groups.get(node, {}).get("attrs"):
            group_diffs.append({"node": node, "old_attrs": old_groups.get(node, {}).get("attrs"),
                                "new_attrs": new_groups.get(node, {}).get("attrs")})
        if old_groups.get(node, {}).get("zgroup") != new_groups.get(node, {}).get("zgroup"):
            group_diffs.append({"node": node, "problem": "zgroup differs"})
    res["schema_diff"] = {
        "array_nodes_old": len(old_arrays),
        "array_nodes_new": len(new_arrays),
        "array_differences": array_diffs,
        "group_differences": group_diffs,
        "identical": not array_diffs and not group_diffs,
        "obs_column_order_identical": old_groups.get("obs", {}).get("attrs", {}).get("column-order")
        == new_groups.get("obs", {}).get("attrs", {}).get("column-order"),
        "var_column_order_identical": old_groups.get("var", {}).get("attrs", {}).get("column-order")
        == new_groups.get("var", {}).get("attrs", {}).get("column-order"),
        "obs_index_identical": old_groups.get("obs", {}).get("attrs", {}).get("_index")
        == new_groups.get("obs", {}).get("attrs", {}).get("_index"),
        "var_index_identical": old_groups.get("var", {}).get("attrs", {}).get("_index")
        == new_groups.get("var", {}).get("attrs", {}).get("_index"),
    }
    # array dtype summary by top-level group
    tops = {}
    for node, meta in new_arrays.items():
        top = node.split("/")[0]
        tops.setdefault(top, set()).add(str(meta["dtype"]))
    res["dtype_by_top_level"] = {k: sorted(v) for k, v in sorted(tops.items())}

    # ---- 3. value comparison for key arrays ----
    value_checks = {}
    for key in ["X", "obsm/spatial", "obsm/X_pca", "obsm/X_umap", "obsm/X_hvg",
                "obsm/segmentations", "var/_index", "obs/_index",
                "varm/PCs", "varp"]:
        try:
            a = go[key]
            b = gn[key]
            if isinstance(a, zarr.Group):
                value_checks[key] = {"group": True, "keys_identical": sorted(a.keys()) == sorted(b.keys())}
            else:
                same = bool(np.array_equal(a[:], b[:]))
                value_checks[key] = {"shape": list(a.shape), "dtype": str(a.dtype), "equal": same}
        except Exception as exc:
            value_checks[key] = {"error": str(exc)}
    for grp in ["obsp/distances", "obsp/connectivities"]:
        try:
            ok = True
            for part in ["data", "indices", "indptr"]:
                ok = ok and np.array_equal(go[f"{grp}/{part}"][:], gn[f"{grp}/{part}"][:])
            value_checks[grp] = {"csr_parts_equal": bool(ok)}
        except Exception as exc:
            value_checks[grp] = {"error": str(exc)}
    res["value_checks"] = value_checks

    # ---- 4. obs label dtypes / metadata ----
    label_schema = {}
    for col in label_cols + ["majority_class", "clusters"]:
        a = gn["obs"][col]
        label_schema[col] = {
            "dtype": str(a.dtype),
            "chunks": list(a.metadata.chunks),
            "shape": list(a.shape),
        }
    res["label_schema"] = {
        "n_label_columns": len(label_cols),
        "label_dtypes": sorted({v["dtype"] for k, v in label_schema.items() if k not in ("clusters",)}),
        "clusters_dtype": label_schema["clusters"]["dtype"],
        "chunks": sorted({tuple(v["chunks"]) for k, v in label_schema.items() if k not in ("clusters",)}),
    }

    # ---- 5. recompute labels and majority_class ----
    x_new = np.asarray(gn["X"][:], dtype=np.float64)
    old_labels = np.empty((x_new.shape[0], len(label_cols)), dtype="<U29")
    for j, col in enumerate(label_cols):
        old_labels[:, j] = np.asarray(go["obs"][col][:]).astype("<U29", copy=False)
    old_majority = np.asarray(go["obs/majority_class"][:]).astype("<U29", copy=False)

    expected, n_invalid = compute_labels(x_new, old_labels, threshold)
    got = np.empty_like(expected)
    for j, col in enumerate(label_cols):
        got[:, j] = np.asarray(gn["obs"][col][:]).astype("<U29", copy=False)
    n_label_mismatch = int((expected != got).sum())
    empty_labels = int((got == "").sum())
    bad_labels = int((~np.isin(got, LABEL_CLASSES)).sum())

    expected_mc = majority_class(expected)
    got_mc = np.asarray(gn["obs/majority_class"][:]).astype("<U29", copy=False)
    n_mc_mismatch = int((expected_mc != got_mc).sum())

    counts = class_counts(got.ravel())
    total = got.size
    non_null = int(total - counts.get(CLASS_NULL, 0))
    res["labels"] = {
        "recompute_mismatches": n_label_mismatch,
        "negative_direction_invalid": n_invalid,
        "empty_strings": empty_labels,
        "values_outside_vocabulary": bad_labels,
        "vocabulary": sorted(counts.keys()),
        "class_counts": counts,
        "class_fractions": frac(counts, total),
        "non_null_calls": non_null,
        "non_null_fraction": non_null / total if total else 0.0,
        "majority_class_recompute_mismatches": n_mc_mismatch,
        "majority_class_counts": class_counts(got_mc),
        "majority_class_fractions": frac(class_counts(got_mc), len(got_mc)),
    }

    # ---- 6. t=0.1 differences vs old ----
    if abs(threshold - 0.1) < 1e-9:
        diff = got != old_labels
        n_diff = int(diff.sum())
        diff_types = {}
        if n_diff:
            for o, n in zip(old_labels[diff], got[diff]):
                diff_types[f"{o} -> {n}"] = diff_types.get(f"{o} -> {n}", 0) + 1
        # boundary proof: every diff cell must satisfy ||r| - 0.1| <= TOL
        r_diff = np.abs(x_new[diff])
        boundary_ok = bool(np.all(np.abs(r_diff - 0.1) <= TOL)) if n_diff else True
        # every diff should be old non-Null -> Null
        all_to_null = bool(np.all(got[diff] == CLASS_NULL)) if n_diff else True
        mc_diff = int((got_mc != old_majority).sum())
        res["t01_comparison"] = {
            "label_mismatches": n_diff,
            "label_mismatch_fraction": n_diff / total if total else 0.0,
            "mismatch_types": diff_types,
            "all_mismatch_cells_at_float32_boundary": boundary_ok,
            "all_mismatches_became_null": all_to_null,
            "max_abs_r_minus_01": float(np.max(np.abs(r_diff - 0.1))) if n_diff else 0.0,
            "majority_class_mismatches": mc_diff,
            "majority_class_mismatch_fraction": mc_diff / len(got_mc) if len(got_mc) else 0.0,
        }

    # ---- 7. clusters unchanged ----
    res["clusters_equal"] = bool(np.array_equal(go["obs/clusters"][:], gn["obs/clusters"][:]))

    # ---- 8. AnnData read + Vitessce keys ----
    ad_info = {}
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            A = ad.read_zarr(new_path)
        ad_info = {
            "shape": list(A.shape),
            "obs_names_match": bool(np.array_equal(A.obs_names.to_numpy(), go["obs/_index"][:])),
            "var_names_match": bool(np.array_equal(A.var_names.to_numpy(), go["var/_index"][:])),
            "n_obs_columns": int(A.obs.shape[1]),
            "obsm_keys": sorted(A.obsm.keys()),
            "obsp_keys": sorted(A.obsp.keys()),
            "X_equal_old": bool(np.array_equal(A.X, go["X"][:])),
            "spatial_equal_old": bool(np.array_equal(np.asarray(A.obsm["spatial"]), go["obsm/spatial"][:])),
            "label_dtype_in_anndata": str(A.obs[label_cols[0]].dtype),
            "n_warnings": len(caught),
            "warning_types": sorted({w.category.__name__ for w in caught}),
        }
    except Exception as exc:
        ad_info = {"error": repr(exc)}
    res["anndata"] = ad_info

    vit = {}
    try:
        vit["obs_group"] = "obs" in gn
        vit["var_group"] = "var" in gn
        vit["obs_index"] = "obs/_index" in gn
        vit["var_index"] = "var/_index" in gn
        vit["X"] = "X" in gn
        vit["X_shape"] = list(gn["X"].shape)
        vit["obsm_spatial"] = "obsm/spatial" in gn
        vit["obsm_spatial_shape"] = list(gn["obsm/spatial"].shape) if "obsm/spatial" in gn else None
        spatial = gn["obsm/spatial"][:]
        vit["obsm_spatial_finite"] = bool(np.isfinite(spatial).all())
        vit["ok"] = all(bool(vit[k]) for k in ["obs_group", "var_group", "obs_index", "var_index", "X", "obsm_spatial", "obsm_spatial_finite"])
    except Exception as exc:
        vit = {"ok": False, "error": repr(exc)}
    res["vitessce"] = vit

    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", required=True)
    ap.add_argument("--old", required=True)
    ap.add_argument("--new-root", required=True, help="directory containing gene_protein_correlations_<t>.zarr")
    ap.add_argument("--json-out")
    args = ap.parse_args(argv)

    stores = []
    for name in sorted(os.listdir(args.new_root)):
        m = STORE_RE.match(name)
        if m:
            stores.append((float(m.group(1)), os.path.join(args.new_root, name)))
    stores.sort()
    if not stores:
        print(f"ERROR: no threshold stores under {args.new_root}", file=sys.stderr)
        return 2

    report = {
        "sample": args.sample,
        "old_store": args.old,
        "new_root": args.new_root,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "thresholds": [t for t, _ in stores],
        "stores": [],
    }
    for t, path in stores:
        print(f"[verify] {args.sample} t={t}: {path}", flush=True)
        report["stores"].append(verify_store(args.old, path, t, args.sample))

    if args.json_out:
        os.makedirs(os.path.dirname(args.json_out), exist_ok=True)
        with open(args.json_out, "w") as fh:
            json.dump(report, fh, indent=2)

    # concise console summary
    for s in report["stores"]:
        print(
            f"t={s['threshold']}: schema={'OK' if s['schema_diff']['identical'] else 'DIFF'} "
            f"nonlabel_bytes={'OK' if s['nonlabel_byte_comparison']['identical'] else 'DIFF'} "
            f"label_recompute_mm={s['labels']['recompute_mismatches']} "
            f"mc_mm={s['labels']['majority_class_recompute_mismatches']} "
            f"nonnull={s['labels']['non_null_calls']} "
            f"anndata={'OK' if 'error' not in s['anndata'] else 'ERR'} "
            f"vitessce={'OK' if s['vitessce'].get('ok') else 'ERR'}"
        )
        if "t01_comparison" in s:
            print(
                f"  t=0.1 vs old: label_mm={s['t01_comparison']['label_mismatches']} "
                f"types={s['t01_comparison']['mismatch_types']} "
                f"mc_mm={s['t01_comparison']['majority_class_mismatches']}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
