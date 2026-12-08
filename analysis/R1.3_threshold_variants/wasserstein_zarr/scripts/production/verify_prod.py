#!/usr/bin/env python
"""Verify every production EXPLORATORY geneXprotein_wa store.

Per sample and per threshold store:
  * zarr v2 schema diff vs the sample's production geneXprotein store
    (node set, shape/dtype/chunks/compressor/filters/fill/order, .zattrs);
    only obsp/connectivities|distances data/indices shape+chunks may differ,
    because the neighbour graph is recomputed from the v2 X;
  * AnnData layout from the store metadata: 55 obs columns, 53 var names,
    obsm/obsp/varm/uns key sets, X shape/dtype/chunks;
  * Vitessce keys: obs/var/X/obsm/spatial/obsm/segmentations, flat obs arrays,
    segmentations (n,k,2) float, spatial (n,2);
  * shared arrays (X, PCA, UMAP, X_hvg, spatial, segmentations, clusters)
    bit-identical across the four threshold stores and to the base store;
  * the 53 labels at each of t=0.1/0.3/0.5/0.7 exactly follow the README rule
    (float64 X, 1e-6 tolerance, directional subclass from the t=0.1 labels),
    and majority_class equals the recomputed per-spot majority;
  * threshold_stats.json internal checks.

Outputs:
  reports/production/verification/<sample>.json   one JSON per sample
  reports/production/verification_manifest.json   cohort manifest
  reports/production/cohort_manifest.csv          one row per sample

Usage:
  verify_prod.py [--workers 4] [--samples SAMPLE ...]
"""
import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import zarr

import prod_common as pc
import v2_common as vc
from schema_dump import node_meta, array_digest

STRUCT_FIELDS = ["shape", "dtype", "chunks", "compressor", "filters",
                 "fill_value", "order"]
SHARED_PATHS = ["X", "obsm/X_pca", "obsm/X_umap", "obsm/X_hvg",
                "obsm/spatial", "obsm/segmentations", "obs/clusters"]


def jd(a, b):
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def is_obsp_payload(path):
    return path.startswith("obsp/connectivities/") or path.startswith("obsp/distances/")


def schema_diff_meta(mo, mn, orig_store, new_store):
    out = {
        "orig_store": orig_store,
        "new_store": new_store,
        "nodes_compared": len(set(mo) & set(mn)),
        "only_orig": sorted(set(mo) - set(mn)),
        "only_new": sorted(set(mn) - set(mo)),
        "structural_differences": [],
        "allowed_obsp_differences": [],
    }
    for path in sorted(set(mo) & set(mn)):
        a, b = mo[path], mn[path]
        if a["kind"] != b["kind"]:
            out["structural_differences"].append(
                {"path": path, "field": "kind", "orig": a["kind"], "new": b["kind"]})
            continue
        for field in STRUCT_FIELDS:
            if field in a or field in b:
                if not jd(a.get(field), b.get(field)):
                    rec = {"path": path, "field": field,
                           "orig": a.get(field), "new": b.get(field)}
                    if is_obsp_payload(path) and field in ("shape", "chunks"):
                        out["allowed_obsp_differences"].append(rec)
                    else:
                        out["structural_differences"].append(rec)
        for meta in [".zattrs", ".zgroup"]:
            if not jd(a.get(meta), b.get(meta)):
                out["structural_differences"].append(
                    {"path": path, "field": meta, "orig": a.get(meta), "new": b.get(meta)})
    out["schema_pass"] = bool(
        not out["only_orig"] and not out["only_new"]
        and not out["structural_differences"])
    return out


def node(meta, path):
    return meta.get(path, {})


def _dtype_str(dtype):
    try:
        return np.dtype(dtype).str
    except Exception:
        return None


def verify_store_layout(store, meta, old_info, old_meta):
    """AnnData / Vitessce checks from zarr metadata without loading all arrays."""
    root = zarr.open_group(store, mode="r")
    obs_cols = sorted(root["obs"].keys())
    var_names = [str(x) for x in root["var/_index"][:]]
    obsm_keys = sorted(root["obsm"].keys())
    obsp_keys = sorted(root["obsp"].keys())
    varm_keys = sorted(root["varm"].keys())
    uns_keys = sorted(root["uns"].keys())

    xm = node(meta, "X")
    n = int(xm.get("shape", [0, 0])[0]) if xm.get("shape") else 0
    out = {
        "n_obs": n,
        "n_vars": int(xm.get("shape", [0, 0])[1]) if xm.get("shape") else 0,
        "obs_columns": obs_cols,
        "obs_columns_match_old": obs_cols == old_info["obs_columns"],
        "var_names_match_old": var_names == old_info["var_names"],
        "obsm_keys": obsm_keys,
        "obsp_keys": obsp_keys,
        "varm_keys": varm_keys,
        "uns_keys": uns_keys,
        "obsm_keys_match_old": obsm_keys == old_info["obsm_keys"],
        "obsp_keys_match_old": obsp_keys == old_info["obsp_keys"],
        "varm_keys_match_old": varm_keys == old_info["varm_keys"],
        "uns_keys_match_old": uns_keys == old_info["uns_keys"],
        "X_shape": list(xm.get("shape") or []),
        "X_dtype": xm.get("dtype"),
        "X_dtype_normalised": _dtype_str(xm.get("dtype")),
        "X_chunks": xm.get("chunks"),
        "X_shape_matches_old": list(xm.get("shape") or []) == old_info["X_shape"],
        "X_dtype_matches_old": _dtype_str(xm.get("dtype")) == old_info["X_dtype"],
        "X_chunks_matches_old": xm.get("chunks") == old_info["X_chunks"],
        "var_names": var_names,
    }
    for p in ["obsm/X_pca", "obsm/X_umap", "obsm/X_hvg", "obsm/spatial",
              "obsm/segmentations", "obs/clusters", "obs/majority_class"]:
        nd = node(meta, p)
        out[p.replace("/", "_") + "_shape"] = list(nd.get("shape") or [])
        out[p.replace("/", "_") + "_dtype"] = nd.get("dtype")

    # Vitessce strict-zarr requirements
    required = ["obs", "var", "X", "obsm/spatial", "obsm/segmentations"]
    missing = [p for p in required if p not in meta]
    flat_obs = all(("obs/" + c) in meta and meta["obs/" + c].get("kind") == "array"
                   for c in root["obs"].keys())
    seg = node(meta, "obsm/segmentations").get("shape") or []
    seg_dtype = node(meta, "obsm/segmentations").get("dtype")
    try:
        seg_is_float = np.issubdtype(np.dtype(seg_dtype), np.floating)
    except Exception:
        seg_is_float = False
    seg_ok = bool(len(seg) == 3 and seg[0] == n and seg[2] == 2 and seg_is_float)
    spatial = node(meta, "obsm/spatial").get("shape") or []
    out["vitessce"] = {
        "required_keys_present": len(missing) == 0,
        "missing_keys": missing,
        "obs_nodes_are_flat_arrays": bool(flat_obs),
        "segmentations_shape_n_k_2_float": seg_ok,
        "spatial_shape_n_2": bool(list(spatial) == [n, 2]),
        "feature_matrix_X_present": "X" in meta,
    }
    out["vitessce_pass"] = bool(
        out["vitessce"]["required_keys_present"]
        and out["vitessce"]["obs_nodes_are_flat_arrays"]
        and out["vitessce"]["segmentations_shape_n_k_2_float"]
        and out["vitessce"]["spatial_shape_n_2"]
        and n > 0)
    out["layout_pass"] = bool(
        out["obs_columns_match_old"] and out["var_names_match_old"]
        and out["obsm_keys_match_old"] and out["obsp_keys_match_old"]
        and out["varm_keys_match_old"] and out["uns_keys_match_old"]
        and out["X_shape_matches_old"] and out["X_dtype_matches_old"]
        and out["X_chunks_matches_old"])
    return out


def class_counts_fractions(labels, var_names):
    """Counts/fractions over all 53 pairs and the 52 valid pairs."""
    names = list(var_names)
    valid = np.ones(len(names), dtype=bool)
    if pc.vc.MISSING_PAIR in names:
        valid[names.index(pc.vc.MISSING_PAIR)] = False
    n, p = labels.shape
    nv = int(valid.sum())
    counts_all = {c: int((labels == c).sum()) for c in pc.vc.CLASSES5}
    counts_valid = {c: int((labels[:, valid] == c).sum()) for c in pc.vc.CLASSES5}
    return {
        "counts_all53": counts_all,
        "fractions_all53": {c: counts_all[c] / float(n * p) for c in pc.vc.CLASSES5},
        "counts_valid52": counts_valid,
        "fractions_valid52": {c: counts_valid[c] / float(n * nv) for c in pc.vc.CLASSES5},
        "n_valid_pairs": nv,
    }


def majority_stats(majority):
    n = len(majority)
    counts = {c: int((majority == c).sum()) for c in pc.vc.CLASSES5}
    return {"counts": counts,
            "fractions": {c: counts[c] / float(n) for c in pc.vc.CLASSES5},
            "n_spots": int(n)}


def read_label_matrix(store, label_cols):
    root = zarr.open_group(store, mode="r")
    return np.column_stack([np.asarray(root["obs/" + c][:]) for c in label_cols])


def read_majority(store):
    root = zarr.open_group(store, mode="r")
    return np.asarray(root["obs/majority_class"][:])


def verify_sample(sample):
    t0 = time.perf_counter()
    out = {"sample": sample, "status": "failed", "exploratory": True,
           "checks": {}, "stores": {}, "schema": {}, "labels": {}, "pass": {}}
    try:
        ok, reason = pc.is_complete(sample)
        if not ok:
            raise RuntimeError("incomplete output: %s" % reason)
        old_store = pc.old_store(sample)
        if not os.path.isdir(old_store):
            raise RuntimeError("missing old store: %s" % old_store)

        old_root = zarr.open_group(old_store, mode="r")
        old_info = {
            "obs_columns": sorted(old_root["obs"].keys()),
            "var_names": [str(x) for x in old_root["var/_index"][:]],
            "obsm_keys": sorted(old_root["obsm"].keys()),
            "obsp_keys": sorted(old_root["obsp"].keys()),
            "varm_keys": sorted(old_root["varm"].keys()),
            "uns_keys": sorted(old_root["uns"].keys()),
        }
        ox = old_root["X"]
        old_info["X_shape"] = list(ox.shape)
        old_info["X_dtype"] = np.dtype(ox.dtype).str
        old_info["X_chunks"] = list(ox.chunks)
        old_meta = node_meta(old_store)
        var_names = old_info["var_names"]
        label_cols = [v.replace("*", "_star_") for v in var_names]
        out["n_spots"] = int(ox.shape[0])
        out["n_vars"] = int(ox.shape[1])
        out["old_store"] = old_store

        # ---- schema + layout + digests for each threshold store ----
        digests = {}
        for t in pc.THRESHOLDS:
            key = "%g" % t
            store = pc.store_path(sample, t)
            meta = node_meta(store)
            sd = schema_diff_meta(old_meta, meta, old_store, store)
            layout = verify_store_layout(store, meta, old_info, old_meta)
            dg = {p: array_digest(store, p) for p in SHARED_PATHS}
            digests[key] = dg
            out["schema"][key] = sd
            out["stores"][key] = {
                "path": store,
                "bytes": pc.store_bytes(store),
                "layout": layout,
                "digests": dg,
            }
        # base store digest for X (if present)
        base = pc.base_store(sample)
        base_x_digest = array_digest(base, "X") if os.path.isdir(base) else None

        # ---- shared-array identity across stores (and vs base X) ----
        ident = {}
        for p in SHARED_PATHS:
            hashes = {digests["%g" % t][p].get("hash") for t in pc.THRESHOLDS}
            ident[p] = {"all_equal": len(hashes) == 1 and None not in hashes,
                        "hashes": sorted(hashes)}
        if base_x_digest is not None:
            ident["X"]["equals_base"] = bool(
                base_x_digest.get("hash") == digests["0.1"]["X"].get("hash"))
        out["value_identity"] = ident

        # ---- labels at all four thresholds ----
        X64 = np.asarray(zarr.open_array(os.path.join(
            pc.store_path(sample, 0.1), "X"), mode="r")[:], dtype=np.float64)
        base_u = read_label_matrix(pc.store_path(sample, 0.1), label_cols)
        base_maj = read_majority(pc.store_path(sample, 0.1))
        thr_stats = None
        try:
            with open(os.path.join(pc.out_dir(sample), "threshold_stats.json")) as f:
                thr_stats = json.load(f)
        except Exception:
            thr_stats = None

        for t in pc.THRESHOLDS:
            key = "%g" % t
            store = pc.store_path(sample, t)
            u = base_u if abs(t - 0.1) < 1e-12 else read_label_matrix(store, label_cols)
            maj = base_maj if abs(t - 0.1) < 1e-12 else read_majority(store)

            pos = X64 > (t + pc.vc.EPS)
            neg = X64 < (-t - pc.vc.EPS)
            nullmask = ~(pos | neg)
            mism_pos = int((u[pos] != pc.vc.POS).sum())
            mism_null = int((u[nullmask] != pc.vc.NULL).sum())
            if abs(t - 0.1) < 1e-12:
                mism_neg = int((~np.isin(u[neg], pc.vc.NEG_CLASSES)).sum())
                rule_note = "t=0.1: negative entries must be one of the three directional classes"
            else:
                mism_neg = int((u[neg] != base_u[neg]).sum())
                rule_note = "t>0.1: negative entries must equal the t=0.1 directional label"
            label_mism = mism_pos + mism_null + mism_neg

            maj_recomputed = pc.vc.majority_vote(pd.DataFrame(u, columns=var_names))
            maj_mism = int((np.asarray(maj, dtype=object) != maj_recomputed).sum())

            cc = class_counts_fractions(u, var_names)
            ms = majority_stats(maj)
            stats_match = None
            if thr_stats is not None and key in thr_stats.get("thresholds", {}):
                ls = thr_stats["thresholds"][key].get("label_stats", {})
                store_counts = ls.get("counts_all53")
                if store_counts is not None:
                    stats_match = bool(store_counts == cc["counts_all53"])
            out["labels"][key] = {
                "label_mismatch_vs_rule": label_mism,
                "mismatch_positive_entries": mism_pos,
                "mismatch_null_entries": mism_null,
                "mismatch_negative_entries": mism_neg,
                "rule_note": rule_note,
                "majority_mismatch_vs_recomputed": maj_mism,
                "class_stats": cc,
                "majority_stats": ms,
                "threshold_stats_counts_match": stats_match,
                "stored_label_dtype": str(u.dtype),
                "t01_labels_identical": bool(np.array_equal(u, base_u)),
            }
            del u
            if abs(t - 0.1) >= 1e-12:
                del maj

        # ---- verdicts ----
        out["pass"] = {
            "schema": bool(all(v["schema_pass"] for v in out["schema"].values())),
            "layout": bool(all(v["layout"]["layout_pass"] for v in out["stores"].values())),
            "vitessce": bool(all(v["layout"]["vitessce_pass"] for v in out["stores"].values())),
            "shared_arrays_identical": bool(all(v["all_equal"] for v in ident.values())),
            "label_rule": bool(all(v["label_mismatch_vs_rule"] == 0
                                   and v["majority_mismatch_vs_recomputed"] == 0
                                   for v in out["labels"].values())),
        }
        out["pass"]["all"] = bool(all(out["pass"].values()))
        out["checks"] = {
            "X_shape": [int(X64.shape[0]), int(X64.shape[1])],
            "X_shape_matches_old": bool(list(X64.shape) == old_info["X_shape"]),
            "all_four_stores_complete": True,
            "exploratory_status_present": os.path.exists(
                os.path.join(pc.out_dir(sample), "EXPLORATORY.txt")),
            "store_bytes_four": int(sum(s["bytes"] for s in out["stores"].values())),
        }
        if not out["checks"]["X_shape_matches_old"]:
            out["pass"]["all"] = False
        out["status"] = "ok" if out["pass"]["all"] else "failed"
        out["errors"] = [] if out["pass"]["all"] else [
            k for k, v in out["pass"].items() if not v]
    except Exception as e:
        out["status"] = "failed"
        out["error"] = "%s: %s" % (type(e).__name__, e)
        out["traceback"] = traceback.format_exc()
        out["pass"] = out.get("pass") or {}
        out["pass"]["all"] = False
    out["elapsed_s"] = time.perf_counter() - t0
    return out


def manifest_row(r):
    row = {
        "sample": r["sample"],
        "status": r["status"],
        "n_spots": r.get("n_spots"),
        "n_vars": r.get("n_vars"),
        "store_bytes": (r.get("checks") or {}).get("store_bytes_four"),
        "schema_pass": (r.get("pass") or {}).get("schema"),
        "layout_pass": (r.get("pass") or {}).get("layout"),
        "vitessce_pass": (r.get("pass") or {}).get("vitessce"),
        "shared_arrays_identical": (r.get("pass") or {}).get("shared_arrays_identical"),
        "label_rule_pass": (r.get("pass") or {}).get("label_rule"),
        "all_pass": (r.get("pass") or {}).get("all"),
        "errors": ";".join(r.get("errors") or []) if r.get("status") != "ok" else "",
        "error": r.get("error", ""),
    }
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--samples", nargs="*", default=None)
    args = ap.parse_args()
    pc.ensure_dirs()
    samples = args.samples or pc.all_samples()
    todo = []
    missing = []
    for s in samples:
        ok, _ = pc.is_complete(s)
        if ok:
            todo.append(s)
        else:
            missing.append(s)
    print("[verify] samples=%d complete=%d incomplete_skipped=%d workers=%d"
          % (len(samples), len(todo), len(missing), args.workers), flush=True)

    t0 = time.time()
    results = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(verify_sample, s): s for s in todo}
        done = 0
        for fut in as_completed(futures):
            s = futures[fut]
            try:
                r = fut.result()
            except Exception as e:
                r = {"sample": s, "status": "failed", "exploratory": True,
                     "error": "%s: %s" % (type(e).__name__, e),
                     "traceback": traceback.format_exc(), "pass": {"all": False}}
            results[s] = r
            pc.atomic_write_json(os.path.join(pc.VERIFICATION_DIR, s + ".json"), r)
            done += 1
            if r["status"] != "ok" or done % 25 == 0 or done == len(todo):
                print("[verify] %d/%d %s %s (%.1fs)"
                      % (done, len(todo), s, r["status"], r.get("elapsed_s", -1)),
                      flush=True)

    rows = [manifest_row(results[s]) for s in todo]
    df = pd.DataFrame(rows).sort_values("sample") if rows else pd.DataFrame()
    csv_path = os.path.join(pc.REPORTS, "cohort_manifest.csv")
    df.to_csv(csv_path, index=False)

    n_ok = int((df["status"] == "ok").sum()) if len(df) else 0
    n_failed = int((df["status"] != "ok").sum()) if len(df) else 0
    verdict = {
        "status": "EXPLORATORY - v2 morphology-W failed the pre-registered reliability gate",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_samples_requested": len(samples),
        "n_complete_verified": len(todo),
        "n_ok": n_ok,
        "n_failed": n_failed,
        "n_incomplete_skipped": len(missing),
        "incomplete_samples": missing,
        "n_spots_total": int(df["n_spots"].sum()) if len(df) else 0,
        "store_bytes_total": int(df["store_bytes"].fillna(0).sum()) if len(df) else 0,
        "pass_counts": {
            "schema": int(df["schema_pass"].fillna(False).sum()) if len(df) else 0,
            "layout": int(df["layout_pass"].fillna(False).sum()) if len(df) else 0,
            "vitessce": int(df["vitessce_pass"].fillna(False).sum()) if len(df) else 0,
            "shared_arrays_identical": int(
                df["shared_arrays_identical"].fillna(False).sum()) if len(df) else 0,
            "label_rule": int(df["label_rule_pass"].fillna(False).sum()) if len(df) else 0,
        },
        "failures": [
            {"sample": r["sample"], "errors": r.get("errors"),
             "error": r.get("error")}
            for r in results.values() if r["status"] != "ok"],
        "per_sample_json_dir": pc.VERIFICATION_DIR,
        "cohort_manifest_csv": csv_path,
        "wall_s": time.time() - t0,
    }
    pc.atomic_write_json(os.path.join(pc.REPORTS, "verification_manifest.json"), verdict)
    print(json.dumps(verdict, indent=1), flush=True)
    print("WROTE", csv_path, flush=True)
    return 0 if n_failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
