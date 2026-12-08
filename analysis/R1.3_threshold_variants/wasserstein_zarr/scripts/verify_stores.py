#!/usr/bin/env python
"""Verify the exploratory v2 geneXprotein_wa stores and collect statistics.

Checks per sample:
  * schema diff vs the production geneXprotein store (zarr v2 node set, dtypes,
    chunks, compressors, filters, attrs);
  * AnnData readability and Vitessce-required keys;
  * X / PCA / UMAP / spatial / segmentations / clusters identity across the
    base store and the four threshold stores;
  * every stored label and majority_class recomputed from X under the README
    threshold rule;
  * class fractions and majority-class fractions at each threshold;
  * agreement with the Euclidean production labels under the same rule.

Outputs (statistics/):
  schema_diff.json, verification.json, threshold_class_fractions.csv,
  majority_fractions.csv, euclid_vs_wa.csv, verification_summary.json

Usage:
  verify_stores.py [--samples SAMPLE ...]
"""
import argparse
import hashlib
import json
import os
import sys

import anndata as ad
import numpy as np
import pandas as pd
import zarr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v2_common as vc
from schema_dump import node_meta, array_digest

WORKSPACE = vc.WORKSPACE
SLICES = vc.SLICES
STATS_DIR = os.path.join(WORKSPACE, "statistics")

SAMPLES = [
    "0f71fe6d-ffbd-489d-a378-e4d73057f828",
    "5a8b25d2-c646-40aa-b9c7-f87de4a4757d",
]

STRUCT_FIELDS = ["shape", "dtype", "chunks", "compressor", "filters",
                 "fill_value", "order"]


def jd(a, b):
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def is_obsp_payload(path):
    return path.startswith("obsp/connectivities/") or path.startswith("obsp/distances/")


def schema_diff(orig_store, new_store):
    mo, mn = node_meta(orig_store), node_meta(new_store)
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
                    {"path": path, "field": meta,
                     "orig": a.get(meta), "new": b.get(meta)})
    out["schema_pass"] = bool(
        not out["only_orig"] and not out["only_new"]
        and not out["structural_differences"])
    return out


def index_info(store, path):
    a = zarr.open_array(os.path.join(store, path), mode="r")
    vals = [str(x) for x in a[:]]
    return {"n": len(vals),
            "hash": hashlib.md5("\x1f".join(vals).encode()).hexdigest(),
            "first5": vals[:5], "last5": vals[-5:]}


def check_anndata_vitessce(store, old_store):
    result = {}
    old = ad.read_zarr(old_store)
    a = ad.read_zarr(store)
    n = a.n_obs
    result["n_obs"] = int(n)
    result["n_vars"] = int(a.n_vars)
    result["obs_columns"] = list(map(str, a.obs.columns))
    result["obs_columns_match_old"] = bool(result["obs_columns"] == list(map(str, old.obs.columns)))
    result["var_names_match_old"] = bool(list(a.var_names) == list(old.var_names))
    result["obsm_keys"] = list(a.obsm.keys())
    result["obsp_keys"] = list(a.obsp.keys())
    result["varm_keys"] = list(a.varm.keys())
    result["uns_keys"] = list(a.uns.keys())
    result["obsm_keys_match_old"] = bool(set(a.obsm.keys()) == set(old.obsm.keys()))
    result["obsp_keys_match_old"] = bool(set(a.obsp.keys()) == set(old.obsp.keys()))
    result["varm_keys_match_old"] = bool(set(a.varm.keys()) == set(old.varm.keys()))
    result["uns_keys_match_old"] = bool(set(a.uns.keys()) == set(old.uns.keys()))
    result["X_shape"] = list(a.X.shape)
    result["X_dtype"] = str(a.X.dtype)
    result["X_chunks"] = list(zarr.open_array(os.path.join(store, "X"), mode="r").chunks)
    result["X_pca_shape"] = list(a.obsm["X_pca"].shape)
    result["X_umap_shape"] = list(a.obsm["X_umap"].shape)
    result["X_hvg_shape"] = list(a.obsm["X_hvg"].shape)
    result["spatial_shape"] = list(a.obsm["spatial"].shape)
    result["segmentations_shape"] = list(a.obsm["segmentations"].shape)
    result["segmentations_dtype"] = str(a.obsm["segmentations"].dtype)
    result["clusters_dtype"] = str(a.obs["clusters"].dtype)

    # Vitessce strict-zarr: obs/var/X/obsm/spatial, flat obs nodes, segs (n,k,2)
    root = zarr.open_group(store, mode="r")
    required = ["obs", "var", "X", "obsm", "obsm/spatial", "obsm/segmentations"]
    missing = [p for p in required if p not in root]
    flat_obs = True
    obs_group = root["obs"]
    for child in obs_group.keys():
        if ".zarray" not in os.listdir(os.path.join(store, "obs", child)):
            flat_obs = False
    seg_ok = bool(a.obsm["segmentations"].ndim == 3
                  and a.obsm["segmentations"].shape[0] == n
                  and a.obsm["segmentations"].shape[2] == 2
                  and np.issubdtype(a.obsm["segmentations"].dtype, np.floating))
    result["vitessce"] = {
        "required_keys_present": len(missing) == 0,
        "missing_keys": missing,
        "obs_nodes_are_flat_arrays": bool(flat_obs),
        "segmentations_shape_n_k_2_float": seg_ok,
        "spatial_shape_n_2": bool(a.obsm["spatial"].shape == (n, 2)),
        "feature_matrix_X_present": "X" in root,
    }
    result["vitessce_pass"] = bool(
        result["vitessce"]["required_keys_present"]
        and result["vitessce"]["obs_nodes_are_flat_arrays"]
        and result["vitessce"]["segmentations_shape_n_k_2_float"]
        and result["vitessce"]["spatial_shape_n_2"])
    result["read_ok"] = True
    return result


def digests(store):
    out = {}
    for p in ["X", "obsm/X_pca", "obsm/X_umap", "obsm/X_hvg",
              "obsm/spatial", "obsm/segmentations", "obs/clusters"]:
        out[p] = array_digest(store, p)
    return out


def read_labels(store, var_names):
    root = zarr.open_group(store, mode="r")
    cols = [v.replace("*", "_star_") for v in var_names]
    labels = np.column_stack([np.asarray(root["obs/" + c][:], dtype=object) for c in cols])
    majority = np.asarray(root["obs/majority_class"][:], dtype=object)
    return labels, majority


def majority_from_labels(labels, var_names):
    return vc.majority_vote(pd.DataFrame(labels, columns=var_names))


def verify_sample(sample):
    work_dir = os.path.join(WORKSPACE, "work", sample)
    base_store = os.path.join(work_dir, "base", "gene_protein_correlations.zarr")
    old_store = os.path.join(SLICES, sample, "geneXprotein", "gene_protein_correlations.zarr")
    pilot_dir = os.path.join(WORKSPACE, "pilot", sample, "geneXprotein_wa")
    with open(os.path.join(base_store.replace("gene_protein_correlations.zarr", ""), "run_stats.json")) as f:
        base_stats = json.load(f)
    var_names = None

    stores = [("base", base_store)]
    for t in vc.THRESHOLDS:
        stores.append(("%g" % t, os.path.join(
            pilot_dir, "gene_protein_correlations_wa_%s.zarr" % ("%g" % t))))

    out = {"sample": sample, "old_store": old_store, "stores": {},
           "checks": {}, "schema_diff": {}, "value_identity": {}}

    # old store read
    old = ad.read_zarr(old_store)
    old_var = [str(x) for x in old.var_names]
    var_names = old_var

    base_digests = None
    base_labels = None
    base_majority = None
    X64 = None
    for label, store in stores:
        if not os.path.exists(store):
            out["stores"][label] = {"missing": True, "path": store}
            continue
        sd = schema_diff(old_store, store)
        adcheck = check_anndata_vitessce(store, old_store)
        dg = digests(store)
        out["schema_diff"][label] = sd
        out["stores"][label] = {
            "path": store,
            "bytes": vc.store_bytes(store),
            "anndata": adcheck,
            "digests": dg,
        }
        if label == "base":
            base_digests = dg
            X64 = np.asarray(zarr.open_array(os.path.join(store, "X"), mode="r")[:],
                             dtype=np.float64)
            base_labels, base_majority = read_labels(store, var_names)
            base_codes = vc.encode_labels(base_labels)
            out["checks"]["base_t01_labels_match_rule"] = None  # checked below
            out["checks"]["base_label_counts"] = {
                c: int((base_codes == i).sum()) for i, c in enumerate(vc.CLASSES5)}
        else:
            # identity of shared arrays vs base
            ident = {}
            for p, dv in dg.items():
                ident[p] = (dv.get("hash") == base_digests[p].get("hash"))
            out["value_identity"][label] = ident

            # ---- verify stored labels against the README rule from X ----
            labels, majority = read_labels(store, var_names)
            codes = vc.encode_labels(labels)
            t = float(label)
            expected = np.full(codes.shape, 1, dtype=np.int8)
            pos = X64 > (t + vc.EPS)
            neg = X64 < (-t - vc.EPS)
            expected[pos] = 0
            expected[neg] = base_codes[neg]
            mism = int((codes != expected).sum())
            maj_recomputed = majority_from_labels(labels, var_names)
            maj_mism = int((majority != maj_recomputed).sum())
            out["checks"]["threshold_%s" % label] = {
                "label_mismatch_vs_rule": mism,
                "majority_mismatch_vs_recomputed": maj_mism,
                "labels_identical_to_base": bool(np.array_equal(labels, base_labels)),
                "majority_identical_to_base": bool(np.array_equal(majority, base_majority)),
                "pair_agreement_vs_base": float((labels == base_labels).mean()),
                "majority_agreement_vs_base": float((majority == base_majority).mean()),
                "X_identical_to_base": bool(out["value_identity"][label]["X"]),
                "PCA_identical_to_base": bool(out["value_identity"][label]["obsm/X_pca"]),
                "UMAP_identical_to_base": bool(out["value_identity"][label]["obsm/X_umap"]),
                "spatial_identical_to_base": bool(out["value_identity"][label]["obsm/spatial"]),
                "segmentations_identical_to_base": bool(
                    out["value_identity"][label]["obsm/segmentations"]),
                "clusters_identical_to_base": bool(out["value_identity"][label]["obs/clusters"]),
            }

    # base labels themselves must satisfy the rule at t=0.1
    expected = np.full(base_codes.shape, 1, dtype=np.int8)
    expected[X64 > 0.1 + vc.EPS] = 0
    # directional codes at -0.1-eps are exactly the base directional labels
    neg = X64 < -0.1 - vc.EPS
    expected[neg] = base_codes[neg]
    out["checks"]["base_t01_labels_match_rule"] = bool((base_codes == expected).all())
    out["checks"]["base_majority_matches_recomputed"] = bool(
        np.array_equal(base_majority, majority_from_labels(base_labels, var_names)))

    out["schema_pass"] = bool(all(
        s.get("schema_pass", False) for s in out["schema_diff"].values()))
    out["anndata_pass"] = bool(all(
        s["anndata"]["read_ok"] and s["anndata"]["obs_columns_match_old"]
        and s["anndata"]["var_names_match_old"]
        and s["anndata"]["obsm_keys_match_old"]
        and s["anndata"]["obsp_keys_match_old"]
        and s["anndata"]["varm_keys_match_old"]
        and s["anndata"]["uns_keys_match_old"]
        for s in out["stores"].values() if not s.get("missing")))
    out["vitessce_pass"] = bool(all(
        s["anndata"]["vitessce_pass"] for s in out["stores"].values()
        if not s.get("missing")))
    out["value_identity_pass"] = bool(all(
        all(v.values()) for v in out["value_identity"].values()))
    out["label_rule_pass"] = bool(
        out["checks"]["base_t01_labels_match_rule"]
        and all(v["label_mismatch_vs_rule"] == 0
                and v["majority_mismatch_vs_recomputed"] == 0
                for k, v in out["checks"].items() if k.startswith("threshold_")))
    return out


def euclid_vs_wa(sample, var_names):
    """Compare the WA threshold labels with Euclidean production labels under
    the same README rule."""
    old_store = os.path.join(SLICES, sample, "geneXprotein", "gene_protein_correlations.zarr")
    root = zarr.open_group(old_store, mode="r")
    Xe = np.asarray(root["X"][:], dtype=np.float64)
    old_labels, old_majority = read_labels(old_store, var_names)
    old_codes = vc.encode_labels(old_labels)
    rows = []
    for t in vc.THRESHOLDS:
        tstore = os.path.join(WORKSPACE, "pilot", sample, "geneXprotein_wa",
                              "gene_protein_correlations_wa_%s.zarr" % ("%g" % t))
        wa_labels, wa_majority = read_labels(tstore, var_names)
        wa_codes = vc.encode_labels(wa_labels)
        # Euclidean rule at t, with directional subclass from old t=0.1 labels
        ec = np.full(old_codes.shape, 1, dtype=np.int8)
        pos = Xe > (t + vc.EPS)
        neg = Xe < (-t - vc.EPS)
        ec[pos] = 0
        ec[neg] = old_codes[neg]
        e_labels = np.empty(ec.shape, dtype=object)
        for i, c in enumerate(vc.CLASSES5):
            e_labels[ec == i] = c
        e_majority = majority_from_labels(e_labels, var_names)
        stats = vc.label_stats(e_labels, var_names)
        rows.append({
            "sample": sample,
            "threshold": float(t),
            "euclid_positive_fraction_valid52":
                stats["fractions_valid52"][vc.POS],
            "euclid_null_fraction_valid52":
                stats["fractions_valid52"][vc.NULL],
            "wa_positive_fraction_valid52":
                vc.label_stats(wa_labels, var_names)["fractions_valid52"][vc.POS],
            "wa_null_fraction_valid52":
                vc.label_stats(wa_labels, var_names)["fractions_valid52"][vc.NULL],
            "pair_label_agreement_wa_vs_euclid": float((wa_labels == e_labels).mean()),
            "majority_agreement_wa_vs_euclid": float((wa_majority == e_majority).mean()),
            "euclid_majority_fractions": vc.majority_stats(e_majority)["fractions"],
            "wa_majority_fractions": vc.majority_stats(wa_majority)["fractions"],
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", nargs="*", default=SAMPLES)
    args = ap.parse_args()
    os.makedirs(STATS_DIR, exist_ok=True)

    verification = {"samples": {}, "verdict": {}}
    class_rows = []
    majority_rows = []
    euclid_rows = []

    for sample in args.samples:
        print("VERIFY", sample, flush=True)
        v = verify_sample(sample)
        verification["samples"][sample] = v
        with open(os.path.join(WORKSPACE, "work", sample, "base", "run_stats.json")) as f:
            base_stats = json.load(f)
        var_names = [str(x) for x in ad.read_zarr(
            os.path.join(SLICES, sample, "geneXprotein",
                         "gene_protein_correlations.zarr")).var_names]

        with open(os.path.join(WORKSPACE, "pilot", sample, "geneXprotein_wa",
                               "threshold_stats.json")) as f:
            tstats = json.load(f)
        for tkey, ts in tstats["thresholds"].items():
            ls = ts["label_stats"]
            for c in vc.CLASSES5:
                class_rows.append({
                    "sample": sample,
                    "threshold": float(tkey),
                    "class": c,
                    "count_all53": ls["counts_all53"][c],
                    "fraction_all53": ls["fractions_all53"][c],
                    "count_valid52": ls["counts_valid52"][c],
                    "fraction_valid52": ls["fractions_valid52"][c],
                })
            ms = ts["majority_stats"]
            for c in vc.CLASSES5:
                majority_rows.append({
                    "sample": sample,
                    "threshold": float(tkey),
                    "class": c,
                    "count": ms["counts"][c],
                    "fraction": ms["fractions"][c],
                })
        euclid_rows.extend(euclid_vs_wa(sample, var_names))
        print(json.dumps(vc.to_py({
            "sample": sample,
            "schema_pass": v["schema_pass"],
            "anndata_pass": v["anndata_pass"],
            "vitessce_pass": v["vitessce_pass"],
            "value_identity_pass": v["value_identity_pass"],
            "label_rule_pass": v["label_rule_pass"],
            "checks": v["checks"],
            "schema_structural_differences": {
                k: len(sd["structural_differences"])
                for k, sd in v["schema_diff"].items()},
            "schema_allowed_obsp_differences": {
                k: len(sd["allowed_obsp_differences"])
                for k, sd in v["schema_diff"].items()},
        }), indent=1))

    pd.DataFrame(class_rows).to_csv(
        os.path.join(STATS_DIR, "threshold_class_fractions.csv"), index=False)
    pd.DataFrame(majority_rows).to_csv(
        os.path.join(STATS_DIR, "majority_fractions.csv"), index=False)
    pd.DataFrame(euclid_rows).to_csv(
        os.path.join(STATS_DIR, "euclid_vs_wa.csv"), index=False)
    verification["verdict"] = {
        "schema_pass_all": bool(all(
            s["schema_pass"] for s in verification["samples"].values())),
        "anndata_pass_all": bool(all(
            s["anndata_pass"] for s in verification["samples"].values())),
        "vitessce_pass_all": bool(all(
            s["vitessce_pass"] for s in verification["samples"].values())),
        "value_identity_pass_all": bool(all(
            s["value_identity_pass"] for s in verification["samples"].values())),
        "label_rule_pass_all": bool(all(
            s["label_rule_pass"] for s in verification["samples"].values())),
    }
    with open(os.path.join(STATS_DIR, "verification.json"), "w") as f:
        json.dump(vc.to_py(verification), f, indent=1)
    with open(os.path.join(STATS_DIR, "verification_summary.json"), "w") as f:
        json.dump(vc.to_py(verification["verdict"]), f, indent=1)
    schema_payload = {
        "old_store": {s: v["old_store"] for s, v in verification["samples"].items()},
        "schema_diff": {s: v["schema_diff"] for s, v in verification["samples"].items()},
        "verdict": {"schema_pass_all": verification["verdict"]["schema_pass_all"]},
        "note": "Only obsp/connectivities/{data,indices} length/chunk differences are "
                "allowed; they follow from recomputing the neighbor graph from X.",
    }
    with open(os.path.join(STATS_DIR, "schema_diff.json"), "w") as f:
        json.dump(vc.to_py(schema_payload), f, indent=1)
    print(json.dumps(vc.to_py(verification["verdict"]), indent=1))
    print("WROTE", STATS_DIR)


if __name__ == "__main__":
    main()
