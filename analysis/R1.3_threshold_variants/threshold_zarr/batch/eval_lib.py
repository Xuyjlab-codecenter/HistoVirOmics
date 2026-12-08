#!/usr/bin/env python3
"""Acceptance checks for verify_threshold_zarr.py reports (batch use).

Kept separate from the provided verifier so the verifier JSON stays raw.
"""

from __future__ import annotations

EXPECTED_THRESHOLDS = (0.1, 0.3, 0.5, 0.7)
EXPECTED_N_PAIRS = 53
EXPECTED_OBS_COLUMNS = 55
EXPECTED_OBSP = {"distances", "connectivities"}
EXPECTED_OBSM = {"spatial", "X_pca", "X_umap", "X_hvg", "segmentations"}
LABEL_VOCAB = {
    "Positive correlation",
    "mRNA+ protein-",
    "mRNA- protein+",
    "Negative correlation (other)",
    "Null correlation",
}


def _value_ok(entry: dict) -> bool:
    if not isinstance(entry, dict) or "error" in entry:
        return False
    if "equal" in entry:
        return bool(entry["equal"])
    if "csr_parts_equal" in entry:
        return bool(entry["csr_parts_equal"])
    if "keys_identical" in entry:
        return bool(entry["keys_identical"])
    return True


def evaluate_report(report: dict, orphan_audits: dict | None = None) -> dict:
    """Return {ok, failures, anomalies, notes, thresholds, n_obs} for one sample.

    orphan_audits maps "0.1".."0.7" to the result of orphan_audit.audit_stale_label_chunks.
    A node-set difference is accepted only when the audit proves every file
    present only in the old store is a stale label chunk beyond the live range.
    """
    fails: list[str] = []
    anomalies: list[str] = []
    notes: list[str] = []

    stores = report.get("stores") or []
    by_t = {}
    for s in stores:
        try:
            by_t[round(float(s.get("threshold")), 1)] = s
        except Exception:
            fails.append("store with unparseable threshold")
    if sorted(by_t) != list(EXPECTED_THRESHOLDS):
        fails.append(
            f"threshold set {sorted(by_t)} does not equal {list(EXPECTED_THRESHOLDS)}"
        )

    n_obs_seen = set()
    th_out = {}
    for t in EXPECTED_THRESHOLDS:
        tag = f"{t:.1f}"
        s = by_t.get(t)
        if s is None:
            fails.append(f"{tag}: store missing from report")
            continue
        sf: list[str] = []

        if s.get("n_pairs") != EXPECTED_N_PAIRS:
            sf.append(f"n_pairs={s.get('n_pairs')}")
        try:
            n_obs_seen.add(int(s["n_obs"]))
        except Exception:
            sf.append("n_obs missing")

        ns = s.get("node_set") or {}
        ns_ok = bool(ns.get("identical"))
        stale_removed = 0
        if not ns_ok:
            if ns.get("extra_in_new"):
                sf.append(f"extra files in new store: {ns.get('extra_in_new')}")
            else:
                audit = (orphan_audits or {}).get(tag)
                if audit is None:
                    sf.append(
                        f"node_set differs ({ns.get('old_files')} old vs "
                        f"{ns.get('new_files')} new files) and no stale-chunk audit"
                    )
                elif not audit.get("ok"):
                    sf.append(
                        f"node_set differs; stale-chunk audit failed: {audit.get('reason')}"
                    )
                else:
                    ns_ok = True
                    stale_removed = int(audit.get("n_stale_removed") or 0)
                    notes.append(
                        f"{tag}: removed {stale_removed} stale orphan label chunk "
                        f"files present only in old store (zarr ignores them)"
                    )

        nlb = s.get("nonlabel_byte_comparison") or {}
        if not nlb.get("identical") or int(nlb.get("n_different", -1)) != 0:
            sf.append(
                f"non-label bytes differ n={nlb.get('n_different')} "
                f"files={nlb.get('different_files')}"
            )
        if int(nlb.get("files_compared", 0)) <= 0:
            sf.append("no non-label files compared")

        lmeta = s.get("label_metadata_comparison") or {}
        if not lmeta.get("identical") or int(lmeta.get("n_different", -1)) != 0:
            sf.append("label .zarray/.zattrs metadata differs")

        sd = s.get("schema_diff") or {}
        if not sd.get("identical"):
            sf.append(
                f"schema differs (arrays={len(sd.get('array_differences') or [])}, "
                f"groups={len(sd.get('group_differences') or [])})"
            )
        for key in (
            "obs_column_order_identical",
            "var_column_order_identical",
            "obs_index_identical",
            "var_index_identical",
        ):
            if not sd.get(key):
                sf.append(f"{key}=False")

        lab = s.get("labels") or {}
        for key in (
            "recompute_mismatches",
            "majority_class_recompute_mismatches",
            "negative_direction_invalid",
            "empty_strings",
            "values_outside_vocabulary",
        ):
            if int(lab.get(key, -1)) != 0:
                sf.append(f"{key}={lab.get(key)}")
        vocab = set(lab.get("vocabulary") or [])
        if vocab and not vocab <= LABEL_VOCAB:
            sf.append(f"label vocabulary outside expected set: {sorted(vocab - LABEL_VOCAB)}")
        if not vocab:
            sf.append("no label vocabulary in report")

        if not s.get("clusters_equal"):
            sf.append("obs/clusters differ from old store")

        vc = s.get("value_checks") or {}
        if not vc:
            sf.append("no value_checks")
        for key, entry in vc.items():
            if not _value_ok(entry):
                sf.append(f"value check failed: {key}")

        ad = s.get("anndata") or {}
        if "error" in ad or not ad:
            sf.append(f"AnnData read failed: {ad.get('error')}")
        else:
            if int(ad.get("n_obs_columns", -1)) != EXPECTED_OBS_COLUMNS:
                sf.append(f"AnnData obs columns={ad.get('n_obs_columns')}")
            for key in ("obs_names_match", "var_names_match", "X_equal_old", "spatial_equal_old"):
                if not ad.get(key):
                    sf.append(f"AnnData {key}=False")
            if not EXPECTED_OBSM <= set(ad.get("obsm_keys") or []):
                sf.append(f"AnnData obsm keys={ad.get('obsm_keys')}")
            if not EXPECTED_OBSP <= set(ad.get("obsp_keys") or []):
                sf.append(f"AnnData obsp keys={ad.get('obsp_keys')}")

        vit = s.get("vitessce") or {}
        if not vit.get("ok"):
            sf.append(f"Vitessce keys failed: {vit.get('error', vit)}")

        if t == 0.1:
            t01 = s.get("t01_comparison") or {}
            if not t01:
                sf.append("missing t01_comparison")
            else:
                if not t01.get("all_mismatch_cells_at_float32_boundary"):
                    sf.append("t=0.1 mismatches not all at float32 boundary")
                if not t01.get("all_mismatches_became_null"):
                    sf.append("t=0.1 mismatches not all reclassified to Null")
                if float(t01.get("max_abs_r_minus_01", 0.0)) > 1.000001e-6:
                    sf.append(f"t=0.1 max_abs(|r|-0.1)={t01.get('max_abs_r_minus_01')}")

        if sf:
            fails.extend(f"{tag}: {x}" for x in sf)

        counts = lab.get("class_counts") or {}
        th_out[tag] = {
            "schema_ok": bool(sd.get("identical")),
            "nonlabel_bytes_ok": bool(nlb.get("identical")),
            "label_metadata_ok": bool(lmeta.get("identical")),
            "node_set_ok": ns_ok,
            "node_set_identical": bool(ns.get("identical")),
            "stale_orphan_chunks_removed": stale_removed,
            "recompute_mismatches": lab.get("recompute_mismatches"),
            "majority_class_recompute_mismatches": lab.get(
                "majority_class_recompute_mismatches"
            ),
            "negative_direction_invalid": lab.get("negative_direction_invalid"),
            "empty_strings": lab.get("empty_strings"),
            "values_outside_vocabulary": lab.get("values_outside_vocabulary"),
            "anndata_ok": "error" not in (s.get("anndata") or {}) and bool(s.get("anndata")),
            "vitessce_ok": bool((s.get("vitessce") or {}).get("ok")),
            "non_null_calls": lab.get("non_null_calls"),
            "non_null_fraction": lab.get("non_null_fraction"),
            "class_counts": counts,
            "class_fractions": lab.get("class_fractions"),
            "majority_class_counts": lab.get("majority_class_counts"),
            "majority_class_fractions": lab.get("majority_class_fractions"),
            "n_obs": s.get("n_obs"),
        }
        if t == 0.1:
            t01 = s.get("t01_comparison") or {}
            th_out[tag]["t01_label_mismatches"] = t01.get("label_mismatches")
            th_out[tag]["t01_label_mismatch_fraction"] = t01.get(
                "label_mismatch_fraction"
            )
            th_out[tag]["t01_majority_class_mismatches"] = t01.get(
                "majority_class_mismatches"
            )
            th_out[tag]["t01_majority_class_mismatch_fraction"] = t01.get(
                "majority_class_mismatch_fraction"
            )
            th_out[tag]["t01_boundary_ok"] = bool(
                t01.get("all_mismatch_cells_at_float32_boundary")
            )
            th_out[tag]["t01_max_abs_r_minus_01"] = t01.get("max_abs_r_minus_01")

    if len(n_obs_seen) > 1:
        fails.append(f"n_obs differs across threshold stores: {sorted(n_obs_seen)}")

    # non-null calls must be non-increasing with threshold (mathematically forced)
    seq = []
    for t in EXPECTED_THRESHOLDS:
        e = th_out.get(f"{t:.1f}")
        if e and e.get("non_null_calls") is not None:
            seq.append((t, int(e["non_null_calls"])))
    for (t1, a), (t2, b) in zip(seq, seq[1:]):
        if b > a:
            fails.append(f"non-null calls not monotonic: t={t1:.1f} {a} < t={t2:.1f} {b}")

    # ---- per-sample anomaly heuristics ----
    e01 = th_out.get("0.1") or {}
    frac = e01.get("t01_label_mismatch_fraction")
    if frac is not None:
        if frac == 0:
            notes.append("t=0.1 labels identical to old store (0 mismatches)")
        elif frac > 0.10:
            anomalies.append(
                f"t=0.1 label mismatch fraction {frac:.4f} > 0.10"
            )
        mcf = e01.get("t01_majority_class_mismatch_fraction")
        if mcf is not None and mcf > 0.20:
            anomalies.append(
                f"t=0.1 majority_class mismatch fraction {mcf:.4f} > 0.20"
            )
    nnf = e01.get("non_null_fraction")
    if nnf is not None and (nnf < 0.40 or nnf > 0.999):
        anomalies.append(f"t=0.1 non-null fraction {nnf:.4f} outside [0.40, 0.999]")

    return {
        "ok": not fails,
        "failures": fails,
        "anomalies": anomalies,
        "notes": notes,
        "thresholds": th_out,
        "n_obs": sorted(n_obs_seen)[0] if len(n_obs_seen) == 1 else None,
    }


PANEL_COL = "PanCK_star_KRT19"


def apply_x_audit(ev: dict, audit: dict | None) -> dict:
    """Apply the X-derived t=0.1 audit to an evaluate_report() result (in place)."""
    if not audit:
        ev["failures"].append("t=0.1 X audit missing")
        ev["ok"] = False
        return ev
    exp = (ev["thresholds"].get("0.1") or {}).get("non_null_calls")
    total = audit.get("total_non_null")
    if total is None:
        total = audit.get("t01_total_non_null")
    if exp is not None and total is not None and int(exp) != int(total):
        ev["failures"].append(
            f"t=0.1 non-null cross-check: verifier={exp} from_X={total}"
        )
        ev["ok"] = False
    if audit.get("pancK_non_null") not in (0, None):
        ev["anomalies"].append(
            f"{PANEL_COL} has {audit['pancK_non_null']} non-null calls at t=0.1 "
            f"(expected 0)"
        )
    other_zero = [c for c in audit.get("zero_non_null_columns") or [] if c != PANEL_COL]
    if other_zero:
        ev["anomalies"].append(f"unexpected all-null columns at t=0.1: {other_zero}")
    return ev
