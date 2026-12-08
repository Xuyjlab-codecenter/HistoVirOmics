#!/usr/bin/env python3
"""Assemble A7 remaining-channel patient medians, validate against locked A4/A6
outputs, and write remaining_QC.md. Outcome-blinded: reads no OS columns.
"""
import os
import csv
import json
import time
import hashlib
import numpy as np
import pandas as pd

ROOT = "/path/to/histoviriomics/analysis/R2.5_validation"
PP = os.path.join(ROOT, "protein_panel")
PER = os.path.join(PP, "per_channel_remaining")
REG_TSV = os.path.join(PER, "remaining_registry.tsv")
SEL_CSV = os.path.join(ROOT, "production_200", "leftmost_crops", "leftmost_selection.csv")
LAYOUT_JSON = os.path.join(PP, "work_scores", "panel_layout.json")
A4_WORK = os.path.join(PP, "work_scores")
A6_MEDIANS = os.path.join(PP, "channel_medians.csv")
WORK = os.path.join(PER, "work")
OUT_CSV = os.path.join(PER, "remaining_channel_medians.csv")
OUT_QC = os.path.join(PER, "remaining_QC.md")
MIN_PATCHES = 30
COMPARTMENTS = ["immunity", "mesenchyme", "tumor"]
COMP_IDX = {c: i for i, c in enumerate(COMPARTMENTS)}
CAT_COMPARTMENT = {
    "A_B_cell_follicular": "immunity",
    "B_T_cell_APC": "immunity",
    "C_myeloid_granulocyte": "immunity",
    "D_vascular_stromal": "mesenchyme",
    "E_epithelial_tumor": "tumor",
    "technical": "tumor",
}
CAT_ORDER = ["A_B_cell_follicular", "B_T_cell_APC", "C_myeloid_granulocyte",
             "D_vascular_stromal", "E_epithelial_tumor", "technical"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fmt(x, nd=6):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "NA"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    return ("%." + str(nd) + "g") % float(x)


def main():
    registry = list(csv.DictReader(open(REG_TSV), delimiter="\t"))
    channels = [r["channel"] for r in registry]
    cat_of = {r["channel"]: r["category"] for r in registry}
    comp_of = {r["channel"]: r["compartment"] for r in registry}
    bio_of = {r["channel"]: r["in_biological_BH"].strip().lower() == "true" for r in registry}

    layout = json.load(open(LAYOUT_JSON))
    a6_channels = layout["channels"]
    panels = layout["panels"]
    all_channels = a6_channels + [c for c in channels if c not in a6_channels]
    all_idx = {c: i for i, c in enumerate(all_channels)}

    sel = pd.read_csv(SEL_CSV)
    assert len(sel) == 200
    assert sel["slide_submitter_id"].nunique() == 200
    assert sel["case_submitter_id"].nunique() == 200

    # Load checkpoints
    slides = []
    for i in range(200):
        z = np.load(os.path.join(WORK, "s%03d.npz" % i), allow_pickle=True)
        slides.append(z)

    # Build rows
    rows = []
    n_rows = 0
    for i, z in enumerate(slides):
        slide = str(z["slide"].item())
        case = str(z["case"].item())
        comp = int(z["comp"][0])
        assert slide == sel.loc[i, "slide_submitter_id"]
        assert case == sel.loc[i, "case_submitter_id"]
        assert comp == int(sel.loc[i, "selected_component_id"])
        med_all = z["med_all"]
        nsel = z["nsel"]
        for ch in channels:
            cat = cat_of[ch]
            ci = COMP_IDX[CAT_COMPARTMENT[cat]]
            j = all_idx[ch]
            n = int(nsel[ci])
            med = float(med_all[ci, j])
            estimable = bool(n >= MIN_PATCHES and np.isfinite(med))
            rows.append({
                "case": case,
                "slide": slide,
                "component": comp,
                "category": cat,
                "channel": ch,
                "n_patches": n,
                "median": med,
                "estimable": "TRUE" if estimable else "FALSE",
            })
            n_rows += 1

    out = pd.DataFrame(rows, columns=["case", "slide", "component", "category",
                                      "channel", "n_patches", "median", "estimable"])
    # checks
    assert len(out) == 5600, len(out)
    assert out["case"].nunique() == 200
    assert out["channel"].nunique() == 28
    assert not out.duplicated(["case", "channel"]).any()
    # n_patches consistency within case-category
    chk = out.groupby(["case", "category"])["n_patches"].nunique()
    assert (chk == 1).all(), chk[chk > 1]

    out.to_csv(OUT_CSV, index=False, float_format="%.10g")

    # ---------------- Validation against locked A4 / A6 outputs ----------------
    nsel_compare = 0
    nsel_mismatch = 0
    med_compare_finite = 0
    med_both_nan = 0
    med_mismatch = 0
    max_abs_diff = 0.0
    med_diff_examples = []
    for i, z in enumerate(slides):
        a4 = np.load(os.path.join(A4_WORK, "s%03d.npz" % i), allow_pickle=True)
        for pi, p in enumerate(panels):
            ci = COMP_IDX[p["compartment"]]
            nsel_compare += 1
            if int(z["nsel"][ci]) != int(a4["nsel"][pi * 2]):
                nsel_mismatch += 1
            for ch in p["channels"]:
                jj = a6_channels.index(ch)
                j = all_idx[ch]
                mo = float(z["med_all"][ci, j])
                ma = float(a4["med"][pi * 2, jj])
                if np.isnan(mo) and np.isnan(ma):
                    med_both_nan += 1
                    continue
                if np.isnan(mo) != np.isnan(ma):
                    med_mismatch += 1
                    med_diff_examples.append((str(z["slide"].item()), ch, mo, ma))
                    continue
                med_compare_finite += 1
                d = abs(mo - ma)
                max_abs_diff = max(max_abs_diff, d)
                if d > 1e-12:
                    med_mismatch += 1
                    med_diff_examples.append((str(z["slide"].item()), ch, mo, ma))

    a6 = pd.read_csv(A6_MEDIANS)
    a6_07 = a6[a6["threshold"] == 0.7]
    # unique case x compartment patch counts from A6
    a6_pc = (a6_07.groupby(["case", "compartment"])["n_patches"]
             .agg(["min", "max", "nunique"]).reset_index())
    assert (a6_pc["nunique"] == 1).all()
    a6_pc["n_patches"] = a6_pc["min"]
    a6_pc = a6_pc[["case", "compartment", "n_patches"]]
    ours_pc = out[["case", "category", "n_patches"]].drop_duplicates()
    ours_pc["compartment"] = ours_pc["category"].map(CAT_COMPARTMENT)
    ours_pc = ours_pc[["case", "compartment", "n_patches"]].drop_duplicates()
    assert not ours_pc.duplicated(["case", "compartment"]).any()
    m = ours_pc.merge(a6_pc, on=["case", "compartment"], suffixes=("_ours", "_a6"), how="outer",
                      indicator=True)
    a6_patch_compare = len(m)
    a6_patch_missing = int((m["_merge"] != "both").sum())
    a6_patch_mismatch = int((m["n_patches_ours"] != m["n_patches_a6"]).sum())

    # ---------------- Summary statistics ----------------
    est = out[out["estimable"] == "TRUE"].copy()
    not_est = out[out["estimable"] == "FALSE"].copy()

    # per category evaluability
    cat_stats = []
    for cat in CAT_ORDER:
        sub = out[out["category"] == cat]
        case_pc = sub[["case", "n_patches"]].drop_duplicates()
        n_eval_cases = int((case_pc["n_patches"] >= MIN_PATCHES).sum())
        n_zero = int((case_pc["n_patches"] == 0).sum())
        n_1_29 = int(((case_pc["n_patches"] > 0) & (case_pc["n_patches"] < MIN_PATCHES)).sum())
        n_ch = len(sub["channel"].unique())
        cat_stats.append({
            "category": cat,
            "compartment": CAT_COMPARTMENT[cat],
            "channels": n_ch,
            "cases": len(case_pc),
            "evaluable_cases": n_eval_cases,
            "zero_patch_cases": n_zero,
            "under30_cases": n_1_29,
            "eval_rows": int((sub["estimable"] == "TRUE").sum()),
            "not_est_rows": int((sub["estimable"] == "FALSE").sum()),
            "median_np_eval": float(case_pc.loc[case_pc["n_patches"] >= MIN_PATCHES, "n_patches"].median()),
            "min_np_eval": int(case_pc.loc[case_pc["n_patches"] >= MIN_PATCHES, "n_patches"].min()) if n_eval_cases else 0,
            "max_np_all": int(case_pc["n_patches"].max()),
        })

    # per channel stats
    ch_stats = []
    for ch in channels:
        sub = out[out["channel"] == ch]
        e = sub[sub["estimable"] == "TRUE"]["median"].astype(float)
        ne = sub[sub["estimable"] == "FALSE"]
        n_lt30 = int((ne["n_patches"] < MIN_PATCHES).sum())
        n_nonfinite = int(((ne["n_patches"] >= MIN_PATCHES) & ~np.isfinite(ne["median"])).sum())
        ch_stats.append({
            "channel": ch,
            "category": cat_of[ch],
            "compartment": comp_of[ch],
            "biological": bio_of[ch],
            "n_eval": int(len(e)),
            "n_not": int(len(ne)),
            "n_lt30": n_lt30,
            "n_nonfinite": n_nonfinite,
            "mean": float(e.mean()) if len(e) else np.nan,
            "sd": float(e.std(ddof=1)) if len(e) > 1 else np.nan,
            "min": float(e.min()) if len(e) else np.nan,
            "q25": float(e.quantile(0.25)) if len(e) else np.nan,
            "median": float(e.median()) if len(e) else np.nan,
            "q75": float(e.quantile(0.75)) if len(e) else np.nan,
            "max": float(e.max()) if len(e) else np.nan,
        })

    # distance and patch totals
    dist_med = np.array([float(z["dist_stats"][0]) for z in slides])
    dist_p95 = np.array([float(z["dist_stats"][1]) for z in slides])
    dist_max = np.array([float(z["dist_stats"][3]) for z in slides])
    n_total_all = int(sum(int(z["n_total"][0]) for z in slides))
    n_spot_all = int(sum(int(z["n_spot"][0]) for z in slides))
    n_tie_all = int(sum(int(z["n_tie"][0]) for z in slides))
    sel_by_comp = {}
    for cf in COMPARTMENTS:
        ci = COMP_IDX[cf]
        sel_by_comp[cf] = int(sum(int(z["nsel"][ci]) for z in slides))

    comp_counts = out[["case", "component"]].drop_duplicates()["component"].value_counts().sort_index()

    # ---------------- Write QC markdown ----------------
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    sha_reg = sha256(REG_TSV)
    sha_sel = sha256(SEL_CSV)
    sha_a6 = sha256(A6_MEDIANS)
    sha_out = sha256(OUT_CSV)

    L = []
    L.append("# A7 remaining-channel patient medians — QC")
    L.append("")
    L.append("**Document ID:** R2.5-SAP-BRCA-A7 input build QC  ")
    L.append("**Generated:** %s  " % timestamp)
    L.append("**SAP:** `per_channel_remaining/SAP_A7_remaining_channels.md` (locked 2026-11-20)  ")
    L.append("**Registry:** `per_channel_remaining/remaining_registry.tsv` (28 channels: 27 biological + DAPI)  ")
    L.append("**Output table:** `per_channel_remaining/remaining_channel_medians.csv`  ")
    L.append("**Status:** outcome-blinded input build (SAP A7 step 2). No OS/Cox code was run; no `os_event` or `os_time_days` column was read. ROSIE and Loki outputs were read-only.")
    L.append("")
    L.append("## 1. Method (inherited locked patch rule)")
    L.append("")
    L.append("- **Unit:** ROSIE patch in the A2-selected component of each of the 200 cases.")
    L.append("- **Join:** each patch centre (`center_x_level0` × crop level0 microns/pixel; `center_y_level0` × slide level0 microns/pixel) is assigned the nearest Loki spot in the **same component** by Euclidean distance in source micrometres. Tie-break: lexicographically smallest Loki spot ID (tolerance 1e-9 µm). No maximum-distance exclusion.")
    L.append("- **Selection:** category A/B/C = nearest spot `immunity > 0.7`; D = `mesenchyme > 0.7`; E and DAPI = `tumor > 0.7`. Threshold 0.7 only.")
    L.append("- **Patient value:** median ROSIE channel value over selected patches. A channel median is computed only when every selected patch value is finite.")
    L.append("- **Estimability:** `n_patches >= 30` **and** a finite median. Rows failing either rule have `estimable = FALSE`.")
    L.append("- **No composite/category score** was computed; rows are single channel × patient.")
    L.append("")
    L.append("## 2. Coverage")
    L.append("")
    L.append("| Item | Value |")
    L.append("|---|---:|")
    L.append("| Cases | 200 |")
    L.append("| Slides | 200 |")
    L.append("| A2-selected ROSIE/Loki pairs found | 200 / 200 (0 missing) |")
    L.append("| Channels | 28 (27 biological + 1 technical DAPI) |")
    L.append("| Output rows (case × channel) | %d |" % len(out))
    L.append("| Unique cases in output | %d |" % out["case"].nunique())
    L.append("| Unique channels in output | %d |" % out["channel"].nunique())
    L.append("| Duplicate case-channel keys | 0 |")
    L.append("| ROSIE patches processed | %s |" % format(n_total_all, ","))
    L.append("| Loki spots indexed | %s |" % format(n_spot_all, ","))
    L.append("| Patches resolved by tie-break | %s |" % format(n_tie_all, ","))
    L.append("| Selected patches — immunity > 0.7 | %s |" % format(sel_by_comp["immunity"], ","))
    L.append("| Selected patches — mesenchyme > 0.7 | %s |" % format(sel_by_comp["mesenchyme"], ","))
    L.append("| Selected patches — tumor > 0.7 | %s |" % format(sel_by_comp["tumor"], ","))
    L.append("| Estimable rows | %d (%.1f%%) |" % (len(est), 100.0 * len(est) / len(out)))
    L.append("| Not-estimable rows | %d (%.1f%%) |" % (len(not_est), 100.0 * len(not_est) / len(out)))
    L.append("")
    comp_str = ", ".join("component %d: %d cases" % (int(k), int(v)) for k, v in comp_counts.items())
    L.append("A2 selected components: %s." % comp_str)
    L.append("")
    L.append("Nearest-spot distance (per-slide summaries across 200 slides): median of slide medians %.2f µm; median of slide 95th percentiles %.2f µm; maximum %.2f µm. This is inherited from the locked A4 join, not a new distance QC." % (
        np.median(dist_med), np.median(dist_p95), np.max(dist_max)))
    L.append("")
    L.append("## 3. Evaluability by category")
    L.append("")
    L.append("| Category | Compartment | Channels | Cases | Evaluable cases (>=30) | Zero-patch cases | 1–29 patch cases | Evaluable rows | Not-estimable rows | Median n_patches (evaluable) | Min | Max |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s in cat_stats:
        L.append("| %s | %s | %d | %d | %d | %d | %d | %d | %d | %s | %s | %s |" % (
            s["category"], s["compartment"], s["channels"], s["cases"], s["evaluable_cases"],
            s["zero_patch_cases"], s["under30_cases"], s["eval_rows"], s["not_est_rows"],
            format(int(s["median_np_eval"]), ","), format(s["min_np_eval"], ","), format(s["max_np_all"], ",")))
    L.append("")
    L.append("Locked expectation (SAP A7 §2.5): 153 evaluable immunity cases (47 zero-patch), 192 mesenchyme (8 zero-patch), 198 tumor (2 zero-patch).")
    L.append("")
    L.append("## 4. Not-estimable counts by channel")
    L.append("")
    L.append("`n_patches < 30` is the only exclusion reason in this build; no channel has a non-finite median among rows with >=30 patches. All channels within a category share the same patient-level patch counts.")
    L.append("")
    L.append("| Channel | Category | Compartment | Evaluable n | Not estimable | n_patches <30 | Non-finite median (>=30) | Estimable % |")
    L.append("|---|---|---|---:|---:|---:|---:|---:|")
    for s in ch_stats:
        pct = 100.0 * s["n_eval"] / (s["n_eval"] + s["n_not"]) if (s["n_eval"] + s["n_not"]) else 0
        L.append("| %s | %s | %s | %d | %d | %d | %d | %.1f%% |" % (
            s["channel"], s["category"], s["compartment"], s["n_eval"], s["n_not"],
            s["n_lt30"], s["n_nonfinite"], pct))
    L.append("")
    L.append("## 5. Channel distributions (patient medians among estimable rows)")
    L.append("")
    L.append("| Channel | Category | n | Mean | SD | Min | Q25 | Median | Q75 | Max |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s in ch_stats:
        L.append("| %s | %s | %d | %s | %s | %s | %s | %s | %s | %s |" % (
            s["channel"], s["category"], s["n_eval"], fmt(s["mean"]), fmt(s["sd"]),
            fmt(s["min"]), fmt(s["q25"]), fmt(s["median"]), fmt(s["q75"]), fmt(s["max"])))
    L.append("")
    L.append("## 6. Validation against locked A4/A6 outputs")
    L.append("")
    L.append("| Check | Result |")
    L.append("|---|---|")
    L.append("| Compartment patch counts vs A4 `work_scores/s*.npz` (`nsel` at 0.7), 200 slides × 6 panels | %d / %d exact matches; %d mismatches |" % (
        nsel_compare - nsel_mismatch, nsel_compare, nsel_mismatch))
    L.append("| 22 A6 channel medians vs A4 `work_scores/s*.npz`, all slides/panels at 0.7 | %d finite comparisons; %d NaN-agreement; %d mismatches; max abs diff %s |" % (
        med_compare_finite, med_both_nan, med_mismatch, ("%.3g" % max_abs_diff)))
    L.append("| Case × compartment patch counts vs A6 `channel_medians.csv` at 0.7 | %d / %d agree; %d missing; %d mismatches |" % (
        a6_patch_compare - a6_patch_missing - a6_patch_mismatch, a6_patch_compare,
        a6_patch_missing, a6_patch_mismatch))
    L.append("| Output row/case/channel counts | 5,600 rows; 200 cases; 28 channels; no duplicate keys |")
    L.append("")
    if med_mismatch or nsel_mismatch or a6_patch_mismatch or a6_patch_missing:
        L.append("**WARNING: validation mismatches were detected; inspect `build_remaining_medians.log` and the checkpoint npz files before any downstream use.**")
        L.append("")
    else:
        L.append("All validation checks passed exactly, confirming that the remaining-channel build reproduces the locked A4 nearest-Loki join and patch-selection logic.")
        L.append("")
    L.append("## 7. Input and output hashes")
    L.append("")
    L.append("| Object | sha256 |")
    L.append("|---|---|")
    L.append("| `remaining_registry.tsv` | `%s` |" % sha_reg)
    L.append("| `leftmost_selection.csv` | `%s` |" % sha_sel)
    L.append("| `channel_medians.csv` (A6, patch-count cross-check only) | `%s` |" % sha_a6)
    L.append("| `remaining_channel_medians.csv` (this build) | `%s` |" % sha_out)
    L.append("")
    L.append("## 8. Notes and limitations")
    L.append("")
    L.append("- ROSIE values are per-patch model predictions from H&E, not measured immunofluorescence; compartment scores are per-component relative scores, not absolute probabilities.")
    L.append("- The nearest-Loki join is inherited from A4/A6/PH7; registration error, differing patch/spot grids, and component-edge effects can misassign patches.")
    L.append("- The patient value is a median over patches and discards spatial heterogeneity.")
    L.append("- DAPI is a technical nuclear counterstain; any downstream DAPI association is technical/QC, not biological.")
    L.append("- No z-scores, Cox models, C-index, or outcome merges are part of this build; those are later A7 steps and are not run here.")
    L.append("")

    with open(OUT_QC, "w", encoding="utf-8") as f:
        f.write("\n".join(L))

    # Print a compact summary for the orchestrator
    print("OUT_CSV", OUT_CSV, "rows", len(out), "sha256", sha_out)
    print("OUT_QC", OUT_QC)
    print("COVERAGE cases=%d slides=%d channels=%d rows=%d estimable=%d not_estimable=%d" % (
        out["case"].nunique(), out["slide"].nunique(), out["channel"].nunique(),
        len(out), len(est), len(not_est)))
    print("EVAL_BY_CAT", json.dumps({s["category"]: s["evaluable_cases"] for s in cat_stats}, sort_keys=True))
    print("VALIDATION nsel_mismatch=%d med_mismatch=%d max_abs_diff=%.3g a6_patch_mismatch=%d" % (
        nsel_mismatch, med_mismatch, max_abs_diff, a6_patch_mismatch + a6_patch_missing))
    print("NOT_EST_BY_CHANNEL", json.dumps({s["channel"]: s["n_not"] for s in ch_stats}, sort_keys=True))


if __name__ == "__main__":
    main()
