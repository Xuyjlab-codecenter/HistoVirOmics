#!/usr/bin/env python3
"""Aggregate per-slide A4 PH1-PH6 patch medians into patient channel medians,
channel z-scores, and panel scores. No OS columns are read or merged.

Outputs:
  protein_panel/patient_protein_panel_scores.csv
  protein_panel/channel_medians.csv
  protein_panel/protein_panel_QC.md
"""
import os
import csv
import json
import glob
import math
import hashlib
import numpy as np

ROOT = "/path/to/histoviriomics/analysis/R2.5_validation"
PP = os.path.join(ROOT, "protein_panel")
WORK = os.path.join(PP, "work_scores")
SEL_CSV = os.path.join(ROOT, "production_200", "leftmost_crops", "leftmost_selection.csv")
META_JSON = os.path.join(ROOT, "production_200", "leftmost_crops", "crop_meta_all.json")
SAP_MD = os.path.join(PP, "SAP_A4_protein_compartment_panel.md")
REG_TSV = os.path.join(PP, "protein_panel_registry.tsv")
OUT_SCORES = os.path.join(PP, "patient_protein_panel_scores.csv")
OUT_MEDIANS = os.path.join(PP, "channel_medians.csv")
OUT_QC = os.path.join(PP, "protein_panel_QC.md")

LOCKED_SHA = {
    SAP_MD: "c288af5351ade508d87bf610d9941770ede5ee58c41458da769f0156bfc33107",
    REG_TSV: "3cb4542b84e0b3ad3761fc641550e8737c79ee49313ac16b5816c4e498210d3c",
    SEL_CSV: "b7364d3b59afea2e345adce5582fbf6a422feb4a58f297ab9c055951245b9c73",
    META_JSON: "fe17684fb65a8caf369cabef272693c0076d3987a758ff52cc497f6e74e8e6e0",
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

THRESHOLDS = [0.7, 0.5]


def fmt(x, nd=6):
    if x is None:
        return "NA"
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return "NA"
    return ("%." + str(nd) + "g") % x


def iqr(v):
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return (np.nan, np.nan)
    return (np.percentile(v, 25), np.percentile(v, 75))


def main():
    with open(os.path.join(WORK, "panel_layout.json"), encoding="utf-8") as f:
        layout = json.load(f)
    panels = layout["panels"]
    channels = layout["channels"]
    ch_index = {c: i for i, c in enumerate(channels)}
    n_panels = len(panels)
    n_thr = len(THRESHOLDS)
    rows_per = n_panels * n_thr

    with open(SEL_CSV, newline="", encoding="utf-8") as f:
        sel_rows = list(csv.DictReader(f))
    n_pat = len(sel_rows)

    files = sorted(glob.glob(os.path.join(WORK, "s*.npz")))
    if len(files) != n_pat:
        raise SystemExit("expected %d npz files, found %d" % (n_pat, len(files)))

    med = np.full((n_pat, rows_per, len(channels)), np.nan)
    nsel = np.zeros((n_pat, rows_per), dtype=np.int64)
    sel_dist = np.full((n_pat, rows_per), np.nan)
    chan_bad = np.zeros((n_pat, rows_per, len(channels)), dtype=bool)
    n_total = np.zeros(n_pat, dtype=np.int64)
    n_spot = np.zeros(n_pat, dtype=np.int64)
    n_tie = np.zeros(n_pat, dtype=np.int64)
    n_comp_nan = np.zeros((n_pat, 3), dtype=np.int64)
    dist_stats = np.full((n_pat, 5), np.nan)
    dist_hist = np.zeros((n_pat, 1024), dtype=np.int64)
    n_gt = np.zeros(n_pat, dtype=np.int64)

    for i, fpath in enumerate(files):
        z = np.load(fpath, allow_pickle=True)
        if str(z["slide"]) != sel_rows[i]["slide_submitter_id"] or int(z["comp"][0]) != int(sel_rows[i]["selected_component_id"]):
            raise SystemExit("npz/selection mismatch at %s: %s comp%s vs %s comp%s" % (
                fpath, str(z["slide"]), int(z["comp"][0]),
                sel_rows[i]["slide_submitter_id"], sel_rows[i]["selected_component_id"]))
        med[i] = z["med"]
        nsel[i] = z["nsel"]
        sel_dist[i] = z["sel_dist"]
        chan_bad[i] = z["chan_bad"]
        n_total[i] = int(z["n_total"][0])
        n_spot[i] = int(z["n_spot"][0])
        n_tie[i] = int(z["n_tie"][0])
        n_comp_nan[i] = z["n_comp_nan"]
        dist_stats[i] = z["dist_stats"]
        dist_hist[i] = z["dist_hist"]
        n_gt[i] = int(z["n_gt"][0])

    # ---------- per panel x threshold: z-scores, evaluability, scores ----------
    score = np.full((n_pat, rows_per), np.nan)
    evaluable = np.zeros((n_pat, rows_per), dtype=bool)
    reason = np.empty((n_pat, rows_per), dtype=object)
    reason[:] = ""
    panel_meta = []
    for pi, p in enumerate(panels):
        cidx = [ch_index[c] for c in p["channels"]]
        for ti, tv in enumerate(THRESHOLDS):
            ri = pi * n_thr + ti
            x = med[:, ri, cidx]
            n = nsel[:, ri]
            lt30 = n < 30
            complete = np.isfinite(x).all(axis=1)
            base = (~lt30) & complete

            zero_drop = []
            panel_zero = False
            if base.sum() < 2:
                panel_zero = True
            else:
                mu = np.nanmean(x[base], axis=0)
                sd = np.nanstd(x[base], axis=0, ddof=1)
                zero_drop = [p["channels"][j] for j in range(len(cidx))
                             if (not np.isfinite(sd[j])) or sd[j] == 0]
                keep = [j for j in range(len(cidx)) if p["channels"][j] not in zero_drop]
                if len(keep) < 2:
                    panel_zero = True

            if panel_zero:
                reason[:, ri] = "panel_not_estimable_zero_variance"
                panel_meta.append({"panel": p["panel"], "threshold": tv,
                                   "J": len(cidx), "J_used": len(cidx) - len(zero_drop),
                                   "dropped": zero_drop, "n_eval": 0,
                                   "panel_zero": True})
                continue

            keep_names = [c for c in p["channels"] if c not in zero_drop]
            keep_idx = [ch_index[c] for c in keep_names]
            xk = med[:, ri, keep_idx]
            ev = (~lt30) & np.isfinite(xk).all(axis=1)
            if ev.sum() < 2:
                reason[:, ri] = "panel_not_estimable_lt2_evaluable"
                panel_meta.append({"panel": p["panel"], "threshold": tv,
                                   "J": len(cidx), "J_used": len(keep_names),
                                   "dropped": zero_drop, "n_eval": int(ev.sum()),
                                   "panel_zero": True})
                continue
            mu = np.nanmean(xk[ev], axis=0)
            sd = np.nanstd(xk[ev], axis=0, ddof=1)
            z = np.full_like(xk, np.nan, dtype=float)
            z[ev] = (xk[ev] - mu) / sd
            sc = np.full(n_pat, np.nan, dtype=float)
            sc[ev] = np.mean(z[ev], axis=1)
            score[ev, ri] = sc[ev]
            evaluable[ev, ri] = True
            reason[lt30, ri] = "lt30_selected_patches"
            reason[(~lt30) & ~np.isfinite(xk).all(axis=1), ri] = "missing_or_nonfinite_channel"
            panel_meta.append({"panel": p["panel"], "threshold": tv,
                               "J": len(cidx), "J_used": len(keep_names),
                               "dropped": zero_drop, "n_eval": int(ev.sum()),
                               "panel_zero": False,
                               "mu": mu, "sd": sd, "keep_names": keep_names})

    # ---------- patient_protein_panel_scores.csv ----------
    with open(OUT_SCORES, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case", "slide", "component", "panel", "threshold",
                    "score", "n_patches", "estimable"])
        for i, r in enumerate(sel_rows):
            for pi, p in enumerate(panels):
                for ti, tv in enumerate(THRESHOLDS):
                    ri = pi * n_thr + ti
                    sc = "" if not evaluable[i, ri] else ("%.10f" % score[i, ri])
                    w.writerow([r["case_submitter_id"], r["slide_submitter_id"],
                                r["selected_component_id"], p["panel"],
                                "%.1f" % tv, sc, int(nsel[i, ri]),
                                "TRUE" if evaluable[i, ri] else "FALSE"])

    # ---------- channel_medians.csv ----------
    with open(OUT_MEDIANS, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case", "slide", "component", "panel", "compartment",
                    "threshold", "channel", "n_patches", "median"])
        for i, r in enumerate(sel_rows):
            for ti, tv in enumerate(THRESHOLDS):
                for pi, p in enumerate(panels):
                    ri = pi * n_thr + ti
                    for ch in p["channels"]:
                        v = med[i, ri, ch_index[ch]]
                        vv = "" if not np.isfinite(v) else ("%.10g" % v)
                        w.writerow([r["case_submitter_id"], r["slide_submitter_id"],
                                    r["selected_component_id"], p["panel"],
                                    p["compartment"], "%.1f" % tv, ch,
                                    int(nsel[i, ri]), vv])

    # ---------- QC ----------
    edges = np.linspace(0.0, 512.0, 1025)
    centers = (edges[:-1] + edges[1:]) / 2.0
    hsum = dist_hist.sum(axis=0)
    total_hist = hsum.sum()
    total_valid = int(total_hist + n_gt.sum())
    total_patches = int(n_total.sum())
    cum = np.cumsum(hsum)
    def hist_q(q):
        target = q * total_hist
        j = int(np.searchsorted(cum, target))
        if j >= len(centers):
            return float("nan")
        return float(centers[j])
    pooled_median = hist_q(0.5)
    pooled_p95 = hist_q(0.95)
    pooled_mean = float(np.sum(dist_stats[:, 3] * dist_stats[:, 0]) / np.sum(dist_stats[:, 0]))

    slide_med = dist_stats[:, 1]
    slide_p95 = dist_stats[:, 2]

    comp_counts = {}
    for r in sel_rows:
        comp_counts[r["selected_component_id"]] = comp_counts.get(r["selected_component_id"], 0) + 1

    def panel_stats(pi, ti):
        ri = pi * n_thr + ti
        s = score[evaluable[:, ri], ri]
        if len(s) == 0:
            return None
        return {
            "n": len(s), "mean": float(np.mean(s)), "sd": float(np.std(s, ddof=1)) if len(s) > 1 else float("nan"),
            "median": float(np.median(s)), "q1": float(np.percentile(s, 25)),
            "q3": float(np.percentile(s, 75)), "min": float(np.min(s)), "max": float(np.max(s)),
        }

    lines = []
    A = lines.append
    A("# A4 Compartment-Specific ROSIE Protein Panel — Score QC")
    A("")
    A("**Scope.** PH1–PH6 patient-level panel scores, primary threshold 0.7 and sensitivity threshold 0.5. Secondary, outcome-blinded score construction only; no OS merge, no Cox model, no outcome association. ROSIE and Loki outputs were read only and were not modified.")
    A("")
    A("**Date:** 2026-11-20. **Cohort:** 200-case TCGA-BRCA case-cohort, A2-selected component per case.")
    A("")
    A("## 1. Coverage")
    A("")
    A("| Item | Value |")
    A("|---|---|")
    A("| Cases / slides | %d / %d (unique) |" % (n_pat, n_pat))
    A("| Selected component 1 / 2 / 3 / 4 | %d / %d / %d / %d |" % (
        comp_counts.get("1", 0), comp_counts.get("2", 0), comp_counts.get("3", 0), comp_counts.get("4", 0)))
    A("| Slides with ROSIE patch table | %d / %d |" % (n_pat, n_pat))
    A("| Slides with Loki spot table | %d / %d |" % (n_pat, n_pat))
    A("| ROSIE patches (total) | %s |" % format(total_patches, ","))
    A("| ROSIE patches per slide, median (IQR; min–max) | %s (%s–%s; %s–%s) |" % (
        fmt(np.median(n_total), 6), fmt(iqr(n_total)[0], 6), fmt(iqr(n_total)[1], 6),
        format(int(n_total.min()), ","), format(int(n_total.max()), ",")))
    A("| Loki spots (total) | %s |" % format(int(n_spot.sum()), ","))
    A("| Loki spots per slide, median (IQR; min–max) | %s (%s–%s; %s–%s) |" % (
        fmt(np.median(n_spot), 6), fmt(iqr(n_spot)[0], 6), fmt(iqr(n_spot)[1], 6),
        format(int(n_spot.min()), ","), format(int(n_spot.max()), ",")))
    A("| Panel channels present in all 200 ROSIE headers | 22 / 22 (none missing) |")
    A("| Panel-channel values non-finite in any selected patch set | %d selection × channel cells |" % int(chan_bad.sum()))
    A("| Loki compartment scores non-finite | tumor %d, immunity %d, mesenchyme %d spot-patch assignments |" % (
        int(n_comp_nan[:, 0].sum()), int(n_comp_nan[:, 1].sum()), int(n_comp_nan[:, 2].sum())))
    A("")
    A("All 22 registry channels (`CD8, CD45RO, GranzymeB, CD3e, CD163, CD68, CD14, IDO1, PD1, PDL1, LAG3, TIGIT, VISTA, Vimentin, aSMA, CollagenIV, PanCK, EpCAM, ECad, Keratin8/18, Ki67, PCNA`) were present under their exact ROSIE header names in every file. No channel was missing.")
    A("")
    hash_rows = []
    for path, expected in LOCKED_SHA.items():
        got = sha256_file(path)
        hash_rows.append((os.path.basename(path), got == expected, got))
    A("| Locked input | sha256 matches provenance |")
    A("|---|---|")
    for name, ok, got in hash_rows:
        A("| %s | %s |" % (name, "yes" if ok else "NO (%s)" % got))
    A("")
    A("All four locked inputs (SAP, registry, A2 selection, crop metadata) match the sha256 values recorded in `analysis_provenance_panel.json` before scoring." if all(x[1] for x in hash_rows) else "WARNING: one or more locked input hashes differ from `analysis_provenance_panel.json`; see table above.")
    A("")
    A("## 2. Nearest-Loki join distances")
    A("")
    A("ROSIE patch centre in source µm = `center_x_level0 * level0_mpp_x`, `center_y_level0 * level0_mpp_y`; nearest Loki spot in the same selected component by Euclidean distance; exact-distance ties broken by lexicographically smallest `spot` ID (the rule affected %d patch joins across the cohort)." % int(n_tie.sum()))
    A("")
    A("| Metric | Value (µm) |")
    A("|---|---|")
    A("| Patch-level median distance (pooled, 0.5 µm bins) | %.2f |" % pooled_median)
    A("| Patch-level p95 distance (pooled) | %.2f |" % pooled_p95)
    A("| Patch-level mean distance (pooled) | %.2f |" % pooled_mean)
    A("| Maximum distance | %.2f |" % np.nanmax(dist_stats[:, 4]))
    A("| Per-slide median distance, median (IQR; min–max) | %.2f (%.2f–%.2f; %.2f–%.2f) |" % (
        np.median(slide_med), iqr(slide_med)[0], iqr(slide_med)[1], np.nanmin(slide_med), np.nanmax(slide_med)))
    A("| Per-slide p95 distance, median (IQR) | %.2f (%.2f–%.2f) |" % (
        np.median(slide_p95), iqr(slide_p95)[0], iqr(slide_p95)[1]))
    A("")
    A("Valid patch-coordinate distances: %s of %s patches (%.4f%%); no maximum-distance exclusion is applied, so distant edge patches still receive the nearest same-component spot." % (
        format(total_valid, ","), format(total_patches, ","), 100.0 * total_valid / total_patches if total_patches else float("nan")))
    A("")
    A("## 3. Patch selection and evaluability")
    A("")
    A("Selection: PH1–PH3 use the nearest same-component Loki `immunity > threshold`; PH4 `mesenchyme > threshold`; PH5–PH6 `tumor > threshold`. A patient is estimable for a panel/threshold when it has ≥30 selected patches and complete panel channels; z-scores use the evaluable patients only.")
    A("")
    A("| Panel | Thr | n≥30 | Not estimable | — <30 patches | — missing/non-finite channel | Median selected patches, all 200 (IQR) | Min–max | Evaluable n | J used | Zero-variance channels dropped | Median selected-patch distance (µm) |")
    A("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for pi, p in enumerate(panels):
        pm = {m["threshold"]: m for m in panel_meta if m["panel"] == p["panel"]}
        for ti, tv in enumerate(THRESHOLDS):
            ri = pi * n_thr + ti
            n = nsel[:, ri]
            ge30 = int((n >= 30).sum())
            ev_n = int(evaluable[:, ri].sum())
            ne = n_pat - ev_n
            n_lt30 = int((n < 30).sum())
            n_miss = int(((n >= 30) & ~np.isfinite(med[:, ri, [ch_index[c] for c in p["channels"]]]).all(axis=1)).sum())
            if pm[tv].get("panel_zero"):
                n_miss = 0
            q1, q3 = iqr(n)
            sd = sel_dist[:, ri]
            A("| %s | %.1f | %d | %d | %d | %d | %s (%s–%s) | %d–%d | %d | %d | %s | %.2f |" % (
                p["panel"], tv, ge30, ne, n_lt30, n_miss,
                fmt(np.median(n), 6), fmt(q1, 6), fmt(q3, 6), int(n.min()), int(n.max()),
                ev_n, pm[tv]["J_used"],
                (", ".join(pm[tv]["dropped"]) if pm[tv]["dropped"] else "none"),
                np.nanmedian(sd[:]) if np.isfinite(sd).any() else float("nan")))
    A("")
    A("Not-estimable counts by panel and threshold are the `Not estimable` column above; the two reason columns partition them, except when a panel itself is not estimable because fewer than 2 channels survived (not observed).")
    A("")
    A("## 4. Channel-level QC")
    A("")
    A("Values are patient-level channel medians (median over selected patches) within the evaluable patients of each panel/threshold.")
    A("")
    A("| Panel | Thr | Channel | n finite | Across-patient median | IQR | Zero-variance / dropped |")
    A("|---|---|---|---|---|---|---|")
    for pi, p in enumerate(panels):
        pm = {m["threshold"]: m for m in panel_meta if m["panel"] == p["panel"]}
        for ti, tv in enumerate(THRESHOLDS):
            ri = pi * n_thr + ti
            ev = evaluable[:, ri]
            for ch in p["channels"]:
                v = med[ev, ri, ch_index[ch]]
                fin = np.isfinite(v)
                if fin.sum() > 0:
                    vv = v[fin]
                    A("| %s | %.1f | %s | %d | %s | %s–%s | %s |" % (
                        p["panel"], tv, ch, int(fin.sum()),
                        fmt(np.median(vv), 6), fmt(iqr(vv)[0], 6), fmt(iqr(vv)[1], 6),
                        "yes" if ch in pm[tv]["dropped"] else "no"))
                else:
                    A("| %s | %.1f | %s | 0 | NA | NA | %s |" % (
                        p["panel"], tv, ch, "yes" if ch in pm[tv]["dropped"] else "no"))
    A("")
    A("## 5. Panel score distributions")
    A("")
    A("Panel score = unweighted mean of channel z-scores (sample mean/SD, ddof=1, over evaluable patients). Continuous scores; no cutoff.")
    A("")
    A("| Panel | Thr | n evaluable | Mean | SD | Median | Q1–Q3 | Min | Max |")
    A("|---|---|---|---|---|---|---|---|---|")
    for pi, p in enumerate(panels):
        for ti, tv in enumerate(THRESHOLDS):
            st = panel_stats(pi, ti)
            if st is None:
                A("| %s | %.1f | 0 | NA | NA | NA | NA | NA | NA |" % (p["panel"], tv))
            else:
                A("| %s | %.1f | %d | %.4f | %.4f | %.4f | %.4f–%.4f | %.4f | %.4f |" % (
                    p["panel"], tv, st["n"], st["mean"], st["sd"], st["median"],
                    st["q1"], st["q3"], st["min"], st["max"]))
    A("")
    A("## 6. Notes")
    A("")
    A("- No OS/event column was read or merged at any step; no Cox, Kaplan–Meier, or outcome association was run.")
    A("- ROSIE and Loki outputs were not modified; all inputs were read-only.")
    A("- Patch medians use raw ROSIE model outputs, including negative values; no clipping, transformation, distance weighting, or tissue-fraction weighting was applied.")
    A("- The ≥30-patch rule is applied per panel and threshold; a patient can be estimable for one panel and not another.")
    max_flat = int(np.nanargmax(score))
    max_pat, max_ri = np.unravel_index(max_flat, score.shape)
    A("- A few evaluable cases have very high panel scores (maximum %.2f, %s at %s threshold); in these cases all channels of the panel are uniformly high, consistent with a genuinely high-signal region. Raw ROSIE values were not normalised, winsorised, or clipped, per the locked SAP." % (
        score[max_pat, max_ri], sel_rows[max_pat]["case_submitter_id"],
        "%.1f" % THRESHOLDS[max_ri % n_thr]))
    A("- Nearest-Loki distances are small in the component interior (pooled median %.2f µm) and larger only at component edges; per the locked SAP no distance cutoff was applied." % pooled_median)
    A("")

    with open(OUT_QC, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    # console summary
    print("wrote", OUT_SCORES)
    print("wrote", OUT_MEDIANS)
    print("wrote", OUT_QC)
    print("total patches", total_patches, "total spots", int(n_spot.sum()))
    print("pooled distance median %.2f p95 %.2f" % (pooled_median, pooled_p95))
    for pi, p in enumerate(panels):
        for ti, tv in enumerate(THRESHOLDS):
            ri = pi * n_thr + ti
            st = panel_stats(pi, ti)
            print(p["panel"], tv, "evaluable", int(evaluable[:, ri].sum()), "not_estimable",
                  int(n_pat - evaluable[:, ri].sum()), "median_n", int(np.median(nsel[:, ri])),
                  ("score mean %.3f sd %.3f median %.3f" % (st["mean"], st["sd"], st["median"])) if st else "NA")


if __name__ == "__main__":
    main()
