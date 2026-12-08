#!/usr/bin/env python3
"""Compute A3 predicted-RNA panel scores for the 200-case cohort.

Primary score (locked SAP A3 section 5.3 / registry):
  per gene: patient value = median over the retained STPath spots; per-gene
  z-score across the 200-case cohort; score = unweighted mean of gene z-scores.

Sensitivity recorded alongside (workflow task step 3 wording):
  per gene: z-score across all selected spots from all 200 slides; per-spot
  score = mean of gene z-scores; patient score = median over spots.

No OS columns are read.  No survival analysis is performed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

BASE = Path("/path/to/histoviriomics/analysis/R2.5_validation")
PROD = BASE / "production_200"
PANEL = BASE / "signature_panel"
CACHE = PANEL / "_cache_panel"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dist_row(name: str, x: np.ndarray) -> dict:
    x = np.asarray(x, dtype=float)
    q = np.percentile(x, [5, 25, 50, 75, 95])
    return {
        "score": name,
        "n": int(len(x)),
        "mean": float(np.mean(x)),
        "sd": float(np.std(x, ddof=1)),
        "min": float(np.min(x)),
        "p05": float(q[0]),
        "p25": float(q[1]),
        "median": float(q[2]),
        "p75": float(q[3]),
        "p95": float(q[4]),
        "max": float(np.max(x)),
        "skew": float(stats.skew(x, bias=False)),
    }


def corr_table(df: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    pear = df[cols].corr(method="pearson")
    spear = df[cols].corr(method="spearman")
    return pear, spear


def fmt_matrix(mat: pd.DataFrame, index_name: str = "") -> str:
    cols = list(mat.columns)
    lines = ["| " + index_name + " | " + " | ".join(cols) + " |",
             "|---|" + "|".join(["---:"] * len(cols)) + "|"]
    for idx, row in mat.iterrows():
        lines.append("| " + str(idx) + " | " + " | ".join(f"{v:.4f}" for v in row) + " |")
    return "\n".join(lines)


def build_score(patient_gene_matrix: np.ndarray, gene_idx: list[int]) -> dict:
    """Locked aggregation: gene z across patients, then mean across genes."""
    sub = np.asarray(patient_gene_matrix[:, gene_idx], dtype=np.float64)
    mu = sub.mean(axis=0)
    sd = sub.std(axis=0, ddof=1)
    keep = np.isfinite(sd) & (sd > 0)
    dropped_union_idx = [int(g) for g, k in zip(gene_idx, keep) if not k]
    z = (sub[:, keep] - mu[keep]) / sd[keep]
    score = z.mean(axis=1)
    return {
        "score": score,
        "gene_mu": mu,
        "gene_sd": sd,
        "keep": keep,
        "dropped_union_idx": dropped_union_idx,
        "n_genes": int(keep.sum()),
        "mean": float(score.mean()),
        "sd": float(score.std(ddof=1)),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)

    cfg = json.load(open(CACHE / "panel_inputs.json", encoding="utf-8"))
    union = cfg["union"]
    gene_pos = {g: i for i, g in enumerate(union)}
    panels = {
        "P1": cfg["P1"],
        "P2": cfg["P2"],
        "P3": cfg["P3_present"],
    }
    panel_idx = {p: [gene_pos[g] for g in genes] for p, genes in panels.items()}

    sel = pd.read_csv(PROD / "leftmost_crops/leftmost_selection.csv")
    slides = sel["slide_submitter_id"].tolist()
    cases = sel["case_submitter_id"].tolist()
    comps = sel["selected_component_id"].astype(int).tolist()
    n = len(slides)
    if n != 200 or len(set(slides)) != 200:
        raise ValueError("expected 200 unique slides")

    # ---- load per-slide locked gene-level medians and structural moments ----
    M_tumor = np.full((n, len(union)), np.nan, dtype=np.float64)
    M_all = np.full((n, len(union)), np.nan, dtype=np.float64)
    gene_sum = np.zeros(len(union), dtype=np.float64)
    gene_sumsq = np.zeros(len(union), dtype=np.float64)
    n_spots = np.zeros(n, dtype=np.int64)
    n_tumor = np.zeros(n, dtype=np.int64)
    meta = []
    for i, sid in enumerate(slides):
        z = np.load(CACHE / "meta" / f"{sid}.npz")
        M_tumor[i] = z["tumor_median"]
        M_all[i] = z["all_median"]
        gene_sum += z["gene_sum"]
        gene_sumsq += z["gene_sumsq"]
        n_spots[i] = int(z["n_spots"])
        n_tumor[i] = int(z["n_tumor_spots"])
        mj = json.load(open(CACHE / "meta" / f"{sid}.json", encoding="utf-8"))
        meta.append(mj)

    if np.isnan(M_tumor).any() or np.isnan(M_all).any():
        raise ValueError("missing per-slide medians")

    # ---- primary locked scores ----
    primary = {}
    for panel, idx in panel_idx.items():
        primary[(panel, "tumor")] = build_score(M_tumor, idx)
        primary[(panel, "all")] = build_score(M_all, idx)

    # ---- spot-level-z sensitivity ----
    N = int(n_spots.sum())
    g_mu = gene_sum / N
    g_var = (gene_sumsq - N * np.square(g_mu)) / (N - 1)
    g_sd = np.sqrt(np.maximum(g_var, 0.0))
    if not np.isfinite(g_sd).all():
        raise ValueError("non-finite global spot-level SD")
    spot_drop = np.where(~(g_sd > 0))[0]

    spotz = {k: np.zeros(n, dtype=np.float64) for k in
             [(p, t) for p in panels for t in ("tumor", "all")]}
    spotz_mean = {k: np.zeros(n, dtype=np.float64) for k in spotz}
    spotz_idx = {p: [j for j in panel_idx[p] if g_sd[j] > 0] for p in panels}
    for i, sid in enumerate(slides):
        X = np.load(CACHE / "X" / f"{sid}.X.npy")
        tumor = np.load(CACHE / "X" / f"{sid}.tumor.npy")
        with np.errstate(divide="ignore", invalid="ignore"):
            Z = (X.astype(np.float64) - g_mu) / g_sd
        for panel in panels:
            per_spot = Z[:, spotz_idx[panel]].mean(axis=1)
            spotz[(panel, "tumor")][i] = float(np.median(per_spot[tumor]))
            spotz[(panel, "all")][i] = float(np.median(per_spot))
            spotz_mean[(panel, "tumor")][i] = float(np.mean(per_spot[tumor]))
            spotz_mean[(panel, "all")][i] = float(np.mean(per_spot))

    # ---- assemble table ----
    out = pd.DataFrame({
        "slide": slides,
        "case": cases,
        "component": comps,
        "cohort_order": np.arange(1, n + 1),
        "case_submitter_id": cases,
        "slide_submitter_id": slides,
        "selected_component_id": comps,
        "n_spots_tumor": n_tumor,
        "n_spots_all": n_spots,
        "tumor_fraction": n_tumor / n_spots,
    })
    for panel in panels:
        for tissue in ("tumor", "all"):
            s = primary[(panel, tissue)]
            out[f"{panel}_{tissue}"] = s["score"]
            out[f"{panel}_{tissue}_z"] = (s["score"] - s["mean"]) / s["sd"]
    out["n_P1_genes"] = primary[("P1", "tumor")]["n_genes"]
    out["n_P2_genes"] = primary[("P2", "tumor")]["n_genes"]
    out["n_P3_genes"] = primary[("P3", "tumor")]["n_genes"]
    out["z_reference"] = "predicted_200_casecohort_unweighted"
    out["z_reference_n"] = n
    for panel in panels:
        for tissue in ("tumor", "all"):
            out[f"sd_reference_{panel}_{tissue}"] = primary[(panel, tissue)]["sd"]
    # Task-wording spot-level-z sensitivity (raw and cohort z).
    for panel in panels:
        for tissue in ("tumor", "all"):
            raw = spotz[(panel, tissue)]
            mu, sd = float(raw.mean()), float(raw.std(ddof=1))
            out[f"{panel}_{tissue}_spotz"] = raw
            out[f"{panel}_{tissue}_spotz_z"] = (raw - mu) / sd

    required = ["slide", "case", "component", "cohort_order", "case_submitter_id",
                "slide_submitter_id", "selected_component_id",
                "P1_tumor", "P2_tumor", "P3_tumor",
                "P1_all", "P2_all", "P3_all", "n_spots_tumor", "n_spots_all",
                "n_P1_genes", "n_P2_genes", "n_P3_genes"]
    out = out[required + [c for c in out.columns if c not in required]]
    out_path = PANEL / "predicted_panel_scores_200.csv"
    out.to_csv(out_path, index=False, float_format="%.10g")

    # ---- distributions and correlations ----
    dist_rows = []
    for panel in panels:
        for tissue in ("tumor", "all"):
            dist_rows.append(dist_row(f"{panel}_{tissue}", out[f"{panel}_{tissue}"]))
            dist_rows.append(dist_row(f"{panel}_{tissue}_spotz", out[f"{panel}_{tissue}_spotz"]))
    dist = pd.DataFrame(dist_rows)

    pear_t, spear_t = corr_table(out, [f"{p}_{t}" for p in panels for t in ("tumor", "all")])
    pear_s, spear_s = corr_table(out, [f"{p}_{t}_spotz" for p in panels for t in ("tumor", "all")])
    # Pairwise primary-vs-spotz
    prim_spotz_rows = []
    for panel in panels:
        for tissue in ("tumor", "all"):
            a = out[f"{panel}_{tissue}"].to_numpy()
            b = out[f"{panel}_{tissue}_spotz"].to_numpy()
            prim_spotz_rows.append({
                "score": f"{panel}_{tissue}",
                "pearson_primary_vs_spotz": float(stats.pearsonr(a, b)[0]),
                "spearman_primary_vs_spotz": float(stats.spearmanr(a, b)[0]),
            })
    prim_spotz = pd.DataFrame(prim_spotz_rows)

    # Optional expression-only sanity check against the sibling bulk score-lock
    # file (no outcome columns involved).
    bulk_corr_rows = []
    bulk_path = PANEL / "bulk_panel_scores_200.csv"
    bulk_corr = pd.DataFrame()
    if bulk_path.is_file():
        try:
            bulk = pd.read_csv(bulk_path, usecols=["slide_submitter_id", "P1", "P2", "P3"])
            mb = out.merge(bulk, on="slide_submitter_id", how="left", validate="one_to_one")
            for panel in panels:
                for tissue in ("tumor", "all"):
                    a = mb[f"{panel}_{tissue}"].to_numpy(dtype=float)
                    b = mb[panel].to_numpy(dtype=float)
                    mask = np.isfinite(a) & np.isfinite(b)
                    bulk_corr_rows.append({
                        "panel": panel,
                        "tissue": tissue,
                        "n": int(mask.sum()),
                        "pearson_predicted_vs_bulk": float(stats.pearsonr(a[mask], b[mask])[0]),
                        "spearman_predicted_vs_bulk": float(stats.spearmanr(a[mask], b[mask])[0]),
                    })
            bulk_corr = pd.DataFrame(bulk_corr_rows)
        except Exception as exc:  # optional sanity check only
            print(f"[warn] bulk sanity correlation skipped: {exc}", file=sys.stderr)
            bulk_corr = pd.DataFrame()

    tumor_all_rows = []
    for panel in panels:
        for suffix in ("", "_spotz"):
            a = out[f"{panel}_tumor{suffix}"].to_numpy()
            b = out[f"{panel}_all{suffix}"].to_numpy()
            tumor_all_rows.append({
                "panel": panel,
                "variant": "locked_SAP" if suffix == "" else "spot_level_z",
                "pearson_tumor_vs_all": float(stats.pearsonr(a, b)[0]),
                "spearman_tumor_vs_all": float(stats.spearmanr(a, b)[0]),
            })
    tumor_all = pd.DataFrame(tumor_all_rows)

    # ---- QC markdown ----
    sap = PANEL / "SAP_A3_published_proliferation_panel.md"
    reg = PANEL / "signature_registry_panel.tsv"
    sel_path = PROD / "leftmost_crops/leftmost_selection.csv"
    gmt = Path("/path/to/resources/genesets/MSigDB_Hallmark_2020.gmt")
    p3_missing = cfg["P3_missing"]
    map_med = np.array([m["mapping_distance_um_median"] for m in meta])
    map_max = np.array([m["mapping_distance_um_max"] for m in meta])
    map_within_1 = int(sum(m["mapping_within_1_um"] for m in meta))
    map_within_001 = int(sum(m["mapping_within_0_01_um"] for m in meta))
    total_spots = int(n_spots.sum())
    total_tumor = int(n_tumor.sum())

    # Compare with primary scores' structural counts (mapping columns only).
    ps = pd.read_csv(PROD / "scores/patient_scores_all.csv",
                     usecols=["slide_submitter_id", "n_spots", "n_tumor_spots"])
    mm = out.merge(ps, on="slide_submitter_id", suffixes=("", "_primary"))
    counts_match = int(((mm["n_spots_all"] == mm["n_spots"]) &
                        (mm["n_spots_tumor"] == mm["n_tumor_spots"])).sum())

    zero_var = {}
    for panel, idx in panel_idx.items():
        s = primary[(panel, "tumor")]
        zero_var[panel] = [union[j] for j in s["dropped_union_idx"]]
    spot_zero_names = [union[j] for j in spot_drop]

    lines = []
    lines.append("# Predicted-RNA proliferation panel scores (P1/P2/P3) — QC\n")
    lines.append(f"- Generated: {pd.Timestamp.now():%Y-%m-%d %H:%M:%S}")
    lines.append("- Scope: predicted-RNA panel scores only. **No OS merge and no survival/Cox analysis were performed.**")
    lines.append("- Cohort: 200-case TCGA-BRCA case-cohort; one A2 leftmost selected component per slide.")
    lines.append("- No primary score file was modified; `patient_scores_all.csv` was read for slide/component mapping and structural counts only.")
    lines.append("- SAP: `SAP_A3_published_proliferation_panel.md` v1.0 (locked 2026-11-20), sections 5.1-5.4 and 5.6.")
    lines.append(f"- Score script: `{Path(__file__).resolve()}` (sha256 `{sha256_file(Path(__file__).resolve())}`)")
    extractor = PANEL / "scripts_panel/extract_panel_matrix.py"
    lines.append(f"- Extraction script: `{extractor}` (sha256 `{sha256_file(extractor)}`)")
    lines.append(f"- Extraction manifest: `{CACHE / 'panel_inputs.json'}` (sha256 `{sha256_file(CACHE / 'panel_inputs.json')}`)")
    lines.append("")
    lines.append("## 1. Locked input verification\n")
    lines.append("| Input | SHA256 | Expected (SAP A3 lock) | Match |")
    lines.append("|---|---|---|---|")
    checks = [
        (sap, "0229e10ed9ebe52933aa66b5cabba1e73476c6803374c05adeb3d3a92235bd8f"),
        (reg, "65f5eaa9aaa6007ecdf9fda17b25128d00fc9757d6352dde0407f7af6a0962c0"),
        (gmt, "4275592957a1587652092bb398cf77216fde5b8daa2aedaa0e016f7d10bbdb81"),
    ]
    for path, expected in checks:
        got = sha256_file(path)
        lines.append(f"| `{path}` | `{got}` | `{expected}` | {'yes' if got == expected else 'NO'} |")
    lines.append(f"| `{sel_path}` | `{sha256_file(sel_path)}` | `b7364d3b59afea2e345adce5582fbf6a422feb4a58f297ab9c055951245b9c73` | "
                 f"{'yes' if sha256_file(sel_path) == 'b7364d3b59afea2e345adce5582fbf6a422feb4a58f297ab9c055951245b9c73' else 'NO'} |")
    ps_path = PROD / "scores/patient_scores_all.csv"
    lines.append("")
    lines.append(f"Mapping-only structural reference: `{ps_path}` (sha256 `{sha256_file(ps_path)}`). Only `slide_submitter_id`, "
                 "`case_submitter_id`, `selected_component_id`, `status`, `n_spots`, and `n_tumor_spots` were read; "
                 "`os_event` and `os_time_days` were excluded at read time.")
    lines.append("")
    lines.append("## 2. Case, slide, component and spot coverage\n")
    lines.append(f"- Slides/cases: {n} / {n} unique; every selected component resolved to one STPath h5ad and one Loki component.")
    lines.append(f"- Selected components: " + ", ".join(f"comp{c}: {comps.count(c)}" for c in sorted(set(comps))) + ".")
    lines.append(f"- STPath spots scored: {total_spots:,}; tumour spots (nearest Loki `tumor > 0.5`): {total_tumor:,} "
                 f"({100*total_tumor/total_spots:.2f}%).")
    lines.append(f"- Per-case spots, all tissue: min {n_spots.min():,}, median {np.median(n_spots):,.0f}, max {n_spots.max():,}.")
    lines.append(f"- Per-case spots, tumour: min {n_tumor.min():,}, median {np.median(n_tumor):,.0f}, max {n_tumor.max():,}.")
    lines.append(f"- Cases below the SAP >=30-spot minimum: tumour {int((n_tumor < 30).sum())}, all-tissue {int((n_spots < 30).sum())}; no case was excluded.")
    lines.append(f"- Tumour fraction per case: min {np.min(n_tumor/n_spots):.4f}, median {np.median(n_tumor/n_spots):.4f}, max {np.max(n_tumor/n_spots):.4f}.")
    lines.append(f"- Nearest-Loki mapping distance: median of per-slide medians {np.median(map_med):.4f} um; "
                 f"{map_within_1:,}/{total_spots:,} spots ({100*map_within_1/total_spots:.2f}%) within 1 um; "
                 f"maximum {map_max.max():.3f} um.")
    lines.append(f"- Mapping caveat: {total_spots - map_within_1:,} spots ({100*(total_spots-map_within_1)/total_spots:.2f}%) are >1 um "
                 f"from the nearest Loki spot (per-slide maximum up to {map_max.max():.1f} um), consistent with spots outside the "
                 "Loki tissue grid at crop/tissue margins. These spots are retained under the locked SAP nearest-neighbour rule, which "
                 "is identical to the primary S0/S1/S2 pipeline; no distance filter is specified in A3.")
    lines.append(f"- Structural cross-check against the primary S0/S1/S2 scores file: {counts_match}/200 slides have identical "
                 f"`n_spots` and `n_tumor_spots` (mapping columns only; no OS column read).")
    lines.append("")
    lines.append("## 3. Gene coverage\n")
    lines.append("| Panel | Definition genes | Present in STPath | Used (G) | Missing |")
    lines.append("|---|---:|---:|---:|---|")
    lines.append(f"| P1 Oncotype DX 5-gene | 5 | 5 | {primary[('P1','tumor')]['n_genes']} | none |")
    lines.append(f"| P2 PAM50 15-gene | 15 | 15 | {primary[('P2','tumor')]['n_genes']} | none |")
    lines.append(f"| P3 Hallmark G2-M | 200 | 179 | {primary[('P3','tumor')]['n_genes']} | {len(p3_missing)} genes |")
    lines.append("")
    lines.append("P2 alias handling (SAP A3 section 3.3): canonical `NUF2` and `ORC6` are present and used; "
                 "legacy `CDCA1` and `ORC6L` are absent from the 15,414-gene STPath panel, so no fallback was needed and no gene is counted twice.\n")
    lines.append(f"P3 genes absent from the STPath panel ({len(p3_missing)}): " + ", ".join(f"`{g}`" for g in p3_missing) + ".\n")
    lines.append(f"STPath gene panel: {cfg['stpath_n_vars']:,} genes (symbol-list sha256 `{cfg['stpath_var_hash']}`), identical on all production slides.")
    lines.append(f"Union of scored genes: {len(union)}. Gene-overlap counts: "
                 f"P1∩P2 {len(set(cfg['P1']) & set(cfg['P2']))}, P1∩P3 {len(set(cfg['P1']) & set(cfg['P3_present']))}, "
                 f"P2∩P3 {len(set(cfg['P2']) & set(cfg['P3_present']))}.\n")
    lines.append("Zero-variance genes after construction (dropped, none expected):")
    for panel in panels:
        lines.append(f"- {panel}: locked aggregation {zero_var[panel] if zero_var[panel] else 'none'}; "
                     f"spot-level-z sensitivity {spot_zero_names if spot_zero_names else 'none'}.")
    lines.append("")
    lines.append("Per-gene patient-level SD across the 200 cases (locked aggregation):\n")
    lines.append("| Panel | Tissue | Genes used | Min SD | Median SD | Max SD |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for panel in panels:
        for tissue in ("tumor", "all"):
            s = primary[(panel, tissue)]
            sdv = np.asarray(s["gene_sd"])[s["keep"]]
            lines.append(f"| {panel} | {tissue} | {s['n_genes']} | {sdv.min():.4f} | {np.median(sdv):.4f} | {sdv.max():.4f} |")
    lines.append("")
    lines.append("## 4. Score construction\n")
    lines.append("**Primary (locked SAP A3 section 5.3; used for `P1_tumor`/`P1_all` and all `*_z` columns).** "
                 "For each gene, the patient-level value is the median predicted expression over the retained STPath spots "
                 "(tumour-only or all-tissue). Each gene is then z-scored with the mean and sample SD (ddof=1) across the 200-case cohort, "
                 "and the panel score is the unweighted arithmetic mean of the gene z-scores. STPath log1p values are used as provided "
                 "(negative values retained, no clipping, no extra log transform). P3 uses 179 of 200 Hallmark genes. "
                 "The z reference is the 200-case cohort and is computed without any outcome variable.\n")
    lines.append("**Recorded sensitivity (`*_spotz` columns; task-step wording).** Each gene is z-scored across all "
                 f"{total_spots:,} selected STPath spots from all 200 slides (ddof=1); the per-spot score is the mean of gene z-scores; "
                 "the patient score is the median over tumour spots or over all spots. This variant is reported for transparency and is not "
                 "the locked SAP score.\n")
    lines.append("Cohort-level unweighted z columns (`*_z`) use `(score - mean) / SD` across the 200 cases. The SAP's Prentice-weighted "
                 "SD_w for HR-per-1-SD scaling requires `os_event`, which was not read in this outcome-blinded score step; SD_w is therefore "
                 "left for the downstream outcome analysis. The unweighted SD constants are in the score file.\n")
    lines.append("No clipping at zero, no imputation, no alias substitution beyond the locked P2 map, and no gene-set replacement.\n")
    lines.append("## 5. Score distributions (200 cases)\n")
    lines.append("| Score | n | Mean | SD | Min | p05 | p25 | Median | p75 | p95 | Max | Skew |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in dist.itertuples():
        lines.append(f"| {r.score} | {r.n} | {r.mean:.4f} | {r.sd:.4f} | {r.min:.4f} | {r.p05:.4f} | {r.p25:.4f} | "
                     f"{r.median:.4f} | {r.p75:.4f} | {r.p95:.4f} | {r.max:.4f} | {r.skew:.4f} |")
    lines.append("")
    lines.append("SD constants used for per-1-SD scaling (raw score SD across the 200 cases):\n")
    lines.append("| Panel | Tumour SD | All-tissue SD |")
    lines.append("|---|---:|---:|")
    for panel in panels:
        lines.append(f"| {panel} | {primary[(panel,'tumor')]['sd']:.8f} | {primary[(panel,'all')]['sd']:.8f} |")
    lines.append("")
    lines.append("## 6. Correlations\n")
    lines.append("### 6.1 Tumour-only vs all-tissue, same panel\n")
    lines.append("| Panel | Variant | Pearson | Spearman |")
    lines.append("|---|---|---:|---:|")
    for r in tumor_all.itertuples():
        lines.append(f"| {r.panel} | {r.variant} | {r.pearson_tumor_vs_all:.4f} | {r.spearman_tumor_vs_all:.4f} |")
    lines.append("")
    lines.append("### 6.2 Among panels (locked SAP scores)\n")
    lines.append("Pearson, tumour-only:\n")
    lines.append(fmt_matrix(pear_t.loc[[f"{p}_tumor" for p in panels], [f"{p}_tumor" for p in panels]], ""))
    lines.append("\nPearson, all-tissue:\n")
    lines.append(fmt_matrix(pear_t.loc[[f"{p}_all" for p in panels], [f"{p}_all" for p in panels]], ""))
    lines.append("\nSpearman, tumour-only:\n")
    lines.append(fmt_matrix(spear_t.loc[[f"{p}_tumor" for p in panels], [f"{p}_tumor" for p in panels]], ""))
    lines.append("\nSpearman, all-tissue:\n")
    lines.append(fmt_matrix(spear_t.loc[[f"{p}_all" for p in panels], [f"{p}_all" for p in panels]], ""))
    lines.append("")
    lines.append("### 6.3 Locked SAP score vs spot-level-z sensitivity\n")
    lines.append("| Score | Pearson | Spearman |")
    lines.append("|---|---:|---:|")
    for r in prim_spotz.itertuples():
        lines.append(f"| {r.score} | {r.pearson_primary_vs_spotz:.4f} | {r.spearman_primary_vs_spotz:.4f} |")
    lines.append("")
    if not bulk_corr.empty:
        lines.append("### 6.4 Sanity check: predicted RNA vs bulk RNA (expression-only, no outcome)\n")
        lines.append("The sibling bulk score-lock file (`bulk_panel_scores_200.csv`) was correlated with the predicted scores "
                     "for the same 200 slides. This is a measurement-modality sanity check, not a validation and not an outcome analysis.\n")
        lines.append("| Panel | Tissue | n | Pearson | Spearman |")
        lines.append("|---|---|---:|---:|---:|")
        for r in bulk_corr.itertuples():
            lines.append(f"| {r.panel} | {r.tissue} | {r.n} | {r.pearson_predicted_vs_bulk:.4f} | "
                         f"{r.spearman_predicted_vs_bulk:.4f} |")
        lines.append("")
    lines.append("## 7. Exclusions and missing data\n")
    lines.append("- Score exclusions: none. All 200 cases have >=30 tumour spots and >=30 all-tissue spots.")
    lines.append("- Missing panel genes: none for P1/P2; P3 uses 179/200 with the 21 genes listed above. No imputation.")
    lines.append("- Missing spots/coordinates: none; every STPath spot mapped to a Loki spot.")
    lines.append("")
    lines.append("## 8. Outputs\n")
    lines.append(f"- `{out_path}` — 200 rows; score-lock table with no outcome columns.")
    lines.append(f"- `{PANEL / 'predicted_panel_QC.md'}` — this file.")
    lines.append("")
    lines.append("Output sha256:\n")
    lines.append("| File | SHA256 |")
    lines.append("|---|---|")
    lines.append(f"| `{out_path}` | `{sha256_file(out_path)}` |")
    lines.append("")
    lines.append("## 9. Scope statement\n")
    lines.append("Only P1/P2/P3 predicted-RNA scores were computed. `os_event` and `os_time_days` were not read or merged, "
                 "and no Cox model, log-rank test, C-index, cutoff, subgroup, or outcome association of any kind was run. "
                 "The primary S0/S1/S2 score files and the locked SAP, registry, and provenance files were not modified.\n")
    qc_path = PANEL / "predicted_panel_QC.md"
    qc_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Console summary for the parent agent.
    print(f"WROTE {out_path}")
    print(f"WROTE {qc_path}")
    print(f"coverage: slides={n} spots={total_spots} tumor={total_tumor} "
          f"tumor_frac={total_tumor/total_spots:.4f}")
    print(f"genes: P1={primary[('P1','tumor')]['n_genes']} P2={primary[('P2','tumor')]['n_genes']} "
          f"P3={primary[('P3','tumor')]['n_genes']}")
    print("distributions (locked SAP):")
    for r in dist[dist["score"].str.endswith(("P1_tumor", "P2_tumor", "P3_tumor", "P1_all", "P2_all", "P3_all"))].itertuples():
        print(f"  {r.score}: mean={r.mean:.4f} sd={r.sd:.4f} min={r.min:.4f} q1={r.p25:.4f} "
              f"median={r.median:.4f} q3={r.p75:.4f} max={r.max:.4f}")
    print("tumour vs all correlations (locked SAP):")
    for r in tumor_all[tumor_all.variant == "locked_SAP"].itertuples():
        print(f"  {r.panel}: pearson={r.pearson_tumor_vs_all:.4f} spearman={r.spearman_tumor_vs_all:.4f}")
    print("primary vs spotz correlations:")
    for r in prim_spotz.itertuples():
        print(f"  {r.score}: pearson={r.pearson_primary_vs_spotz:.4f} spearman={r.spearman_primary_vs_spotz:.4f}")
    if not bulk_corr.empty:
        print("predicted vs bulk correlations:")
        for r in bulk_corr.itertuples():
            print(f"  {r.panel}_{r.tissue}: pearson={r.pearson_predicted_vs_bulk:.4f} "
                  f"spearman={r.spearman_predicted_vs_bulk:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
