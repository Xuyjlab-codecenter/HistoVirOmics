#!/usr/bin/env python3
"""R1.8 Atera pathway-level measured-vs-predicted validation (RNA only).

For one Atera sample:
  - map STPath 112-px spot centres to the measured micrometre frame (same
    affine / spot matching as the prior R1.1 Atera validation);
  - assign measured cells to spot centres with radius = spot_spacing / 2
    (the 30.7 um pseudospot rule) and keep spots with >= 5 cells;
  - aggregate measured counts, logCPM, intersect genes with STPath output;
  - AUCell for the 84-row production KEGG metabolic pathway dictionary (auc_threshold = 0.05,
    i.e. top 5% of genes; pathways with >= 5 overlapping genes);
  - per-pathway Spearman/Pearson/ICC/calibration/residual metrics with
    bootstrap CI for Spearman;
  - save score matrix, residual model, per-pathway CSV and QC JSON.

RNA only: no protein claims.
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import anndata as ad
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.stats import rankdata

ROOT = "/path/to/histoviriomics/analysis/Atera_validation"
OUT = os.environ.get("ATERA_PATHWAY_OUT", "/path/to/histoviriomics/analysis/R1.8_uncertainty/atera_pathway_fullmap")
PATHWAY_MAP = ("/path/to/histoviriomics/analysis/R2.5_validation/hest_pilot/brca/"
               "results/pathway_gene_set_map.csv")
GENE_SETS = "/path/to/histoviriomics/辅助材料/kegg_metabolic_genesets_hsa.csv"

SEED = 20261118
AUC_THRESHOLD = 0.05          # aucMaxRank = top 5% of genes
MIN_OVERLAP_GENES = 5         # pathway evaluable if >= 5 genes in matrix
MIN_CELLS_PER_SPOT = 5        # pseudospot rule
N_BOOT = 1000                 # bootstrap resamples for Spearman CI
NUM_WORKERS = 8
BOOT_CHUNK = 200

SAMPLES = {
    "WTA_Preview_FFPE_Breast_Cancer": dict(
        role="primary", label="Breast",
        # affine from the prior R1.1 Atera breast run (03_atera_metrics.py);
        # this sample's meta JSON predates the generic affine fields.
        meta=None,
        affine_A_xy=[[0.012629412318247074, 1.2883796127033547],
                     [-1.2884365525468615, 0.015321689877289097]],
        affine_T=[-2675.253648818707, 30398.146727691565],
        global_um=0.2125,
    ),
    "WTA_Preview_FFPE_Cervical_Cancer": dict(
        role="secondary", label="Cervical",
        meta=os.path.join(ROOT, "data",
                          "WTA_Preview_FFPE_Cervical_Cancer_meta.json")),
    "Atera_CRC": dict(
        role="secondary", label="CRC",
        meta=os.path.join(ROOT, "data", "Atera_CRC_meta.json")),
}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def get_affine(cfg):
    if cfg.get("meta"):
        m = json.load(open(cfg["meta"]))
        return (np.asarray(m["affine_A_xy"], dtype=float),
                np.asarray(m["affine_T"], dtype=float),
                float(m["global_um"]))
    return (np.asarray(cfg["affine_A_xy"], dtype=float),
            np.asarray(cfg["affine_T"], dtype=float),
            float(cfg["global_um"]))


def _norm_pathway(name):
    """Match production names to the dictionary.

    The HEST map wrote the three slash-containing names with `` _ `` because
    the original CSV export replaced ``/`` to keep file names simple.
    """
    text = str(name).replace(" _ ", " / ")
    return " ".join(text.split()).strip().lower()


def load_pathway_sets(common_genes):
    """Return the 84 production metabolic pathways scored with the production
    gene dictionary (the same CSV the pipeline uses in 11_aucell.py)."""
    src = pd.read_csv(GENE_SETS)
    src["dict_name"] = src["pathway_name"].str.replace(
        r" - Homo sapiens \(human\)$", "", regex=True)
    dict_sets = {k: sorted(set(v.dropna().astype(str)))
                 for k, v in src.groupby("dict_name")["gene_symbol"]}
    by_norm = {_norm_pathway(k): k for k in dict_sets}
    mp = pd.read_csv(PATHWAY_MAP)
    rows = []
    for _, r in mp.iterrows():
        key = by_norm.get(_norm_pathway(r["pathway"]))
        genes_dict = dict_sets.get(key, []) if key else []
        key_set = set(genes_dict)
        overlap = [g for g in common_genes if g in key_set]
        rows.append(dict(
            pathway=r["pathway"],
            gmt_name=key if key else "",
            n_genes_gmt=len(genes_dict),
            n_overlap_genes=len(overlap),
            evaluable=len(overlap) >= MIN_OVERLAP_GENES,
            genes=overlap))
    return pd.DataFrame(rows)


def icc_2_1(a, b):
    """Two-way random-effects, absolute-agreement, single-measure ICC(2,1)."""
    x = np.column_stack([np.asarray(a, float), np.asarray(b, float)])
    n, k = x.shape
    grand = x.mean()
    row = x.mean(1)
    col = x.mean(0)
    msr = k * np.sum((row - grand) ** 2) / (n - 1)
    msc = n * np.sum((col - grand) ** 2) / (k - 1)
    mse = np.sum((x - row[:, None] - col[None, :] + grand) ** 2) / \
        ((n - 1) * (k - 1))
    denom = msr + (k - 1) * mse + k * (msc - mse) / n
    return float((msr - mse) / denom) if denom > 0 else np.nan


def bootstrap_spearman(rm, rp, boot_idx):
    """Percentile bootstrap CI for Spearman from precomputed ranks."""
    B = boot_idx.shape[0]
    out = np.empty(B, dtype=np.float64)
    for start in range(0, B, BOOT_CHUNK):
        idx = boot_idx[start:start + BOOT_CHUNK]
        a = rm[idx]
        b = rp[idx]
        a = a - a.mean(1, keepdims=True)
        b = b - b.mean(1, keepdims=True)
        num = (a * b).sum(1)
        den = np.sqrt((a * a).sum(1) * (b * b).sum(1))
        with np.errstate(invalid="ignore", divide="ignore"):
            out[start:start + BOOT_CHUNK] = num / den
    out = out[np.isfinite(out)]
    if out.size == 0:
        return np.nan, np.nan
    lo, hi = np.percentile(out, [2.5, 97.5])
    return float(lo), float(hi)


def describe(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return dict(median=float(np.median(x)), q25=float(np.quantile(x, .25)),
                q75=float(np.quantile(x, .75)),
                iqr=float(np.quantile(x, .75) - np.quantile(x, .25)),
                mean=float(np.mean(x)), min=float(np.min(x)),
                max=float(np.max(x)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", required=True, choices=list(SAMPLES))
    args = ap.parse_args()
    sample = args.sample
    cfg = SAMPLES[sample]
    os.makedirs(OUT, exist_ok=True)
    t_start = time.time()
    log(f"{sample}: start")

    # ---------------- load predicted + measured ----------------
    A, T, um_scale = get_affine(cfg)
    pred = ad.read_h5ad(os.path.join(ROOT, "stpath", sample,
                                     "pred_gene_expression.h5ad"))
    coords = pd.read_csv(os.path.join(ROOT, "stpath", sample,
                                      "pred_coords.csv"), index_col=0)
    xy_um = (coords[["x", "y"]].to_numpy() @ A.T + T) * um_scale
    pred_genes = np.asarray(pred.var_names.astype(str))
    Xp_full = np.asarray(pred.X, dtype=np.float32)
    del pred
    log(f"predicted {Xp_full.shape}, spots {len(xy_um)}, "
        f"um range {xy_um.min(0)} .. {xy_um.max(0)}")

    meas = ad.read_h5ad(os.path.join(ROOT, "data",
                                     f"{sample}_measured.h5ad"))
    mxy = np.asarray(meas.obsm["spatial"])
    meas_genes = np.asarray(meas.var_names.astype(str))
    n_meas_cells = int(meas.n_obs)
    log(f"measured {meas.shape}, um range {mxy.min(0)} .. {mxy.max(0)}")

    # ---------------- spots: 30.7 um pseudospot rule ----------------
    dnn, _ = cKDTree(xy_um).query(xy_um, k=2)
    spacing = float(np.median(dnn[:, 1]))
    radius = spacing / 2.0
    lists = cKDTree(mxy).query_ball_point(xy_um, r=radius)
    n_cells = np.array([len(x) for x in lists], dtype=np.int32)
    rows, cols = [], []
    for i, lst in enumerate(lists):
        if lst:
            rows.extend([i] * len(lst))
            cols.extend(lst)
    M = csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                   shape=(len(xy_um), meas.n_obs))
    n_matched = int((n_cells >= 1).sum())
    log(f"spot spacing {spacing:.3f} um, radius {radius:.3f} um, "
        f"assigned cells {M.nnz}, spots with cells {n_matched}, "
        f"spots >= {MIN_CELLS_PER_SPOT} cells {int((n_cells >= MIN_CELLS_PER_SPOT).sum())}")

    # ---------------- gene matching (same as prior Atera validation) ----
    pidx = {g: i for i, g in enumerate(pred_genes)}
    midx = {g: i for i, g in enumerate(meas_genes)}
    common = [g for g in meas_genes if g in pidx]
    mi = np.array([midx[g] for g in common])
    pi = np.array([pidx[g] for g in common])
    log(f"genes: measured {len(meas_genes)}, predicted {len(pred_genes)}, "
        f"common {len(common)}")

    # ---------------- aggregate measured counts ----------------
    log("aggregating measured counts to spots")
    counts_all = (M @ meas.X).toarray().astype(np.float32)
    del meas, M
    counts = np.ascontiguousarray(counts_all[:, mi])
    del counts_all
    log(f"measured pseudospot matrix {counts.shape}")

    logcpm = np.log1p(counts / np.maximum(counts.sum(1, keepdims=True), 1)
                      * 1e4)
    del counts
    Xp = np.ascontiguousarray(Xp_full[:, pi])
    del Xp_full

    valid = ((n_cells >= MIN_CELLS_PER_SPOT)
             & np.all(np.isfinite(xy_um), axis=1))
    n_valid = int(valid.sum())
    log(f"valid spots (>= {MIN_CELLS_PER_SPOT} cells): {n_valid}")

    # ---------------- pathways / signatures ----------------
    pmap = load_pathway_sets(common)
    pmap.drop(columns=["genes"]).to_csv(
        os.path.join(OUT, f"pathway_map_{sample}.csv"), index=False)
    ev = pmap[pmap.evaluable].reset_index(drop=True)
    log(f"pathways: {len(pmap)} in map, "
        f"{int((pmap.n_genes_gmt > 0).sum())} resolved to production dictionary, "
        f"{len(ev)} evaluable (>= {MIN_OVERLAP_GENES} genes)")

    from pyscenic.aucell import aucell
    from ctxcore.genesig import GeneSignature
    sigs = [GeneSignature(str(r.pathway),
                          {g: 1.0 for g in r.genes}) for _, r in ev.iterrows()]

    spot_names = np.asarray(coords.index.astype(str))[valid]
    genes_use = common

    def run_aucell(mat, tag):
        df = pd.DataFrame(mat, index=spot_names, columns=genes_use)
        t0 = time.time()
        auc = aucell(df, sigs, auc_threshold=AUC_THRESHOLD,
                     noweights=False, normalize=False, seed=SEED,
                     num_workers=NUM_WORKERS)
        del df
        auc = auc.reindex(index=spot_names,
                          columns=[str(r.pathway) for _, r in ev.iterrows()])
        log(f"AUCell {tag}: {auc.shape} in {time.time() - t0:.1f}s, "
            f"NaN={int(np.isnan(auc.values).sum())}")
        return auc

    auc_meas = run_aucell(np.ascontiguousarray(logcpm[valid]), "measured")
    del logcpm
    auc_pred = run_aucell(Xp[valid], "predicted")
    del Xp

    m_auc = auc_meas.to_numpy(dtype=np.float64)
    p_auc = auc_pred.to_numpy(dtype=np.float64)

    # ---------------- per-pathway metrics ----------------
    n = n_valid
    rm_all = rankdata(m_auc, axis=0)
    rp_all = rankdata(p_auc, axis=0)
    rng = np.random.default_rng(SEED)
    boot_idx = rng.integers(0, n, size=(N_BOOT, n), dtype=np.int32)

    rows = []
    residuals = np.empty_like(m_auc, dtype=np.float32)
    for j, r in ev.iterrows():
        m = m_auc[:, j]
        p = p_auc[:, j]
        residuals[:, j] = (m - p).astype(np.float32)
        if np.std(m) < 1e-12 or np.std(p) < 1e-12:
            rows.append(dict(pathway=r.pathway, gmt_name=r.gmt_name,
                             n_genes_gmt=r.n_genes_gmt,
                             n_overlap_genes=r.n_overlap_genes,
                             n_spots=n, measurable=False))
            continue
        rho = float(np.corrcoef(rm_all[:, j], rp_all[:, j])[0, 1])
        pear = float(np.corrcoef(m, p)[0, 1])
        lo, hi = bootstrap_spearman(rm_all[:, j], rp_all[:, j], boot_idx)
        icc = icc_2_1(m, p)
        # calibration: measured = intercept + slope * predicted
        slope = pear * np.std(m) / np.std(p)
        intercept = m.mean() - slope * p.mean()
        resid_cal = m - (intercept + slope * p)
        resid_raw = m - p
        rows.append(dict(
            pathway=r.pathway, gmt_name=r.gmt_name,
            n_genes_gmt=r.n_genes_gmt, n_overlap_genes=r.n_overlap_genes,
            n_spots=n, measurable=True,
            measured_mean=float(m.mean()), measured_sd=float(m.std(ddof=1)),
            measured_min=float(m.min()), measured_max=float(m.max()),
            predicted_mean=float(p.mean()), predicted_sd=float(p.std(ddof=1)),
            predicted_min=float(p.min()), predicted_max=float(p.max()),
            spearman=rho, spearman_ci_lo=lo, spearman_ci_hi=hi,
            spearman_ci_width=(hi - lo) if np.isfinite(lo) else np.nan,
            pearson=pear, icc_2_1=icc,
            calib_slope=float(slope), calib_intercept=float(intercept),
            resid_sd_calib=float(np.sqrt(np.sum(resid_cal ** 2) / (n - 2))),
            resid_sd_raw=float(resid_raw.std(ddof=1)),
            mean_diff_pred_minus_meas=float(np.mean(p - m)),
            rmse_raw=float(np.sqrt(np.mean(resid_raw ** 2)))))
    metrics = pd.DataFrame(rows)
    metrics.insert(0, "sample", sample)
    metrics.insert(1, "role", cfg["role"])
    metrics.to_csv(os.path.join(OUT, f"per_pathway_metrics_{sample}.csv"),
                   index=False)
    log("per-pathway metrics written")

    # ---------------- save score matrix ----------------
    np.savez_compressed(
        os.path.join(OUT, f"pathway_score_matrix_{sample}.npz"),
        measured_auc=m_auc.astype(np.float32),
        predicted_auc=p_auc.astype(np.float32),
        pathways=np.array([str(r.pathway) for _, r in ev.iterrows()]),
        n_overlap_genes=ev.n_overlap_genes.to_numpy(dtype=np.int32),
        spots=spot_names.astype(str),
        xy=xy_um[valid].astype(np.float32),
        n_cells=n_cells[valid].astype(np.int32))

    # ---------------- residual model ----------------
    meas_ok = metrics.measurable.to_numpy()
    res_ok = residuals[:, meas_ok]
    resid_sd = np.std(res_ok.astype(np.float64), axis=0, ddof=1)
    resid_corr = np.corrcoef(res_ok.astype(np.float64), rowvar=False)
    resid_corr = np.atleast_2d(resid_corr)
    np.savez_compressed(
        os.path.join(OUT, f"residual_model_{sample}.npz"),
        residual=res_ok.astype(np.float32),
        residual_sd=resid_sd.astype(np.float64),
        residual_corr=resid_corr.astype(np.float64),
        pathways=np.asarray(list(metrics.pathway[meas_ok]), dtype=str),
        spots=np.asarray(list(spot_names), dtype=str),
        xy=xy_um[valid].astype(np.float32))
    pd.DataFrame(resid_corr,
                 index=metrics.pathway[meas_ok],
                 columns=metrics.pathway[meas_ok]).to_csv(
        os.path.join(OUT, f"residual_corr_{sample}.csv"))
    log("score matrix and residual model written")

    # ---------------- QC + per-sample summary ----------------
    det = metrics[metrics.measurable].copy()
    x = det.spearman.to_numpy()
    qc = dict(
        sample=sample, label=cfg["label"], role=cfg["role"],
        n_spots_predicted=int(len(xy_um)),
        n_spots_with_cells=n_matched,
        n_spots_valid=n_valid,
        frac_spots_valid=float(n_valid / len(xy_um)),
        cells_per_spot=dict(
            median=float(np.median(n_cells)), mean=float(n_cells.mean()),
            q25=float(np.quantile(n_cells, .25)),
            q75=float(np.quantile(n_cells, .75)),
            min=int(n_cells.min()), max=int(n_cells.max()),
            median_valid=float(np.median(n_cells[valid])),
            mean_valid=float(n_cells[valid].mean())),
        spot_spacing_um=spacing, pseudospot_radius_um=radius,
        n_cells_total=n_meas_cells,
        n_genes_measured=int(len(meas_genes)),
        n_genes_predicted=int(len(pred_genes)),
        n_genes_common=int(len(common)),
        n_pathways_in_map=int(len(pmap)),
        n_pathways_resolved_dict=int((pmap.n_genes_gmt > 0).sum()),
        gene_sets_source=GENE_SETS,
        n_pathways_evaluable=int(len(ev)),
        n_pathways_measurable=int(len(det)),
        aucell_nan_measured=int(np.isnan(m_auc).sum()),
        aucell_nan_predicted=int(np.isnan(p_auc).sum()),
        measured_score_range=[float(np.nanmin(m_auc)), float(np.nanmax(m_auc))],
        predicted_score_range=[float(np.nanmin(p_auc)), float(np.nanmax(p_auc))],
        spearman=describe(x),
        frac_spearman_gt_0p3=float((x > 0.3).mean()),
        frac_spearman_gt_0p5=float((x > 0.5).mean()),
        frac_spearman_positive=float((x > 0).mean()),
        frac_ci_lo_gt_0=float((det.spearman_ci_lo > 0).mean()),
        pearson=describe(det.pearson),
        icc_2_1=describe(det.icc_2_1),
        calib_slope=describe(det.calib_slope),
        calib_intercept=describe(det.calib_intercept),
        resid_sd_raw=describe(det.resid_sd_raw),
        resid_sd_calib=describe(det.resid_sd_calib),
        mean_diff_pred_minus_meas=describe(det.mean_diff_pred_minus_meas),
        residual_corr_mean_offdiag=float(
            (resid_corr.sum() - np.trace(resid_corr))
            / (resid_corr.shape[0] * (resid_corr.shape[0] - 1))),
        best_pathways=det.nlargest(10, "spearman")[
            ["pathway", "n_overlap_genes", "spearman", "spearman_ci_lo",
             "spearman_ci_hi", "pearson", "icc_2_1", "calib_slope",
             "resid_sd_raw"]].to_dict(orient="records"),
        worst_pathways=det.nsmallest(5, "spearman")[
            ["pathway", "n_overlap_genes", "spearman", "pearson", "icc_2_1",
             "calib_slope", "resid_sd_raw"]].to_dict(orient="records"),
    )
    # pseudobulk and per-spot pathway-profile concordance
    pb_m = m_auc.mean(0)
    pb_p = p_auc.mean(0)
    qc["pseudobulk_pathway_spearman"] = float(
        np.corrcoef(rankdata(pb_m), rankdata(pb_p))[0, 1])
    qc["pseudobulk_pathway_pearson"] = float(np.corrcoef(pb_m, pb_p)[0, 1])
    spot_prof = []
    for i in range(n):
        a, b = rm_all[i], rp_all[i]
        if a.std() < 1e-12 or b.std() < 1e-12:
            continue
        spot_prof.append(np.corrcoef(a, b)[0, 1])
    qc["spot_pathway_profile_spearman_median"] = float(np.median(spot_prof))
    qc["runtime_sec"] = float(time.time() - t_start)
    with open(os.path.join(OUT, f"qc_{sample}.json"), "w") as f:
        json.dump(qc, f, indent=2)
    log(f"done in {qc['runtime_sec'] / 60:.1f} min")


if __name__ == "__main__":
    main()
