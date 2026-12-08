#!/usr/bin/env python3
"""Paired predicted-vs-measured validation for HEST-1k breast (Visium) pilot.

Predicted: STPath run on tissue crops (log1p raw-count scale).
Measured : HEST h5ad (raw counts -> filter min_counts>=3 -> log1p), matching
           STPath's log1pv2 training normalisation.

Outputs under results/:
  paired_units_<sample>.npz        tile-level paired matrices (pred, meas)
  per_gene_corr_<sample>.csv       per-gene Spearman/Pearson
  summary.json                     all headline numbers
  pathway_corr.csv                 per-pathway correlations
  de_direction.csv                 DE-direction checks
"""
import os
import json
import re
import numpy as np
import pandas as pd
import anndata as ad
import scipy.sparse as sp
import zarr
from scipy.spatial import cKDTree
from scipy.stats import rankdata, t as tdist
from statsmodels.stats.multitest import multipletests
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

ROOT = "/path/to/histoviriomics/analysis/R2.5_validation/hest_pilot/brca"
HEST = "/path/to/data/MOXING/空转真实数据/HEST-1k/Breast"
STPATH_OUT = os.path.join(ROOT, "stpath")
RES = os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)

SAMPLES = [s for s in os.environ.get("BRCA_SAMPLES", "TENX68,TENX53,NCBI776").split(",") if s]
GENE_ST_CSV = "/path/to/models/STPath-main/gene_st.csv"
GMT = "/path/to/resources/genesets/KEGG_2021_Human.gmt"
PATHWAY_ZARR = "/path/to/histoviriomics/slices/00408140-d006-4cfa-be92-c8475edb5bde/gene_daixiepathway/output_adata_pwy.zarr"
PAIR_RADIUS_TILES = 180.0   # in saved-crop pixels (224 px tile -> half diagonal 158)
MIN_PATHWAY_GENES = 5
SEED = 42


def bh(p):
    p = np.asarray(p, dtype=float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if ok.any():
        q[ok] = multipletests(p[ok], method="fdr_bh")[1]
    return q


def corr_pair(A, B, rank=True):
    """Column-wise Pearson, optionally on ranks (Spearman). Returns r, p, n."""
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    n = A.shape[0]
    if rank:
        A = rankdata(A, axis=0)
        B = rankdata(B, axis=0)
    A = A - A.mean(axis=0, keepdims=True)
    B = B - B.mean(axis=0, keepdims=True)
    sa = np.sqrt((A * A).sum(axis=0))
    sb = np.sqrt((B * B).sum(axis=0))
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (A * B).sum(axis=0) / (sa * sb)
    r[(sa == 0) | (sb == 0)] = np.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        tt = r * np.sqrt((n - 2) / (1 - r * r))
    p = 2 * tdist.sf(np.abs(tt), max(n - 2, 1))
    p[~np.isfinite(r)] = np.nan
    return r, p, n


def load_gene_sets():
    z = zarr.open(PATHWAY_ZARR, mode="r")
    names = [str(x) for x in z["var"]["_index"][:]]
    gmt = {}
    for line in open(GMT):
        parts = line.rstrip("\n").split("\t")
        if len(parts) >= 3:
            gmt[parts[0]] = [g for g in parts[2:] if g]

    def norm(s):
        s = s.lower().replace("_", " / ")
        s = re.sub(r"[^a-z0-9]+", " ", s).strip()
        return s

    gmtn = {norm(k): k for k in gmt}
    alias = {
        "porphyrin metabolism": "porphyrin and chlorophyll metabolism",
    }
    sets, rows = {}, []
    for name in names:
        key = norm(name)
        gk = gmtn.get(key) or gmtn.get(alias.get(key, ""))
        genes = gmt.get(gk, []) if gk else []
        sets[name] = genes
        rows.append(dict(pathway=name, gmt_name=gk, n_genes_gmt=len(genes), matched=bool(gk)))
    return sets, pd.DataFrame(rows)


def load_predicted(sample):
    base = os.path.join(STPATH_OUT, sample)
    xs, cs, meta = [], [], []
    for d in sorted(os.listdir(base)):
        p = os.path.join(base, d, "pred_expression.npz")
        if not os.path.exists(p):
            continue
        z = np.load(p)
        xs.append(np.asarray(z["X"], dtype=np.float32))
        cs.append(np.asarray(z["coords_centers_full"], dtype=np.float64))
        meta.append(json.load(open(os.path.join(base, d, "meta.json"))))
    if not xs:
        return None, None, []
    genes = np.asarray(z["genes"]).astype(str)
    return np.vstack(xs), np.vstack(cs), (genes, meta)


def pair_units(pred_centers, pred_X, meas_X, meas_coords, k, radius_tiles=PAIR_RADIUS_TILES):
    """Nearest-predicted-tile pairing; aggregate measured spots within a tile."""
    tree = cKDTree(pred_centers)
    dist, idx = tree.query(meas_coords, k=1)
    ok = dist <= radius_tiles * k
    idx = idx[ok]
    # tile-level mean of measured spots
    uniq, inv = np.unique(idx, return_inverse=True)
    meas_tile = np.zeros((len(uniq), meas_X.shape[1]), dtype=np.float32)
    counts = np.zeros(len(uniq), dtype=np.int64)
    np.add.at(meas_tile, inv, meas_X[ok])
    np.add.at(counts, inv, 1)
    meas_tile /= counts[:, None]
    pred_tile = pred_X[uniq]
    # spot-level pairs (for sensitivity)
    meas_spot = meas_X[ok]
    pred_spot = pred_X[idx]
    info = dict(n_measured_spots=int(meas_X.shape[0]), n_paired_spots=int(ok.sum()),
                n_paired_tiles=int(len(uniq)),
                mean_spots_per_tile=float(counts.mean()) if len(counts) else 0.0,
                median_spot_dist_px=float(np.median(dist[ok])) if ok.any() else None)
    return pred_tile, meas_tile, pred_spot, meas_spot, info


def de_stats(meas, pred, groups, genes):
    """Welch DE between two groups; sign concordance on measured-significant genes."""
    g0 = groups == 0
    g1 = groups == 1
    if g0.sum() < 5 or g1.sum() < 5:
        return None
    m0, m1 = meas[g0].mean(0), meas[g1].mean(0)
    p0, p1 = pred[g0].mean(0), pred[g1].mean(0)
    dm, dp = m1 - m0, p1 - p0
    # Welch t on measured
    v0, v1 = meas[g0].var(0, ddof=1), meas[g1].var(0, ddof=1)
    n0, n1 = g0.sum(), g1.sum()
    se = np.sqrt(v0 / n0 + v1 / n1)
    with np.errstate(invalid="ignore", divide="ignore"):
        tt = dm / se
    p = 2 * tdist.sf(np.abs(tt), max(min(n0, n1) - 1, 1))
    p[~np.isfinite(p)] = 1.0
    q = bh(p)
    sig = (q < 0.05) & (np.abs(dm) >= 0.5) & np.isfinite(dm) & np.isfinite(dp)
    concord = float(np.mean(np.sign(dm[sig]) == np.sign(dp[sig]))) if sig.any() else None
    # correlation of effect sizes over all genes
    good = np.isfinite(dm) & np.isfinite(dp)
    r_eff = float(np.corrcoef(dm[good], dp[good])[0, 1]) if good.sum() > 10 else None
    return dict(n_sig=int(sig.sum()), sign_concordance=concord, effect_spearman=r_eff,
                n_tested=int(good.sum()))


def pathway_scores(expr, genes, gene_sets, unit="z"):
    """Mean z-scored expression over pathway genes; returns (units x pathways)."""
    gi = {g: i for i, g in enumerate(genes)}
    out = np.full((expr.shape[0], len(gene_sets)), np.nan, dtype=np.float32)
    used = []
    for j, (name, gs) in enumerate(gene_sets.items()):
        idx = [gi[g] for g in gs if g in gi]
        used.append(len(idx))
        if len(idx) < MIN_PATHWAY_GENES:
            continue
        sub = expr[:, idx].astype(np.float32)
        mu = sub.mean(0, keepdims=True)
        sd = sub.std(0, keepdims=True)
        sd[sd == 0] = 1.0
        out[:, j] = ((sub - mu) / sd).mean(1)
    return out, used


def main():
    summary = dict(samples={}, config=dict(samples=SAMPLES, pair_radius_tiles=PAIR_RADIUS_TILES,
                                           measured_norm="filter min_counts>=3 then log1p",
                                           predicted_norm="STPath output (log1p)"),
                   )
    gene_sets, gmt_map = load_gene_sets()
    gmt_map.to_csv(os.path.join(RES, "pathway_gene_set_map.csv"), index=False)
    print(f"pathways: {len(gene_sets)}, matched GMT: {int(gmt_map.matched.sum())}", flush=True)

    all_path_rows, all_de_rows = [], []
    for sample in SAMPLES:
        print(f"\n=== {sample} ===", flush=True)
        pred_X_all, pred_centers, pmeta = load_predicted(sample)
        if pred_X_all is None:
            print("  no prediction", flush=True)
            continue
        pred_genes, metas = pmeta
        # measured
        a = ad.read_h5ad(os.path.join(HEST, sample, f"{sample}.h5ad"))
        X = a.X.tocsr() if sp.issparse(a.X) else sp.csr_matrix(a.X)
        counts = np.asarray(X.sum(axis=0)).ravel()
        keep_meas = counts >= 3
        meas_genes_all = np.asarray(a.var_names).astype(str)
        meas_genes = meas_genes_all[keep_meas]
        Xm = X[:, np.where(keep_meas)[0]].astype(np.float32).toarray()
        Xm = np.log1p(Xm)
        coords = np.asarray(a.obsm["spatial"], dtype=np.float64)
        # common genes
        common = np.intersect1d(meas_genes, pred_genes, assume_unique=False)
        # preserve measured order
        m_idx = {g: i for i, g in enumerate(meas_genes)}
        p_idx = {g: i for i, g in enumerate(pred_genes)}
        mi = np.array([m_idx[g] for g in common])
        pi = np.array([p_idx[g] for g in common])
        Xm = Xm[:, mi]
        Xp_all = pred_X_all[:, pi]
        print(f"  measured spots {Xm.shape[0]}, predicted spots {Xp_all.shape[0]}, "
              f"common genes {len(common)}", flush=True)

        # pair using crop-specific k; here one crop per sample but support several
        per_crop = []
        offset = 0
        for meta in metas:
            n = meta["n_spots"]
            cm = meta["crop_meta"]
            k = float(cm["downsample_from_level0"])
            pc = pred_centers[offset:offset + n]
            px = Xp_all[offset:offset + n]
            offset += n
            per_crop.append((pc, px, k))
        # choose global nearest across crops
        best_dist = np.full(Xm.shape[0], np.inf)
        best_pred = np.full(Xm.shape[0], -1, dtype=np.int64)
        all_centers = np.vstack([c for c, _, _ in per_crop])
        k_global = max(k for _, _, k in per_crop)
        tree = cKDTree(all_centers)
        dist, idx = tree.query(coords, k=1)
        ok = dist <= PAIR_RADIUS_TILES * k_global
        idx = idx[ok]
        uniq, inv = np.unique(idx, return_inverse=True)
        meas_tile = np.zeros((len(uniq), Xm.shape[1]), dtype=np.float32)
        np.add.at(meas_tile, inv, Xm[ok])
        meas_tile /= np.bincount(inv)[:, None]
        pred_tile = Xp_all[uniq]
        meas_spot = Xm[ok]
        pred_spot = Xp_all[idx]
        pinfo = dict(n_measured_spots=int(Xm.shape[0]), n_paired_spots=int(ok.sum()),
                     n_paired_tiles=int(len(uniq)),
                     mean_spots_per_tile=float(np.bincount(inv).mean()),
                     median_spot_dist_px=float(np.median(dist[ok])))
        print("  pairing:", pinfo, flush=True)

        # unit-level (primary) = tile-level
        P, M = pred_tile, meas_tile
        det = (M > 0).mean(0)
        var_m = M.var(0)
        var_p = P.var(0)
        test = (det >= 0.05) & (var_m > 0) & (var_p > 0)
        genes_t = common[test]
        Pt, Mt = P[:, test], M[:, test]
        print(f"  genes tested: {len(genes_t)} / {len(common)}", flush=True)

        rho, p_rho, n_units = corr_pair(Mt, Pt, rank=True)
        pear, p_pear, _ = corr_pair(Mt, Pt, rank=False)
        q_rho = bh(p_rho)
        df = pd.DataFrame(dict(gene=genes_t, spearman=rho, pearson=pear,
                               p_spearman=p_rho, q_spearman=q_rho,
                               measured_mean=Mt.mean(0), measured_det=det[test]))
        df.to_csv(os.path.join(RES, f"per_gene_corr_{sample}.csv"), index=False)

        # top-variable genes (measured variance)
        hv = np.argsort(-var_m[test])[:2000]
        top = df.iloc[hv]
        def summ(x):
            x = np.asarray(x, dtype=float); x = x[np.isfinite(x)]
            return dict(n=int(len(x)), mean=float(x.mean()), median=float(np.median(x)),
                        q25=float(np.quantile(x, .25)), q75=float(np.quantile(x, .75)),
                        frac_positive=float((x > 0).mean()),
                        frac_gt_0_3=float((x > 0.3).mean()))
        summ_all = summ(rho)
        summ_hvg = summ(top.spearman)
        n_sig = int((q_rho < 0.05).sum())
        # pseudo-bulk concordance across genes
        pbm, pbp = M.mean(0), P.mean(0)
        rho_pb, _, _ = corr_pair(pbm[:, None], pbp[:, None], rank=True)
        pear_pb, _, _ = corr_pair(pbm[:, None], pbp[:, None], rank=False)
        rho_pb, pear_pb = float(rho_pb[0]), float(pear_pb[0])
        print(f"  Spearman median {summ_all['median']:.3f}; HVG median {summ_hvg['median']:.3f}; "
              f"q<0.05 {n_sig}; pseudobulk rho {rho_pb:.3f} r {pear_pb:.3f}", flush=True)

        # spot-level sensitivity
        det_s = (meas_spot > 0).mean(0)
        test_s = (det_s >= 0.05) & (meas_spot.var(0) > 0) & (pred_spot.var(0) > 0)
        rho_s, _, n_s = corr_pair(meas_spot[:, test_s], pred_spot[:, test_s], rank=True)
        summ_spot = summ(rho_s)

        # ---- DE direction: within-sample KMeans clusters on measured HVGs ----
        hv_idx = np.argsort(-M.var(0))[:2000]
        Z = M[:, hv_idx]
        Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-8)
        pc = PCA(n_components=min(30, Z.shape[1], Z.shape[0] - 1), random_state=SEED).fit_transform(Z)
        groups = KMeans(n_clusters=2, random_state=SEED, n_init=10).fit_predict(pc)
        # orient clusters as tumour-high (group 1) vs tumour-low (group 0)
        markers = ["EPCAM", "KRT8", "KRT18", "KRT19", "ESR1", "GATA3", "FOXA1",
                   "ERBB2", "MKI67", "KRT5", "KRT14", "ELF5"]
        mi = [i for i, g in enumerate(common) if g in markers]
        marker_desc = None
        if len(mi) >= 3:
            ms = M[:, mi]
            ms = (ms - ms.mean(0)) / (ms.std(0) + 1e-8)
            ms = ms.mean(1)
            ps = P[:, mi]
            ps = (ps - ps.mean(0)) / (ps.std(0) + 1e-8)
            ps = ps.mean(1)
            if ms[groups == 0].mean() > ms[groups == 1].mean():
                groups = 1 - groups
            marker_desc = dict(genes=[common[i] for i in mi],
                               measured_diff=float(ms[groups == 1].mean() - ms[groups == 0].mean()),
                               predicted_diff=float(ps[groups == 1].mean() - ps[groups == 0].mean()))
        de_cluster = de_stats(M, P, groups, common)
        de_cluster.update(sample=sample, contrast="kmeans2_measured_HVG_tumour_high_vs_low",
                          n0=int((groups == 0).sum()), n1=int((groups == 1).sum()),
                          tumour_marker=marker_desc)
        all_de_rows.append(de_cluster)
        print("  DE clusters:", de_cluster, flush=True)

        # ---- pathway scores on tile-level units ----
        ps_meas, used = pathway_scores(M, common, gene_sets)
        ps_pred, _ = pathway_scores(P, common, gene_sets)
        path_rows = []
        for j, name in enumerate(gene_sets):
            if used[j] < MIN_PATHWAY_GENES:
                path_rows.append(dict(sample=sample, pathway=name, n_genes=used[j],
                                      spearman=np.nan, pearson=np.nan, p_spearman=np.nan,
                                      evaluable=False))
                continue
            a1, a2 = ps_meas[:, j], ps_pred[:, j]
            if np.std(a1) == 0 or np.std(a2) == 0:
                rr, pp, pr = np.nan, np.nan, np.nan
            else:
                rr, pp, _ = corr_pair(a1[:, None], a2[:, None], rank=True)
                pr, _, _ = corr_pair(a1[:, None], a2[:, None], rank=False)
                rr, pp, pr = float(rr[0]), float(pp[0]), float(pr[0])
            path_rows.append(dict(sample=sample, pathway=name, n_genes=used[j],
                                  spearman=rr, pearson=pr, p_spearman=pp,
                                  evaluable=True))
        all_path_rows.extend(path_rows)
        n_eval = sum(1 for x in path_rows if x["evaluable"])
        print(f"  pathways evaluable {n_eval}/{len(gene_sets)}", flush=True)

        summary["samples"][sample] = dict(
            n_measured_spots=int(Xm.shape[0]), n_predicted_spots=int(Xp_all.shape[0]),
            n_common_genes=int(len(common)), n_genes_tested=int(len(genes_t)),
            n_units=int(n_units), pairing=pinfo,
            spearman_all=summ_all, spearman_top2000_hvg=summ_hvg,
            pearson_all=summ(pear), n_q_lt_0_05=n_sig,
            pseudobulk_spearman=rho_pb, pseudobulk_pearson=pear_pb,
            spearman_spot_level=summ_spot, n_genes_spot_level=int(test_s.sum()),
            de_cluster=de_cluster, n_pathways_evaluable=int(n_eval),
            pathway_spearman_median=float(np.nanmedian([x["spearman"] for x in path_rows])),
        )

    pd.DataFrame(all_path_rows).to_csv(os.path.join(RES, "pathway_corr.csv"), index=False)
    pd.DataFrame(all_de_rows).to_csv(os.path.join(RES, "de_direction.csv"), index=False)
    with open(os.path.join(RES, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\nsummary written", flush=True)


if __name__ == "__main__":
    main()
