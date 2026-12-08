#!/usr/bin/env python3
"""R2.5: molecular-cluster differential-expression (DE) concordance.

Predicted vs measured RNA and protein, using the same spot resolution and the
same molecular clusters as R1.1 (KMeans k=4 on log1p measured logCPM).

Inputs are read-only R1.1 files:
  data/measured_pseudospot_rna.npz
  data/measured_pseudospot_protein_official.npz
  data/predicted_protein_rosie.npz
  data/spots_mapped.csv
  pred_gene_expression.h5ad (stpath predicted RNA)

Outputs: tables + figures + REPORT.md in the R2.5 de_concordance directory.

DE definition (per cluster c vs rest):
  Wilcoxon rank-sum (Mann-Whitney U, two-sided, asymptotic)
  logFC = mean(cluster) - mean(rest)
  BH-FDR q within each cluster (genes for RNA, channels for protein)

Significance:
  RNA     : q < 0.05 and |logFC| > 0.25 (logCPM scale)
  Protein : q < 0.05 and |logFC_z| > 0.25, where each channel is z-scored
            across the paired valid spots before taking the mean difference.
            Rationale: measured official intensities (0-1299) and ROSIE
            predictions (0-0.84) are on totally different scales, so a raw
            mean-difference threshold would mark 20-22/22 measured channels
            but 0/22 predicted channels significant purely from scale.
            Raw-scale logFC is still reported and its Spearman is reported.
"""
import json
import os
from itertools import permutations

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, pearsonr, spearmanr
from sklearn.cluster import KMeans

ROOT = "/path/to/histoviriomics/analysis/R1.1_Xenium_validation"
DATA = os.path.join(ROOT, "data")
PRED_H5AD = ("/path/to/models/cz_test1/out/stpath/"
             "Xenium_V1_Human_Kidney_FFPE_Protein_updated_he_image/"
             "pred_gene_expression.h5ad")
OUT = "/path/to/histoviriomics/analysis/R2.5_validation/de_concordance"
FIG = os.path.join(OUT, "figures")
SEED = 20261116
K = 4
Q_THR = 0.05
LFC_THR = 0.25

# R1.1 04_metrics_protein.py mapping: ROSIE index -> official protein name
PAIRS_OFFICIAL = {
    "CD45": (1, "CD45"), "CD68": (2, "CD68"), "PD1": (4, "PD-1"),
    "CD8": (6, "CD8A"), "HLA-DR": (7, "HLA-DR"), "PanCK": (8, "PanCK"),
    "CD3e": (9, "CD3E"), "CD4": (10, "CD4"), "aSMA": (11, "alphaSMA"),
    "CD31": (12, "CD31"), "Vimentin": (13, "Vimentin"),
    "CD45RO": (14, "CD45RO"), "Ki67": (15, "Ki-67"), "CD20": (16, "CD20"),
    "CD11c": (17, "CD11c"), "PDL1": (19, "PD-L1"), "GranzymeB": (20, "GranzymeB"),
    "CD163": (24, "CD163"), "LAG3": (26, "LAG-3"), "ECad": (35, "E-Cadherin"),
    "VISTA": (37, "VISTA"), "PCNA": (40, "PCNA"),
}

# Okabe-Ito colour-blind-safe palette
CB = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9",
      "#F0E442", "#999999"]


def bh_fdr(p):
    """Benjamini-Hochberg FDR."""
    p = np.asarray(p, dtype=float)
    n = p.size
    order = np.argsort(p)
    ranked = p[order]
    q = np.empty(n, dtype=float)
    q[order] = np.minimum.accumulate(
        (ranked * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.clip(q, 0.0, 1.0)


def mwu_p(a, b):
    if np.all(a == a[0]) and np.all(b == b[0]):
        return 1.0
    try:
        return float(mannwhitneyu(a, b, alternative="two-sided",
                                  method="asymptotic").pvalue)
    except ValueError:
        return np.nan


def de_stats(Y, mask):
    """Per-feature cluster-vs-rest DE statistics for matrix Y (spots x features)."""
    A, B = Y[mask], Y[~mask]
    mean_c = A.mean(0)
    mean_r = B.mean(0)
    logfc = mean_c - mean_r
    p = np.array([mwu_p(A[:, j], B[:, j]) for j in range(Y.shape[1])],
                 dtype=float)
    q = bh_fdr(np.nan_to_num(p, nan=1.0))
    return dict(mean_c=mean_c, mean_r=mean_r, logfc=logfc, p=p, q=q)


def sign_agreement(a, b):
    return float(np.mean(np.sign(a) == np.sign(b)))


def set_metrics(measured_sig, predicted_sig):
    """Measured set = reference/truth; predicted set = calls."""
    ms = np.asarray(measured_sig, dtype=bool)
    ps = np.asarray(predicted_sig, dtype=bool)
    inter = int(np.sum(ms & ps))
    union = int(np.sum(ms | ps))
    jac = inter / union if union else np.nan
    prec = inter / int(ps.sum()) if ps.sum() else np.nan
    rec = inter / int(ms.sum()) if ms.sum() else np.nan
    f1 = (2 * prec * rec / (prec + rec)
          if np.isfinite(prec) and np.isfinite(rec) and (prec + rec) else np.nan)
    return dict(n_overlap_sig=inter, jaccard=jac, precision=prec, recall=rec,
                f1=f1)


def md_table(df, floatfmt=3):
    """Minimal markdown table writer (avoids optional dependencies)."""
    cols = list(df.columns)
    int_cols = {c for c in cols if pd.api.types.is_integer_dtype(df[c].dtype)}
    lines = ["| " + " | ".join(str(c) for c in cols) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            if c in int_cols and np.isfinite(v):
                vals.append(str(int(v)))
            elif isinstance(v, (float, np.floating)):
                vals.append("NA" if not np.isfinite(v) else f"{v:.{floatfmt}f}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def fmt_q(x):
    if not np.isfinite(x):
        return "NA"
    if x < 1e-4:
        return f"{x:.1e}"
    return f"{x:.4f}"


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)

    # ------------------------------------------------------------------ load
    with h5py.File(PRED_H5AD, "r") as f:
        pred_genes = np.array([x.decode() for x in f["var"]["_index"][:]])
        Xpred = f["X"][:]

    z = np.load(os.path.join(DATA, "measured_pseudospot_rna.npz"),
                allow_pickle=True)
    genes_meas = z["genes"].astype(str)
    logcpm = z["logcpm_spot"]
    n_cells = z["n_cells"]
    spots = pd.read_csv(os.path.join(DATA, "spots_mapped.csv"))

    valid = (n_cells >= 5) & spots.inside_measured_bbox.to_numpy()
    pidx = {g: i for i, g in enumerate(pred_genes)}
    common = [g for g in genes_meas if g in pidx]
    mi = np.array([np.where(genes_meas == g)[0][0] for g in common])
    pi = np.array([pidx[g] for g in common])

    yt_all = logcpm[:, mi][valid].astype(np.float64)
    yp_all = Xpred[valid][:, pi].astype(np.float64)
    det_frac = (yt_all > 0).mean(0)
    keep = (det_frac >= 0.10) & (yt_all.var(0) > 1e-8)
    genes = [g for g, k in zip(common, keep) if k]
    yt_all, yp_all = yt_all[:, keep], yp_all[:, keep]
    det_frac = det_frac[keep]
    n_spots = yt_all.shape[0]
    n_genes = yt_all.shape[1]
    print(f"[R1.1 filter] valid spots={n_spots}  genes={n_genes}", flush=True)
    assert n_spots == 16002 and n_genes == 324, "R1.1 filtering not reproduced"

    # --------------------------------------------------------------- cluster
    Xclu = np.log1p(np.maximum(yt_all, 0))
    km = KMeans(n_clusters=K, n_init=20, random_state=SEED)
    clusters = km.fit_predict(Xclu)
    sizes = np.bincount(clusters, minlength=K)
    ref_path = os.path.join(ROOT, "results", "rna_cluster_labels.npy")
    ref_agreement = None
    if os.path.exists(ref_path):
        ref = np.load(ref_path)
        if ref.shape == clusters.shape:
            ref_agreement = max(np.mean(clusters == np.array(p)[ref])
                                for p in permutations(range(K)))
    np.save(os.path.join(OUT, "rna_cluster_labels.npy"), clusters)
    pd.DataFrame({
        "cluster": np.arange(K),
        "n_spots": sizes,
        "frac_spots": sizes / n_spots,
    }).to_csv(os.path.join(OUT, "cluster_sizes.csv"), index=False)
    print(f"[cluster] sizes={sizes.tolist()}  "
          f"reference label agreement={ref_agreement}", flush=True)

    # ------------------------------------------------------------------- RNA
    rna_rows = []
    rna_metric_rows = []
    rna_sig_sets = {}
    for c in range(K):
        mask = clusters == c
        dm = de_stats(yt_all, mask)
        dp = de_stats(yp_all, mask)
        ms = (dm["q"] < Q_THR) & (np.abs(dm["logfc"]) > LFC_THR)
        ps = (dp["q"] < Q_THR) & (np.abs(dp["logfc"]) > LFC_THR)
        rna_sig_sets[c] = (ms, ps)

        for j, g in enumerate(genes):
            rna_rows.append(dict(
                cluster=c, gene=g,
                measured_detection_frac=det_frac[j],
                measured_mean_cluster=dm["mean_c"][j],
                measured_mean_rest=dm["mean_r"][j],
                measured_logFC=dm["logfc"][j],
                measured_p=dm["p"][j], measured_q=dm["q"][j],
                measured_sig=bool(ms[j]),
                predicted_mean_cluster=dp["mean_c"][j],
                predicted_mean_rest=dp["mean_r"][j],
                predicted_logFC=dp["logfc"][j],
                predicted_p=dp["p"][j], predicted_q=dp["q"][j],
                predicted_sig=bool(ps[j]),
                sign_concordant=bool(np.sign(dm["logfc"][j]) ==
                                     np.sign(dp["logfc"][j])),
                both_sig=bool(ms[j] and ps[j]),
            ))

        sm = set_metrics(ms, ps)
        sig_meas_only = ms
        rho_sig = (spearmanr(dm["logfc"][sig_meas_only],
                             dp["logfc"][sig_meas_only])[0]
                   if sig_meas_only.sum() > 2 else np.nan)
        rna_metric_rows.append(dict(
            cluster=c, n_spots=int(mask.sum()), n_rest=int((~mask).sum()),
            n_genes=n_genes,
            n_measured_sig=int(ms.sum()),
            n_measured_up=int((ms & (dm["logfc"] > 0)).sum()),
            n_measured_down=int((ms & (dm["logfc"] < 0)).sum()),
            n_predicted_sig=int(ps.sum()),
            n_predicted_up=int((ps & (dp["logfc"] > 0)).sum()),
            n_predicted_down=int((ps & (dp["logfc"] < 0)).sum()),
            **sm,
            logfc_spearman=float(spearmanr(dm["logfc"], dp["logfc"])[0]),
            logfc_pearson=float(pearsonr(dm["logfc"], dp["logfc"])[0]),
            logfc_spearman_measured_sig=float(rho_sig),
            sign_agreement_all=sign_agreement(dm["logfc"], dp["logfc"]),
            direction_agreement_measured_sig=(
                float(np.mean(np.sign(dp["logfc"][ms]) ==
                              np.sign(dm["logfc"][ms]))) if ms.sum() else np.nan),
            direction_agreement_both_sig=(
                float(np.mean(np.sign(dp["logfc"][ms & ps]) ==
                              np.sign(dm["logfc"][ms & ps])))
                if (ms & ps).sum() else np.nan),
            frac_measured_sig=float(ms.mean()),
            frac_predicted_sig=float(ps.mean()),
        ))

    rna_full = pd.DataFrame(rna_rows)
    rna_metrics = pd.DataFrame(rna_metric_rows)
    rna_full.to_csv(os.path.join(OUT, "rna_de_full.csv"), index=False)
    rna_metrics.to_csv(os.path.join(OUT, "rna_de_metrics.csv"), index=False)
    print("\n[RNA per-cluster DE concordance]")
    print(rna_metrics.round(3).to_string(index=False), flush=True)

    # top marker genes (measured and predicted), up and down
    top_rows = []
    for c in range(K):
        sub = rna_full[rna_full.cluster == c].set_index("gene")
        for source, lfc_col, q_col, other_lfc, other_q in [
            ("measured", "measured_logFC", "measured_q",
             "predicted_logFC", "predicted_q"),
            ("predicted", "predicted_logFC", "predicted_q",
             "measured_logFC", "measured_q"),
        ]:
            lfc = sub[lfc_col].to_numpy()
            q = sub[q_col].to_numpy()
            for direction, sign in [("up", 1), ("down", -1)]:
                cand = np.where((q < Q_THR) & (np.abs(lfc) > LFC_THR) &
                                (np.sign(lfc) == sign))[0]
                cand = cand[np.argsort(-np.abs(lfc[cand]))][:10]
                for rank, j in enumerate(cand, 1):
                    top_rows.append(dict(
                        cluster=c, source=source, direction=direction, rank=rank,
                        gene=sub.index[j], logFC=lfc[j], p=sub["%s_p" % source].iloc[j],
                        q=q[j], other_logFC=sub[other_lfc].iloc[j],
                        other_q=sub[other_q].iloc[j],
                        other_sig=bool((sub[other_q].iloc[j] < Q_THR) and
                                       (abs(sub[other_lfc].iloc[j]) > LFC_THR)),
                        direction_match=bool(np.sign(lfc[j]) ==
                                             np.sign(sub[other_lfc].iloc[j])),
                    ))
    rna_top = pd.DataFrame(top_rows)
    rna_top.to_csv(os.path.join(OUT, "rna_de_top_genes.csv"), index=False)

    # --------------------------------------------------------------- protein
    pred_p = np.load(os.path.join(DATA, "predicted_protein_rosie.npz"),
                     allow_pickle=True)
    Praw = pred_p["raw"].astype(np.float64)
    rosie_channels = pred_p["channels"].astype(str)

    off = np.load(os.path.join(DATA, "measured_pseudospot_protein_official.npz"),
                  allow_pickle=True)
    onames = [str(x) for x in off["proteins"]]
    oidx = {n: i for i, n in enumerate(onames)}
    Mofficial = off["mean"].astype(np.float64)  # spots x proteins
    pairs = {k: (p, oidx[n]) for k, (p, n) in PAIRS_OFFICIAL.items()
             if n in oidx}
    pair_names = list(pairs.keys())
    assert len(pair_names) == 22, len(pair_names)

    Ym = np.vstack([Mofficial[valid, o] for _, o in pairs.values()]).T
    Yp = np.vstack([Praw[p][valid] for p, _ in pairs.values()]).T
    assert np.isfinite(Ym).all() and np.isfinite(Yp).all()
    Zm = (Ym - Ym.mean(0)) / Ym.std(0)
    Zp = (Yp - Yp.mean(0)) / Yp.std(0)

    prot_rows = []
    prot_metric_rows = []
    for c in range(K):
        mask = clusters == c
        dm = de_stats(Ym, mask)
        dp = de_stats(Yp, mask)
        dzm = de_stats(Zm, mask)
        dzp = de_stats(Zp, mask)
        # ranks are invariant to the z transform; use raw p/q for testing
        dm["logfc_z"], dp["logfc_z"] = dzm["logfc"], dzp["logfc"]
        ms = (dm["q"] < Q_THR) & (np.abs(dm["logfc_z"]) > LFC_THR)
        ps = (dp["q"] < Q_THR) & (np.abs(dp["logfc_z"]) > LFC_THR)
        ms_raw = (dm["q"] < Q_THR) & (np.abs(dm["logfc"]) > LFC_THR)
        ps_raw = (dp["q"] < Q_THR) & (np.abs(dp["logfc"]) > LFC_THR)

        for j, name in enumerate(pair_names):
            prot_rows.append(dict(
                cluster=c, channel=name,
                rosie_index=pairs[name][0],
                official_name=PAIRS_OFFICIAL[name][1],
                measured_mean_cluster=dm["mean_c"][j],
                measured_mean_rest=dm["mean_r"][j],
                measured_logFC_raw=dm["logfc"][j],
                measured_logFC_z=dm["logfc_z"][j],
                measured_p=dm["p"][j], measured_q=dm["q"][j],
                measured_sig=bool(ms[j]),
                measured_sig_rawthr=bool(ms_raw[j]),
                predicted_mean_cluster=dp["mean_c"][j],
                predicted_mean_rest=dp["mean_r"][j],
                predicted_logFC_raw=dp["logfc"][j],
                predicted_logFC_z=dp["logfc_z"][j],
                predicted_p=dp["p"][j], predicted_q=dp["q"][j],
                predicted_sig=bool(ps[j]),
                predicted_sig_rawthr=bool(ps_raw[j]),
                sign_concordant=bool(np.sign(dm["logfc_z"][j]) ==
                                     np.sign(dp["logfc_z"][j])),
                both_sig=bool(ms[j] and ps[j]),
            ))

        sm = set_metrics(ms, ps)
        sm_qonly = set_metrics(dm["q"] < Q_THR, dp["q"] < Q_THR)
        sig_meas_only = ms
        rho_sig = (spearmanr(dm["logfc_z"][sig_meas_only],
                             dp["logfc_z"][sig_meas_only])[0]
                   if sig_meas_only.sum() > 2 else np.nan)
        prot_metric_rows.append(dict(
            cluster=c, n_spots=int(mask.sum()), n_rest=int((~mask).sum()),
            n_channels=len(pair_names),
            n_measured_sig=int(ms.sum()),
            n_measured_up=int((ms & (dm["logfc_z"] > 0)).sum()),
            n_measured_down=int((ms & (dm["logfc_z"] < 0)).sum()),
            n_predicted_sig=int(ps.sum()),
            n_predicted_up=int((ps & (dp["logfc_z"] > 0)).sum()),
            n_predicted_down=int((ps & (dp["logfc_z"] < 0)).sum()),
            **sm,
            logfc_spearman_raw=float(spearmanr(dm["logfc"],
                                               dp["logfc"])[0]),
            logfc_pearson_raw=float(pearsonr(dm["logfc"], dp["logfc"])[0]),
            logfc_spearman_z=float(spearmanr(dm["logfc_z"],
                                             dp["logfc_z"])[0]),
            logfc_pearson_z=float(pearsonr(dm["logfc_z"], dp["logfc_z"])[0]),
            logfc_spearman_measured_sig_z=float(rho_sig),
            sign_agreement_all=sign_agreement(dm["logfc_z"], dp["logfc_z"]),
            direction_agreement_measured_sig=(
                float(np.mean(np.sign(dp["logfc_z"][ms]) ==
                              np.sign(dm["logfc_z"][ms]))) if ms.sum() else np.nan),
            direction_agreement_both_sig=(
                float(np.mean(np.sign(dp["logfc_z"][ms & ps]) ==
                              np.sign(dm["logfc_z"][ms & ps])))
                if (ms & ps).sum() else np.nan),
            jaccard_qonly=sm_qonly["jaccard"],
            n_measured_sig_rawthr=int(ms_raw.sum()),
            n_predicted_sig_rawthr=int(ps_raw.sum()),
            frac_measured_sig=float(ms.mean()),
            frac_predicted_sig=float(ps.mean()),
        ))

    prot_full = pd.DataFrame(prot_rows)
    prot_metrics = pd.DataFrame(prot_metric_rows)
    prot_full.to_csv(os.path.join(OUT, "protein_de_full.csv"), index=False)
    prot_metrics.to_csv(os.path.join(OUT, "protein_de_metrics.csv"), index=False)
    print("\n[Protein per-cluster DE concordance]")
    print(prot_metrics.round(3).to_string(index=False), flush=True)

    # channel-level wide table across clusters
    ch_rows = []
    for name in pair_names:
        rec = dict(channel=name,
                   rosie_index=pairs[name][0],
                   official_name=PAIRS_OFFICIAL[name][1])
        lfc_m, lfc_p, q_m, q_p, sig_m, sig_p = [], [], [], [], [], []
        for c in range(K):
            r = prot_full[(prot_full.cluster == c) &
                          (prot_full.channel == name)].iloc[0]
            rec[f"measured_logFC_z_c{c}"] = r.measured_logFC_z
            rec[f"predicted_logFC_z_c{c}"] = r.predicted_logFC_z
            rec[f"measured_q_c{c}"] = r.measured_q
            rec[f"predicted_q_c{c}"] = r.predicted_q
            lfc_m.append(r.measured_logFC_z)
            lfc_p.append(r.predicted_logFC_z)
            q_m.append(r.measured_q)
            q_p.append(r.predicted_q)
            sig_m.append(r.measured_sig)
            sig_p.append(r.predicted_sig)
        rec["n_clusters_measured_sig"] = int(np.sum(sig_m))
        rec["n_clusters_predicted_sig"] = int(np.sum(sig_p))
        rec["n_clusters_both_sig"] = int(np.sum(np.array(sig_m) & np.array(sig_p)))
        rec["n_clusters_direction_concordant"] = int(np.sum(
            np.sign(lfc_m) == np.sign(lfc_p)))
        rec["spearman_across_clusters"] = (
            float(spearmanr(lfc_m, lfc_p)[0]) if len(set(np.sign(lfc_m))) > 1
            else np.nan)
        ch_rows.append(rec)
    prot_channels = pd.DataFrame(ch_rows)
    prot_channels.to_csv(os.path.join(OUT, "protein_de_channels.csv"), index=False)

    # ------------------------------------------------------------- aggregate
    agg_rows = []
    key_metrics = ["n_measured_sig", "n_predicted_sig", "n_overlap_sig",
                   "jaccard", "precision", "recall", "f1",
                   "logfc_spearman", "logfc_pearson",
                   "logfc_spearman_measured_sig",
                   "sign_agreement_all",
                   "direction_agreement_measured_sig",
                   "direction_agreement_both_sig"]
    for modality, df in [("RNA", rna_metrics), ("Protein", prot_metrics)]:
        cols = key_metrics + (["logfc_spearman_raw", "logfc_pearson_raw",
                               "logfc_spearman_z", "logfc_pearson_z",
                               "logfc_spearman_measured_sig_z", "jaccard_qonly",
                               "n_measured_sig_rawthr", "n_predicted_sig_rawthr"]
                              if modality == "Protein" else [])
        for m in cols:
            if m not in df:
                continue
            v = df[m].astype(float)
            agg_rows.append(dict(
                modality=modality, metric=m,
                median=float(np.nanmedian(v)),
                q25=float(np.nanpercentile(v, 25)),
                q75=float(np.nanpercentile(v, 75)),
                iqr=float(np.nanpercentile(v, 75) - np.nanpercentile(v, 25)),
                min=float(np.nanmin(v)), max=float(np.nanmax(v)),
                n_clusters=int(v.notna().sum()),
            ))
    cluster_summary = pd.DataFrame(agg_rows)
    cluster_summary.to_csv(os.path.join(OUT, "cluster_summary.csv"), index=False)
    print("\n[Aggregate across clusters]")
    print(cluster_summary.round(3).to_string(index=False), flush=True)

    # ---------------------------------------------------------------- figures
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42,
                         "ps.fonttype": 42})

    def scatter_panel(ax, x, y, m_sig, p_sig, xlabel, ylabel, title,
                      label_names=None, label_thr=None):
        both_same = m_sig & p_sig & (np.sign(x) == np.sign(y))
        both_opp = m_sig & p_sig & (np.sign(x) != np.sign(y))
        m_only = m_sig & ~p_sig
        p_only = ~m_sig & p_sig
        neither = ~m_sig & ~p_sig
        ax.scatter(x[neither], y[neither], s=8, c="#CCCCCC", alpha=.55,
                   linewidths=0, label="neither")
        ax.scatter(x[m_only], y[m_only], s=14, c=CB[0], alpha=.75,
                   linewidths=0, label="measured only")
        ax.scatter(x[p_only], y[p_only], s=14, c=CB[1], alpha=.75,
                   linewidths=0, label="predicted only")
        ax.scatter(x[both_same], y[both_same], s=16, c=CB[2], alpha=.8,
                   linewidths=0, label="both, same sign")
        ax.scatter(x[both_opp], y[both_opp], s=22, c=CB[3], alpha=.9,
                   linewidths=0, marker="x", label="both, opposite")
        lim = np.nanmax(np.abs(np.concatenate([x, y]))) * 1.05
        if not np.isfinite(lim) or lim <= 0:
            lim = 1.0
        ax.plot([-lim, lim], [-lim, lim], ls="--", c="k", lw=.7, alpha=.6)
        ax.axhline(0, c="k", lw=.5, alpha=.4)
        ax.axvline(0, c="k", lw=.5, alpha=.4)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=9)
        if label_names is not None and label_thr is not None:
            for i, nm in enumerate(label_names):
                if abs(x[i]) > label_thr or abs(y[i]) > label_thr:
                    ax.annotate(nm, (x[i], y[i]), fontsize=6.5,
                                xytext=(2, 2), textcoords="offset points",
                                color="#333333")

    # RNA scatter (2x2)
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 8.6))
    for c, ax in enumerate(axes.ravel()):
        ms, ps = rna_sig_sets[c]
        m = rna_metrics[rna_metrics.cluster == c].iloc[0]
        scatter_panel(
            ax,
            rna_full[rna_full.cluster == c].measured_logFC.to_numpy(),
            rna_full[rna_full.cluster == c].predicted_logFC.to_numpy(),
            ms, ps, "Measured RNA logFC (cluster - rest)",
            "Predicted RNA logFC (cluster - rest)",
            "Cluster %d (n=%d): Spearman=%.2f, sign=%.2f, F1=%.2f"
            % (c, sizes[c], m.logfc_spearman, m.sign_agreement_all, m.f1))
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False,
               fontsize=7.5, bbox_to_anchor=(0.5, 0.005))
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG, f"fig_rna_logfc_scatter.{ext}"),
                    dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Protein scatter (2x2)
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 9.0))
    for c, ax in enumerate(axes.ravel()):
        sub = prot_full[prot_full.cluster == c]
        m = prot_metrics[prot_metrics.cluster == c].iloc[0]
        scatter_panel(
            ax, sub.measured_logFC_z.to_numpy(),
            sub.predicted_logFC_z.to_numpy(),
            sub.measured_sig.to_numpy(), sub.predicted_sig.to_numpy(),
            "Measured protein logFC$_z$ (cluster - rest)",
            "Predicted protein logFC$_z$ (cluster - rest)",
            "Cluster %d (n=%d): Spearman$_z$=%.2f, sign=%.2f, F1=%.2f"
            % (c, sizes[c], m.logfc_spearman_z, m.sign_agreement_all, m.f1),
            label_names=sub.channel.tolist(), label_thr=0.7)
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False,
               fontsize=7.5, bbox_to_anchor=(0.5, 0.005))
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG, f"fig_protein_logfc_scatter.{ext}"),
                    dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Metric bars
    metrics_plot = [("logfc", "logFC Spearman"),
                    ("sign_agreement_all", "Sign agreement"),
                    ("direction_agreement_measured_sig", "Direction agreement\n(measured-sig)"),
                    ("jaccard", "Jaccard"),
                    ("f1", "F1")]
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4), sharey=True)
    width = 0.15
    for ax, (mod, df) in zip(axes, [("RNA", rna_metrics),
                                    ("Protein", prot_metrics)]):
        xpos = np.arange(K)
        for k, (col, lab) in enumerate(metrics_plot):
            if col == "logfc":
                col = "logfc_spearman" if mod == "RNA" else "logfc_spearman_z"
            vals = df.sort_values("cluster")[col].to_numpy()
            ax.bar(xpos + (k - 2) * width, vals, width, color=CB[k],
                   label=lab, edgecolor="white", linewidth=.4)
        ax.axhline(0.5, ls=":", c="k", lw=.8, alpha=.6)
        ax.set_xticks(xpos)
        ax.set_xticklabels([f"Cluster {c}\n(n={sizes[c]})" for c in range(K)])
        ax.set_ylim(0, 1.02)
        if mod == "RNA":
            ax.set_title("RNA DE concordance (cluster vs rest, logCPM)")
        else:
            ax.set_title("Protein DE concordance (cluster vs rest, z-scale logFC)")
        ax.set_ylabel("Metric value")
    axes[1].legend(frameon=False, fontsize=7.5, loc="upper right")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG, f"fig_de_metric_bars.{ext}"),
                    dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ----------------------------------------------------------------- report
    def agg(mod, metric):
        r = cluster_summary[(cluster_summary.modality == mod) &
                            (cluster_summary.metric == metric)]
        if len(r) == 0:
            return "NA"
        r = r.iloc[0]
        return f"{r['median']:.3f} ({r['q25']:.3f}-{r['q75']:.3f})"

    def med(mod, metric):
        r = cluster_summary[(cluster_summary.modality == mod) &
                            (cluster_summary.metric == metric)]
        return float(r["median"].iloc[0]) if len(r) else float("nan")

    rna_rho_med = med("RNA", "logfc_spearman")
    rna_sign_med = med("RNA", "sign_agreement_all")
    rna_dir_med = med("RNA", "direction_agreement_measured_sig")
    rna_f1_med = med("RNA", "f1")
    prot_rho_raw_med = med("Protein", "logfc_spearman_raw")
    prot_rho_z_med = med("Protein", "logfc_spearman_z")
    prot_sign_med = med("Protein", "sign_agreement_all")
    prot_dir_med = med("Protein", "direction_agreement_measured_sig")
    prot_f1_med = med("Protein", "f1")

    # top markers table for report (measured, top 4 up/down)
    rep_top = rna_top[(rna_top.source == "measured") & (rna_top["rank"] <= 4)]
    top_lines = []
    for c in range(K):
        sub = rep_top[rep_top.cluster == c]
        up = sub[sub.direction == "up"].gene.tolist()
        dn = sub[sub.direction == "down"].gene.tolist()
        top_lines.append(f"| {c} | {sizes[c]} | {', '.join(up)} | "
                         f"{', '.join(dn)} |")
    top_table = ("| Cluster | n spots | Top up markers | Top down markers |\n"
                 "|---|---|---|---|\n" + "\n".join(top_lines))

    rna_show = rna_metrics[["cluster", "n_spots", "n_measured_sig",
                            "n_predicted_sig", "n_overlap_sig",
                            "logfc_spearman", "logfc_pearson",
                            "sign_agreement_all",
                            "direction_agreement_measured_sig",
                            "jaccard", "precision", "recall", "f1"]].copy()
    prot_show = prot_metrics[["cluster", "n_spots", "n_measured_sig",
                              "n_predicted_sig", "n_overlap_sig",
                              "logfc_spearman_raw", "logfc_spearman_z",
                              "sign_agreement_all",
                              "direction_agreement_measured_sig",
                              "jaccard", "precision", "recall", "f1"]].copy()

    agg_rna = cluster_summary[(cluster_summary.modality == "RNA") &
                              (cluster_summary.metric.isin(
                                  ["logfc_spearman", "logfc_pearson",
                                   "sign_agreement_all",
                                   "direction_agreement_measured_sig",
                                   "jaccard", "precision", "recall", "f1"]))]
    agg_prot = cluster_summary[(cluster_summary.modality == "Protein") &
                               (cluster_summary.metric.isin(
                                   ["logfc_spearman_raw", "logfc_spearman_z",
                                    "sign_agreement_all",
                                    "direction_agreement_measured_sig",
                                    "jaccard", "precision", "recall", "f1"]))]

    with open(os.path.join(OUT, "de_concordance_summary.json"), "w") as f:
        json.dump(dict(
            sample="Xenium_V1_Human_Kidney_FFPE_Protein_updated_he_image",
            n_spots_total=int(len(spots)), n_spots_valid=int(n_spots),
            n_genes=int(n_genes), n_protein_channels=len(pair_names),
            cluster_sizes={int(c): int(sizes[c]) for c in range(K)},
            kmeans=dict(n_clusters=K, n_init=20, random_state=SEED,
                        reference_label_agreement=ref_agreement),
            thresholds=dict(q=Q_THR, rna_abs_logFC=LFC_THR,
                            protein_abs_logFC_z=LFC_THR),
            rna=dict(
                logfc_spearman_median=float(rna_metrics.logfc_spearman.median()),
                logfc_pearson_median=float(rna_metrics.logfc_pearson.median()),
                sign_agreement_median=float(rna_metrics.sign_agreement_all.median()),
                direction_agreement_measured_sig_median=float(
                    rna_metrics.direction_agreement_measured_sig.median()),
                jaccard_median=float(rna_metrics.jaccard.median()),
                precision_median=float(rna_metrics.precision.median()),
                recall_median=float(rna_metrics.recall.median()),
                f1_median=float(rna_metrics.f1.median()),
            ),
            protein=dict(
                logfc_spearman_raw_median=float(prot_metrics.logfc_spearman_raw.median()),
                logfc_spearman_z_median=float(prot_metrics.logfc_spearman_z.median()),
                sign_agreement_median=float(prot_metrics.sign_agreement_all.median()),
                direction_agreement_measured_sig_median=float(
                    prot_metrics.direction_agreement_measured_sig.median()),
                jaccard_median=float(prot_metrics.jaccard.median()),
                precision_median=float(prot_metrics.precision.median()),
                recall_median=float(prot_metrics.recall.median()),
                f1_median=float(prot_metrics.f1.median()),
            ),
        ), f, indent=2)

    report = f"""# R2.5 分子聚类差异表达一致性（预测 vs 实测）

**样本**: Xenium_V1_Human_Kidney_FFPE_Protein_updated_he_image
**目的**: 在相同 spot 分辨率、相同分子聚类（k=4）下，比较 stpath 预测 RNA 与实测 RNA、
ROSIE 预测蛋白与实测 official protein 的 cluster-vs-rest 差异表达（DE）一致性。
仅技术验证，未使用任何 OS/临床数据。

## 1. 数据与方法

- 有效 spot 与基因过滤完全复现 R1.1 `02b_fast_metrics_rna.py`：
  `n_cells >= 5` 且 `inside_measured_bbox`，得到 **{n_spots}** 个 spot；
  实测 405 基因 panel 与预测 RNA 交集后，保留检测率 >= 10% 且方差 > 1e-8 的基因，
  得到 **{n_genes}** 个基因。
- 聚类：对实测 RNA logCPM 取 `log1p(max(x, 0))`，KMeans `n_clusters=4, n_init=20,
  random_state=20261116`。cluster 大小：{", ".join(f"C{c}={sizes[c]}" for c in range(K))}；
  与 R1.1 保存的标签一致率 = {ref_agreement:.3f}（标签置换后）。
- DE 定义：每个 cluster c vs rest，Wilcoxon rank-sum（Mann-Whitney U，双侧），
  `logFC = mean(cluster) - mean(rest)`，BH 校正得 q。
  实测 RNA 使用 logCPM；预测 RNA 使用其原生 normalized 表达尺度（可为负值），
  两种模态均在各自尺度上做 mean-difference。
- 显著性阈值：RNA 为 `q < 0.05 且 |logFC| > 0.25`（logCPM 尺度）。
- 蛋白：使用 R1.1 `04_metrics_protein.py` 的 22 个 ROSIE-official 配对通道。
  由于实测 official 强度（0-1299）与 ROSIE 预测（0-0.84）量纲差异极大，
  原始 mean-difference 阈值会使实测 18-22/22 通道显著、预测 0/22 通道显著
  （纯尺度假象），因此蛋白显著性采用通道内 z-score 后的 `|logFC_z| > 0.25 且 q < 0.05`；
  原始尺度 logFC 及其 Spearman 同时报告。
- 集合指标以实测显著集为参考、预测显著集为调用：precision = 交集/预测显著数，
  recall = 交集/实测显著数，F1 为二者调和平均，Jaccard = 交集/并集。
- `direction_agreement_measured_sig`：在实测显著特征中，预测 logFC 符号一致的比例。

## 2. Cluster 标记基因（实测 RNA，top 4）

{top_table}

Cluster 0 为免疫/淋巴样（CD79A、MS4A1、IL7R、SELL），cluster 1 为基质/淋巴管样
（TNC、LYVE1、VWF、CNN1），cluster 2 为血管内皮样（CLEC14A、CD34、VWF、PDGFRB），
cluster 3 为上皮/小管样（MET、CDH2、EGFR、KRT8/18）。

## 3. RNA DE 一致性（逐 cluster）

{md_table(rna_show)}

跨 4 个 cluster 的汇总（median 与 IQR=q25-q75）：

{md_table(agg_rna.set_index("metric")[["median","q25","q75"]].reset_index())}

RNA 结果：logFC Spearman 中位数 {rna_rho_med:.3f}，
符号一致率 {rna_sign_med:.3f}，
实测显著基因中的方向一致率
{rna_dir_med:.3f}，
F1 {rna_f1_med:.3f}。
Cluster 0/1 一致性最高，cluster 2（血管内皮）在集合层面最弱。

## 4. 蛋白 DE 一致性（逐 cluster，同一套 RNA cluster 标签）

{md_table(prot_show)}

跨 4 个 cluster 的汇总（median 与 IQR=q25-q75）：

{md_table(agg_prot.set_index("metric")[["median","q25","q75"]].reset_index())}

蛋白原始尺度 logFC Spearman 中位数
{prot_rho_raw_med:.3f}，
z 尺度 Spearman 中位数
{prot_rho_z_med:.3f}；
符号一致率 {prot_sign_med:.3f}，
实测显著通道中的方向一致率
{prot_dir_med:.3f}，
F1 {prot_f1_med:.3f}。
Cluster 1（基质/淋巴管）蛋白一致性最好，cluster 3（上皮/小管）最弱。
蛋白通道数仅 22，集合指标（Jaccard/precision/recall/F1）的粒度较粗，应结合
logFC 相关与方向一致率解读。

## 5. 解释

- 在完全相同的 spot 分辨率和同一套分子 cluster 下，预测 RNA 能较好复现实测 RNA 的
  cluster 特异差异表达：logFC 高度相关，符号一致率明显高于 0.5 的随机期望，
  实测显著基因中约 8 成方向一致。说明预测 RNA 保留了主要的组织区域/细胞类型表达程序。
- 预测蛋白与实测 official protein 的 cluster DE 方向一致性同样高于随机，
  但强度弱于 RNA，且对通道强度和尺度敏感；22 通道中多数在 cluster 间差异幅度较小。
- 一致性存在 cluster 异质性：免疫/基质类 cluster 优于血管内皮和上皮/小管类 cluster。
  可能反映不同区域细胞组成混合度、预测模型对少见细胞状态的表达能力，
  以及蛋白通道 panel 覆盖偏向免疫标志物。
- 局限：BH 仅在单 cluster 内跨基因/通道校正；spot 水平存在空间自相关，Wilcoxon 的
  p 值偏乐观，因此本分析以效应量（logFC 相关、符号/方向一致率、集合重叠）为主要判据，
  显著性集合仅作描述。未进行置换零分布，随机期望符号一致率为 0.5。

## 6. 文件

- `rna_de_metrics.csv` / `protein_de_metrics.csv`: 逐 cluster DE 一致性指标
- `cluster_summary.csv`: 跨 cluster 的 median/IQR 汇总
- `rna_de_top_genes.csv`: 各 cluster 实测/预测 top marker（up/down 各 10）
- `protein_de_channels.csv`: 22 通道逐 cluster logFC_z/q 及跨 cluster 汇总
- `rna_de_full.csv` / `protein_de_full.csv`: 逐基因/通道完整 DE 统计（补充）
- `cluster_sizes.csv`, `de_concordance_summary.json`, `rna_cluster_labels.npy`
- `figures/fig_rna_logfc_scatter.png|pdf`
- `figures/fig_protein_logfc_scatter.png|pdf`
- `figures/fig_de_metric_bars.png|pdf`
"""
    with open(os.path.join(OUT, "REPORT.md"), "w") as f:
        f.write(report)
    print("\nDONE", flush=True)


if __name__ == "__main__":
    main()
