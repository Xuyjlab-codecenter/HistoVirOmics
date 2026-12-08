#!/usr/bin/env python
"""Matched-Xenium performance of predicted vs measured local coupling,
extended to correlation thresholds t = 0.1, 0.3, 0.5, 0.7.

Reuses the R1.3 xenium_perf pipeline exactly (same 24 pairs, same 16,002
valid spots, same k = 5/9/15/25 Euclidean neighbourhoods, same local Spearman
r and same predicted/measured layers), and adds:

  * 3-class accuracy / Cohen kappa / balanced accuracy / majority agreement
    (Positive / Negative / Null);
  * 5-class metrics for every t (directional labels exist for t >= 0.1);
  * AUROC / AUPRC for measured r > t from the continuous predicted r;
  * continuous predicted-vs-measured Spearman (threshold-free);
  * the production 1e-6 boundary tolerance, with an exact-comparison
    sensitivity column and a QC reproduction of the old t=0.1/0.3 grid.

Outputs (results/):
  xenium_per_pair_k_t_metrics.csv
  xenium_performance_grid.csv
  xenium_continuous_concordance.csv
  xenium_statistical_tests.csv
  xenium_confusion_3c_k9_t*.csv
  xenium_qc_vs_R1.3.csv
  xenium_key_numbers.csv
"""
import os
import warnings

import h5py
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import rankdata, spearmanr, pearsonr, wilcoxon
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             cohen_kappa_score, confusion_matrix, f1_score,
                             roc_auc_score, average_precision_score)

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT_IN = "/path/to/histoviriomics/analysis/R1.1_Xenium_validation"
OLD = "/path/to/histoviriomics/analysis/R1.3_sensitivity/xenium_perf/results"
ROOT = "/path/to/histoviriomics/analysis/R1.3_threshold_variants/statistics"
DATA = os.path.join(ROOT_IN, "data")
RES_IN = os.path.join(ROOT_IN, "results")
RES = os.path.join(ROOT, "results")
PRED_H5AD = ("/path/to/models/cz_test1/out/stpath/"
             "Xenium_V1_Human_Kidney_FFPE_Protein_updated_he_image/"
             "pred_gene_expression.h5ad")

K_LIST = [5, 9, 15, 25]
T_LIST = [0.10, 0.30, 0.50, 0.70]
DEFAULT_K = 9
EPS = 1e-6
MIN_CLASS_FOR_AUROC = 10
N_BOOT = 5000
SEED = 20261117

LABELS5 = ["Positive correlation", "mRNA+ protein-", "mRNA- protein+",
           "Negative correlation (other)", "Null correlation"]
LABELS3 = ["Positive", "Negative", "Null"]

PROTEIN_TO_GENES = {
    "CD45": ["PTPRC"], "CD68": ["CD68"], "CD14": ["CD14"], "PD1": ["PDCD1"],
    "FoxP3": ["FOXP3"], "CD8": ["CD8A"], "HLA-DR": ["HLA-DRA", "HLA-DRB1"],
    "PanCK": ["KRT8", "KRT18", "KRT19"], "CD3e": ["CD3E"], "CD4": ["CD4"],
    "aSMA": ["ACTA2"], "CD31": ["PECAM1"], "Vimentin": ["VIM"],
    "CD45RO": ["PTPRC"], "Ki67": ["MKI67"], "CD20": ["MS4A1"],
    "CD11c": ["ITGAX"], "Podoplanin": ["PDPN"], "PDL1": ["CD274"],
    "GranzymeB": ["GZMB"], "CD38": ["CD38"], "CD141": ["THBD"],
    "CD21": ["CR2"], "CD163": ["CD163"], "BCL2": ["BCL2"], "LAG3": ["LAG3"],
    "EpCAM": ["EPCAM"], "CD44": ["CD44"], "ICOS": ["ICOS"], "GATA3": ["GATA3"],
    "Gal3": ["LGALS3"], "CD39": ["ENTPD1"], "CD34": ["CD34"], "TIGIT": ["TIGIT"],
    "ECad": ["CDH1"], "CD40": ["CD40"], "VISTA": ["VSIR"], "HLA-A": ["HLA-A"],
    "PCNA": ["PCNA"], "ATM": ["ATM"], "TP63": ["TP63"], "IFNg": ["IFNG"],
    "Keratin8/18": ["KRT8", "KRT18"], "IDO1": ["IDO1"], "CD79a": ["CD79A"],
    "HLA-E": ["HLA-E"], "CollagenIV": ["COL4A1", "COL4A2"], "CD66": ["CEACAM5"],
}
PROT_IDX = {"CD45": (1, "CD45"), "CD68": (2, "CD68"), "PD1": (4, "PD-1"),
            "CD8": (6, "CD8A"), "HLA-DR": (7, "HLA-DR"), "PanCK": (8, "PanCK"),
            "CD3e": (9, "CD3E"), "CD4": (10, "CD4"), "aSMA": (11, "alphaSMA"),
            "CD31": (12, "CD31"), "Vimentin": (13, "Vimentin"),
            "CD45RO": (14, "CD45RO"), "Ki67": (15, "Ki-67"), "CD20": (16, "CD20"),
            "CD11c": (17, "CD11c"), "PDL1": (19, "PD-L1"),
            "GranzymeB": (20, "GranzymeB"), "CD163": (24, "CD163"),
            "LAG3": (26, "LAG-3"), "ECad": (35, "E-Cadherin"),
            "VISTA": (37, "VISTA"), "PCNA": (40, "PCNA")}


def local_corr(X, Y, nb):
    A = X[nb]
    B = Y[nb]
    ra = rankdata(A, axis=1)
    rb = rankdata(B, axis=1)
    ra = ra - ra.mean(axis=1, keepdims=True)
    rb = rb - rb.mean(axis=1, keepdims=True)
    num = (ra * rb).sum(axis=1)
    den = np.sqrt((ra * ra).sum(axis=1) * (rb * rb).sum(axis=1))
    out = np.full(len(nb), np.nan)
    ok = den > 1e-12
    out[ok] = num[ok] / den[ok]
    return out


def classify5(r, gene_center, prot_center, gene_med, prot_med, thr, eps=0.0):
    lab = np.full(len(r), "Null correlation", dtype=object)
    pos = r > thr + eps
    neg = r < -thr - eps
    lab[pos] = "Positive correlation"
    lab[neg & (gene_center > gene_med) & (prot_center < prot_med)] = "mRNA+ protein-"
    lab[neg & (gene_center < gene_med) & (prot_center > prot_med)] = "mRNA- protein+"
    lab[neg & ~(((gene_center > gene_med) & (prot_center < prot_med)) |
                ((gene_center < gene_med) & (prot_center > prot_med)))] = \
        "Negative correlation (other)"
    return lab


def classify3(r, thr, eps=0.0):
    lab = np.full(len(r), "Null", dtype=object)
    lab[r > thr + eps] = "Positive"
    lab[r < -thr - eps] = "Negative"
    return lab


def safe_kappa(y_true, y_pred):
    try:
        v = cohen_kappa_score(y_true, y_pred)
        return float(v)
    except Exception:
        return np.nan


def safe_bal_acc(y_true, y_pred):
    try:
        return float(balanced_accuracy_score(y_true, y_pred))
    except Exception:
        return np.nan


def bootstrap_median_ci(values, n_boot=N_BOOT, seed=SEED):
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return (np.nan, np.nan)
    if len(v) == 1:
        return (float(v[0]), float(v[0]))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    meds = np.median(v[idx], axis=1)
    return (float(np.quantile(meds, 0.025)), float(np.quantile(meds, 0.975)))


def bh_qvalues(pvals):
    p = np.asarray(pvals, dtype=float)
    q = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return q
    pp = p[ok]
    order = np.argsort(pp)
    ranked = pp[order]
    m = len(ranked)
    qs = ranked * m / (np.arange(m) + 1)
    qs = np.minimum.accumulate(qs[::-1])[::-1]
    qs = np.clip(qs, 0, 1)
    out = np.empty(m)
    out[order] = qs
    q[ok] = out
    return q


def build_pairs(pidx, midx, oidx):
    pairs = []
    for prot, genes in PROTEIN_TO_GENES.items():
        if prot not in PROT_IDX:
            continue
        pi, mname = PROT_IDX[prot]
        if mname not in oidx:
            continue
        mi = oidx[mname]
        for g in genes:
            if g in pidx and g in midx:
                pairs.append(dict(protein=prot, gene=g, pi=pi, mi=mi,
                                  pgi=pidx[g], mgi=midx[g]))
    return pairs


def main():
    os.makedirs(RES, exist_ok=True)

    with h5py.File(PRED_H5AD, "r") as f:
        pgenes = np.array([x.decode() for x in f["var"]["_index"][:]])
        Xr = f["X"][:]
    pidx = {g: i for i, g in enumerate(pgenes)}

    z = np.load(os.path.join(DATA, "measured_pseudospot_rna.npz"),
                allow_pickle=True)
    mgenes = z["genes"].astype(str)
    logcpm = z["logcpm_spot"]
    n_cells = z["n_cells"]
    spot_ids_meas = z["spot_ids"].astype(str)
    midx = {g: i for i, g in enumerate(mgenes)}

    off = np.load(os.path.join(DATA, "measured_pseudospot_protein_official.npz"),
                  allow_pickle=True)
    onames = [str(x) for x in off["proteins"]]
    oidx = {n: i for i, n in enumerate(onames)}
    meas_prot = off["mean"].T

    pred_prot = np.load(os.path.join(DATA, "predicted_protein_rosie.npz"),
                        allow_pickle=True)["raw"]

    spots = pd.read_csv(os.path.join(DATA, "spots_mapped.csv"))
    valid = (n_cells >= 5) & spots.inside_measured_bbox.to_numpy()
    n_valid = int(valid.sum())
    assert n_valid == 16002, f"expected 16002 valid spots, got {n_valid}"
    xy = spots.loc[valid, ["x_um", "y_um"]].to_numpy(dtype=float)
    spot_ids = spots.loc[valid, "spot_id"].astype(str).to_numpy()
    assert np.array_equal(spot_ids, spot_ids_meas[valid]), "spot order mismatch"

    pairs = build_pairs(pidx, midx, oidx)
    assert len(pairs) == 24, f"expected 24 pairs, got {len(pairs)}"

    nbs = {k: cKDTree(xy).query(xy, k=k)[1] for k in K_LIST}

    rows = []
    cont_rows = []
    cm3 = {(k, t): np.zeros((3, 3), dtype=float) for k in K_LIST for t in T_LIST}

    for p in pairs:
        prot, g = p["protein"], p["gene"]
        yp_gene_all = Xr[valid, p["pgi"]].astype(np.float64)
        yp_prot_all = pred_prot[p["pi"]][valid].astype(np.float64)
        ym_gene_all = logcpm[:, p["mgi"]][valid].astype(np.float64)
        ym_prot_all = meas_prot[p["mi"]][valid].astype(np.float64)

        for k in K_LIST:
            nb = nbs[k]
            r_pred = local_corr(yp_gene_all, yp_prot_all, nb)
            r_meas = local_corr(ym_gene_all, ym_prot_all, nb)
            ok = np.isfinite(r_pred) & np.isfinite(r_meas)
            n_spots = int(ok.sum())
            rho = float(spearmanr(r_pred[ok], r_meas[ok]).statistic)
            rp = float(pearsonr(r_pred[ok], r_meas[ok])[0])

            cont_rows.append(dict(
                protein=prot, gene=g, k=k, n_spots=n_spots,
                spearman_r=rho, pearson_r=rp,
                pred_r_median=float(np.median(r_pred[ok])),
                meas_r_median=float(np.median(r_meas[ok])),
            ))

            gp_med = np.median(yp_gene_all[nb], axis=1)
            pp_med = np.median(yp_prot_all[nb], axis=1)
            gm_med = np.median(ym_gene_all[nb], axis=1)
            pm_med = np.median(ym_prot_all[nb], axis=1)

            for t in T_LIST:
                # ---------------- production labels (1e-6 tolerance) -------
                lp3 = classify3(r_pred, t, EPS)[ok]
                lm3 = classify3(r_meas, t, EPS)[ok]
                lp5 = classify5(r_pred, yp_gene_all, yp_prot_all, gp_med, pp_med,
                                t, EPS)[ok]
                lm5 = classify5(r_meas, ym_gene_all, ym_prot_all, gm_med, pm_med,
                                t, EPS)[ok]

                # ---------------- exact-comparison sensitivity -------------
                lp3e = classify3(r_pred, t, 0.0)[ok]
                lm3e = classify3(r_meas, t, 0.0)[ok]
                lp5e = classify5(r_pred, yp_gene_all, yp_prot_all, gp_med, pp_med,
                                 t, 0.0)[ok]
                lm5e = classify5(r_meas, ym_gene_all, ym_prot_all, gm_med, pm_med,
                                 t, 0.0)[ok]

                acc3 = float(accuracy_score(lm3, lp3))
                kap3 = safe_kappa(lm3, lp3)
                bal3 = safe_bal_acc(lm3, lp3)
                f13 = f1_score(lm3, lp3, labels=LABELS3, average=None,
                               zero_division=0)
                f1m3 = float(f1_score(lm3, lp3, labels=LABELS3,
                                      average="macro", zero_division=0))
                cm = confusion_matrix(lm3, lp3, labels=LABELS3)
                if cm.sum() > 0:
                    cm3[(k, t)] += cm / cm.sum()

                acc5 = float(accuracy_score(lm5, lp5))
                kap5 = safe_kappa(lm5, lp5)
                bal5 = safe_bal_acc(lm5, lp5)
                f1m5 = float(f1_score(lm5, lp5, labels=LABELS5,
                                      average="macro", zero_division=0))

                # exact-comparison equivalents (QC / sensitivity)
                acc3e = float(accuracy_score(lm3e, lp3e))
                kap3e = safe_kappa(lm3e, lp3e)
                acc5e = float(accuracy_score(lm5e, lp5e))
                kap5e = safe_kappa(lm5e, lp5e)

                # ---------------- AUROC: measured r > t from r_pred --------
                ytol = (r_meas[ok] > t + EPS).astype(int)
                yexact = (r_meas[ok] > t).astype(int)
                n_pos = int(ytol.sum())
                n_neg = int(len(ytol) - n_pos)
                meaningful = (n_pos >= MIN_CLASS_FOR_AUROC and
                              n_neg >= MIN_CLASS_FOR_AUROC)
                auroc = np.nan
                auprc = np.nan
                auroc_exact = np.nan
                if meaningful:
                    auroc = float(roc_auc_score(ytol, r_pred[ok]))
                    auprc = float(average_precision_score(ytol, r_pred[ok]))
                    if yexact.min() == 0 and yexact.max() == 1:
                        auroc_exact = float(roc_auc_score(yexact, r_pred[ok]))

                # ---------------- majority-class agreement ------------------
                vals_m, cnt_m = np.unique(lm3, return_counts=True)
                jm = int(np.argmax(cnt_m))
                maj_meas = str(vals_m[jm])
                maj_base = float(cnt_m[jm] / len(lm3))
                vals_p, cnt_p = np.unique(lp3, return_counts=True)
                maj_pred = str(vals_p[int(np.argmax(cnt_p))])
                maj_match = bool(maj_pred == maj_meas)

                vals_m5, cnt_m5 = np.unique(lm5, return_counts=True)
                maj5_meas = str(vals_m5[int(np.argmax(cnt_m5))])
                maj5_base = float(cnt_m5.max() / len(lm5))
                vals_p5, cnt_p5 = np.unique(lp5, return_counts=True)
                maj5_pred = str(vals_p5[int(np.argmax(cnt_p5))])
                maj5_match = bool(maj5_pred == maj5_meas)

                def frac(labs, label):
                    return float(np.mean(labs == label))

                rows.append(dict(
                    protein=prot, gene=g, k=k, threshold=t, n_spots=n_spots,
                    n_pos_meas=n_pos, n_neg_meas=n_neg,
                    # 3-class fractions
                    frac_pos_meas_3c=frac(lm3, "Positive"),
                    frac_neg_meas_3c=frac(lm3, "Negative"),
                    frac_null_meas_3c=frac(lm3, "Null"),
                    frac_pos_pred_3c=frac(lp3, "Positive"),
                    frac_neg_pred_3c=frac(lp3, "Negative"),
                    frac_null_pred_3c=frac(lp3, "Null"),
                    # 5-class fractions
                    frac_pos_meas_5c=frac(lm5, "Positive correlation"),
                    frac_null_meas_5c=frac(lm5, "Null correlation"),
                    frac_neg_meas_5c=1.0 - frac(lm5, "Positive correlation")
                    - frac(lm5, "Null correlation"),
                    frac_pos_pred_5c=frac(lp5, "Positive correlation"),
                    frac_null_pred_5c=frac(lp5, "Null correlation"),
                    frac_neg_pred_5c=1.0 - frac(lp5, "Positive correlation")
                    - frac(lp5, "Null correlation"),
                    # 3-class performance
                    accuracy_3c=acc3, kappa_3c=kap3,
                    balanced_accuracy_3c=bal3,
                    f1_positive_3c=float(f13[0]), f1_macro_3c=f1m3,
                    accuracy_3c_exact=acc3e, kappa_3c_exact=kap3e,
                    # 5-class performance
                    accuracy_5c=acc5, kappa_5c=kap5,
                    balanced_accuracy_5c=bal5, f1_macro_5c=f1m5,
                    accuracy_5c_exact=acc5e, kappa_5c_exact=kap5e,
                    # threshold-free continuous concordance (repeated by t)
                    spearman_r=rho, pearson_r=rp,
                    # AUROC
                    auroc=auroc, auprc=auprc, auroc_exact=auroc_exact,
                    auroc_meaningful=bool(meaningful),
                    # majority-class agreement
                    majority_label_meas=maj_meas, majority_label_pred=maj_pred,
                    majority_baseline_accuracy=maj_base,
                    majority_label_match=maj_match,
                    accuracy_minus_majority_3c=acc3 - maj_base,
                    majority_label_meas_5c=maj5_meas,
                    majority_label_pred_5c=maj5_pred,
                    majority_baseline_accuracy_5c=maj5_base,
                    majority_label_match_5c=maj5_match,
                    accuracy_minus_majority_5c=acc5 - maj5_base,
                    # boundary bookkeeping
                    n_boundary_meas=int((np.abs(np.abs(r_meas[ok]) - t) <= EPS).sum()),
                    n_boundary_pred=int((np.abs(np.abs(r_pred[ok]) - t) <= EPS).sum()),
                ))

        print(f"done {prot}:{g}", flush=True)

    met = pd.DataFrame(rows)
    met.to_csv(os.path.join(RES, "xenium_per_pair_k_t_metrics.csv"), index=False)
    cont = pd.DataFrame(cont_rows)
    cont.to_csv(os.path.join(RES, "xenium_continuous_concordance.csv"), index=False)

    # ------------------------------------------------------------- QC vs R1.3
    old = pd.read_csv(os.path.join(OLD, "per_pair_k_t_metrics.csv"))
    old = old[old.threshold.isin([0.1, 0.3])].copy()
    key = ["protein", "gene", "k", "threshold"]
    qc = met.merge(old, on=key, suffixes=("", "_old"))
    qc_rows = []
    for col in ["spearman_r", "class_accuracy", "class_kappa", "auroc"]:
        ours = {"class_accuracy": "accuracy_5c", "class_kappa": "kappa_5c",
                "auroc": "auroc", "spearman_r": "spearman_r"}[col]
        d = (qc[ours] - qc[col]).abs()
        qc_rows.append(dict(metric=col, n=len(d), max_absdiff=float(d.max()),
                            allclose=bool(np.allclose(
                                qc[ours].fillna(-999), qc[col].fillna(-999),
                                atol=1e-9))))
    qc_rows.append(dict(metric="accuracy_5c_exact",
                        n=len(qc),
                        max_absdiff=float((qc["accuracy_5c_exact"]
                                           - qc["class_accuracy"]).abs().max()),
                        allclose=bool(np.allclose(
                            qc["accuracy_5c_exact"].fillna(-999),
                            qc["class_accuracy"].fillna(-999), atol=1e-9))))
    qc_rows.append(dict(metric="kappa_5c_exact", n=len(qc),
                        max_absdiff=float((qc["kappa_5c_exact"]
                                           - qc["class_kappa"]).abs().max()),
                        allclose=bool(np.allclose(
                            qc["kappa_5c_exact"].fillna(-999),
                            qc["class_kappa"].fillna(-999), atol=1e-9))))
    qcd = pd.DataFrame(qc_rows)
    qcd.to_csv(os.path.join(RES, "xenium_qc_vs_R1.3.csv"), index=False)
    print(qcd.to_string(index=False), flush=True)
    assert qcd.loc[qcd.metric.isin(["accuracy_5c_exact", "kappa_5c_exact"]),
                   "allclose"].all(), "exact 5-class labels failed to reproduce R1.3"

    # -------------------------------------------------- aggregate grid table
    specs = [
        ("accuracy_3c", "accuracy_3c", None),
        ("kappa_3c", "kappa_3c", None),
        ("balanced_accuracy_3c", "balanced_accuracy_3c", None),
        ("accuracy_minus_majority_3c", "accuracy_minus_majority_3c", None),
        ("accuracy_5c", "accuracy_5c", None),
        ("kappa_5c", "kappa_5c", None),
        ("balanced_accuracy_5c", "balanced_accuracy_5c", None),
        ("accuracy_minus_majority_5c", "accuracy_minus_majority_5c", None),
        ("auroc", "auroc", "auroc_meaningful"),
        ("auprc", "auprc", "auroc_meaningful"),
        ("majority_baseline_accuracy", "majority_baseline_accuracy", None),
    ]
    grid_rows = []
    for (k, t), g in met.groupby(["k", "threshold"], sort=True):
        row = dict(k=int(k), threshold=float(t), n_pairs=int(len(g)),
                   n_spots_median=float(g.n_spots.median()),
                   n_pos_meas_median=float(g.n_pos_meas.median()),
                   n_pos_meas_min=int(g.n_pos_meas.min()),
                   frac_pos_meas_3c_median=float(g.frac_pos_meas_3c.median()),
                   majority_label_match_rate=float(g.majority_label_match.mean()),
                   majority_label_match_5c_rate=float(
                       g.majority_label_match_5c.mean()))
        for name, col, flt in specs:
            sub = g if flt is None else g[g[flt].astype(bool)]
            vals = sub[col].dropna().to_numpy(dtype=float)
            row[f"{name}_n"] = int(len(vals))
            if len(vals):
                row[f"{name}_median"] = float(np.median(vals))
                row[f"{name}_mean"] = float(np.mean(vals))
                row[f"{name}_q25"] = float(np.quantile(vals, 0.25))
                row[f"{name}_q75"] = float(np.quantile(vals, 0.75))
                row[f"{name}_min"] = float(np.min(vals))
                row[f"{name}_max"] = float(np.max(vals))
                lo, hi = bootstrap_median_ci(vals, seed=SEED + 100 * k + int(t * 100))
                row[f"{name}_ci_low"] = lo
                row[f"{name}_ci_high"] = hi
            else:
                for s in ["median", "mean", "q25", "q75", "min", "max",
                          "ci_low", "ci_high"]:
                    row[f"{name}_{s}"] = np.nan
        grid_rows.append(row)
    grid = pd.DataFrame(grid_rows)
    grid.to_csv(os.path.join(RES, "xenium_performance_grid.csv"), index=False)

    # --------------------------------------------------- continuous summary
    cont_rows2 = []
    for k in K_LIST:
        v = cont.loc[cont.k == k, "spearman_r"].dropna().to_numpy()
        r = cont.loc[cont.k == k, "pearson_r"].dropna().to_numpy()
        lo, hi = bootstrap_median_ci(v)
        cont_rows2.append(dict(
            k=k, n_pairs=len(v),
            n_spots_median=float(cont.loc[cont.k == k, "n_spots"].median()),
            spearman_median=float(np.median(v)),
            spearman_mean=float(np.mean(v)),
            spearman_q25=float(np.quantile(v, 0.25)),
            spearman_q75=float(np.quantile(v, 0.75)),
            spearman_min=float(np.min(v)), spearman_max=float(np.max(v)),
            spearman_ci_low=lo, spearman_ci_high=hi,
            pearson_median=float(np.median(r)),
            frac_spearman_gt0=float(np.mean(v > 0)),
            frac_spearman_gt01=float(np.mean(v > 0.1)),
            frac_spearman_gt03=float(np.mean(v > 0.3)),
        ))
    pd.DataFrame(cont_rows2).to_csv(
        os.path.join(RES, "xenium_continuous_summary.csv"), index=False)

    # ------------------------------------------------------ paired tests vs t=0.1
    test_rows = []
    for metric in ["auroc", "accuracy_3c", "kappa_3c", "accuracy_5c",
                   "kappa_5c", "majority_baseline_accuracy"]:
        for k in K_LIST:
            sub = met[met.k == k]
            piv = sub.pivot_table(index=["protein", "gene"],
                                  columns="threshold", values=metric)
            if 0.1 not in piv.columns:
                continue
            for t in T_LIST[1:]:
                if t not in piv.columns:
                    continue
                pair = piv[[0.1, t]].dropna()
                if len(pair) < 5:
                    continue
                diff = pair[t] - pair[0.1]
                try:
                    res = wilcoxon(pair[t], pair[0.1], zero_method="wilcox")
                    stat, p = float(res.statistic), float(res.pvalue)
                except Exception:
                    stat, p = np.nan, np.nan
                test_rows.append(dict(
                    metric=metric, k=k, comparison=f"t={t:g} vs t=0.1",
                    n_pairs=len(pair), median_diff=float(np.median(diff)),
                    q25_diff=float(np.quantile(diff, 0.25)),
                    q75_diff=float(np.quantile(diff, 0.75)),
                    wilcoxon_stat=stat, p_value=p,
                ))
    tests = pd.DataFrame(test_rows)
    tests["q_bh"] = bh_qvalues(tests.p_value.to_numpy())
    tests.to_csv(os.path.join(RES, "xenium_statistical_tests.csv"), index=False)

    # -------------------------------------------- aggregate 3-class confusion
    for (k, t), cm in cm3.items():
        if k != DEFAULT_K:
            continue
        cdf = pd.DataFrame(cm, index=[f"measured_{x}" for x in LABELS3],
                           columns=[f"pred_{x}" for x in LABELS3])
        cdf.to_csv(os.path.join(RES, f"xenium_confusion_3c_k{k}_t{int(t*100):03d}.csv"))

    # ------------------------------------------------------------- key numbers
    kn = []

    def add(key, value):
        kn.append(dict(key=key, value=value))

    add("xenium_section",
        "Xenium_V1_Human_Kidney_FFPE_Protein (matched STPath/ROSIE)")
    add("n_pairs", int(met[["protein", "gene"]].drop_duplicates().shape[0]))
    add("n_spots", 16002)
    add("k_list", ",".join(str(k) for k in K_LIST))
    add("threshold_list", ",".join(f"{t:g}" for t in T_LIST))
    add("label_rule", "float64; r>t+1e-6 Positive; r<-t-1e-6 negative subclass; else Null")
    for k in K_LIST:
        v = cont.loc[cont.k == k, "spearman_r"].dropna()
        add(f"k{k}_continuous_spearman_median", float(v.median()))
        add(f"k{k}_continuous_spearman_q25", float(v.quantile(.25)))
        add(f"k{k}_continuous_spearman_q75", float(v.quantile(.75)))
        g9 = grid[(grid.k == k) & (grid.threshold == 0.1)].iloc[0]
        add(f"k{k}_t0.1_auroc_median", float(g9.auroc_median))
        add(f"k{k}_t0.1_accuracy_3c_median", float(g9.accuracy_3c_median))
        add(f"k{k}_t0.1_kappa_3c_median", float(g9.kappa_3c_median))
    for _, r in grid[grid.k == DEFAULT_K].iterrows():
        t = r.threshold
        for m in ["accuracy_3c", "kappa_3c", "auroc", "accuracy_5c", "kappa_5c",
                  "majority_baseline_accuracy"]:
            add(f"k9_t{t:g}_{m}_median", float(r[f"{m}_median"]))
        add(f"k9_t{t:g}_n_pos_meas_median", float(r["n_pos_meas_median"]))
        add(f"k9_t{t:g}_majority_label_match_rate",
            float(r["majority_label_match_rate"]))
    pd.DataFrame(kn).to_csv(os.path.join(RES, "xenium_key_numbers.csv"), index=False)
    print("wrote xenium tables", met.shape, grid.shape, flush=True)


if __name__ == "__main__":
    main()
