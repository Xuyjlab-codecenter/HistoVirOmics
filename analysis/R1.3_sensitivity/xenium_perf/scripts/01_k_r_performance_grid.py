#!/usr/bin/env python3
"""R1.3 / Reviewer #1 comment 3 -- Xenium performance across k and r.

Recompute predicted and measured local RNA-protein coupling maps for the 24
matched pairs in the R1.1 Xenium validation workspace, at neighbourhood sizes
k in {5, 9, 15, 25}, and evaluate recovery of measured local coupling for
r thresholds t in {0.05, 0.10, 0.15, 0.20, 0.30}.

Definitions are identical to R1.1 scripts/05_coupling_validation.py:
  * valid spots: n_cells >= 5 AND inside_measured_bbox (n = 16002);
  * local r: Spearman correlation over the spot + its k-1 nearest neighbours
    (Euclidean KDTree on x_um/y_um, including self);
  * measured layers: Xenium pseudospot logCPM RNA and official protein mean;
  * predicted layers: STPath RNA (h5ad X) and ROSIE protein raw;
  * five classes at threshold t: Positive (r > t); Null (|r| <= t);
    for r < -t, mRNA+ protein- / mRNA- protein+ / Negative (other) using the
    central spot versus the neighbourhood medians, as in gene_protein.py.

Outputs (under xenium_perf/results):
  local_r_maps_k{5,9,15,25}.npz   full per-pair r maps on the fixed spot order
  spot_order_valid.csv            spot order used for every map
  per_pair_k_t_metrics.csv        24 pairs x 4 k x 5 t, all metrics
  continuous_concordance_by_k.csv per-pair Spearman/Pearson by k
  continuous_concordance_summary.csv
  performance_grid.csv            aggregate metrics for every k,t
  five_class_agreement_by_k_t.csv per-class macro agreement
  aggregate_confusion_*.csv       pair-normalised confusion matrices
  per_pair_best_settings.csv      best k/t per pair and default-setting values
  statistical_tests.csv           Friedman / Wilcoxon tests with BH q values
  qc_reproduction_k9_t010.csv     reproduction check against R1.1
  best_settings.json              machine-readable recommendation inputs
"""
import glob
import json
import os
import warnings

import h5py
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import rankdata, spearmanr, pearsonr, friedmanchisquare, wilcoxon
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             cohen_kappa_score, confusion_matrix, f1_score,
                             roc_auc_score, average_precision_score)

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT_IN = "/path/to/histoviriomics/analysis/R1.1_Xenium_validation"
OUT = "/path/to/histoviriomics/analysis/R1.3_sensitivity/xenium_perf"
DATA = os.path.join(ROOT_IN, "data")
RES_IN = os.path.join(ROOT_IN, "results")
RES = os.path.join(OUT, "results")
FIG = os.path.join(OUT, "figures")
PRED_H5AD = ("/path/to/models/cz_test1/out/stpath/"
             "Xenium_V1_Human_Kidney_FFPE_Protein_updated_he_image/"
             "pred_gene_expression.h5ad")

K_LIST = [5, 9, 15, 25]
T_LIST = [0.05, 0.10, 0.15, 0.20, 0.30]
DEFAULT_K = 9
DEFAULT_T = 0.10
MIN_CLASS_FOR_AUROC = 10       # both classes need >=10 spots for a meaningful AUROC
N_BOOT = 5000
SEED = 20261117

LABELS = ["Positive correlation", "mRNA+ protein-", "mRNA- protein+",
          "Negative correlation (other)", "Null correlation"]
LABEL_SHORT = {"Positive correlation": "Positive",
               "mRNA+ protein-": "mRNA+ protein-",
               "mRNA- protein+": "mRNA- protein+",
               "Negative correlation (other)": "Negative (other)",
               "Null correlation": "Null"}

# Exact same pair dictionary / indices as R1.1 scripts/05_coupling_validation.py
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
    """Row-wise Spearman r for windows nb (n x k); identical to R1.1."""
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


def classify(r, gene_center, prot_center, gene_med, prot_med, thr):
    """Five-class labels; identical logic to R1.1, threshold parameterised."""
    lab = np.full(len(r), "Null correlation", dtype=object)
    pos = r > thr
    neg = r < -thr
    lab[pos] = "Positive correlation"
    lab[neg & (gene_center > gene_med) & (prot_center < prot_med)] = "mRNA+ protein-"
    lab[neg & (gene_center < gene_med) & (prot_center > prot_med)] = "mRNA- protein+"
    lab[neg & ~(((gene_center > gene_med) & (prot_center < prot_med)) |
                ((gene_center < gene_med) & (prot_center > prot_med)))] = \
        "Negative correlation (other)"
    return lab


def safe_spearman(a, b):
    if len(a) < 10:
        return np.nan
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return np.nan
    return float(spearmanr(a, b).statistic)


def safe_pearson(a, b):
    if len(a) < 10:
        return np.nan
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return np.nan
    return float(pearsonr(a, b)[0])


def within_bin_residual(r, ok, bins):
    """Subtract the per-region mean from r (within-region concordance check)."""
    out = np.array(r, dtype=float, copy=True)
    for b in np.unique(bins):
        sel = ok & (bins == b)
        if sel.sum() > 5:
            out[sel] = r[sel] - r[sel].mean()
    return out


def safe_kappa(y_true, y_pred):
    try:
        v = cohen_kappa_score(y_true, y_pred)
        return float(v)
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
    if ok.sum() == 0:
        return q
    pp = p[ok]
    order = np.argsort(pp)
    ranked = pp[order]
    m = len(ranked)
    qsorted = ranked * m / (np.arange(m) + 1)
    qsorted = np.minimum.accumulate(qsorted[::-1])[::-1]
    qsorted = np.clip(qsorted, 0, 1)
    qq = np.empty(m)
    qq[order] = qsorted
    q[ok] = qq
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
    os.makedirs(FIG, exist_ok=True)

    # ------------------------------------------------------------------ load
    with h5py.File(PRED_H5AD, "r") as f:
        pgenes = np.array([x.decode() for x in f["var"]["_index"][:]])
        Xr = f["X"][:]
    pidx = {g: i for i, g in enumerate(pgenes)}

    z = np.load(os.path.join(DATA, "measured_pseudospot_rna.npz"), allow_pickle=True)
    mgenes = z["genes"].astype(str)
    logcpm = z["logcpm_spot"]
    n_cells = z["n_cells"]
    spot_ids_meas = z["spot_ids"].astype(str)
    midx = {g: i for i, g in enumerate(mgenes)}

    off = np.load(os.path.join(DATA, "measured_pseudospot_protein_official.npz"),
                  allow_pickle=True)
    onames = [str(x) for x in off["proteins"]]
    oidx = {n: i for i, n in enumerate(onames)}
    meas_prot = off["mean"].T  # proteins x spots

    pred_prot = np.load(os.path.join(DATA, "predicted_protein_rosie.npz"),
                        allow_pickle=True)["raw"]  # channels x spots

    spots = pd.read_csv(os.path.join(DATA, "spots_mapped.csv"))
    valid = (n_cells >= 5) & spots.inside_measured_bbox.to_numpy()
    n_valid = int(valid.sum())
    assert n_valid == 16002, f"expected 16002 valid spots, got {n_valid}"
    xy = spots.loc[valid, ["x_um", "y_um"]].to_numpy(dtype=float)
    spot_ids = spots.loc[valid, "spot_id"].astype(str).to_numpy()
    assert np.array_equal(spot_ids, spot_ids_meas[valid]), "spot order mismatch"

    pd.DataFrame({
        "row": np.arange(n_valid, dtype=int),
        "spot_id": spot_ids,
        "x_um": xy[:, 0],
        "y_um": xy[:, 1],
        "n_cells": n_cells[valid],
    }).to_csv(os.path.join(RES, "spot_order_valid.csv"), index=False)

    # 4x4 region labels used by R1.1 for the within-region robustness check
    rz = np.load(os.path.join(RES_IN, "rna_plot_arrays.npz"), allow_pickle=True)
    bins = rz["bins"].astype(int)
    assert len(bins) == n_valid, "region bin vector is not aligned to valid spots"

    # neighbourhood geometry (regular spot lattice; k-th neighbour distances)
    geom_rows = []
    for k in K_LIST:
        d, _ = cKDTree(xy).query(xy, k=k)
        rad = d[:, k - 1]
        geom_rows.append(dict(
            k=k,
            kth_neighbour_distance_um_median=float(np.median(rad)),
            kth_neighbour_distance_um_q25=float(np.quantile(rad, 0.25)),
            kth_neighbour_distance_um_q75=float(np.quantile(rad, 0.75)),
            mean_neighbour_distance_um_median=float(np.median(d[:, 1:].mean(axis=1))),
            self_plus_neighbours=k,
        ))
    pd.DataFrame(geom_rows).to_csv(
        os.path.join(RES, "neighbourhood_geometry.csv"), index=False)

    pairs = build_pairs(pidx, midx, oidx)
    pair_names = [f"{p['protein']}_{p['gene']}" for p in pairs]
    print(f"valid spots={n_valid}  pairs={len(pairs)}", flush=True)
    assert len(pairs) == 24, f"expected 24 pairs, got {len(pairs)}"

    # pair order must match R1.1 for exact reproduction
    ref = pd.read_csv(os.path.join(RES_IN, "coupling_per_pair.csv"))
    ref_order = list(zip(ref.protein, ref.gene))
    our_order = [(p["protein"], p["gene"]) for p in pairs]
    assert our_order == ref_order, "pair order does not match R1.1 coupling_per_pair.csv"
    ref_bin = pd.read_csv(os.path.join(RES_IN, "coupling_per_pair_binary.csv"))
    ref_bin_key = {(r.protein, r.gene): r for r in ref_bin.itertuples()}

    # KDTree once per k, exactly as R1.1 script 11 (a separate query per k)
    nbs = {k: cKDTree(xy).query(xy, k=k)[1] for k in K_LIST}
    for k in K_LIST:
        assert nbs[k].shape == (n_valid, k)

    cont_rows = []
    metric_rows = []
    qc_rows = []
    cm_store = {}

    # --------------------------------------------------------- pair x k loop
    for p in pairs:
        prot, g = p["protein"], p["gene"]
        yp_gene_all = Xr[valid, p["pgi"]].astype(np.float64)
        yp_prot_all = pred_prot[p["pi"]][valid].astype(np.float64)
        ym_gene_all = logcpm[:, p["mgi"]][valid].astype(np.float64)
        ym_prot_all = meas_prot[p["mi"]][valid].astype(np.float64)
        for arr, nm in [(yp_gene_all, "pred gene"), (yp_prot_all, "pred protein"),
                        (ym_gene_all, "meas gene"), (ym_prot_all, "meas protein")]:
            assert np.isfinite(arr).all(), f"non-finite values in {prot}:{g} {nm}"
            assert arr.std() > 1e-9, f"zero variance in {prot}:{g} {nm}"

        maps_pred = []
        maps_meas = []
        ok_masks = []
        for k in K_LIST:
            nb = nbs[k]
            r_pred = local_corr(yp_gene_all, yp_prot_all, nb)
            r_meas = local_corr(ym_gene_all, ym_prot_all, nb)
            maps_pred.append(r_pred.astype(np.float32))
            maps_meas.append(r_meas.astype(np.float32))
            ok = np.isfinite(r_pred) & np.isfinite(r_meas)
            ok_masks.append(ok)
            n_spots = int(ok.sum())
            rho = safe_spearman(r_pred[ok], r_meas[ok])
            rp = safe_pearson(r_pred[ok], r_meas[ok])
            rp_res = within_bin_residual(r_pred, ok, bins)
            rm_res = within_bin_residual(r_meas, ok, bins)
            rho_wb = safe_spearman(rp_res[ok], rm_res[ok])
            cont_rows.append(dict(
                protein=prot, gene=g, k=k, n_spots=n_spots,
                spearman_r=rho, pearson_r=rp,
                spearman_within_bin=rho_wb,
                pred_r_median=float(np.median(r_pred[ok])),
                meas_r_median=float(np.median(r_meas[ok])),
                frac_pos_pred_t010=float(np.mean(r_pred[ok] > DEFAULT_T)),
                frac_pos_meas_t010=float(np.mean(r_meas[ok] > DEFAULT_T)),
            ))

            gp_med = np.median(yp_gene_all[nb], axis=1)
            pp_med = np.median(yp_prot_all[nb], axis=1)
            gm_med = np.median(ym_gene_all[nb], axis=1)
            pm_med = np.median(ym_prot_all[nb], axis=1)

            for t in T_LIST:
                lab_pred = classify(r_pred, yp_gene_all, yp_prot_all,
                                    gp_med, pp_med, t)
                lab_meas = classify(r_meas, ym_gene_all, ym_prot_all,
                                    gm_med, pm_med, t)
                lp = lab_pred[ok]
                lm = lab_meas[ok]

                acc = float(accuracy_score(lm, lp)) if n_spots > 0 else np.nan
                kappa = safe_kappa(lm, lp) if n_spots > 0 else np.nan
                bal_acc = (float(balanced_accuracy_score(lm, lp))
                           if n_spots > 0 else np.nan)
                f1s = f1_score(lm, lp, labels=LABELS, average=None,
                               zero_division=0)
                f1_macro = float(f1_score(lm, lp, labels=LABELS,
                                          average="macro", zero_division=0))
                cm = confusion_matrix(lm, lp, labels=LABELS)
                cm_store.setdefault((k, t), np.zeros((5, 5), dtype=float))
                if cm.sum() > 0:
                    cm_store[(k, t)] += cm / cm.sum()

                ybin = (r_meas[ok] > t).astype(int)
                n_pos = int(ybin.sum())
                n_neg = int(len(ybin) - n_pos)
                meaningful = (n_pos >= MIN_CLASS_FOR_AUROC and
                              n_neg >= MIN_CLASS_FOR_AUROC)
                auroc = np.nan
                auprc = np.nan
                if meaningful:
                    auroc = float(roc_auc_score(ybin, r_pred[ok]))
                    auprc = float(average_precision_score(ybin, r_pred[ok]))

                # majority-class baseline / agreement
                vals_m, cnt_m = np.unique(lm, return_counts=True)
                jm = int(np.argmax(cnt_m))
                maj_label = str(vals_m[jm])
                maj_frac = float(cnt_m[jm] / len(lm)) if len(lm) else np.nan
                vals_p, cnt_p = np.unique(lp, return_counts=True)
                pred_maj = str(vals_p[int(np.argmax(cnt_p))]) if len(lp) else ""
                maj_match = bool(pred_maj == maj_label)

                def frac(labels_arr, label):
                    return float(np.mean(labels_arr == label)) if len(labels_arr) else np.nan

                metric_rows.append(dict(
                    protein=prot, gene=g, k=k, threshold=t, n_spots=n_spots,
                    n_pos_meas=n_pos, n_neg_meas=n_neg,
                    frac_pos_meas=frac(lm, "Positive correlation"),
                    frac_null_meas=frac(lm, "Null correlation"),
                    frac_neg_meas=frac(lm, "mRNA+ protein-") + frac(lm, "mRNA- protein+") + frac(lm, "Negative correlation (other)"),
                    frac_pos_pred=frac(lp, "Positive correlation"),
                    frac_null_pred=frac(lp, "Null correlation"),
                    frac_neg_pred=frac(lp, "mRNA+ protein-") + frac(lp, "mRNA- protein+") + frac(lp, "Negative correlation (other)"),
                    spearman_r=rho, pearson_r=rp,
                    class_accuracy=acc, class_kappa=kappa,
                    class_balanced_accuracy=bal_acc,
                    f1_positive=float(f1s[0]), f1_macro=f1_macro,
                    auroc=auroc, auprc=auprc, auroc_meaningful=bool(meaningful),
                    majority_label_meas=maj_label,
                    majority_label_pred=pred_maj,
                    majority_baseline_accuracy=maj_frac,
                    majority_label_match=maj_match,
                    accuracy_minus_majority=(acc - maj_frac
                                             if np.isfinite(acc) and
                                             np.isfinite(maj_frac) else np.nan),
                ))

                if k == DEFAULT_K and t == DEFAULT_T:
                    rrow = ref[ref.protein.eq(prot) & ref.gene.eq(g)].iloc[0]
                    qc_rows.append(dict(
                        protein=prot, gene=g, n_spots_ours=n_spots,
                        n_spots_ref=int(rrow.n_spots),
                        spearman_ours=rho,
                        spearman_ref=float(rrow.r_pred_vs_meas_spearman),
                        spearman_absdiff=abs(rho - float(rrow.r_pred_vs_meas_spearman)),
                        pearson_ours=rp,
                        pearson_ref=float(rrow.r_pred_vs_meas_pearson),
                        pearson_absdiff=abs(rp - float(rrow.r_pred_vs_meas_pearson)),
                        accuracy_ours=acc,
                        accuracy_ref=float(rrow.class_accuracy),
                        accuracy_absdiff=abs(acc - float(rrow.class_accuracy)),
                        kappa_ours=kappa,
                        kappa_ref=float(rrow.class_kappa),
                        kappa_absdiff=abs(kappa - float(rrow.class_kappa)),
                        auroc_ours=auroc,
                        auroc_ref=(float(ref_bin_key[(prot, g)].auroc)
                                   if (prot, g) in ref_bin_key else np.nan),
                    ))

        # save maps for this pair into per-k stacks later
        for j, k in enumerate(K_LIST):
            key = f"_stack_{k}"
            if not hasattr(main, key):
                setattr(main, key, {"pred": [], "meas": [], "ok": []})
            store = getattr(main, key)
            store["pred"].append(maps_pred[j])
            store["meas"].append(maps_meas[j])
            store["ok"].append(ok_masks[j])
        print(f"done {prot}:{g}", flush=True)

    # ------------------------------------------------------------- save maps
    for k in K_LIST:
        st = getattr(main, f"_stack_{k}")
        np.savez_compressed(
            os.path.join(RES, f"local_r_maps_k{k}.npz"),
            proteins=np.array([p["protein"] for p in pairs], dtype=object),
            genes=np.array([p["gene"] for p in pairs], dtype=object),
            pair_names=np.array(pair_names, dtype=object),
            r_pred=np.stack(st["pred"]).astype(np.float32),
            r_meas=np.stack(st["meas"]).astype(np.float32),
            finite_mask=np.stack(st["ok"]).astype(bool),
            spot_ids=spot_ids,
            xy=xy,
        )

    cont = pd.DataFrame(cont_rows)
    met = pd.DataFrame(metric_rows)
    cont.to_csv(os.path.join(RES, "continuous_concordance_by_k.csv"), index=False)
    met.to_csv(os.path.join(RES, "per_pair_k_t_metrics.csv"), index=False)

    # ------------------------------------------------------------------- QC
    # Direct map-level reproduction against the R1.1 per-pair npz files.
    # R1.1 script 05 stores r maps as float32; AUROC in the R1.1 binary table is
    # computed from those float32 arrays, so we reproduce it on the float32 maps
    # as well as reporting the float64 result.
    maps9 = np.load(os.path.join(RES, "local_r_maps_k9.npz"), allow_pickle=True)
    map_qc_rows = []
    for i, p in enumerate(pairs):
        prot, g = p["protein"], p["gene"]
        safe = (prot + "_" + g).replace("/", "_").replace(" ", "_")
        ref_npz = np.load(os.path.join(RES_IN, f"coupling_{safe}.npz"),
                          allow_pickle=True)
        rp32 = maps9["r_pred"][i]
        rm32 = maps9["r_meas"][i]
        ok = np.isfinite(rp32) & np.isfinite(rm32)
        d_pred = float(np.nanmax(np.abs(rp32[ok] -
                          ref_npz["r_pred"].astype(np.float32)[ok])))
        d_meas = float(np.nanmax(np.abs(rm32[ok] -
                          ref_npz["r_meas"].astype(np.float32)[ok])))
        # R1.1 script 05c casts the stored float32 map to float64 *before*
        # comparing with 0.1, which matters for values exactly float32(0.1).
        ybin32 = (rm32[ok].astype(np.float64) > DEFAULT_T).astype(int)
        if ybin32.min() == 0 and ybin32.max() == 1:
            auroc32 = float(roc_auc_score(ybin32, rp32[ok].astype(np.float64)))
        else:
            auroc32 = np.nan
        ref_auroc = (float(ref_bin_key[(prot, g)].auroc)
                     if (prot, g) in ref_bin_key else np.nan)
        map_qc_rows.append(dict(protein=prot, gene=g,
                                r_pred_map_absdiff=d_pred,
                                r_meas_map_absdiff=d_meas,
                                auroc_float32_ours=auroc32,
                                auroc_float32_ref=ref_auroc,
                                auroc_float32_absdiff=abs(auroc32 - ref_auroc)
                                if np.isfinite(auroc32) else np.nan))
    map_qc = pd.DataFrame(map_qc_rows)
    qc = pd.DataFrame(qc_rows).merge(map_qc, on=["protein", "gene"], how="left")
    qc.to_csv(os.path.join(RES, "qc_reproduction_k9_t010.csv"), index=False)
    qc_summary = {
        "n_pairs": int(len(qc)),
        "max_absdiff_spearman": float(qc.spearman_absdiff.max()),
        "max_absdiff_pearson": float(qc.pearson_absdiff.max()),
        "max_absdiff_accuracy": float(qc.accuracy_absdiff.max()),
        "max_absdiff_kappa": float(qc.kappa_absdiff.max()),
        "max_absdiff_r_pred_map_vs_R1.1_npz": float(qc.r_pred_map_absdiff.max()),
        "max_absdiff_r_meas_map_vs_R1.1_npz": float(qc.r_meas_map_absdiff.max()),
        "max_absdiff_auroc_float32_vs_binary_csv": float(
            qc.auroc_float32_absdiff.max()),
        "max_absdiff_auroc_float64_vs_binary_csv": float(
            (qc.auroc_ours - qc.auroc_ref).abs().max()),
        "n_spots_all_match": bool((qc.n_spots_ours == qc.n_spots_ref).all()),
        "note_auroc_float64": ("R1.1 binary table used float32-stored r maps; "
                               "the float64 difference reflects float32 rank ties."),
    }
    print("QC k=9,t=0.1 vs R1.1:", json.dumps(qc_summary, indent=2), flush=True)
    assert qc_summary["max_absdiff_spearman"] < 1e-6
    assert qc_summary["max_absdiff_accuracy"] < 1e-9
    assert qc_summary["max_absdiff_kappa"] < 1e-9
    assert qc_summary["max_absdiff_r_pred_map_vs_R1.1_npz"] < 1e-6
    assert qc_summary["max_absdiff_r_meas_map_vs_R1.1_npz"] < 1e-6
    assert qc_summary["max_absdiff_auroc_float32_vs_binary_csv"] < 1e-6
    assert qc_summary["max_absdiff_auroc_float64_vs_binary_csv"] < 0.02
    assert qc_summary["n_spots_all_match"]

    # --------------------------------------------------- continuous summary
    cont_summary_rows = []
    for k in K_LIST:
        v = cont.loc[cont.k == k, "spearman_r"].dropna().to_numpy()
        r = cont.loc[cont.k == k, "pearson_r"].dropna().to_numpy()
        lo, hi = bootstrap_median_ci(v)
        vwb = cont.loc[cont.k == k, "spearman_within_bin"].dropna().to_numpy()
        lo_wb, hi_wb = bootstrap_median_ci(vwb)
        row = dict(k=k, n_pairs=len(v), n_spots_median=float(cont.loc[cont.k == k, "n_spots"].median()),
                   spearman_median=float(np.median(v)),
                   spearman_mean=float(np.mean(v)),
                   spearman_q25=float(np.quantile(v, 0.25)),
                   spearman_q75=float(np.quantile(v, 0.75)),
                   spearman_min=float(np.min(v)),
                   spearman_max=float(np.max(v)),
                   spearman_ci_low=lo, spearman_ci_high=hi,
                   spearman_within_bin_median=float(np.median(vwb)),
                   spearman_within_bin_ci_low=lo_wb,
                   spearman_within_bin_ci_high=hi_wb,
                   pred_r_median_median=float(cont.loc[cont.k == k, "pred_r_median"].median()),
                   meas_r_median_median=float(cont.loc[cont.k == k, "meas_r_median"].median()),
                   frac_pos_pred_t010_median=float(cont.loc[cont.k == k, "frac_pos_pred_t010"].median()),
                   frac_pos_meas_t010_median=float(cont.loc[cont.k == k, "frac_pos_meas_t010"].median()),
                   pearson_median=float(np.median(r)),
                   frac_spearman_gt0=float(np.mean(v > 0)),
                   frac_spearman_gt01=float(np.mean(v > 0.1)),
                   frac_spearman_gt03=float(np.mean(v > 0.3)))
        try:
            row["wilcoxon_p_vs0_greater"] = float(wilcoxon(v, alternative="greater").pvalue)
        except Exception:
            row["wilcoxon_p_vs0_greater"] = np.nan
        cont_summary_rows.append(row)
    cont_summary = pd.DataFrame(cont_summary_rows)
    # paired comparisons vs default k=9
    piv = cont.pivot_table(index=["protein", "gene"], columns="k",
                           values="spearman_r")
    for i, row in cont_summary.iterrows():
        k = int(row["k"])
        if k == DEFAULT_K:
            cont_summary.loc[i, "wilcoxon_p_vs_k9"] = np.nan
            cont_summary.loc[i, "median_diff_vs_k9"] = 0.0
            continue
        d = piv[[k, DEFAULT_K]].dropna()
        try:
            pval = float(wilcoxon(d[k], d[DEFAULT_K]).pvalue)
        except Exception:
            pval = np.nan
        cont_summary.loc[i, "wilcoxon_p_vs_k9"] = pval
        cont_summary.loc[i, "median_diff_vs_k9"] = float(np.median(d[k] - d[DEFAULT_K]))
    cont_summary.to_csv(os.path.join(RES, "continuous_concordance_summary.csv"),
                        index=False)

    # ------------------------------------------------------ aggregate grid
    agg_rows = []
    for (k, t), g in met.groupby(["k", "threshold"], sort=True):
        g = g.copy()
        row = dict(k=int(k), threshold=float(t), n_pairs=int(len(g)),
                   n_spots_median=float(g.n_spots.median()))
        specs = [
            ("spearman", "spearman_r", None),
            ("pearson", "pearson_r", None),
            ("class_accuracy", "class_accuracy", None),
            ("class_kappa", "class_kappa", None),
            ("balanced_accuracy", "class_balanced_accuracy", None),
            ("accuracy_minus_majority", "accuracy_minus_majority", None),
            ("f1_positive", "f1_positive", None),
            ("f1_macro", "f1_macro", None),
            ("auroc", "auroc", "auroc_meaningful"),
            ("auprc", "auprc", "auroc_meaningful"),
        ]
        for name, col, flt in specs:
            sub = g
            if flt is not None:
                sub = g[g[flt].astype(bool)]
            vals = sub[col].dropna().to_numpy(dtype=float)
            row[f"{name}_n"] = int(len(vals))
            if len(vals):
                row[f"{name}_median"] = float(np.median(vals))
                row[f"{name}_mean"] = float(np.mean(vals))
                row[f"{name}_q25"] = float(np.quantile(vals, 0.25))
                row[f"{name}_q75"] = float(np.quantile(vals, 0.75))
                row[f"{name}_min"] = float(np.min(vals))
                row[f"{name}_max"] = float(np.max(vals))
                lo, hi = bootstrap_median_ci(
                    vals, seed=SEED + 1000 * int(k) + int(round(t * 100)))
                row[f"{name}_ci_low"] = lo
                row[f"{name}_ci_high"] = hi
            else:
                for suffix in ["median", "mean", "q25", "q75", "min", "max",
                               "ci_low", "ci_high"]:
                    row[f"{name}_{suffix}"] = np.nan
        # binary rates
        row["frac_pairs_spearman_gt0"] = float((g.spearman_r > 0).mean())
        row["frac_pairs_spearman_gt01"] = float((g.spearman_r > 0.1).mean())
        row["frac_pairs_spearman_gt03"] = float((g.spearman_r > 0.3).mean())
        row["frac_pairs_kappa_gt0"] = float((g.class_kappa > 0).mean())
        row["frac_pairs_kappa_gt005"] = float((g.class_kappa > 0.05).mean())
        am = g[g.auroc_meaningful.astype(bool)]
        row["n_pairs_auroc_meaningful"] = int(len(am))
        if len(am):
            row["frac_pairs_auroc_gt05"] = float((am.auroc > 0.5).mean())
            row["frac_pairs_auroc_gt06"] = float((am.auroc > 0.6).mean())
            row["frac_pairs_auroc_gt07"] = float((am.auroc > 0.7).mean())
            row["prevalence_median_auroc_subset"] = float(am.frac_pos_meas.median())
        else:
            for c in ["frac_pairs_auroc_gt05", "frac_pairs_auroc_gt06",
                      "frac_pairs_auroc_gt07", "prevalence_median_auroc_subset"]:
                row[c] = np.nan
        # majority-class behaviour
        row["majority_baseline_accuracy_median"] = float(g.majority_baseline_accuracy.median())
        row["majority_label_match_frac"] = float(g.majority_label_match.mean())
        row["frac_pos_meas_median"] = float(g.frac_pos_meas.median())
        row["frac_null_meas_median"] = float(g.frac_null_meas.median())
        row["frac_neg_meas_median"] = float(g.frac_neg_meas.median())
        row["frac_pos_pred_median"] = float(g.frac_pos_pred.median())
        row["frac_null_pred_median"] = float(g.frac_null_pred.median())
        row["frac_neg_pred_median"] = float(g.frac_neg_pred.median())
        agg_rows.append(row)
    agg = pd.DataFrame(agg_rows).sort_values(["k", "threshold"]).reset_index(drop=True)
    agg.to_csv(os.path.join(RES, "performance_grid.csv"), index=False)

    # long matrix format for easy pivoting
    long_rows = []
    grid_metrics = ["spearman_median", "class_accuracy_median", "class_kappa_median",
                    "balanced_accuracy_median", "accuracy_minus_majority_median",
                    "auroc_median", "auprc_median", "f1_positive_median",
                    "majority_baseline_accuracy_median", "frac_pos_meas_median",
                    "frac_pairs_auroc_gt06", "n_pairs_auroc_meaningful"]
    for _, row in agg.iterrows():
        for m in grid_metrics:
            long_rows.append(dict(metric=m, k=int(row.k),
                                  threshold=float(row.threshold),
                                  value=row.get(m, np.nan)))
    pd.DataFrame(long_rows).to_csv(os.path.join(RES, "performance_grid_long.csv"),
                                   index=False)

    # --------------------------------------------- five-class agreement table
    agr_rows = []
    for (k, t), cm in sorted(cm_store.items()):
        total = cm.sum()
        if total <= 0:
            continue
        row_sum = cm.sum(axis=1)
        col_sum = cm.sum(axis=0)
        for i, lab in enumerate(LABELS):
            rec = cm[i, i] / row_sum[i] if row_sum[i] > 0 else np.nan
            prec = cm[i, i] / col_sum[i] if col_sum[i] > 0 else np.nan
            f1 = (2 * rec * prec / (rec + prec)
                  if np.isfinite(rec) and np.isfinite(prec) and
                  (rec + prec) > 0 else np.nan)
            agr_rows.append(dict(
                k=int(k), threshold=float(t), class_label=lab,
                measured_fraction=float(row_sum[i] / total),
                predicted_fraction=float(col_sum[i] / total),
                recall=float(rec) if np.isfinite(rec) else np.nan,
                precision=float(prec) if np.isfinite(prec) else np.nan,
                f1=float(f1) if np.isfinite(f1) else np.nan,
                support_normalised_pairs=float(row_sum[i]),
            ))
    agr = pd.DataFrame(agr_rows)
    agr.to_csv(os.path.join(RES, "five_class_agreement_by_k_t.csv"), index=False)

    # ------------------------------------------------------ statistical tests
    tests = []

    def add_test(family, test, stratum, values, statistic, p, n, effect=np.nan,
                 median_diff=np.nan, note=""):
        tests.append(dict(family=family, test=test, stratum=stratum,
                          n_pairs=int(n), statistic=float(statistic) if
                          np.isfinite(statistic) else np.nan,
                          p_value=float(p) if np.isfinite(p) else np.nan,
                          effect_size=float(effect) if np.isfinite(effect) else np.nan,
                          median_diff=float(median_diff) if
                          np.isfinite(median_diff) else np.nan,
                          note=note))

    # Spearman across k: Friedman + Wilcoxon vs k=9 + one-sample vs 0
    cols = [k for k in K_LIST if piv[k].notna().sum() >= 10]
    if len(cols) >= 3:
        complete = piv[cols].dropna()
        if len(complete) >= 5:
            stat, p = friedmanchisquare(*[complete[k] for k in cols])
            W = stat / (len(complete) * (len(cols) - 1))
            add_test("spearman_k", "friedman", "all_pairs", None, stat, p,
                     len(complete), effect=W,
                     note="Kendall W in effect_size")
    for k in K_LIST:
        v = cont.loc[cont.k == k, "spearman_r"].dropna().to_numpy()
        if len(v) >= 10:
            try:
                stat, p = wilcoxon(v, alternative="greater")
            except Exception:
                stat, p = np.nan, np.nan
            add_test("spearman_k", "wilcoxon_vs_0_greater", f"k={k}", None,
                     stat, p, len(v), median_diff=float(np.median(v)))
        if k != DEFAULT_K:
            d = piv[[k, DEFAULT_K]].dropna()
            if len(d) >= 10:
                try:
                    stat, p = wilcoxon(d[k], d[DEFAULT_K])
                except Exception:
                    stat, p = np.nan, np.nan
                add_test("spearman_k", "wilcoxon_paired_vs_k9", f"k={k}",
                         None, stat, p, len(d),
                         median_diff=float(np.median(d[k] - d[DEFAULT_K])))

    # Friedman across k for each t for kappa, balanced accuracy, AUROC
    for t in T_LIST:
        for metric, mcol, flt in [
                ("kappa", "class_kappa", None),
                ("balanced_accuracy", "class_balanced_accuracy", None),
                ("accuracy_minus_majority", "accuracy_minus_majority", None),
                ("auroc", "auroc", "auroc_meaningful")]:
            sub = met[np.isclose(met.threshold, t)]
            if flt is not None:
                sub = sub[sub[flt].astype(bool)]
            pv = sub.pivot_table(index=["protein", "gene"], columns="k",
                                 values=mcol)
            cols2 = [k for k in K_LIST if pv[k].notna().sum() >= 5]
            if len(cols2) >= 3:
                complete = pv[cols2].dropna()
                if len(complete) >= 5:
                    try:
                        stat, p = friedmanchisquare(*[complete[k] for k in cols2])
                        W = stat / (len(complete) * (len(cols2) - 1))
                        add_test(f"{metric}_k_at_t={t:.2f}", "friedman",
                                 f"t={t:.2f}", None, stat, p, len(complete),
                                 effect=W, note="Kendall W in effect_size")
                    except Exception:
                        pass
            # one-sample tests vs chance at each k (kappa 0, auROC 0.5,
            # balanced accuracy 0.2)
            for k in K_LIST:
                v = pv[k].dropna().to_numpy()
                if len(v) < 10:
                    continue
                if metric == "kappa":
                    nullv, alt = 0.0, "greater"
                elif metric == "auroc":
                    nullv, alt = 0.5, "greater"
                elif metric == "balanced_accuracy":
                    nullv, alt = 0.2, "greater"
                else:
                    nullv, alt = 0.0, "greater"
                try:
                    stat, p = wilcoxon(v - nullv, alternative=alt)
                except Exception:
                    stat, p = np.nan, np.nan
                add_test(f"{metric}_k_at_t={t:.2f}", "wilcoxon_vs_chance_greater",
                         f"k={k},t={t:.2f}", None, stat, p, len(v),
                         median_diff=float(np.median(v) - nullv),
                         note=f"null={nullv}")
    # threshold effect at each fixed k: Friedman across t and paired vs t=0.10
    for k in K_LIST:
        for metric, mcol, flt in [
                ("kappa", "class_kappa", None),
                ("balanced_accuracy", "class_balanced_accuracy", None),
                ("auroc", "auroc", "auroc_meaningful")]:
            sub = met[met.k == k]
            if flt is not None:
                sub = sub[sub[flt].astype(bool)]
            pv = sub.pivot_table(index=["protein", "gene"],
                                 columns="threshold", values=mcol)
            ts = [t for t in T_LIST if pv[t].notna().sum() >= 5]
            if len(ts) >= 3:
                complete = pv[ts].dropna()
                if len(complete) >= 5:
                    try:
                        stat, p = friedmanchisquare(*[complete[t] for t in ts])
                        W = stat / (len(complete) * (len(ts) - 1))
                        add_test(f"{metric}_t_at_k={k}", "friedman", f"k={k}",
                                 None, stat, p, len(complete), effect=W,
                                 note="Kendall W in effect_size")
                    except Exception:
                        pass
            for t in T_LIST:
                if np.isclose(t, DEFAULT_T):
                    continue
                d = pv[[DEFAULT_T, t]].dropna()
                if len(d) >= 10:
                    try:
                        stat, p = wilcoxon(d[t], d[DEFAULT_T])
                    except Exception:
                        stat, p = np.nan, np.nan
                    add_test(f"{metric}_t_at_k={k}",
                             "wilcoxon_paired_t0.1_vs_t",
                             f"k={k},t={t:.2f}", None, stat, p, len(d),
                             median_diff=float(np.median(d[t] - d[DEFAULT_T])))

    tests_df = pd.DataFrame(tests)
    if len(tests_df):
        tests_df["q_value_bh"] = np.nan
        for fam, idx in tests_df.groupby("family").groups.items():
            tests_df.loc[idx, "q_value_bh"] = bh_qvalues(
                tests_df.loc[idx, "p_value"].to_numpy())
    tests_df.to_csv(os.path.join(RES, "statistical_tests.csv"), index=False)

    # ------------------------------------------------------- best settings
    def row_to_setting(row, extra=None):
        d = dict(k=int(row["k"]), threshold=float(row["threshold"]),
                 spearman_median=float(row["spearman_median"]),
                 kappa_median=float(row["class_kappa_median"]),
                 accuracy_median=float(row["class_accuracy_median"]),
                 balanced_accuracy_median=float(row["balanced_accuracy_median"]),
                 accuracy_minus_majority_median=float(row["accuracy_minus_majority_median"]),
                 auroc_median=float(row["auroc_median"]) if np.isfinite(row["auroc_median"]) else None,
                 n_pairs_auroc_meaningful=int(row["n_pairs_auroc_meaningful"]),
                 auprc_median=float(row["auprc_median"]) if np.isfinite(row["auprc_median"]) else None,
                 frac_pairs_auroc_gt06=float(row["frac_pairs_auroc_gt06"]) if np.isfinite(row["frac_pairs_auroc_gt06"]) else None)
        if extra:
            d.update(extra)
        return d

    # continuous best k (unique k)
    cbest = cont_summary.sort_values("spearman_median", ascending=False).iloc[0]
    best_k_cont = dict(k=int(cbest.k), spearman_median=float(cbest.spearman_median),
                       spearman_ci_low=float(cbest.spearman_ci_low),
                       spearman_ci_high=float(cbest.spearman_ci_high))

    best_kappa_row = agg.sort_values(["class_kappa_median", "spearman_median"],
                                     ascending=False).iloc[0]
    best_bal_row = agg.sort_values(["balanced_accuracy_median", "class_kappa_median"],
                                   ascending=False).iloc[0]
    best_accmaj_row = agg.sort_values(["accuracy_minus_majority_median",
                                       "class_kappa_median"],
                                      ascending=False).iloc[0]
    au_candidates = agg[agg.n_pairs_auroc_meaningful >= 12].copy()
    if len(au_candidates) == 0:
        au_candidates = agg[agg.auroc_median.notna()].copy()
    best_auroc_row = au_candidates.sort_values("auroc_median", ascending=False).iloc[0]

    # exploratory composite: average rank over four complementary criteria
    comp = agg.copy()
    comp["rank_spearman"] = comp["spearman_median"].rank(ascending=False, method="average")
    comp["rank_kappa"] = comp["class_kappa_median"].rank(ascending=False, method="average")
    comp["rank_balacc"] = comp["balanced_accuracy_median"].rank(ascending=False, method="average")
    comp["rank_accmaj"] = comp["accuracy_minus_majority_median"].rank(ascending=False, method="average")
    comp["rank_auroc"] = comp["auroc_median"].rank(ascending=False, method="average")
    # settings where AUROC is not meaningful get the worst rank
    worst = comp["rank_auroc"].max() + 1
    comp["rank_auroc"] = comp["rank_auroc"].fillna(worst)
    comp["composite_rank"] = comp[["rank_spearman", "rank_kappa", "rank_balacc",
                                   "rank_accmaj", "rank_auroc"]].mean(axis=1)
    comp = comp.sort_values("composite_rank")
    best_comp_row = comp.iloc[0]

    default_row = agg[(agg.k == DEFAULT_K) & np.isclose(agg.threshold, DEFAULT_T)].iloc[0]
    k9_best_kappa = agg[agg.k == DEFAULT_K].sort_values("class_kappa_median",
                                                        ascending=False).iloc[0]
    k9_best_auroc = agg[(agg.k == DEFAULT_K) & (agg.n_pairs_auroc_meaningful >= 12)]
    k9_best_auroc = k9_best_auroc.sort_values("auroc_median", ascending=False).iloc[0]

    best_settings = {
        "criteria": {
            "continuous_spearman": "max median per-pair Spearman(pred local r, meas local r); t-independent",
            "five_class_kappa": "max median per-pair Cohen kappa over five classes",
            "balanced_accuracy": "max median per-pair five-class balanced accuracy",
            "accuracy_minus_majority": "max median per-pair accuracy minus measured majority-class baseline",
            "auroc": "max median per-pair AUROC among settings with >=12 pairs having >=10 positive and >=10 negative spots",
            "composite_rank_exploratory": "mean rank over Spearman, kappa, balanced accuracy, accuracy-minus-majority and AUROC; exploratory",
        },
        "best_k_continuous": best_k_cont,
        "best_kappa": row_to_setting(best_kappa_row),
        "best_balanced_accuracy": row_to_setting(best_bal_row),
        "best_accuracy_minus_majority": row_to_setting(best_accmaj_row),
        "best_auroc": row_to_setting(best_auroc_row),
        "best_composite_exploratory": row_to_setting(
            best_comp_row, {"composite_rank": float(best_comp_row.composite_rank)}),
        "default_k9_t010": row_to_setting(default_row),
        "k25_t010_sensitivity": row_to_setting(
            agg[(agg.k == 25) & np.isclose(agg.threshold, 0.10)].iloc[0]),
        "k25_t030_upper_bound": row_to_setting(
            agg[(agg.k == 25) & np.isclose(agg.threshold, 0.30)].iloc[0]),
        "k9_t030": row_to_setting(
            agg[(agg.k == DEFAULT_K) & np.isclose(agg.threshold, 0.30)].iloc[0]),
        "best_at_k9": {
            "kappa": row_to_setting(k9_best_kappa),
            "auroc": row_to_setting(k9_best_auroc),
        },
        "top5_composite": [row_to_setting(r) for _, r in comp.head(5).iterrows()],
    }
    with open(os.path.join(RES, "best_settings.json"), "w") as fh:
        json.dump(best_settings, fh, indent=2)

    # ------------------------------------- confusion matrices for key settings
    cm_tags = {
        "k9_t010": (DEFAULT_K, DEFAULT_T),
        "default_best_kappa": (int(best_kappa_row.k), float(best_kappa_row.threshold)),
        "best_composite": (int(best_comp_row.k), float(best_comp_row.threshold)),
    }
    for tag, (kk, tt) in cm_tags.items():
        cm = cm_store.get((kk, tt))
        if cm is None:
            continue
        cmdf = pd.DataFrame(cm, index=[LABEL_SHORT[x] for x in LABELS],
                            columns=[LABEL_SHORT[x] for x in LABELS])
        cmdf.to_csv(os.path.join(RES, f"aggregate_confusion_{tag}.csv"))

    # ----------------------------------------------------- per-pair best table
    per_pair_rows = []
    for (prot, g), sub in met.groupby(["protein", "gene"], sort=False):
        csub = cont[(cont.protein == prot) & (cont.gene == g)]
        srow = csub.sort_values("spearman_r", ascending=False).iloc[0]
        s9 = csub[csub.k == DEFAULT_K].iloc[0]
        default_sub = sub[(sub.k == DEFAULT_K) &
                          np.isclose(sub.threshold, DEFAULT_T)].iloc[0]
        kbest = sub.sort_values("class_kappa", ascending=False).iloc[0]
        bbest = sub.sort_values("class_balanced_accuracy", ascending=False).iloc[0]
        asub = sub[sub.auroc_meaningful.astype(bool)]
        if len(asub):
            abest = asub.sort_values("auroc", ascending=False).iloc[0]
            abest_k, abest_t, abest_auroc = int(abest.k), float(abest.threshold), float(abest.auroc)
            abest_kappa = float(abest.class_kappa)
            abest_bal = float(abest.class_balanced_accuracy)
        else:
            abest_k = abest_t = abest_auroc = abest_kappa = abest_bal = np.nan
        per_pair_rows.append(dict(
            protein=prot, gene=g, n_spots_k9=int(s9.n_spots),
            spearman_k5=float(csub[csub.k == 5].spearman_r.iloc[0]),
            spearman_k9=float(s9.spearman_r),
            spearman_k15=float(csub[csub.k == 15].spearman_r.iloc[0]),
            spearman_k25=float(csub[csub.k == 25].spearman_r.iloc[0]),
            best_k_by_spearman=int(srow.k),
            best_spearman=float(srow.spearman_r),
            best_k_t_by_kappa=f"k={int(kbest.k)},t={kbest.threshold:.2f}",
            best_kappa=float(kbest.class_kappa),
            kappa_k9_t010=float(default_sub.class_kappa),
            accuracy_k9_t010=float(default_sub.class_accuracy),
            accuracy_minus_majority_k9_t010=float(default_sub.accuracy_minus_majority),
            majority_baseline_accuracy_k9_t010=float(default_sub.majority_baseline_accuracy),
            best_k_t_by_balanced_accuracy=f"k={int(bbest.k)},t={bbest.threshold:.2f}",
            best_balanced_accuracy=float(bbest.class_balanced_accuracy),
            best_k_t_by_auroc=(f"k={abest_k},t={abest_t:.2f}"
                               if np.isfinite(abest_auroc) else ""),
            best_auroc=abest_auroc,
            kappa_at_best_auroc=abest_kappa,
            balanced_accuracy_at_best_auroc=abest_bal,
            auroc_k9_t010=float(default_sub.auroc),
            auroc_meaningful_k9_t010=bool(default_sub.auroc_meaningful),
            majority_label_meas_k9_t010=str(default_sub.majority_label_meas),
            frac_pos_meas_k9_t010=float(default_sub.frac_pos_meas),
        ))
    per_pair = pd.DataFrame(per_pair_rows)
    per_pair.to_csv(os.path.join(RES, "per_pair_best_settings.csv"), index=False)

    # ---------------------------------------------------------- analysis JSON
    summary = dict(
        sample="Xenium_V1_Human_Kidney_FFPE_Protein_updated_he_image",
        n_spots=n_valid,
        n_pairs=len(pairs),
        k_list=K_LIST,
        threshold_list=T_LIST,
        default_k=DEFAULT_K,
        default_threshold=DEFAULT_T,
        auroc_min_class=MIN_CLASS_FOR_AUROC,
        qc=qc_summary,
        continuous_summary=cont_summary.to_dict(orient="records"),
        best_settings=best_settings,
        note=("Single matched Xenium section; one tissue; morphology-derived measured "
              "protein. All performance estimates are descriptive, not independent "
              "validation. Thresholds were not tuned on a separate split."),
    )
    with open(os.path.join(RES, "analysis_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)

    print("\n=== continuous concordance by k ===", flush=True)
    print(cont_summary.round(4).to_string(index=False), flush=True)
    print("\n=== performance grid (selected) ===", flush=True)
    cols_show = ["k", "threshold", "spearman_median", "class_accuracy_median",
                 "majority_baseline_accuracy_median", "accuracy_minus_majority_median",
                 "class_kappa_median", "balanced_accuracy_median",
                 "auroc_median", "n_pairs_auroc_meaningful",
                 "frac_pairs_auroc_gt06", "frac_pos_meas_median"]
    print(agg[cols_show].round(4).to_string(index=False), flush=True)
    print("\n=== best settings ===", flush=True)
    print(json.dumps(best_settings, indent=2), flush=True)


if __name__ == "__main__":
    main()
