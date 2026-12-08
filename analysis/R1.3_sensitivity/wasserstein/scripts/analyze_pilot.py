#!/usr/bin/env python
"""Value-level comparison of the Plan-A pilot stores against production stores."""
import json
import os
import sys

import anndata as ad
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLICES = "/path/to/histoviriomics/slices"
SAMPLES = ["0f71fe6d-ffbd-489d-a378-e4d73057f828", "5a8b25d2-c646-40aa-b9c7-f87de4a4757d"]
LABELS = {"0f71fe6d-ffbd-489d-a378-e4d73057f828": "small",
          "5a8b25d2-c646-40aa-b9c7-f87de4a4757d": "medium"}


def dense(X):
    return np.asarray(X.toarray() if hasattr(X, "toarray") else X)


def lixue_metrics(sample):
    orig = ad.read_zarr(os.path.join(SLICES, sample, "lixue", "lixue.zarr"))
    new = ad.read_zarr(os.path.join(ROOT, "pilot", sample, "lixue_wa", "lixue_wa.zarr"))
    Xo, Xn = dense(orig.X), dense(new.X)
    out = {"sample": sample, "kind": LABELS[sample], "n_orig": orig.n_obs, "n_new": new.n_obs,
           "obs_order_identical": bool(orig.obs_names.equals(new.obs_names))}
    for j, name in enumerate(["Average_pressure", "Gauss_pressure"]):
        d = np.abs(Xo[:, j].astype(np.float64) - Xn[:, j].astype(np.float64))
        out[name] = {
            "pearson": float(np.corrcoef(Xo[:, j], Xn[:, j])[0, 1]),
            "spearman": float(spearmanr(Xo[:, j], Xn[:, j]).statistic),
            "median_abs_diff": float(np.median(d)),
            "p95_abs_diff": float(np.percentile(d, 95)),
            "max_abs_diff": float(d.max()),
            "orig_range": [float(Xo[:, j].min()), float(Xo[:, j].max())],
            "new_range": [float(Xn[:, j].min()), float(Xn[:, j].max())],
        }
    # cross: WA Gauss vs original Average
    out["cross_gauss_vs_avg"] = {
        "pearson": float(np.corrcoef(Xo[:, 0], Xn[:, 1])[0, 1]),
    }
    # pad comparison
    pad_path = os.path.join(ROOT, "work", "pad", sample, "lixue_wa", "lixue_wa.zarr")
    if os.path.isdir(pad_path):
        p = ad.read_zarr(pad_path)
        Xp = dense(p.X)
        d0 = np.abs(Xn[:, 0].astype(np.float64) - Xp[:, 0].astype(np.float64))
        d1 = np.abs(Xn[:, 1].astype(np.float64) - Xp[:, 1].astype(np.float64))
        out["pad_vs_main"] = {
            "n_spots_changed_avg": int((d0 > 1e-12).sum()),
            "max_abs_diff_avg": float(d0.max()),
            "median_abs_diff_changed_avg": float(np.median(d0[d0 > 1e-12])) if (d0 > 1e-12).any() else 0.0,
            "n_spots_changed_gauss": int((d1 > 1e-12).sum()),
            "max_abs_diff_gauss": float(d1.max()),
            "frac_of_range_avg": float(d0.max() / (Xp[:, 0].max() - Xp[:, 0].min())),
        }
    stats_path = os.path.join(ROOT, "pilot", sample, "lixue_wa", "run_stats.json")
    if os.path.exists(stats_path):
        s = json.load(open(stats_path))
        out["run_stats"] = {k: s.get(k) for k in
                            ["n_candidate_pairs", "wasserstein_median", "feature_mean_share",
                             "k_eff_lt_k", "k_eff_min", "sigma_w"]}
    return out


def gxp_metrics(sample):
    orig = ad.read_zarr(os.path.join(SLICES, sample, "geneXprotein", "gene_protein_correlations.zarr"))
    new = ad.read_zarr(os.path.join(ROOT, "pilot", sample, "geneXprotein_wa", "gene_protein_correlations.zarr"))
    Xo, Xn = dense(orig.X).astype(np.float64), dense(new.X).astype(np.float64)
    out = {"sample": sample, "kind": LABELS[sample], "n_orig": orig.n_obs, "n_new": new.n_obs,
           "obs_order_identical": bool(orig.obs_names.equals(new.obs_names)),
           "var_order_identical": bool(orig.var_names.equals(new.var_names)),
           "matrix_pearson": float(np.corrcoef(Xo.ravel(), Xn.ravel())[0, 1]),
           "matrix_median_abs_diff": float(np.median(np.abs(Xo - Xn))),
           "matrix_p95_abs_diff": float(np.percentile(np.abs(Xo - Xn), 95))}
    per_pair = np.array([np.corrcoef(Xo[:, j], Xn[:, j])[0, 1] for j in range(Xo.shape[1])])
    out["per_pair_pearson"] = {"min": float(np.nanmin(per_pair)), "median": float(np.nanmedian(per_pair)),
                               "n_below_0.5": int((per_pair < 0.5).sum())}
    # labels
    cols = [c for c in orig.obs.columns if "_star_" in c]
    agree = np.array([np.mean(orig.obs[c].values == new.obs[c].values) for c in cols])
    out["pair_label_agreement"] = {"mean": float(agree.mean()), "min": float(agree.min()),
                                   "n_below_0.9": int((agree < 0.9).sum()), "n_pairs": len(cols)}
    out["majority_agreement"] = float(np.mean(orig.obs["majority_class"].values == new.obs["majority_class"].values))
    out["class_counts_orig"] = {k: int(v) for k, v in orig.obs["majority_class"].value_counts().items()}
    out["class_counts_new"] = {k: int(v) for k, v in new.obs["majority_class"].value_counts().items()}
    out["class_fraction_orig"] = {k: float(v) for k, v in orig.obs["majority_class"].value_counts(normalize=True).items()}
    out["class_fraction_new"] = {k: float(v) for k, v in new.obs["majority_class"].value_counts(normalize=True).items()}
    # internal consistency: majority_class recomputed from obs pair columns
    label_matrix = new.obs[cols].astype(str)
    maj = label_matrix.apply(lambda row: row.value_counts().idxmax(), axis=1)
    out["internal_majority_consistent"] = float(np.mean(maj.values == new.obs["majority_class"].values))
    out["X_dtype"] = str(dense(new.X).dtype if not hasattr(new.X, "dtype") else new.X.dtype)
    out["n_hvg"] = int(np.asarray(new.var["highly_variable"]).sum())
    out["X_hvg_equals_X"] = bool(np.array_equal(dense(new.obsm["X_hvg"]), dense(new.X)))
    # threshold-mode sensitivity (same WA neighbourhood, float32 thresholding)
    p32 = os.path.join(ROOT, "work", "wa32", sample, "geneXprotein_wa", "gene_protein_correlations.zarr")
    if os.path.isdir(p32):
        a32 = ad.read_ad if False else ad.read_zarr(p32)
        cols32 = [c for c in a32.obs.columns if "_star_" in c]
        ag = np.array([np.mean(new.obs[c].values == a32.obs[c].values) for c in cols32])
        out["threshold_float32_vs_float64"] = {
            "pair_label_agreement_mean": float(ag.mean()),
            "n_pair_cells_changed": int(sum((new.obs[c].values != a32.obs[c].values).sum() for c in cols32)),
            "n_pair_cells_total": int(len(cols32) * new.n_obs),
            "majority_agreement": float(np.mean(new.obs["majority_class"].values == a32.obs["majority_class"].values)),
            "class_counts_float32": {k: int(v) for k, v in a32.obs["majority_class"].value_counts().items()},
        }
    stats_path = os.path.join(ROOT, "pilot", sample, "geneXprotein_wa", "run_stats.json")
    if os.path.exists(stats_path):
        s = json.load(open(stats_path))
        out["run_stats"] = {k: s.get(k) for k in
                            ["n_zero_cell_spots", "n_single_cell_spots", "n_fallback_used",
                             "k_eff_lt_k", "k_eff_min", "wasserstein_median", "sigma_w", "n_candidate_pairs"]}
        # how did fallback (zero-cell) rows change majority class?
        zero = np.array([isinstance(d, dict) for d in []])  # placeholder
    # fallback-row effect: zero-cell spots are known only from stats; recompute mask
    return out


def main():
    result = {"lixue": [], "gxp": []}
    for s in SAMPLES:
        print("lixue", s, flush=True)
        result["lixue"].append(lixue_metrics(s))
        print("gxp", s, flush=True)
        result["gxp"].append(gxp_metrics(s))
    with open(os.path.join(ROOT, "work", "pilot_metrics.json"), "w") as f:
        json.dump(result, f, indent=1)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
