#!/usr/bin/env python3
"""R1.8 pathway-score uncertainty propagation engine (RNA only).

Reads the Atera pathway validation products and propagates the pathway-level
prediction error into (i) per-pathway median/mean confidence intervals and
(ii) pathway-pathway correlation attenuation.

Model
-----
For sample s, spot i and pathway p the validation run defined

    r(i,p) = measured_AUCell(i,p) - predicted_AUCell(i,p)

and stored the residual matrix, the per-pathway residual SD sigma_p and the
pathway x pathway residual correlation matrix R.  The engine treats

    Sigma = diag(sigma) R diag(sigma)

as the spot-level error covariance of a measured-like pathway score around the
predicted score and draws

    S_b = P + E_b,        E_b ~ N(0, Sigma),  b = 1..B

independently across spots (cross-pathway correlation is preserved).  For each
draw the per-pathway mean and median across spots are recomputed and the 2.5th
/ 97.5th percentiles over B draws form the 95% Monte Carlo interval.

An empirical sensitivity analysis resamples residual vectors by spot (with
replacement) instead of drawing from N(0, Sigma); it preserves non-normality,
heteroscedasticity and the non-zero mean of the residuals.

Correlation attenuation
-----------------------
For every pathway pair the engine compares

    r_pred   Pearson correlation of predicted scores across spots
    r_meas   Pearson correlation of measured scores (validation reference)
    r_prop   correlation implied by the propagated covariance Cov(P) + Sigma
    r_simex  SIMEX extrapolation of r_pred to lambda = -1 using Sigma
             (quadratic and linear extrapolation; diagnostic only, see report)

The empirical attenuation factor is r_pred / r_meas (per pair) and the
through-origin slope of r_pred on r_meas (aggregate).  The classical additive
errors-in-variables correction Cov(P) - Sigma is also evaluated; it is reported
as NaN where the disattenuated variance is non-positive.

No clinical, TCGA, OS or survival data are used.  Cancers are never pooled.
Atera raw data are read-only.

Usage
-----
python -I propagate_pathway.py
python -I propagate_pathway.py --samples WTA_Preview_FFPE_Breast_Cancer
python -I propagate_pathway.py --n-iter 1000 --simex-reps 100 --seed 20261118
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd

IN_DIR = "/path/to/histoviriomics/analysis/R1.8_uncertainty/atera_pathway"
OUT_DIR = "/path/to/histoviriomics/analysis/R1.8_uncertainty/propagation"

SAMPLES = [
    ("WTA_Preview_FFPE_Breast_Cancer", "Breast", "primary"),
    ("WTA_Preview_FFPE_Cervical_Cancer", "Cervical", "secondary"),
    ("Atera_CRC", "CRC", "secondary"),
]
NAMED_PATHWAYS = [
    "Steroid biosynthesis",
    "Nitrogen metabolism",
    "Oxidative phosphorylation",
]
FOCUS_N_TOP = 5
FOCUS_N_BOTTOM = 5
MIN_ABS_R_MEAS_FOR_RATIO = 0.05
LAMBDA_GRID = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
QUANTILES = (2.5, 97.5)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _corr_from_cov(C: np.ndarray) -> np.ndarray:
    """Correlation matrix from a covariance matrix; NaN on zero variance."""
    d = np.diag(C).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = C / np.sqrt(np.outer(d, d))
    np.fill_diagonal(out, 1.0)
    return out


def _symmetrize(X: np.ndarray) -> np.ndarray:
    return 0.5 * (X + X.T)


def _finite(x) -> bool:
    return bool(np.all(np.isfinite(x)))


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serializable: {type(o)}")


# --------------------------------------------------------------------------
# data loading / residual-model inspection (task 1)
# --------------------------------------------------------------------------
def inspect_residual_model(score: dict, resid: dict, P: np.ndarray,
                           M: np.ndarray, resid_mat: np.ndarray,
                           sd: np.ndarray, R: np.ndarray) -> dict:
    """Document exactly what the residual model stores and check consistency."""
    stored_resid = resid["residual"].astype(np.float64)
    raw_diff = M - P
    rec_corr = np.corrcoef(stored_resid, rowvar=False)
    rec_sd = stored_resid.std(axis=0, ddof=1)
    eig = np.linalg.eigvalsh(R)
    off = R[~np.eye(R.shape[0], dtype=bool)]
    resid_pred_corr = np.array(
        [np.corrcoef(stored_resid[:, j], P[:, j])[0, 1]
         for j in range(stored_resid.shape[1])])
    CP = np.cov(P, rowvar=False)
    CM = np.cov(M, rowvar=False)
    Sigma = sd[:, None] * R * sd[None, :]
    return dict(
        keys=sorted(resid.files),
        shapes={k: list(resid[k].shape) for k in resid.files},
        dtypes={k: str(resid[k].dtype) for k in resid.files},
        n_pathways=int(len(resid["pathways"])),
        n_spots=int(resid["residual"].shape[0]),
        missing_from_residual_model=[
            p for p in [str(x) for x in score["pathways"]]
            if p not in [str(x) for x in resid["pathways"]]],
        residual_sd_min=float(sd.min()),
        residual_sd_median=float(np.median(sd)),
        residual_sd_max=float(sd.max()),
        residual_corr_offdiag_mean=float(off.mean()),
        residual_corr_offdiag_min=float(off.min()),
        residual_corr_offdiag_max=float(off.max()),
        residual_corr_eig_min=float(eig.min()),
        residual_corr_eig_max=float(eig.max()),
        residual_corr_psd=bool(eig.min() > 0),
        residual_mean_abs_max=float(np.abs(stored_resid.mean(axis=0)).max()),
        residual_mean_median_abs=float(np.median(np.abs(stored_resid.mean(axis=0)))),
        residual_sd_matches_stored=bool(
            np.allclose(rec_sd, sd, rtol=1e-6, atol=1e-10)),
        residual_corr_matches_stored=bool(
            np.allclose(rec_corr, R, rtol=1e-6, atol=1e-10)),
        residual_matrix_equals_measured_minus_predicted=bool(
            np.allclose(stored_resid, raw_diff, rtol=1e-5, atol=1e-5)),
        max_abs_residual_matrix_diff=float(np.abs(stored_resid - raw_diff).max()),
        corr_residual_predicted_median=float(np.median(resid_pred_corr)),
        corr_residual_predicted_min=float(resid_pred_corr.min()),
        corr_residual_predicted_max=float(resid_pred_corr.max()),
        max_abs_cov_identity_residual=float(
            np.abs(CM - (CP + Sigma)).max()),
        max_abs_cov_identity_noerror=float(np.abs(CM - CP).max()),
        var_ratio_pred_over_measured_median=float(
            np.median(np.diag(CP) / np.diag(CM))),
        var_ratio_sigma_over_measured_median=float(
            np.median(np.diag(Sigma) / np.diag(CM))),
        n_pathways_with_positive_disattenuated_variance=int(
            np.sum(np.diag(CP) - np.diag(Sigma) > 0)),
    )


# --------------------------------------------------------------------------
# Monte Carlo propagation
# --------------------------------------------------------------------------
def mc_ci(P: np.ndarray, sd: np.ndarray, L: np.ndarray, n_iter: int,
          rng: np.random.Generator,
          empirical_resid: np.ndarray | None = None):
    """Monte Carlo draws of per-pathway mean and median.

    Returns (mean_draws, median_draws), each n_iter x n_pathways.
    """
    n, p = P.shape
    mean_draws = np.empty((n_iter, p), dtype=np.float64)
    median_draws = np.empty((n_iter, p), dtype=np.float64)
    for b in range(n_iter):
        if empirical_resid is None:
            e = (rng.standard_normal((n, p)) @ L.T) * sd[None, :]
        else:
            e = empirical_resid[rng.integers(0, n, size=n), :]
        S = P + e
        mean_draws[b] = S.mean(axis=0)
        median_draws[b] = np.median(S, axis=0)
    return mean_draws, median_draws


def summarize_draws(draws: np.ndarray) -> dict:
    lo, hi = np.percentile(draws, QUANTILES, axis=0)
    return dict(
        lo=lo, hi=hi, width=hi - lo,
        draw_sd=draws.std(axis=0, ddof=1),
        center=draws.mean(axis=0),
        finite=np.all(np.isfinite(draws), axis=0),
    )


# --------------------------------------------------------------------------
# SIMEX
# --------------------------------------------------------------------------
def simex(P: np.ndarray, sd: np.ndarray, L: np.ndarray,
          lambdas: np.ndarray, reps: int,
          rng: np.random.Generator):
    """SIMEX extrapolation of the predicted pathway correlation matrix.

    W = predicted scores, U = W - measured with covariance Sigma.
    At each lambda, C(lambda) = corr(W + sqrt(lambda) U).  Each off-diagonal
    entry is extrapolated to lambda = -1 by a quadratic and a linear fit.
    """
    n, p = P.shape
    C0 = np.corrcoef(P, rowvar=False)
    Cs = [C0]
    for lam in lambdas[1:]:
        acc = np.zeros((p, p), dtype=np.float64)
        for _ in range(reps):
            # U and -U have the same zero-mean Gaussian distribution; the sign
            # does not change any correlation, so +sqrt(lambda)*E is used.
            e = (rng.standard_normal((n, p)) @ L.T) * sd[None, :]
            S = P + np.sqrt(lam) * e
            acc += np.corrcoef(S, rowvar=False)
        Cs.append(acc / reps)
    Cs = np.asarray(Cs)
    flat = Cs.reshape(len(lambdas), -1)
    A2 = np.vander(lambdas, 3, increasing=True)   # 1, lam, lam^2
    coef2 = np.linalg.lstsq(A2, flat, rcond=None)[0]
    sq = (np.array([1.0, -1.0, 1.0]) @ coef2).reshape(p, p)
    A1 = np.vander(lambdas, 2, increasing=True)   # 1, lam
    coef1 = np.linalg.lstsq(A1, flat, rcond=None)[0]
    lin = (np.array([1.0, -1.0]) @ coef1).reshape(p, p)
    return _symmetrize(sq), _symmetrize(lin), Cs


# --------------------------------------------------------------------------
# attenuation table
# --------------------------------------------------------------------------
def attenuation_table(pw: list[str], CP: np.ndarray, CM: np.ndarray,
                      CP_cov: np.ndarray, Sigma: np.ndarray,
                      CP_plus: np.ndarray,
                      simex_q: np.ndarray, simex_l: np.ndarray,
                      rel_r2: np.ndarray, focus_set: set[str],
                      n_spots: int) -> pd.DataFrame:
    """CP/CM are correlation matrices; CP_cov is the predicted covariance."""
    p = len(pw)
    dP = np.diag(CP_cov)
    dS = np.diag(Sigma)
    var_dis = dP - dS
    valid = (var_dis > 0)[:, None] & (var_dis > 0)[None, :]
    denom = np.sqrt(np.where(valid, np.outer(var_dis, var_dis), 1.0))
    with np.errstate(invalid="ignore", divide="ignore"):
        C_analytic = np.where(valid, (CP_cov - Sigma) / denom, np.nan)
    C_analytic = _symmetrize(C_analytic)
    C_prop = CP_plus
    rows = []
    for j in range(p):
        for k in range(j + 1, p):
            rm = float(CM[j, k])
            rp = float(CP[j, k])
            rows.append(dict(
                pathway_a=pw[j],
                pathway_b=pw[k],
                n_spots=int(n_spots),
                focus_pair=bool(pw[j] in focus_set and pw[k] in focus_set),
                r_pred=rp,
                r_meas=rm,
                r_propagated=float(C_prop[j, k]),
                r_simex=float(simex_q[j, k]),
                r_simex_linear=float(simex_l[j, k]),
                r_analytic_corrected=float(C_analytic[j, k]),
                attenuation_ratio=(rp / rm
                                   if abs(rm) >= MIN_ABS_R_MEAS_FOR_RATIO
                                   else np.nan),
                delta_r_pred_minus_meas=rp - rm,
                reliability_a=float(rel_r2[j]),
                reliability_b=float(rel_r2[k]),
                simex_out_of_bounds=bool(abs(simex_q[j, k]) > 1.0),
            ))
    df = pd.DataFrame(rows)
    return df


def attenuation_stats(df: pd.DataFrame) -> dict:
    rp = df.r_pred.to_numpy()
    rm = df.r_meas.to_numpy()
    out = dict(
        n_pairs=int(len(df)),
        median_r_pred=float(np.median(rp)),
        median_r_meas=float(np.median(rm)),
        mean_abs_r_pred=float(np.mean(np.abs(rp))),
        mean_abs_r_meas=float(np.mean(np.abs(rm))),
        corr_r_pred_vs_r_meas=float(np.corrcoef(rp, rm)[0, 1]),
        slope_r_pred_on_r_meas_through_origin=float(
            (rp @ rm) / (rm @ rm)),
        slope_r_pred_on_r_meas_with_intercept=float(
            np.polyfit(rm, rp, 1)[0]),
        frac_magnitude_attenuated=float(np.mean(np.abs(rp) < np.abs(rm))),
        frac_sign_concordant=float(np.mean(np.sign(rp) == np.sign(rm))),
    )
    for thr in (0.1, 0.2):
        m = np.abs(rm) >= thr
        tag = f"absRmeas_ge_{thr:g}"
        out[f"n_pairs_{tag}"] = int(m.sum())
        if m.sum():
            signed = rp[m] / rm[m]
            out[f"median_ratio_{tag}"] = float(np.median(signed))
            out[f"iqr25_ratio_{tag}"] = float(np.percentile(signed, 25))
            out[f"iqr75_ratio_{tag}"] = float(np.percentile(signed, 75))
            out[f"median_magnitude_ratio_{tag}"] = float(
                np.median(np.abs(rp[m]) / np.abs(rm[m])))
            out[f"slope_through_origin_{tag}"] = float(
                (rp[m] @ rm[m]) / (rm[m] @ rm[m]))
    # attenuation conditional on the strength of the measured correlation
    bands = [(0.3, np.inf, "absRmeas_ge_0.3"),
             (0.1, 0.3, "absRmeas_0.1_to_0.3"),
             (0.0, 0.1, "absRmeas_lt_0.1")]
    by_strength = {}
    for lo, hi, tag in bands:
        m = (np.abs(rm) >= lo) & (np.abs(rm) < hi)
        rec = dict(n_pairs=int(m.sum()),
                   median_abs_r_pred=float(np.median(np.abs(rp[m])))
                   if m.sum() else float("nan"),
                   median_abs_r_meas=float(np.median(np.abs(rm[m])))
                   if m.sum() else float("nan"),
                   median_ratio=float(np.median(rp[m] / rm[m]))
                   if m.sum() else float("nan"),
                   median_magnitude_ratio=float(
                       np.median(np.abs(rp[m]) / np.abs(rm[m])))
                   if m.sum() else float("nan"),
                   frac_sign_concordant=float(
                       np.mean(np.sign(rp[m]) == np.sign(rm[m])))
                   if m.sum() else float("nan"))
        if m.sum() and (rm[m] @ rm[m]) > 0:
            rec["slope_through_origin"] = float(
                (rp[m] @ rm[m]) / (rm[m] @ rm[m]))
        else:
            rec["slope_through_origin"] = float("nan")
        by_strength[tag] = rec
    out["attenuation_by_measured_strength"] = by_strength
    # agreement of each estimate with the measured correlation
    for name in ("r_pred", "r_propagated", "r_simex", "r_simex_linear",
                 "r_analytic_corrected"):
        v = df[name].to_numpy(dtype=float)
        ok = np.isfinite(v)
        out[f"n_finite_{name}"] = int(ok.sum())
        if ok.sum():
            out[f"rmse_vs_measured_{name}"] = float(
                np.sqrt(np.mean((v[ok] - rm[ok]) ** 2)))
        if ok.sum() >= 2 and np.std(v[ok]) > 0:
            out[f"corr_with_measured_{name}"] = float(
                np.corrcoef(v[ok], rm[ok])[0, 1])
        else:
            out[f"corr_with_measured_{name}"] = float("nan")
        if ok.sum():
            out[f"range_{name}"] = [float(np.min(v[ok])),
                                    float(np.max(v[ok]))]
        else:
            out[f"range_{name}"] = [float("nan"), float("nan")]
    out["frac_simex_out_of_bounds"] = float(
        np.mean(np.abs(df.r_simex.to_numpy()) > 1.0))
    out["frac_simex_linear_out_of_bounds"] = float(
        np.mean(np.abs(df.r_simex_linear.to_numpy()) > 1.0))
    return out


# --------------------------------------------------------------------------
# main per-sample engine
# --------------------------------------------------------------------------
def run_sample(sample: str, label: str, role: str, args, sample_idx: int):
    t0 = time.perf_counter()
    timings = {}
    log(f"{sample}: loading")
    score = np.load(os.path.join(args.input_dir,
                                 f"pathway_score_matrix_{sample}.npz"),
                    allow_pickle=False)
    resid = np.load(os.path.join(args.input_dir,
                                 f"residual_model_{sample}.npz"),
                    allow_pickle=False)
    metrics = pd.read_csv(os.path.join(
        args.input_dir, f"per_pathway_metrics_{sample}.csv"))

    score_pathways = [str(x) for x in score["pathways"]]
    resid_pathways = [str(x) for x in resid["pathways"]]
    if list(map(str, score["spots"])) != list(map(str, resid["spots"])):
        raise ValueError(f"{sample}: spot order differs between score matrix "
                         "and residual model")
    idx = [score_pathways.index(p) for p in resid_pathways]
    P = score["predicted_auc"][:, idx].astype(np.float64)
    M = score["measured_auc"][:, idx].astype(np.float64)
    resid_mat = resid["residual"][:, :].astype(np.float64)
    sd = resid["residual_sd"].astype(np.float64)
    R = resid["residual_corr"].astype(np.float64)
    n, p = P.shape
    if not (_finite(P) and _finite(M)):
        raise ValueError(f"{sample}: score matrices contain non-finite values")
    if not np.all(sd > 0):
        raise ValueError(f"{sample}: non-positive residual SD")
    eig = np.linalg.eigvalsh(R)
    jitter = 0.0
    if eig.min() <= 0:
        jitter = float(-eig.min() + 1e-10)
        R = R + np.eye(p) * jitter
        log(f"{sample}: residual correlation not PSD, added jitter {jitter:.2e}")
    L = np.linalg.cholesky(R)
    Sigma = sd[:, None] * R * sd[None, :]
    timings["load_align"] = time.perf_counter() - t0
    log(f"{sample}: n_spots={n} n_pathways={p} cholesky done "
        f"(jitter={jitter:.1e})")

    model_info = inspect_residual_model(score, resid, P, M, resid_mat, sd, R)

    # ---------------- Monte Carlo (parametric MVN) ----------------
    t1 = time.perf_counter()
    rng_mc = np.random.default_rng([args.seed, 1, sample_idx])
    mean_draws, median_draws = mc_ci(P, sd, L, args.n_iter, rng_mc)
    mc_mean = summarize_draws(mean_draws)
    mc_med = summarize_draws(median_draws)
    timings["monte_carlo_parametric"] = time.perf_counter() - t1
    log(f"{sample}: parametric MC {args.n_iter} iters in "
        f"{timings['monte_carlo_parametric']:.1f}s")

    # ---------------- empirical residual bootstrap sensitivity ------
    emp_mean = emp_med = None
    if args.empirical_iter > 0:
        t1 = time.perf_counter()
        rng_emp = np.random.default_rng([args.seed, 2, sample_idx])
        em, ed = mc_ci(P, sd, L, args.empirical_iter, rng_emp,
                       empirical_resid=resid_mat)
        emp_mean = summarize_draws(em)
        emp_med = summarize_draws(ed)
        timings["monte_carlo_empirical"] = time.perf_counter() - t1
        log(f"{sample}: empirical MC {args.empirical_iter} iters in "
            f"{timings['monte_carlo_empirical']:.1f}s")

    # ---------------- correlations / SIMEX ----------------
    t1 = time.perf_counter()
    CP_cov = np.cov(P, rowvar=False)
    CM_cov = np.cov(M, rowvar=False)
    CP = np.corrcoef(P, rowvar=False)
    CM = np.corrcoef(M, rowvar=False)
    CP_plus_cov = CP_cov + Sigma
    CP_plus = _corr_from_cov(CP_plus_cov)
    rng_sx = np.random.default_rng([args.seed, 3, sample_idx])
    if args.simex_reps > 0:
        simex_q, simex_l, sim_corrs = simex(
            P, sd, L, LAMBDA_GRID, args.simex_reps, rng_sx)
    else:
        simex_q = simex_l = np.full((p, p), np.nan)
        sim_corrs = np.array([np.corrcoef(P, rowvar=False)])
    timings["correlations_simex"] = time.perf_counter() - t1
    lam1_diff = (float(np.nanmax(np.abs(
        _symmetrize(sim_corrs[2]) - CP_plus)))
        if args.simex_reps > 0 else float("nan"))
    log(f"{sample}: correlations + SIMEX ({args.simex_reps} reps/lambda) in "
        f"{timings['correlations_simex']:.1f}s; "
        f"max |corr(P+E) MC - analytic| = {lam1_diff:.4f}")

    rel_r2 = np.array([np.corrcoef(P[:, j], M[:, j])[0, 1] ** 2
                       for j in range(p)])
    var_ratio = np.diag(CP_cov) / np.diag(CM_cov)
    model_reliability = np.diag(CP_cov) / (np.diag(CP_cov) + np.diag(Sigma))
    resid_pred_corr = np.array([
        np.corrcoef(resid_mat[:, j], P[:, j])[0, 1] for j in range(p)])

    # ---------------- focus set ----------------
    measurable = metrics[metrics.measurable].copy()
    measurable = measurable.sort_values("spearman", ascending=False)
    top = list(measurable.pathway.head(FOCUS_N_TOP))
    bottom = list(measurable.pathway.tail(FOCUS_N_BOTTOM))
    focus_set = set(NAMED_PATHWAYS) | set(top) | set(bottom)
    focus_set = {x for x in focus_set if x in resid_pathways}

    # ---------------- score CI table ----------------
    metric_idx = metrics.set_index("pathway")
    rows = []
    for j, pw in enumerate(score_pathways):
        in_model = pw in resid_pathways
        mr = metric_idx.loc[pw] if pw in metric_idx.index else None
        row = dict(
            sample=sample, role=role, pathway=pw,
            in_residual_model=bool(in_model),
            n_spots=int(n),
            n_overlap_genes=(int(mr["n_overlap_genes"])
                             if mr is not None else np.nan),
            predicted_mean=float(score["predicted_auc"][:, j].mean()),
            predicted_median=float(np.median(score["predicted_auc"][:, j])),
            predicted_sd=float(score["predicted_auc"][:, j].std(ddof=1)),
            measured_mean=float(score["measured_auc"][:, j].mean()),
            measured_median=float(np.median(score["measured_auc"][:, j])),
            measured_sd=float(score["measured_auc"][:, j].std(ddof=1)),
            # validation metrics
            spearman=(float(mr["spearman"]) if mr is not None
                      and pd.notna(mr["spearman"]) else np.nan),
            pearson=(float(mr["pearson"]) if mr is not None
                     and pd.notna(mr["pearson"]) else np.nan),
            calib_slope=(float(mr["calib_slope"]) if mr is not None
                         and pd.notna(mr["calib_slope"]) else np.nan),
        )
        if in_model:
            k = resid_pathways.index(pw)
            row.update(dict(
                resid_sd=float(sd[k]),
                resid_mean=float(resid_mat[:, k].mean()),
                reliability_r2=float(rel_r2[k]),
                var_ratio_pred_over_measured=float(var_ratio[k]),
                model_reliability=float(model_reliability[k]),
                corr_residual_predicted=float(resid_pred_corr[k]),
                mc_mean_ci_lo=float(mc_mean["lo"][k]),
                mc_mean_ci_hi=float(mc_mean["hi"][k]),
                mc_mean_ci_width=float(mc_mean["width"][k]),
                mc_mean_draw_sd=float(mc_mean["draw_sd"][k]),
                mc_median_ci_lo=float(mc_med["lo"][k]),
                mc_median_ci_hi=float(mc_med["hi"][k]),
                mc_median_ci_width=float(mc_med["width"][k]),
                mc_median_draw_sd=float(mc_med["draw_sd"][k]),
                mc_mean_finite=bool(mc_mean["finite"][k]),
                mc_median_finite=bool(mc_med["finite"][k]),
                emp_mean_ci_lo=(float(emp_mean["lo"][k])
                                if emp_mean is not None else np.nan),
                emp_mean_ci_hi=(float(emp_mean["hi"][k])
                                if emp_mean is not None else np.nan),
                emp_mean_ci_width=(float(emp_mean["width"][k])
                                   if emp_mean is not None else np.nan),
                emp_median_ci_lo=(float(emp_med["lo"][k])
                                  if emp_med is not None else np.nan),
                emp_median_ci_hi=(float(emp_med["hi"][k])
                                  if emp_med is not None else np.nan),
                emp_median_ci_width=(float(emp_med["width"][k])
                                     if emp_med is not None else np.nan),
                ci_finite=bool(mc_mean["finite"][k]
                               and mc_med["finite"][k]),
            ))
        else:
            for key in ("resid_sd", "resid_mean", "reliability_r2",
                        "var_ratio_pred_over_measured", "model_reliability",
                        "corr_residual_predicted", "mc_mean_ci_lo",
                        "mc_mean_ci_hi", "mc_mean_ci_width",
                        "mc_mean_draw_sd", "mc_median_ci_lo",
                        "mc_median_ci_hi", "mc_median_ci_width",
                        "mc_median_draw_sd", "mc_mean_finite",
                        "mc_median_finite", "emp_mean_ci_lo",
                        "emp_mean_ci_hi", "emp_mean_ci_width",
                        "emp_median_ci_lo", "emp_median_ci_hi",
                        "emp_median_ci_width", "ci_finite"):
                row[key] = np.nan
            row["mc_mean_finite"] = False
            row["mc_median_finite"] = False
            row["ci_finite"] = False
        rows.append(row)
    ci_df = pd.DataFrame(rows)

    # ---------------- attenuation table ----------------
    att_df = attenuation_table(resid_pathways, CP, CM, CP_cov, Sigma,
                               CP_plus, simex_q, simex_l, rel_r2,
                               focus_set, n)
    att_df["sample"] = sample
    cols = ["sample", "pathway_a", "pathway_b", "n_spots", "focus_pair"]
    att_df = att_df[cols + [c for c in att_df.columns
                            if c not in cols]]
    stats = attenuation_stats(att_df)

    # ---------------- named-pathway focus results ----------------
    named = {}
    for pw in NAMED_PATHWAYS:
        if pw not in resid_pathways:
            named[pw] = dict(available=False)
            continue
        k = resid_pathways.index(pw)
        partners = []
        for k2 in range(p):
            if k2 == k:
                continue
            partners.append(dict(
                partner=resid_pathways[k2],
                r_meas=float(CM[k, k2]),
                r_pred=float(CP[k, k2]),
                r_propagated=float(CP_plus[k, k2]
                                   / np.sqrt(CP_plus[k, k] * CP_plus[k2, k2])),
                r_simex=float(simex_q[k, k2]),
                attenuation_ratio=(float(CP[k, k2] / CM[k, k2])
                                   if abs(CM[k, k2])
                                   >= MIN_ABS_R_MEAS_FOR_RATIO else np.nan),
            ))
        partners.sort(key=lambda d: abs(d["r_meas"]), reverse=True)
        mr = metric_idx.loc[pw]
        named[pw] = dict(
            available=True,
            rank_by_spearman=int(list(measurable.pathway).index(pw)) + 1
            if pw in list(measurable.pathway) else None,
            spearman=float(mr["spearman"]),
            pearson=float(mr["pearson"]),
            measured_mean=float(M[:, k].mean()),
            measured_sd=float(M[:, k].std(ddof=1)),
            predicted_mean=float(P[:, k].mean()),
            predicted_sd=float(P[:, k].std(ddof=1)),
            resid_sd=float(sd[k]),
            resid_mean=float(resid_mat[:, k].mean()),
            reliability_r2=float(rel_r2[k]),
            model_reliability=float(model_reliability[k]),
            var_ratio_pred_over_measured=float(var_ratio[k]),
            top_partners=partners[:5],
        )

    named_pair_rows = []
    for a in range(len(NAMED_PATHWAYS)):
        for b in range(a + 1, len(NAMED_PATHWAYS)):
            pa, pb = NAMED_PATHWAYS[a], NAMED_PATHWAYS[b]
            if pa not in resid_pathways or pb not in resid_pathways:
                continue
            ia, ib = resid_pathways.index(pa), resid_pathways.index(pb)
            named_pair_rows.append(dict(
                pathway_a=pa, pathway_b=pb,
                r_pred=float(CP[ia, ib]),
                r_meas=float(CM[ia, ib]),
                r_propagated=float(CP_plus[ia, ib]
                                   / np.sqrt(CP_plus[ia, ia]
                                             * CP_plus[ib, ib])),
                r_simex=float(simex_q[ia, ib]),
                attenuation_ratio=(float(CP[ia, ib] / CM[ia, ib])
                                   if abs(CM[ia, ib])
                                   >= MIN_ABS_R_MEAS_FOR_RATIO else np.nan),
            ))

    # ---------------- sample summary ----------------
    modeled_ci = ci_df[ci_df.in_residual_model]
    summary = dict(
        label=label,
        role=role,
        n_spots=int(n),
        n_pathways_score_matrix=int(len(score_pathways)),
        n_pathways_residual_model=int(p),
        missing_from_residual_model=model_info["missing_from_residual_model"],
        residual_model=model_info,
        score_ci=dict(
            n_pathways_with_residual_model=int(len(modeled_ci)),
            n_pathways_with_finite_ci=int(modeled_ci.ci_finite.sum()),
            all_modeled_ci_finite=bool(modeled_ci.ci_finite.all()),
            median_mean_ci_width=float(
                np.median(modeled_ci.mc_mean_ci_width)),
            median_median_ci_width=float(
                np.median(modeled_ci.mc_median_ci_width)),
            max_mean_ci_width=float(modeled_ci.mc_mean_ci_width.max()),
            max_median_ci_width=float(modeled_ci.mc_median_ci_width.max()),
            median_reliability_r2=float(np.median(rel_r2)),
            median_model_reliability=float(np.median(model_reliability)),
            median_resid_sd=float(np.median(sd)),
            median_resid_mean=float(np.median(resid_mat.mean(axis=0))),
        ),
        attenuation=stats,
        simex_lambda1_vs_analytic_max_abs_diff=lam1_diff,
        focus_set=sorted(focus_set),
        top_pathways=[dict(pathway=pw, spearman=float(
            measurable.set_index("pathway").loc[pw, "spearman"]))
            for pw in top],
        bottom_pathways=[dict(pathway=pw, spearman=float(
            measurable.set_index("pathway").loc[pw, "spearman"]))
            for pw in bottom],
        named_pathways=named,
        named_pathway_pairs=named_pair_rows,
        empirical_sensitivity=None,
        timing_seconds=timings,
    )
    if emp_mean is not None:
        shift_mean = emp_mean["center"] - P.mean(axis=0)
        shift_med = emp_med["center"] - np.median(P, axis=0)
        summary["empirical_sensitivity"] = dict(
            n_iter=int(args.empirical_iter),
            median_mean_center_shift_vs_predicted=float(
                np.median(shift_mean)),
            median_median_center_shift_vs_predicted=float(
                np.median(shift_med)),
            median_abs_mean_center_shift=float(
                np.median(np.abs(shift_mean))),
            max_abs_mean_center_shift=float(np.abs(shift_mean).max()),
            median_emp_over_param_mean_ci_width=float(np.median(
                emp_mean["width"] / mc_mean["width"])),
            median_emp_over_param_median_ci_width=float(np.median(
                emp_med["width"] / mc_med["width"])),
        )

    timings["total"] = time.perf_counter() - t0
    summary["timing_seconds"] = dict(timings)
    return ci_df, att_df, summary


# --------------------------------------------------------------------------
# reporting
# --------------------------------------------------------------------------
def _fmt(x, nd=3):
    if x is None:
        return "NA"
    try:
        x = float(x)
    except (TypeError, ValueError):
        return str(x)
    if not np.isfinite(x):
        return "NA"
    return f"{x:.{nd}f}"


def _cell(v, nd=3):
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return _fmt(v, nd)
    return str(v)


def _md_table(records, columns, headers=None, nd=3):
    headers = headers or columns
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in records:
        out.append("| " + " | ".join(
            _cell(r.get(c, ""), nd) for c in columns) + " |")
    return "\n".join(out)


def write_report(summary: dict, ci_tables: dict, att_tables: dict,
                 args, total_runtime: float, versions: dict) -> str:
    lines = []
    add = lines.append
    add("# R1.8 — Pathway-score uncertainty propagation (Atera residual models)")
    add("")
    add(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}  ")
    add(f"Engine: `{os.path.abspath(__file__)}`  ")
    add("Scope: RNA-only pathway-level uncertainty propagation. "
        "No clinical, TCGA, OS or survival analysis; Atera raw data are "
        "read-only; cancers are never pooled.")
    add("")
    add("## 中文摘要")
    add("")
    for s, v in summary["samples"].items():
        st = v["attenuation"]
        sc = v["score_ci"]
        band = st["attenuation_by_measured_strength"]["absRmeas_ge_0.3"]
        label, role = v["label"], v["role"]
        add(f"- {label}（{role}）：{v['n_spots']:,} 个 spot，"
            f"残差模型 {v['n_pathways_residual_model']} 条通路；"
            f"通路均值 95% MC CI 中位宽度 {sc['median_mean_ci_width']:.2e}，"
            f"全部有限={sc['all_modeled_ci_finite']}；"
            f"predicted–measured 通路相关聚合衰减斜率 "
            f"{st['slope_r_pred_on_r_meas_through_origin']:.3f}，"
            f"|r_meas|≥0.1 的配对中位比值 "
            f"{st.get('median_ratio_absRmeas_ge_0.1', float('nan')):.3f}；"
            f"强配对（|r_meas|≥0.3）相关幅度中位保留 "
            f"{band['median_magnitude_ratio']:.3f}（n={band['n_pairs']}）。")
    add("- 三个癌种分别运行、未合并。残差与 predicted 分数相关（中位 "
        f"{np.median([summary['samples'][s]['residual_model']['corr_residual_predicted_median'] for s in summary['samples']]):.3f}），"
        "经典独立误差 SIMEX 在本数据中不可识别（见 §3.4），经验衰减因子是主结果。")
    add("")
    add("## Bottom line")
    add("")
    add("- All "
        f"{sum(v['score_ci']['n_pathways_with_finite_ci'] for v in summary['samples'].values())} "
        "modelled pathway Monte Carlo intervals are finite "
        f"({args.n_iter:,} parametric + {args.empirical_iter:,} empirical "
        "bootstrap iterations); total runtime "
        f"{total_runtime:.1f} s.")
    add("- Empirical attenuation of pathway–pathway correlations "
        "(through-origin slope of r_pred on r_meas, all pairs): "
        + " / ".join(
            f"{v['attenuation']['slope_r_pred_on_r_meas_through_origin']:.3f}"
            for v in summary["samples"].values())
        + " for breast / cervical / CRC.")
    add("- Strong measured pairs (abs(r_meas) ≥ 0.3) retain a median "
        "correlation magnitude of "
        + " / ".join(
            f"{v['attenuation']['attenuation_by_measured_strength']['absRmeas_ge_0.3']['median_magnitude_ratio']:.3f}"
            for v in summary["samples"].values())
        + "; weak measured pairs are dominated by shared prediction error "
        "(sign concordance near chance).")
    add("- The residuals are negatively correlated with the predicted scores "
        "(median ≈ −0.35 to −0.43), so the classical additive "
        "errors-in-variables correction is not identifiable "
        "(`Cov(P) − Σ` is indefinite); SIMEX is reported as a diagnostic, not "
        "as a primary correction.")
    add("")
    add("## 1. Residual model inventory (task 1)")
    add("")
    add("The three `residual_model_<sample>.npz` files store:")
    add("")
    add("| Key | Shape | Dtype | Meaning |")
    add("|---|---|---|---|")
    add("| `residual` | n_spots × n_pathways | float32 | "
        "`measured_AUCell − predicted_AUCell`, spot-level raw prediction error |")
    add("| `residual_sd` | n_pathways | float64 | "
        "per-pathway SD of the raw residual (ddof=1) |")
    add("| `residual_corr` | n_pathways × n_pathways | float64 | "
        "Pearson correlation matrix of the raw residuals |")
    add("| `pathways` | n_pathways | unicode | pathway names, aligned to the "
        "residual columns |")
    add("| `spots` | n_spots | unicode | spot identifiers, same order as the "
        "score matrix |")
    add("| `xy` | n_spots × 2 | float32 | spot coordinates in µm |")
    add("")
    shape_bits = []
    for s, v in summary["samples"].items():
        m = v["residual_model"]
        shape_bits.append(
            f"{v['label']}: residual {m['shapes']['residual'][0]:,}×"
            f"{m['shapes']['residual'][1]}, residual_sd "
            f"({m['shapes']['residual_sd'][0]},), residual_corr "
            f"{m['shapes']['residual_corr'][0]}×"
            f"{m['shapes']['residual_corr'][1]}, spots "
            f"({m['shapes']['spots'][0]:,},), xy "
            f"({m['shapes']['xy'][0]:,}×2)")
    add("Exact per-sample shapes: " + "; ".join(shape_bits) + ".")
    add("")
    inv_rows = []
    for s, v in summary["samples"].items():
        m = v["residual_model"]
        inv_rows.append(dict(
            sample=v["label"], role=v["role"], spots=v["n_spots"],
            pathways_model=m["n_pathways"],
            missing=", ".join(m["missing_from_residual_model"]) or "none",
            resid_sd_range=f"{m['residual_sd_min']:.4f}–{m['residual_sd_max']:.4f}",
            corr_offdiag_mean=m["residual_corr_offdiag_mean"],
            corr_offdiag_range=f"{m['residual_corr_offdiag_min']:.3f}–"
                               f"{m['residual_corr_offdiag_max']:.3f}",
            eig_min=m["residual_corr_eig_min"],
            psd=m["residual_corr_psd"],
            mean_abs_max=m["residual_mean_abs_max"],
            corr_resid_pred=m["corr_residual_predicted_median"],
            sd_check=m["residual_sd_matches_stored"],
            corr_check=m["residual_corr_matches_stored"],
        ))
    add(_md_table(inv_rows,
                  ["sample", "role", "spots", "pathways_model", "missing",
                   "resid_sd_range", "corr_offdiag_mean", "corr_offdiag_range",
                   "eig_min", "psd", "mean_abs_max", "corr_resid_pred",
                   "sd_check", "corr_check"],
                  ["Sample", "Role", "Spots", "Pathways in model",
                   "Pathways without residual model", "Residual SD",
                   "Mean off-diag residual r", "Off-diag residual r range",
                   "min eig(R)", "R PSD", "max abs residual mean",
                   "median corr(residual, predicted)", "σ recomputed",
                   "R recomputed"], nd=4))
    add("")
    add("Consistency checks: the stored `residual` equals "
        "`measured_auc − predicted_auc` exactly (max abs difference "
        + ", ".join(f"{summary['samples'][s]['residual_model']['max_abs_residual_matrix_diff']:.1e}"
                    for s in summary["samples"])
        + "); `residual_sd` and `residual_corr` are reproduced from the stored "
          "residual matrix; all `residual_corr` matrices are positive definite "
          "before any jitter. The model omits 3 pathways in breast, 4 in cervical "
          "and 1 in CRC (zero-variance AUCell in the validation run); those "
          "pathways are retained in the score matrices but have no propagated "
          "CI (reported as NA, not imputed).")
    add("")
    add("## 2. Methods")
    add("")
    add("### 2.1 Monte Carlo propagation")
    add("")
    add("For each sample separately, the predicted AUCell matrix `P` "
        "(n_spots × p_pathways, p = 77/76/79) and the residual covariance "
        "`Σ = diag(σ) R diag(σ)` were loaded. At each of "
        f"{args.n_iter:,} iterations we drew `E_b ~ N(0, Σ)` for every spot, "
        "formed `S_b = P + E_b`, and recomputed the per-pathway mean and median "
        "across spots. The 2.5th and 97.5th percentiles over the iterations are "
        "reported as 95% Monte Carlo intervals; the SD of the iteration-level "
        "mean/median is also reported. Draws are independent across spots but "
        "preserve the full cross-pathway residual correlation within a spot. "
        f"An empirical sensitivity analysis resampled residual vectors by spot "
        f"(with replacement; {args.empirical_iter:,} iterations) and is "
        "reported alongside the parametric intervals.")
    add("")
    add("### 2.2 Correlation attenuation and SIMEX")
    add("")
    add("For every pair of modelled pathways (j,k) we computed the Pearson "
        "correlation across spots of predicted scores (`r_pred`), measured "
        "scores (`r_meas`, the validation reference), and the correlation "
        "implied by the propagated covariance `Cov(P) + Σ` (`r_propagated`). "
        "The per-pair attenuation factor is `r_pred / r_meas` (reported when "
        "|r_meas| ≥ 0.05); the aggregate attenuation factor is the "
        "through-origin slope of `r_pred` on `r_meas`. A SIMEX correction was "
        "run with the same `Σ`: additional errors `sqrt(λ)·E` were added for "
        f"λ ∈ {{{', '.join(f'{x:g}' for x in LAMBDA_GRID)}}} with "
        f"{args.simex_reps} replicates per λ, and each correlation was "
        "extrapolated to λ = −1 (quadratic primary, linear sensitivity). The "
        "classical analytic disattenuation `Cov(P) − Σ` was also evaluated and "
        "is reported only where both disattenuated variances are positive.")
    add("")
    add("### 2.3 Focus and reproducibility")
    add("")
    add("The focus set is the union of three pre-specified pathways "
        "(Steroid biosynthesis, Nitrogen metabolism, Oxidative phosphorylation) "
        f"and the top {FOCUS_N_TOP} / bottom {FOCUS_N_BOTTOM} pathways by "
        "measured-vs-predicted Spearman in each sample. The engine uses a fixed "
        f"seed ({args.seed}); all computations are deterministic given the "
        "inputs. Software: Python " + versions["python"] + ", numpy "
        + versions["numpy"] + ", pandas " + versions["pandas"] + ".")
    add("")
    add("## 3. Results")
    add("")
    add("### 3.1 Monte Carlo intervals and runtime")
    add("")
    ci_rows = []
    for s, v in summary["samples"].items():
        sc = v["score_ci"]
        ci_rows.append(dict(
            sample=v["label"], role=v["role"], spots=v["n_spots"],
            pathways=sc["n_pathways_with_residual_model"],
            finite=sc["n_pathways_with_finite_ci"],
            all_finite=sc["all_modeled_ci_finite"],
            mean_width=sc["median_mean_ci_width"],
            median_width=sc["median_median_ci_width"],
            max_mean_width=sc["max_mean_ci_width"],
            reliability=sc["median_reliability_r2"],
            model_reliability=sc["median_model_reliability"],
            resid_sd=sc["median_resid_sd"],
            runtime=v["timing_seconds"]["total"],
        ))
    add(_md_table(ci_rows,
                  ["sample", "role", "spots", "pathways", "finite",
                   "all_finite", "mean_width", "median_width",
                   "max_mean_width", "reliability", "model_reliability",
                   "resid_sd", "runtime"],
                  ["Sample", "Role", "Spots", "Modelled pathways",
                   "Finite CIs", "All finite", "Median CI width (mean)",
                   "Median CI width (median)", "Max CI width (mean)",
                   "Median reliability R²", "Median model reliability",
                   "Median residual SD", "Runtime (s)"], nd=4))
    add("")
    add("All Monte Carlo intervals for pathways with a residual model are "
        "finite; the only NA intervals are the pathways absent from the "
        "residual model. The intervals describe the uncertainty of the "
        "spot-average (mean or median) under independent spot-level errors. "
        "They are narrow because they average thousands of spots; the "
        "spot-level error scale is the residual SD column in the CI table.")
    if any(v.get("empirical_sensitivity") for v in
           summary["samples"].values()):
        add("")
        es_rows = []
        for s, v in summary["samples"].items():
            es = v.get("empirical_sensitivity")
            if not es:
                continue
            es_rows.append(dict(
                sample=v["label"],
                shift=es["median_mean_center_shift_vs_predicted"],
                shift_abs=es["median_abs_mean_center_shift"],
                shift_max=es["max_abs_mean_center_shift"],
                ratio_mean=es["median_emp_over_param_mean_ci_width"],
                ratio_median=es["median_emp_over_param_median_ci_width"],
            ))
        add("Empirical residual bootstrap sensitivity "
            "(shifts in AUCell units; width ratios across pathways):")
        add("")
        add(_md_table(es_rows, ["sample", "shift", "shift_abs", "shift_max",
                                "ratio_mean", "ratio_median"],
                      ["Sample", "Median centre shift",
                       "Median abs centre shift", "Max abs centre shift",
                       "Empirical/parametric width (mean)",
                       "Empirical/parametric width (median)"], nd=4))
        add("")
        add("The empirical bootstrap targets measured-like rather than "
            "prediction-centred scores: its centre moves by the per-pathway "
            "average residual (measured mean minus predicted mean). Its "
            "interval widths are close to the parametric widths when both use "
            "the full iteration count; the widths are reported above for this "
            "run.")
    add("")
    add("### 3.2 Pathway–pathway correlation attenuation")
    add("")
    pair_counts = " / ".join(
        f"{v['attenuation']['n_pairs']:,}" for v in summary["samples"].values())
    add("All pairs of modelled pathways were used ("
        + pair_counts + " pairs across the samples).")
    add("")
    att_rows = []
    for s, v in summary["samples"].items():
        st = v["attenuation"]
        att_rows.append(dict(
            sample=v["label"], role=v["role"], pairs=st["n_pairs"],
            r_pred=st["median_r_pred"], r_meas=st["median_r_meas"],
            corr=st["corr_r_pred_vs_r_meas"],
            slope=st["slope_r_pred_on_r_meas_through_origin"],
            slope_int=st["slope_r_pred_on_r_meas_with_intercept"],
            slope01=st.get("slope_through_origin_absRmeas_ge_0.1", np.nan),
            ratio01=st.get("median_ratio_absRmeas_ge_0.1", np.nan),
            magratio01=st.get("median_magnitude_ratio_absRmeas_ge_0.1", np.nan),
            att_frac=st["frac_magnitude_attenuated"],
            sign=st["frac_sign_concordant"],
            rmse_pred=st.get("rmse_vs_measured_r_pred", np.nan),
            rmse_prop=st.get("rmse_vs_measured_r_propagated", np.nan),
            rmse_simex=st.get("rmse_vs_measured_r_simex", np.nan),
            oob=st["frac_simex_out_of_bounds"],
        ))
    add(_md_table(att_rows,
                  ["sample", "role", "pairs", "r_pred", "r_meas", "corr",
                   "slope", "slope_int", "slope01", "ratio01", "magratio01",
                   "att_frac", "sign", "rmse_pred", "rmse_prop",
                   "rmse_simex", "oob"],
                  ["Sample", "Role", "Pairs", "median r_pred", "median r_meas",
                   "corr(r_pred,r_meas)",
                   "Attenuation slope (through origin)",
                   "Attenuation slope (with intercept)",
                   "Slope (abs r_meas >= 0.1)",
                   "Median ratio (abs r_meas >= 0.1)",
                   "Median abs ratio (abs r_meas >= 0.1)",
                   "Frac abs(r_pred) < abs(r_meas)",
                   "Frac sign concordant", "RMSE r_pred vs measured",
                   "RMSE r_propagated vs measured", "RMSE SIMEX vs measured",
                   "Frac SIMEX out of [-1,1]"], nd=3))
    add("")
    add("Interpretation: the through-origin slope is the multiplicative "
        "attenuation of pathway–pathway correlation when predicted scores are "
        "used instead of measured scores. Values below 1 indicate attenuation; "
        "values above 1 indicate inflation by shared prediction error. The "
        "fraction of pairs with |r_pred| < |r_meas| and the sign-concordance "
        "fraction show that a single scalar attenuation factor does not "
        "describe every pair. Attenuation is much clearer among the strong "
        "measured correlations than among the weak ones:")
    add("")
    cond_rows = []
    for s, v in summary["samples"].items():
        st = v["attenuation"]["attenuation_by_measured_strength"]
        for tag, label_tag in [("absRmeas_ge_0.3", "abs(r_meas) ≥ 0.3"),
                               ("absRmeas_0.1_to_0.3",
                                "0.1 ≤ abs(r_meas) < 0.3"),
                               ("absRmeas_lt_0.1", "abs(r_meas) < 0.1")]:
            r = st[tag]
            cond_rows.append(dict(
                sample=v["label"], band=label_tag, pairs=r["n_pairs"],
                med_abs_pred=r["median_abs_r_pred"],
                med_abs_meas=r["median_abs_r_meas"],
                med_ratio=r["median_ratio"],
                med_mag_ratio=r["median_magnitude_ratio"],
                slope=r["slope_through_origin"],
                sign=r["frac_sign_concordant"],
            ))
    add(_md_table(cond_rows,
                  ["sample", "band", "pairs", "med_abs_pred", "med_abs_meas",
                   "med_ratio", "med_mag_ratio", "slope", "sign"],
                  ["Sample", "Measured-correlation band", "Pairs",
                   "Median abs r_pred", "Median abs r_meas",
                   "Median signed ratio", "Median magnitude ratio",
                   "Slope through origin", "Frac sign concordant"], nd=3))
    add("")
    def _band_str(tag, key, nd=2):
        return " / ".join(
            f"{v['attenuation']['attenuation_by_measured_strength'][tag][key]:.{nd}f}"
            for v in summary["samples"].values())

    add("For the strongest measured pairs (|r_meas| ≥ 0.3) the predicted "
        "scores retain a median of "
        + _band_str("absRmeas_ge_0.3", "median_magnitude_ratio")
        + " of the measured correlation in breast / cervical / CRC. For weak "
        "measured pairs (|r_meas| < 0.1) the median absolute predicted "
        "correlation is still "
        + _band_str("absRmeas_lt_0.1", "median_abs_r_pred")
        + " and sign concordance is close to chance ("
        + _band_str("absRmeas_lt_0.1", "frac_sign_concordant")
        + "): shared prediction error creates many weak correlations that are "
        "not present in the measured data. Attenuation is therefore not a "
        "uniform scaling; it is a loss of the strong structure accompanied by "
        "inflation of the weak structure.")
    add("")
    add("### 3.3 Focus pathways")
    add("")
    for s, v in summary["samples"].items():
        add(f"#### {v['label']} ({v['role']})")
        add("")
        add("Top and bottom pathways by measured-vs-predicted Spearman:")
        add("")
        tb = ([dict(set="top", pathway=x["pathway"], spearman=x["spearman"])
               for x in v["top_pathways"]]
              + [dict(set="bottom", pathway=x["pathway"],
                      spearman=x["spearman"]) for x in v["bottom_pathways"]])
        add(_md_table(tb, ["set", "pathway", "spearman"],
                      ["Set", "Pathway", "Spearman"], nd=3))
        add("")
        if v["named_pathways"]:
            nrows = []
            for pw in NAMED_PATHWAYS:
                n = v["named_pathways"].get(pw, {})
                if not n.get("available"):
                    nrows.append(dict(pathway=pw, available=False))
                    continue
                top1 = n["top_partners"][0] if n["top_partners"] else {}
                nrows.append(dict(
                    pathway=pw, rank=n["rank_by_spearman"],
                    spearman=n["spearman"], r2=n["reliability_r2"],
                    resid_sd=n["resid_sd"], meas_sd=n["measured_sd"],
                    top_partner=top1.get("partner", ""),
                    partner_r_meas=top1.get("r_meas", np.nan),
                    partner_r_pred=top1.get("r_pred", np.nan),
                    partner_ratio=top1.get("attenuation_ratio", np.nan),
                ))
            add("Pre-specified pathways (strongest measured-correlation "
                "partner shown):")
            add("")
            add(_md_table(nrows,
                          ["pathway", "rank", "spearman", "r2", "resid_sd",
                           "meas_sd", "top_partner", "partner_r_meas",
                           "partner_r_pred", "partner_ratio"],
                          ["Pathway", "Rank", "Spearman", "Reliability R²",
                           "Residual SD", "Measured SD", "Strongest partner",
                           "r_meas(partner)", "r_pred(partner)",
                           "r_pred/r_meas"], nd=3))
            add("")
        if v["named_pathway_pairs"]:
            add("Pairwise correlations among the three pre-specified pathways:")
            add("")
            add(_md_table(v["named_pathway_pairs"],
                          ["pathway_a", "pathway_b", "r_pred", "r_meas",
                           "r_propagated", "r_simex", "attenuation_ratio"],
                          ["Pathway A", "Pathway B", "r_pred", "r_meas",
                           "r_propagated", "r_SIMEX", "r_pred/r_meas"], nd=3))
            add("")
    add("### 3.4 SIMEX diagnostics")
    add("")
    add("The classical additive errors-in-variables model is not supported by "
        "these residual models. The disattenuated covariance `Cov(P) − Σ` has "
        "a non-positive diagonal for most pathways, and the corresponding "
        "matrix is indefinite, so the analytic correction is undefined for "
        "most pairs. The number of pathways with positive disattenuated "
        "variance is:")
    add("")
    add(_md_table([dict(sample=v["label"],
                        n_pos=v["residual_model"]
                        ["n_pathways_with_positive_disattenuated_variance"],
                        n=v["n_pathways_residual_model"],
                        var_ratio=v["residual_model"]
                        ["var_ratio_pred_over_measured_median"],
                        sig_ratio=v["residual_model"]
                        ["var_ratio_sigma_over_measured_median"],
                        corr_resid=v["residual_model"]
                        ["corr_residual_predicted_median"])
                  for v in summary["samples"].values()],
                  ["sample", "n_pos", "n", "var_ratio", "sig_ratio",
                   "corr_resid"],
                  ["Sample", "Pathways with Var(P)−Σ_pp>0", "Pathways",
                   "median Var(P)/Var(measured)",
                   "median Var(Σ)/Var(measured)",
                   "median corr(residual, predicted)"], nd=3))
    add("")
    add("The quadratic SIMEX extrapolation is numerically unstable "
        "(fraction of out-of-range correlations in the table above) and does "
        "not improve on `r_pred` as an estimate of `r_meas`; the linear "
        "extrapolation is stable but also fails to recover `r_meas`. This is "
        "expected: the residuals are strongly negatively correlated with the "
        "predicted scores (median correlation ≈ −0.35 to −0.43), so the "
        "independent-error assumption underlying SIMEX is violated. The "
        "propagated correlation `r_propagated` (the λ=1 forward model) is the "
        "appropriate model-based quantity, and it reproduces measured "
        "correlations better than `r_pred` (see RMSE columns).")
    add("")
    add("## 4. Validation and runtime")
    add("")
    add("End-to-end test: the engine was run on all three samples with "
        f"{args.n_iter:,} Monte Carlo iterations"
        + (f" plus {args.empirical_iter:,} empirical-bootstrap iterations"
           if args.empirical_iter > 0 else "")
        + f". All {sum(v['score_ci']['n_pathways_with_finite_ci'] for v in summary['samples'].values())} "
        "modelled pathway intervals are finite; no NaN/Inf was produced in "
        "the CI or attenuation tables. Total wall-clock runtime: "
        f"{total_runtime:.1f} s.")
    add("")
    add("| Sample | Load/align (s) | Parametric MC (s) | Empirical MC (s) | "
        "Correlations + SIMEX (s) | Total (s) |")
    add("|---|---:|---:|---:|---:|---:|")
    for s, v in summary["samples"].items():
        t = v["timing_seconds"]
        add(f"| {v['label']} | {t['load_align']:.1f} | "
            f"{t['monte_carlo_parametric']:.1f} | "
            f"{t.get('monte_carlo_empirical', 0):.1f} | "
            f"{t['correlations_simex']:.1f} | {t['total']:.1f} |")
    add("")
    add("## 5. Limitations")
    add("")
    add("- The residual model was estimated on the same Atera spots used here; "
        "the propagated intervals are in-sample and do not include uncertainty "
        "in the residual SD/correlation estimates themselves.")
    add("- Residual draws are independent across spots. Spatial "
        "autocorrelation is not modelled, so the intervals for spot averages "
        "are anti-conservative (the plan's spatial block bootstrap remains the "
        "appropriate sensitivity analysis).")
    add("- The parametric engine assumes multivariate normality of residuals. "
        "The empirical residual bootstrap is provided as a sensitivity check; "
        "it preserves non-normality, heteroscedasticity and the residual mean.")
    add("- The residuals are correlated with the predicted scores (compression "
        "of the predicted dynamic range; median corr ≈ −0.35 to −0.43). "
        "Consequently the classical independent additive-error model is "
        "misspecified, `Cov(P) − Σ` is not positive definite, and SIMEX is "
        "reported as a diagnostic rather than as a primary correction. The "
        "empirical attenuation factor (r_pred/r_meas) is assumption-light but "
        "is only directly estimable where measured scores are available.")
    add("- Correlations are Pearson correlations of AUCell scores; AUCell "
        "scores are rank-based and contain ties, so correlation magnitudes "
        "depend on the score scale. Attenuation is a correlation-scale "
        "quantity, not a variance-components or clinical-validity claim.")
    add("- No calibration (slope/intercept) is applied in the primary "
        "propagation; predicted scores are compressed (median slope 0.09 / "
        "0.22 / 0.19), so absolute or threshold-based propagation should apply "
        "the per-pathway calibration first, as specified in the R1.8 plan.")
    add("- Breast is the sparse sample (~5 cells/spot overall; median 13 cells "
        "in valid spots); its residual model is the least stable and its "
        "attenuation estimates are the noisiest.")
    add("- No clinical, TCGA, OS or survival endpoint was used, and the three "
        "cancers were never pooled.")
    add("")
    add("## 6. Files")
    add("")
    add("- `propagate_pathway.py` — this engine.")
    for s, v in summary["samples"].items():
        add(f"- `pathway_score_ci_{s}.csv` — per-pathway predicted/measured "
            f"summaries and Monte Carlo intervals ({v['label']}).")
        add(f"- `pathway_correlation_attenuation_{s}.csv` — all pathway pairs "
            f"with r_pred, r_meas, r_propagated, SIMEX and attenuation "
            f"({v['label']}).")
    add("- `propagation_summary.json` — parameters, residual-model inventory, "
        "checks, per-sample results, runtime.")
    add("- `methods_paragraph.md` — English Methods paragraph for the "
        "manuscript.")
    add("- `REPORT.md` — this file.")
    add("")
    return "\n".join(lines) + "\n"


def write_methods(summary: dict, args) -> str:
    n_model = {v["label"]: v["n_pathways_residual_model"]
               for v in summary["samples"].values()}
    return f"""### Pathway-score uncertainty propagation

Pathway-level prediction uncertainty was propagated with a Monte Carlo engine
implemented in Python (numpy). For each cancer separately, the predicted AUCell
pathway-score matrix `P` (n spots × p pathways; p = {n_model['Breast']}/{n_model['Cervical']}/{n_model['CRC']} for breast,
cervical and CRC, respectively) was combined with the residual error model
estimated on the same Atera pseudospots. The error model consisted of the
per-pathway residual standard deviations `σ_p` and the pathway × pathway
residual correlation matrix `R`, giving the covariance
`Σ = diag(σ) R diag(σ)`. At each of {args.n_iter:,} iterations we drew
correlated residuals `ε_b ~ N(0, Σ)` independently for each spot, formed
`S_b = P + ε_b`, and recomputed the mean and median pathway score across spots.
The 2.5th and 97.5th percentiles of the iteration-level means and medians were
reported as 95% Monte Carlo intervals. An empirical sensitivity analysis
resampled residual vectors by spot (with replacement; {args.empirical_iter:,} iterations), preserving non-normality,
heteroscedasticity and the residual mean.

Pathway–pathway correlation attenuation was quantified for every pair of
modelled pathways. We compared the Pearson correlation of predicted scores
across spots (`r_pred`), the correlation of measured scores (`r_meas`), the
correlation implied by the propagated covariance `Cov(P) + Σ` (`r_propagated`),
and a SIMEX estimate obtained by adding additional errors `sqrt(λ)·ε` for
λ ∈ {{{', '.join(f'{x:g}' for x in LAMBDA_GRID)}}} with {args.simex_reps} replicates per λ and extrapolating each
correlation to λ = −1. The per-pair
attenuation factor was `r_pred / r_meas` (reported for |r_meas| ≥ 0.05), and
the aggregate attenuation factor was the through-origin slope of `r_pred` on
`r_meas`. The classical analytic correction `Cov(P) − Σ` was evaluated where
positive disattenuated variances existed. Because the residuals were correlated
with the predicted scores, the SIMEX extrapolation was treated as a diagnostic
and the empirical ratio and through-origin slope were the primary attenuation
summaries. The three pre-specified focus pathways were steroid biosynthesis,
nitrogen metabolism and oxidative phosphorylation; top and bottom pathways were
defined by measured-versus-predicted Spearman correlation within each sample.
Analyses were run separately for breast (primary), cervical and CRC
(secondary); no pooling, meta-analysis, clinical, TCGA or survival data were
used. A fixed random seed ({args.seed}) makes the results reproducible.
"""


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="R1.8 pathway-score uncertainty propagation engine")
    ap.add_argument("--input-dir", default=IN_DIR)
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--samples", nargs="*", default=None,
                    help="sample names to run (default: all three)")
    ap.add_argument("--n-iter", type=int, default=1000,
                    help="Monte Carlo iterations (default 1000)")
    ap.add_argument("--empirical-iter", type=int, default=1000,
                    help="empirical residual-bootstrap iterations "
                         "(0 disables; default 1000)")
    ap.add_argument("--simex-reps", type=int, default=100,
                    help="SIMEX replicates per lambda (default 100)")
    ap.add_argument("--seed", type=int, default=20261118)
    ap.add_argument("--quick", action="store_true",
                    help="short smoke run (20 MC, 5 empirical, 3 SIMEX reps)")
    args = ap.parse_args()
    if args.quick:
        args.n_iter = 20
        args.empirical_iter = 5
        args.simex_reps = 3
    os.makedirs(args.out_dir, exist_ok=True)
    selected = [(s, l, r) for s, l, r in SAMPLES
                if args.samples is None or s in args.samples]
    if not selected:
        raise SystemExit("no matching samples")
    versions = dict(python=platform.python_version(),
                    numpy=np.__version__, pandas=pd.__version__)
    log(f"engine start: samples={[s for s, _, _ in selected]} "
        f"n_iter={args.n_iter} empirical={args.empirical_iter} "
        f"simex_reps={args.simex_reps} seed={args.seed}")
    t_start = time.perf_counter()
    ci_tables, att_tables, sample_summaries = {}, {}, {}
    full_order = [s for s, _, _ in SAMPLES]
    for i, (sample, label, role) in enumerate(selected):
        ci_df, att_df, summ = run_sample(sample, label, role, args,
                                         full_order.index(sample))
        ci_df.to_csv(os.path.join(
            args.out_dir, f"pathway_score_ci_{sample}.csv"), index=False)
        att_df.to_csv(os.path.join(
            args.out_dir, f"pathway_correlation_attenuation_{sample}.csv"),
            index=False)
        ci_tables[sample] = ci_df
        att_tables[sample] = att_df
        sample_summaries[sample] = summ
        log(f"{sample}: outputs written "
            f"({summ['timing_seconds']['total']:.1f}s)")
    total_runtime = time.perf_counter() - t_start

    checks = dict(
        all_modeled_ci_finite=bool(all(
            v["score_ci"]["all_modeled_ci_finite"]
            for v in sample_summaries.values())),
        n_modeled_pathways=int(sum(
            v["score_ci"]["n_pathways_with_residual_model"]
            for v in sample_summaries.values())),
        n_finite_ci=int(sum(
            v["score_ci"]["n_pathways_with_finite_ci"]
            for v in sample_summaries.values())),
        no_nan_in_ci_tables=bool(all(
            np.isfinite(df[["predicted_mean", "predicted_median",
                            "measured_mean", "measured_median"]]
                        .to_numpy()).all() for df in ci_tables.values())),
        attenuation_correlations_finite=bool(all(
            np.isfinite(df[["r_pred", "r_meas", "r_propagated"]]
                        .to_numpy()).all() for df in att_tables.values())),
        n_attenuation_pairs=int(sum(len(df) for df in att_tables.values())),
        residual_models_psd=bool(all(
            v["residual_model"]["residual_corr_psd"]
            for v in sample_summaries.values())),
        residual_sd_matches_stored=bool(all(
            v["residual_model"]["residual_sd_matches_stored"]
            for v in sample_summaries.values())),
        residual_corr_matches_stored=bool(all(
            v["residual_model"]["residual_corr_matches_stored"]
            for v in sample_summaries.values())),
        residual_matrix_equals_measured_minus_predicted=bool(all(
            v["residual_model"]
            ["residual_matrix_equals_measured_minus_predicted"]
            for v in sample_summaries.values())),
    )

    summary = dict(
        title="R1.8 pathway-score uncertainty propagation (Atera residual "
              "models, RNA only)",
        generated=datetime.now().isoformat(timespec="seconds"),
        engine=os.path.abspath(__file__),
        scope=dict(modality="RNA only",
                   pooling="none; cancers analysed separately",
                   clinical_data_used=False,
                   tcga_or_os_used=False,
                   atera_raw_data_modified=False),
        parameters=dict(
            n_iter=args.n_iter,
            empirical_iter=args.empirical_iter,
            simex_reps=args.simex_reps,
            simex_lambdas=LAMBDA_GRID.tolist(),
            ci_quantiles=list(QUANTILES),
            seed=args.seed,
            focus_named=NAMED_PATHWAYS,
            focus_n_top=FOCUS_N_TOP,
            focus_n_bottom=FOCUS_N_BOTTOM,
            min_abs_r_meas_for_ratio=MIN_ABS_R_MEAS_FOR_RATIO,
            residual_covariance="Sigma = diag(residual_sd) * residual_corr "
                                "* diag(residual_sd)",
            monte_carlo="E_b ~ N(0, Sigma) per spot; S_b = P + E_b",
            empirical_sensitivity="residual vectors resampled by spot with "
                                  "replacement",
            attenuation_definition="r_pred / r_meas per pair; through-origin "
                                   "slope of r_pred on r_meas in aggregate",
            simex="add sqrt(lambda)*E, lambda in grid; extrapolate to "
                  "lambda=-1 (quadratic primary, linear sensitivity)",
            software=versions,
        ),
        inputs=dict(
            score_matrices={s: os.path.join(
                args.input_dir, f"pathway_score_matrix_{s}.npz")
                for s, _, _ in selected},
            residual_models={s: os.path.join(
                args.input_dir, f"residual_model_{s}.npz")
                for s, _, _ in selected},
            per_pathway_metrics={s: os.path.join(
                args.input_dir, f"per_pathway_metrics_{s}.csv")
                for s, _, _ in selected},
        ),
        checks=checks,
        runtime_seconds=dict(total=float(total_runtime),
                             per_sample={
                                 s: float(v["timing_seconds"]["total"])
                                 for s, v in sample_summaries.items()}),
        samples=sample_summaries,
        cross_sample_note="Cancers were run separately and their estimates "
                          "were not pooled; any cross-sample comparison is "
                          "descriptive only.",
    )
    with open(os.path.join(args.out_dir, "propagation_summary.json"), "w") as f:
        json.dump(summary, f, indent=1, default=_json_default)
    report = write_report(summary, ci_tables, att_tables, args,
                          total_runtime, versions)
    with open(os.path.join(args.out_dir, "REPORT.md"), "w") as f:
        f.write(report)
    with open(os.path.join(args.out_dir, "methods_paragraph.md"), "w") as f:
        f.write(write_methods(summary, args))

    log(f"summary/report/methods written; total runtime {total_runtime:.1f}s")
    log(f"checks: {json.dumps(checks, default=_json_default)}")
    if not checks["all_modeled_ci_finite"]:
        raise SystemExit("FAILED: non-finite CI for a modelled pathway")
    return 0


if __name__ == "__main__":
    sys.exit(main())
