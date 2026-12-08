#!/usr/bin/env python3
"""17-channel ROSIE-vs-RPPA concordance analysis (R1.10 80-slide cohort).

Extends the primary 11-exact-name-channel protein analysis to all 17 ROSIE
channels that have at least one RPPA peptide target (n_rppa_targets_matching>0),
using the alias mapping recorded in reference/overlap_rppa_targets.csv.

This is cross-modal BULK concordance (predicted protein vs bulk RPPA).
It is NOT spatial validation.

Outputs (analysis_17ch/):
  protein_patient_profile_correlations_17ch.csv
  protein_channel_correlations_17ch.csv
  channel_mapping_17ch.csv
  comparison_11_vs_17.csv
  analysis_summary_17ch.json
  REPORT.md
"""

import json
import os
from datetime import datetime

import numpy as np
import pandas as pd
from scipy import stats

BASE = "/path/to/histoviriomics/analysis/R1.10_pancancer"
OUT = os.path.join(BASE, "analysis_17ch")
REF = os.path.join(BASE, "reference")
os.makedirs(OUT, exist_ok=True)

CANCER_ORDER = ["BRCA", "COAD", "KIRC", "LGG", "LUAD", "SKCM", "STAD", "UCEC"]
MIN_PAIRED_CHANNELS = 5

# 17 ROSIE channels with n_rppa_targets_matching > 0, in overlap-file order.
# rppa_target_used is resolved below from overlap_rppa_targets.csv, with the
# documented ATM choice and the CD45/CD45RO shared target.
PRIMARY_RPPA_TARGET = {
    "CD45": "CD45",
    "PD1": "PDCD1",
    "CD4": "CD4",
    "CD31": "CD31",
    "CD45RO": "CD45",
    "CD20": "CD20",
    "PDL1": "PDL1",
    "GranzymeB": "Granzyme-B",
    "CD38": "CD38",
    "BCL2": "BCL2",
    "CD44": "CD44",
    "GATA3": "GATA3",
    "ECad": "ECADHERIN",
    "PCNA": "PCNA",
    "ATM": "ATM",
    "TP63": "P63",
    "IDO1": "IDO",
}

TARGET_NOTES = {
    "CD45": "Shared RPPA target with CD45RO. Both ROSIE channels are kept as "
            "specified, so RPPA CD45 enters per-patient profiles twice "
            "(double weight); a de-duplicated sensitivity is also reported.",
    "CD45RO": "Alias of PTPRC; maps to the same RPPA target as CD45. Both ROSIE "
              "channels are kept as specified; see CD45 note.",
    "PD1": "Alias PD1 -> PDCD1. Only 10/80 RPPA values (LUAD 8, UCEC 2); not "
           "all-NA, so retained (drop rule not triggered). Per-channel rho is "
           "estimable only in LUAD (n=8) and UCEC (n=2, low_n).",
    "ATM": "Two matching RPPA targets: ATM (80/80 non-missing) and ATM_pS1981 "
           "(71/80). Selected total ATM: higher coverage and avoids mixing a "
           "phospho-site measurement with total protein. ATM_pS1981 not used.",
    "GranzymeB": "Alias GranzymeB -> Granzyme-B (GZMB). KIRC has only 3/10 "
                 "RPPA values (low_n).",
    "ECad": "Alias ECad -> ECADHERIN (CDH1).",
    "TP63": "Alias TP63 -> P63. Only 10/80 RPPA values (LUAD 8, UCEC 2); "
            "per-channel rho estimable only in LUAD (n=8) and UCEC (n=2, low_n).",
    "IDO1": "Alias IDO1 -> IDO. KIRC has only 3/10 RPPA values (low_n).",
    "CD4": "Exact name. KIRC has only 3/10 RPPA values (low_n).",
    "CD38": "Exact name. KIRC has only 3/10 RPPA values (low_n).",
    "CD44": "Exact name. KIRC has only 3/10 RPPA values (low_n).",
    "CD20": "Exact name; RPPA target CD20 maps to gene MS4A1.",
    "CD31": "Exact name; RPPA target CD31 maps to gene PECAM1.",
    "PDL1": "Exact name; RPPA target PDL1 maps to gene CD274.",
}


def spearman_pair(x, y, min_n=3):
    """Pairwise-complete Spearman. Returns rho, p, n."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = int(len(x))
    if n < min_n or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan, np.nan, n
    rho, p = stats.spearmanr(x, y)
    return float(rho), float(p), n


def summarize_rho(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return dict(n=0, median=np.nan, q1=np.nan, q3=np.nan,
                    mean=np.nan, min=np.nan, max=np.nan)
    return dict(n=int(len(x)),
                median=float(np.median(x)),
                q1=float(np.percentile(x, 25)),
                q3=float(np.percentile(x, 75)),
                mean=float(np.mean(x)),
                min=float(np.min(x)),
                max=float(np.max(x)))


def bh_adjust(p):
    p = np.asarray(p, dtype=float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if ok.sum() == 0:
        return out
    pv = p[ok]
    m = len(pv)
    order = np.argsort(pv)
    ranked = pv[order]
    q = ranked * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0, 1)
    tmp = np.empty(m)
    tmp[order] = q
    out[ok] = tmp
    return out


def wilcoxon_paired(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 1:
        return np.nan, 0
    d = a - b
    if np.all(d == 0):
        return np.nan, int(len(a))
    try:
        p = stats.wilcoxon(a, b, zero_method="wilcox").pvalue
    except ValueError:
        p = np.nan
    return float(p), int(len(a))


def main():
    # ------------------------------------------------------------------
    # Inputs
    # ------------------------------------------------------------------
    overlap_ch = pd.read_csv(os.path.join(REF, "overlap_rosie_channels.csv"))
    overlap_tg = pd.read_csv(os.path.join(REF, "overlap_rppa_targets.csv"))
    pred_all = pd.read_csv(os.path.join(BASE, "analysis",
                                        "predicted_protein_slide_medians.csv"))
    rppa_all = pd.read_csv(os.path.join(REF, "rppa_80.csv"))
    cohort = pd.read_csv(os.path.join(BASE, "cohort", "cohort_80_adapter.csv"))
    old_patient = pd.read_csv(os.path.join(
        BASE, "analysis", "protein_patient_profile_correlations.csv"))

    channels = overlap_ch.loc[overlap_ch["n_rppa_targets_matching"] > 0,
                              "channel"].tolist()
    assert len(channels) == 17, channels
    assert set(channels) == set(PRIMARY_RPPA_TARGET)
    assert set(channels) <= set(pred_all.columns)

    pred = pred_all.set_index("slide_submitter_id")
    rppa = rppa_all.set_index("slide_submitter_id")
    cohort = cohort.set_index("slide_submitter_id")
    slide_ids = old_patient["slide_submitter_id"].tolist()
    assert set(slide_ids) == set(pred.index) == set(rppa.index)
    meta = cohort.loc[slide_ids, ["case_submitter_id", "project"]].copy()
    meta["cancer_type"] = meta["project"].str.replace("TCGA-", "", regex=False)

    # ------------------------------------------------------------------
    # 1. Channel mapping
    # ------------------------------------------------------------------
    rows = []
    for ch in channels:
        used = PRIMARY_RPPA_TARGET[ch]
        cand_rows = overlap_tg[overlap_tg["rosie_channels"].fillna("")
                               .str.split(";").apply(lambda v: ch in v)]
        candidates = cand_rows["peptide_target"].tolist()
        assert used in candidates, (ch, used, candidates)
        n_nonmiss = int(rppa[used].notna().sum())
        by_cancer = {}
        for c in CANCER_ORDER:
            idx = meta.index[meta["cancer_type"] == c]
            by_cancer[c] = int(rppa.loc[idx, used].notna().sum())
        exact = used.upper() == ch.upper()
        rows.append(dict(
            channel=ch,
            candidate_gene=overlap_ch.loc[overlap_ch.channel == ch,
                                          "candidate_genes"].iloc[0],
            rppa_target_used=used,
            rppa_targets_available=";".join(candidates),
            mapping_type="exact_name" if exact else "alias",
            n_rppa_targets_matching_overlap_file=int(
                overlap_ch.loc[overlap_ch.channel == ch,
                               "n_rppa_targets_matching"].iloc[0]),
            n_rppa_nonmissing_total=n_nonmiss,
            n_rppa_nonmissing_by_cancer=";".join(
                f"{c}:{by_cancer[c]}" for c in CANCER_ORDER),
            shared_rppa_target=bool(
                (overlap_tg.loc[overlap_tg.peptide_target == used,
                                "rosie_channels"].fillna("")
                 .str.split(";").apply(lambda v: len([x for x in v if x]) > 1)
                 .any())),
            usable=bool(n_nonmiss > 0),
            notes=TARGET_NOTES.get(ch, "Exact name match."),
        ))
    mapping = pd.DataFrame(rows)
    mapping.to_csv(os.path.join(OUT, "channel_mapping_17ch.csv"), index=False)

    # ------------------------------------------------------------------
    # 2. Per-patient profile correlations
    # ------------------------------------------------------------------
    targets = [PRIMARY_RPPA_TARGET[c] for c in channels]
    P = pred.loc[slide_ids, channels].to_numpy(dtype=float)
    R = rppa.loc[slide_ids, targets].to_numpy(dtype=float)

    # De-duplicated sensitivity: collapse CD45 + CD45RO into one target by
    # averaging their predicted values; RPPA CD45 appears once.
    dedup_channels = []
    dedup_pred = []
    dedup_targets = []
    i = 0
    while i < len(channels):
        ch = channels[i]
        if ch == "CD45":
            j = channels.index("CD45RO")
            dedup_channels.append("CD45+CD45RO")
            dedup_pred.append((P[:, i] + P[:, j]) / 2.0)
            dedup_targets.append("CD45")
            i += 1
            continue
        if ch == "CD45RO":
            i += 1
            continue
        dedup_channels.append(ch)
        dedup_pred.append(P[:, i])
        dedup_targets.append(targets[i])
        i += 1
    Pd = np.column_stack(dedup_pred)
    Rd = rppa.loc[slide_ids, dedup_targets].to_numpy(dtype=float)
    assert Pd.shape[1] == 16 and Rd.shape[1] == 16

    rows = []
    for k, sid in enumerate(slide_ids):
        pvec, rvec = P[k], R[k]
        rho, p, n = spearman_pair(pvec, rvec, min_n=MIN_PAIRED_CHANNELS)
        rhod, pd_, nd = spearman_pair(Pd[k], Rd[k],
                                      min_n=MIN_PAIRED_CHANNELS)
        missing = [channels[j] for j in range(len(channels))
                   if not np.isfinite(rvec[j])]
        rows.append(dict(
            slide_submitter_id=sid,
            case_submitter_id=meta.loc[sid, "case_submitter_id"],
            project=meta.loc[sid, "project"],
            cancer_type=meta.loc[sid, "cancer_type"],
            n_channels_expected=len(channels),
            n_channels_paired=n,
            spearman_rho=rho,
            p_value=p,
            meets_min5=bool(n >= MIN_PAIRED_CHANNELS),
            rppa_channels_missing=";".join(missing),
            n_channels_paired_dedup=nd,
            spearman_rho_dedup=rhod,
            p_value_dedup=pd_,
        ))
    patient = pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # 3. Per-cancer summary and 11-vs-17 comparison
    # ------------------------------------------------------------------
    old_map = old_patient.set_index("slide_submitter_id")["spearman_rho"]
    patient["spearman_rho_11ch"] = patient["slide_submitter_id"].map(old_map)
    patient["delta_rho_17_minus_11"] = (patient["spearman_rho"] -
                                        patient["spearman_rho_11ch"])
    patient.to_csv(os.path.join(
        OUT, "protein_patient_profile_correlations_17ch.csv"), index=False)

    comp_rows = []
    patient_by_cancer = {}
    for c in CANCER_ORDER:
        d = patient[patient.cancer_type == c]
        s17 = summarize_rho(d["spearman_rho"])
        s11 = summarize_rho(d["spearman_rho_11ch"])
        sd = summarize_rho(d["spearman_rho_dedup"])
        p_w, n_w = wilcoxon_paired(d["spearman_rho"], d["spearman_rho_11ch"])
        dd = d.dropna(subset=["spearman_rho", "spearman_rho_11ch"])
        rho_rhos = (stats.spearmanr(dd["spearman_rho"],
                                    dd["spearman_rho_11ch"]).statistic
                    if len(dd) >= 3 else np.nan)
        patient_by_cancer[c] = dict(
            n_patients=int(len(d)),
            median_17ch=s17["median"], q1_17ch=s17["q1"], q3_17ch=s17["q3"],
            mean_17ch=s17["mean"], min_17ch=s17["min"], max_17ch=s17["max"],
            median_11ch=s11["median"], q1_11ch=s11["q1"], q3_11ch=s11["q3"],
            median_dedup=sd["median"],
            median_n_channels_17=int(np.median(d["n_channels_paired"])),
            wilcoxon_p_11_vs_17=p_w,
            n_paired_for_wilcoxon=n_w,
            rho_of_patient_rhos_11_vs_17=float(rho_rhos)
            if np.isfinite(rho_rhos) else None,
        )
        comp_rows.append(dict(
            cancer_type=c,
            n_patients=int(len(d)),
            n_patients_meeting_min5=int(d["meets_min5"].sum()),
            median_n_channels_17=int(np.median(d["n_channels_paired"])),
            median_rho_11ch=s11["median"],
            q1_rho_11ch=s11["q1"],
            q3_rho_11ch=s11["q3"],
            median_rho_17ch=s17["median"],
            q1_rho_17ch=s17["q1"],
            q3_rho_17ch=s17["q3"],
            delta_median_rho_17_minus_11=(s17["median"] - s11["median"]
                                          if np.isfinite(s17["median"]) and
                                          np.isfinite(s11["median"]) else np.nan),
            median_rho_17ch_dedup=sd["median"],
            wilcoxon_p_paired_11_vs_17=p_w,
            n_patients_improved=int((dd["spearman_rho"] >
                                     dd["spearman_rho_11ch"]).sum()),
            n_patients_worsened=int((dd["spearman_rho"] <
                                     dd["spearman_rho_11ch"]).sum()),
            spearman_between_11_and_17_patient_rhos=(float(rho_rhos)
                                                     if np.isfinite(rho_rhos)
                                                     else np.nan),
            descriptive_only=False,
        ))

    # ALL row: descriptive only, not a pooled primary estimate.
    s17 = summarize_rho(patient["spearman_rho"])
    s11 = summarize_rho(patient["spearman_rho_11ch"])
    sd = summarize_rho(patient["spearman_rho_dedup"])
    p_w, n_w = wilcoxon_paired(patient["spearman_rho"],
                               patient["spearman_rho_11ch"])
    dd = patient.dropna(subset=["spearman_rho", "spearman_rho_11ch"])
    rho_rhos = stats.spearmanr(dd["spearman_rho"],
                               dd["spearman_rho_11ch"]).statistic
    comp_rows.append(dict(
        cancer_type="ALL",
        n_patients=int(len(patient)),
        n_patients_meeting_min5=int(patient["meets_min5"].sum()),
        median_n_channels_17=int(np.median(patient["n_channels_paired"])),
        median_rho_11ch=s11["median"], q1_rho_11ch=s11["q1"],
        q3_rho_11ch=s11["q3"],
        median_rho_17ch=s17["median"], q1_rho_17ch=s17["q1"],
        q3_rho_17ch=s17["q3"],
        delta_median_rho_17_minus_11=s17["median"] - s11["median"],
        median_rho_17ch_dedup=sd["median"],
        wilcoxon_p_paired_11_vs_17=p_w,
        n_patients_improved=int((dd["spearman_rho"] >
                                 dd["spearman_rho_11ch"]).sum()),
        n_patients_worsened=int((dd["spearman_rho"] <
                                 dd["spearman_rho_11ch"]).sum()),
        spearman_between_11_and_17_patient_rhos=float(rho_rhos),
        descriptive_only=True,
    ))
    comparison = pd.DataFrame(comp_rows)
    comparison.to_csv(os.path.join(OUT, "comparison_11_vs_17.csv"), index=False)

    # ------------------------------------------------------------------
    # 4. Per-channel correlations within cancer
    # ------------------------------------------------------------------
    rows = []
    for c in CANCER_ORDER:
        idx = np.where(meta["cancer_type"].values == c)[0]
        for j, ch in enumerate(channels):
            rho, p, n = spearman_pair(P[idx, j], R[idx, j], min_n=3)
            rows.append(dict(
                cancer_type=c,
                channel=ch,
                rppa_target=targets[j],
                n_patients=n,
                spearman_rho=rho,
                p_value=p,
                low_n=bool(n < MIN_PAIRED_CHANNELS),
                included_in_summary=bool(n >= MIN_PAIRED_CHANNELS and
                                         np.isfinite(rho)),
            ))
    channel_corr = pd.DataFrame(rows)
    # BH-FDR within cancer among channels included in the summary.
    channel_corr["p_adj_bh"] = np.nan
    for c in CANCER_ORDER:
        m = (channel_corr.cancer_type == c) & channel_corr.included_in_summary
        channel_corr.loc[m, "p_adj_bh"] = bh_adjust(
            channel_corr.loc[m, "p_value"].to_numpy())
    channel_corr.to_csv(os.path.join(OUT,
                                     "protein_channel_correlations_17ch.csv"),
                        index=False)

    # ------------------------------------------------------------------
    # 5. Best / worst channels and JSON summary
    # ------------------------------------------------------------------
    best = {}
    for c in CANCER_ORDER:
        d = channel_corr[(channel_corr.cancer_type == c) &
                         channel_corr.included_in_summary].copy()
        d = d.sort_values("spearman_rho", ascending=False)
        best[c] = dict(
            n_channels_testable=int(len(d)),
            best=[dict(channel=r.channel, rppa_target=r.rppa_target,
                       rho=float(r.spearman_rho), n=int(r.n_patients),
                       p=float(r.p_value)) for r in d.head(3).itertuples()],
            worst=[dict(channel=r.channel, rppa_target=r.rppa_target,
                        rho=float(r.spearman_rho), n=int(r.n_patients),
                        p=float(r.p_value)) for r in d.tail(3).iloc[::-1]
                   .itertuples()],
        )

    summary = dict(
        generated=datetime.now().strftime("%Y-%m-%d %H:%M"),
        n_slides=int(len(patient)),
        n_cancers=len(CANCER_ORDER),
        channels=channels,
        n_channels=len(channels),
        n_exact_name=int((mapping.mapping_type == "exact_name").sum()),
        n_alias=int((mapping.mapping_type == "alias").sum()),
        shared_rppa_targets=["CD45 (CD45, CD45RO)"],
        atm_selected="ATM",
        atm_alternative="ATM_pS1981",
        sparse_channels={"PD1": "10/80 (LUAD 8, UCEC 2)",
                          "TP63": "10/80 (LUAD 8, UCEC 2)"},
        all_na_channels=[],
        channels_without_rppa_target=overlap_ch.loc[
            overlap_ch.n_rppa_targets_matching == 0, "channel"].tolist(),
        min_paired_channels=MIN_PAIRED_CHANNELS,
        patient_by_cancer=patient_by_cancer,
        best_channels=best,
        comparison=comparison.set_index("cancer_type").to_dict(orient="index"),
    )
    with open(os.path.join(OUT, "analysis_summary_17ch.json"), "w") as f:
        json.dump(summary, f, indent=2, default=lambda o: (
            None if (isinstance(o, float) and not np.isfinite(o)) else o))

    # ------------------------------------------------------------------
    # 6. REPORT.md
    # ------------------------------------------------------------------
    def f3(x):
        return "NA" if not np.isfinite(x) else f"{x:.3f}"

    lines = []
    lines.append("# 17-channel ROSIE-vs-RPPA concordance (80-slide cohort)\n")
    lines.append(f"Generated: {summary['generated']}\n")
    lines.append("Scope: **cross-modal bulk concordance only. This is not "
                 "spatial validation.** Predicted protein (median over all "
                 "ROSIE patches per slide) is compared with bulk TCGA RPPA. "
                 "No spatial claim is made.\n")
    med17 = comparison.loc[comparison.cancer_type != "ALL", "median_rho_17ch"]
    pos = [c for c in CANCER_ORDER
           if comparison.loc[comparison.cancer_type == c,
                             "median_rho_17ch"].iloc[0] > 0]
    lines.append("**Key result.** With 17 channels, per-cancer median "
                 f"profile rho spans {f3(med17.min())} to {f3(med17.max())}; "
                 f"{len(pos)}/8 cancers have a positive median "
                 f"({', '.join(pos)}). Relative to the 11-channel result the "
                 "largest changes are LGG (+0.295) and UCEC (-0.186); the "
                 "other six deltas are within +/-0.14. No per-channel "
                 "association survives BH-FDR (minimum q=0.091), so channel "
                 "rankings are descriptive.\n")
    lines.append("## 1. Channel mapping\n")
    lines.append("All 17 ROSIE channels with `n_rppa_targets_matching > 0` "
                 f"were used: **{summary['n_exact_name']} exact-name + "
                 f"{summary['n_alias']} alias** channels. The primary "
                 "11-channel analysis used only the exact-name subset.\n")
    lines.append("- **CD45 and CD45RO share RPPA target CD45.** Both ROSIE "
                 "channels are retained as specified, so the profile vector "
                 "contains the same RPPA value twice. A de-duplicated "
                 "sensitivity (CD45 and CD45RO predictions averaged into one "
                 "target) is reported alongside the primary 17-channel result.")
    lines.append("- **PD1 -> PDCD1.** 10/80 RPPA values are non-missing (LUAD "
                 "8, UCEC 2), so the drop-if-all-NA rule was not triggered. "
                 "PD1 was retained; it contributes only in those 10 patients.")
    lines.append("- **ATM -> ATM.** Two RPPA targets match (ATM, ATM_pS1981). "
                 "Total ATM was selected because it has more non-missing "
                 "values (80 vs 71) and avoids mixing phospho-S1981 with total "
                 "protein; ATM_pS1981 was not used.")
    lines.append("- **GranzymeB -> Granzyme-B; ECad -> ECADHERIN; TP63 -> P63; "
                 "IDO1 -> IDO** are alias mappings.")
    lines.append("- **No channel was all-NA**, so none was dropped. The "
                 "sparsest are PD1 (10/80) and TP63 (10/80); KIRC has only "
                 "3/10 values for CD45, CD45RO, CD4, CD38, CD44, GranzymeB and "
                 "IDO1.")
    no_target = overlap_ch.loc[overlap_ch.n_rppa_targets_matching == 0,
                               "channel"].tolist()
    lines.append(f"- **{len(no_target)} of {len(overlap_ch)} ROSIE channels "
                 "have no RPPA peptide target and remain outside this "
                 "analysis:** " + ", ".join(no_target) + ". They have no "
                 "usable RPPA data in this cohort.")
    lines.append("\nFull mapping, per-cancer non-missing counts and notes: "
                 "`channel_mapping_17ch.csv`.\n")

    lines.append("## 2. Per-patient profile concordance by cancer\n")
    lines.append("Spearman rho across channels within each patient, using "
                 "pairwise-complete channels and requiring at least 5 paired "
                 "channels. Per-cancer median (IQR) across the 10 patients; "
                 "comparison with the 11-channel result is paired by patient.\n")
    lines.append("| Cancer | n | median channels | 11ch median (IQR) | "
                 "17ch median (IQR) | delta | 17ch dedup median | "
                 "Wilcoxon p | improved/worsened |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for c in CANCER_ORDER:
        r = comparison[comparison.cancer_type == c].iloc[0]
        lines.append(
            f"| {c} | {int(r.n_patients)} | {int(r.median_n_channels_17)} | "
            f"{f3(r.median_rho_11ch)} ({f3(r.q1_rho_11ch)} to "
            f"{f3(r.q3_rho_11ch)}) | {f3(r.median_rho_17ch)} "
            f"({f3(r.q1_rho_17ch)} to {f3(r.q3_rho_17ch)}) | "
            f"{f3(r.delta_median_rho_17_minus_11)} | "
            f"{f3(r.median_rho_17ch_dedup)} | {f3(r.wilcoxon_p_paired_11_vs_17)} "
            f"| {int(r.n_patients_improved)}/{int(r.n_patients_worsened)} |")
    r = comparison[comparison.cancer_type == "ALL"].iloc[0]
    lines.append(
        f"| ALL (descriptive) | {int(r.n_patients)} | "
        f"{int(r.median_n_channels_17)} | {f3(r.median_rho_11ch)} | "
        f"{f3(r.median_rho_17ch)} | {f3(r.delta_median_rho_17_minus_11)} | "
        f"{f3(r.median_rho_17ch_dedup)} | "
        f"{f3(r.wilcoxon_p_paired_11_vs_17)} | "
        f"{int(r.n_patients_improved)}/{int(r.n_patients_worsened)} |")
    lines.append("\nThe ALL row pools cancer types and is descriptive only; "
                 "the per-cancer estimates (n=10 each) are the primary unit.\n")
    lines.append("Sign of per-cancer median rho: 17-channel medians are "
                 + ", ".join(f"{c} {f3(comparison.loc[comparison.cancer_type == c, 'median_rho_17ch'].iloc[0])}"
                             for c in CANCER_ORDER) + ".\n")

    lines.append("## 3. Best channels within cancer\n")
    lines.append("Ranked by Spearman rho across the 10 patients, excluding "
                 "channels with n<5 (`low_n=TRUE`). Full table with p and "
                 "BH-FDR: `protein_channel_correlations_17ch.csv`.\n")
    lines.append("| Cancer | Best channel (rho, n) | Second (rho, n) | "
                 "Third (rho, n) | Testable channels |")
    lines.append("|---|---|---|---|---|")
    for c in CANCER_ORDER:
        b = best[c]["best"]
        cells = []
        for item in b + [None] * (3 - len(b)):
            cells.append("NA" if item is None else
                         f"{item['channel']} ({f3(item['rho'])}, {item['n']})")
        lines.append(f"| {c} | " + " | ".join(cells) +
                     f" | {best[c]['n_channels_testable']} |")
    lines.append("\nSTAD has a tie at the top: PCNA and ECad both have "
                 "rho=0.455. ECad is the top-ranked channel in BRCA, KIRC and "
                 "SKCM; BCL2 (LGG), CD31 (COAD), CD4 (LUAD) and CD20 (UCEC) "
                 "lead the other cancers.")
    neg = channel_corr[channel_corr.included_in_summary].nsmallest(5,
                                                                   "spearman_rho")
    lines.append("Strongest **negative** per-channel associations (not "
                 "validation; possibly inverse biology or confounding): "
                 + "; ".join(f"{r.cancer_type} {r.channel} "
                             f"rho={f3(r.spearman_rho)} (p={f3(r.p_value)})"
                             for r in neg.itertuples()) + ".")
    lines.append("No per-channel association survives BH-FDR within cancer "
                 f"(minimum q={f3(channel_corr.p_adj_bh.min())}); seven are "
                 "nominally p<0.05.\n")

    lines.append("## 4. Caveats\n")
    lines.append("1. **Small n.** Every cancer has 10 patients; per-channel "
                 "Spearman estimates are very coarse and none should be read "
                 "as a validated biomarker association. BH-FDR is reported "
                 "within cancer but the analysis is exploratory.")
    lines.append("2. **Duplicate CD45 target.** CD45 and CD45RO map to the "
                 "same RPPA target, so the primary 17-channel profile "
                 "double-weights CD45. The `*_dedup` columns collapse the two "
                 "predicted channels into one; conclusions should be checked "
                 "against them.")
    lines.append("3. **Sparse channels change patient-vector composition.** "
                 "PD1 (PDCD1) and TP63 (P63) are measured only in LUAD (8 "
                 "patients) and UCEC (2 patients). Elsewhere the profile uses "
                 "15 channels; KIRC uses only 8 channels because seven immune "
                 "markers are missing in 7/10 KIRC RPPA samples. Per-patient "
                 "rho is therefore not computed on an identical channel set "
                 "across patients.")
    lines.append("4. **Alias mapping mixes non-identical names.** Six alias "
                 "channels (CD45RO, PD1, GranzymeB, ECad, TP63, IDO1) were "
                 "not part of the pre-specified exact-name 11-channel overlap. "
                 "The 17-channel analysis is a sensitivity/broader mapping, "
                 "not a replacement for the exact-name primary estimate.")
    lines.append("5. **Per-channel exclusions.** Rows with n<5 are retained "
                 "in `protein_channel_correlations_17ch.csv` for audit but "
                 "flagged `low_n=TRUE` and excluded from all rankings and "
                 "summaries. This removes, for example, KIRC CD45/CD4/CD38/"
                 "CD44 and GranzymeB/IDO1 (n=3) and UCEC PD1/TP63 (n=2).")
    lines.append("6. **Bulk, not spatial.** RPPA is a bulk tumor lysate "
                 "measurement. Agreement with slide-level predicted protein "
                 "medians reflects cross-modal bulk concordance only; it does "
                 "not validate spatial localisation.")
    lines.append("7. **Multiple testing and direction.** With 17 channels x 8 "
                 "cancers, some nominally small p-values are expected by "
                 "chance; sign and consistency across cancers are more "
                 "informative than any single p-value.\n")

    lines.append("## 5. Files\n")
    lines.append("- `protein_patient_profile_correlations_17ch.csv` - "
                 "per-slide/per-patient rho, n paired channels, dedup "
                 "sensitivity.")
    lines.append("- `protein_channel_correlations_17ch.csv` - per cancer x "
                 "channel rho, n, p, BH-FDR, low_n flag.")
    lines.append("- `channel_mapping_17ch.csv` - 17-channel alias/target "
                 "mapping and non-missing counts.")
    lines.append("- `comparison_11_vs_17.csv` - per-cancer 11- vs 17-channel "
                 "medians, paired Wilcoxon p, dedup median.")
    lines.append("- `analysis_summary_17ch.json` - machine-readable summary.")

    with open(os.path.join(OUT, "REPORT.md"), "w") as f:
        f.write("\n".join(lines) + "\n")

    print("done")
    print(comparison.to_string(index=False))
    print()
    for c in CANCER_ORDER:
        print(c, best[c]["best"])


if __name__ == "__main__":
    main()
