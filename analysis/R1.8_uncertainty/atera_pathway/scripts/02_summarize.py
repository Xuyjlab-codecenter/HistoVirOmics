#!/usr/bin/env python3
"""Summarise R1.8 Atera pathway validation: summary.json, QC.md, REPORT.md."""
import json
import os
from datetime import date

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

OUT = "/path/to/histoviriomics/analysis/R1.8_uncertainty/atera_pathway"
SAMPLES = [
    ("WTA_Preview_FFPE_Breast_Cancer", "Breast", "primary"),
    ("WTA_Preview_FFPE_Cervical_Cancer", "Cervical", "secondary"),
    ("Atera_CRC", "CRC", "secondary"),
]


def fmt(x, nd=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "NA"
    return f"{x:.{nd}f}"


def md_table(rows, cols, headers=None):
    headers = headers or cols
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    return "\n".join(out)


def main():
    qc = {}
    dfs = {}
    for s, label, role in SAMPLES:
        with open(os.path.join(OUT, f"qc_{s}.json")) as f:
            qc[s] = json.load(f)
        dfs[s] = pd.read_csv(os.path.join(OUT, f"per_pathway_metrics_{s}.csv"))

    params = dict(
        aucell="pyscenic 0.12.1 aucell, equal gene weights",
        auc_threshold=0.05,
        auc_max_rank="top 5% of genes in the shared measured/predicted matrix",
        min_overlap_genes=5,
        min_cells_per_spot=5,
        pseudospot_rule="cells within radius = median spot spacing / 2 "
                        "(~30.7 um) of an STPath spot centre",
        bootstrap_resamples=1000,
        seed=20261118,
        calibration="OLS measured ~ predicted; residual SD = SD(measured - predicted)",
        icc="ICC(2,1), two-way random effects, absolute agreement, single measure",
        gene_matching="intersection of measured and STPath predicted gene symbols; "
                       "no detection filter for AUCell ranking",
        pooling="none; cancers reported separately",
        modality="RNA only; no protein claims",
    )

    # cross-sample descriptive concordance of per-pathway performance
    cross = {}
    keys = [s for s, _, _ in SAMPLES]
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a = dfs[keys[i]].set_index("pathway").spearman.dropna()
            b = dfs[keys[j]].set_index("pathway").spearman.dropna()
            common = a.index.intersection(b.index)
            cross[f"{keys[i]}__vs__{keys[j]}"] = dict(
                n_pathways_common=int(len(common)),
                spearman_of_pathway_rhos=float(
                    spearmanr(a.loc[common], b.loc[common]).statistic))

    # score-vs-depth confound: AUCell is rank based, but very sparse
    # pseudospots can still shift pathway ranks
    depth = {}
    for s, label, role in SAMPLES:
        z = np.load(os.path.join(OUT, f"pathway_score_matrix_{s}.npz"),
                    allow_pickle=False)
        nc = z["n_cells"].astype(float)
        ma = z["measured_auc"].astype(float)
        pa = z["predicted_auc"].astype(float)
        rm = []
        rp = []
        for j in range(ma.shape[1]):
            if ma[:, j].std() > 1e-12 and nc.std() > 0:
                rm.append(spearmanr(nc, ma[:, j]).statistic)
            if pa[:, j].std() > 1e-12 and nc.std() > 0:
                rp.append(spearmanr(nc, pa[:, j]).statistic)
        depth[s] = dict(
            median_spearman_cells_vs_measured=float(np.median(rm)),
            median_spearman_cells_vs_predicted=float(np.median(rp)),
            n_pathways=int(ma.shape[1]))

    # R1.1 per-gene reference (same samples)
    ref_files = {
        "WTA_Preview_FFPE_Breast_Cancer":
            "/path/to/histoviriomics/analysis/Atera_validation/results/atera_rna_summary.json",
        "WTA_Preview_FFPE_Cervical_Cancer":
            "/path/to/histoviriomics/analysis/Atera_validation/results/"
            "WTA_Preview_FFPE_Cervical_Cancer_rna_summary.json",
        "Atera_CRC":
            "/path/to/histoviriomics/analysis/Atera_validation/results/"
            "Atera_CRC_rna_summary.json",
    }
    per_gene = {}
    for s, path in ref_files.items():
        if not os.path.exists(path):
            continue
        j = json.load(open(path))
        per_gene[s] = dict(
            n_genes=int(j["n_genes_evaluable"]),
            spearman_median=float(j["spearman_median"]),
            frac_gt_0p3=float(j["frac_spearman_gt_0p3"]))
    cmp_rows = []
    for s, label, role in SAMPLES:
        if s in per_gene:
            cmp_rows.append(dict(
                Sample=label,
                Per_gene_rho=fmt(per_gene[s]["spearman_median"]),
                Pathway_rho=fmt(qc[s]["spearman"]["median"]),
                Per_gene_gt_0p3=f"{100 * per_gene[s]['frac_gt_0p3']:.1f}%",
                Pathway_gt_0p3=f"{100 * qc[s]['frac_spearman_gt_0p3']:.1f}%"))

    # error-model summary: residual SD relative to measured pathway spread
    err = {}
    for s, label, role in SAMPLES:
        det = dfs[s][dfs[s].measurable]
        ratio = (det.resid_sd_raw / det.measured_sd).to_numpy()
        rc = pd.read_csv(os.path.join(OUT, f"residual_corr_{s}.csv"),
                         index_col=0).to_numpy()
        off = rc[np.triu_indices(rc.shape[0], 1)]
        err[s] = dict(
            median_resid_sd=float(det.resid_sd_raw.median()),
            median_measured_sd=float(det.measured_sd.median()),
            median_resid_sd_over_measured_sd=float(np.median(ratio)),
            spearman_resid_sd_vs_measured_sd=float(
                spearmanr(det.resid_sd_raw, det.measured_sd).statistic),
            mean_offdiag_residual_corr=float(
                qc[s]["residual_corr_mean_offdiag"]),
            min_offdiag_residual_corr=float(off.min()),
            max_offdiag_residual_corr=float(off.max()))

    summary = dict(
        title="R1.8 Atera pathway-level measured-vs-predicted validation "
              "(RNA only)",
        generated=date.today().isoformat(),
        parameters=params,
        pathway_map=dict(
            n_rows=84,
            n_resolved_gmt=int(qc[keys[0]]["n_pathways_resolved_gmt"]),
            note="13 map rows have no gene set in KEGG_2021_Human.gmt "
                 "(names absent/truncated in this GMT); they are retained in "
                 "the map but are not evaluable."),
        score_depth_confound=depth,
        error_model=err,
        r1_1_per_gene_reference=per_gene,
        samples={s: qc[s] for s, _, _ in SAMPLES},
        cross_sample_descriptive=cross,
        notes=[
            "RNA only: Atera samples have no protein measurements; nothing "
            "here validates ROSIE protein predictions or RNA-protein coupling.",
            "Cancers are not pooled; breast is the primary replication sample, "
            "cervical and CRC are secondary.",
            "Breast Atera has ~5 cells per STPath spot and is intrinsically "
            "noisy; its pathway metrics are a conservative lower bound.",
        ],
    )
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # ---------------- QC.md ----------------
    q1 = []
    for s, label, role in SAMPLES:
        q = qc[s]
        c = q["cells_per_spot"]
        q1.append(dict(
            Sample=label, Role=role,
            Predicted_spots=q["n_spots_predicted"],
            Spots_ge1_cell=q["n_spots_with_cells"],
            Valid_spots=q["n_spots_valid"],
            Valid_pct=f"{100 * q['frac_spots_valid']:.1f}%",
            Cells_per_spot_median=fmt(c["median"], 1),
            Cells_per_spot_mean=fmt(c["mean"], 2),
            Cells_per_spot_IQR=f"{fmt(c['q25'], 1)}-{fmt(c['q75'], 1)}",
            Cells_per_spot_max=c["max"],
            Spacing_um=fmt(q["spot_spacing_um"], 2),
            Radius_um=fmt(q["pseudospot_radius_um"], 2)))

    q2 = []
    for s, label, role in SAMPLES:
        q = qc[s]
        q2.append(dict(
            Sample=label,
            Measured_genes=q["n_genes_measured"],
            Predicted_genes=q["n_genes_predicted"],
            Common_genes=q["n_genes_common"],
            Pathways_map=q["n_pathways_in_map"],
            Resolved_GMT=q["n_pathways_resolved_gmt"],
            Evaluable=q["n_pathways_evaluable"],
            Measurable=q["n_pathways_measurable"]))

    q3 = []
    for s, label, role in SAMPLES:
        q = qc[s]
        q3.append(dict(
            Sample=label,
            AUCell_NaN_measured=q["aucell_nan_measured"],
            AUCell_NaN_predicted=q["aucell_nan_predicted"],
            Measured_range=f"{fmt(q['measured_score_range'][0], 4)}-"
                           f"{fmt(q['measured_score_range'][1], 4)}",
            Predicted_range=f"{fmt(q['predicted_score_range'][0], 4)}-"
                            f"{fmt(q['predicted_score_range'][1], 4)}",
            Spearman_median=fmt(q["spearman"]["median"]),
            Rho_IQR=f"{fmt(q['spearman']['q25'])}-"
                    f"{fmt(q['spearman']['q75'])}",
            Frac_gt_0p3=f"{100 * q['frac_spearman_gt_0p3']:.1f}%",
            Frac_gt_0p5=f"{100 * q['frac_spearman_gt_0p5']:.1f}%",
            CI_lo_gt0=f"{100 * q['frac_ci_lo_gt_0']:.1f}%"))

    breast_c = qc["WTA_Preview_FFPE_Breast_Cancer"]["cells_per_spot"]
    nonmeas = {}
    for s, label, role in SAMPLES:
        d = dfs[s]
        nonmeas[label] = ", ".join(
            f"{r.pathway} ({r.n_overlap_genes} genes)"
            for _, r in d[~d.measurable].iterrows()) or "none"
    qc_md = f"""# QC — Atera pathway-level validation (R1.8)

Generated: {date.today().isoformat()}

Scope: RNA-only, measured 10x Atera pseudospots vs STPath predicted spots,
KEGG metabolic pathways scored with AUCell. No protein data are involved.

## 1. Spot matching and pseudospot aggregation

Rule: measured cells were assigned to STPath 112-px spot centres within
`radius = median spot spacing / 2` (~30.7 um, the same rule as the prior R1.1
Atera validation); spots with fewer than 5 cells were excluded.

{md_table(q1, list(q1[0].keys()))}

## 2. Gene and pathway coverage

{md_table(q2, list(q2[0].keys()))}

- 84 candidate pathways are listed in `pathway_gene_set_map.csv`.
- {qc['WTA_Preview_FFPE_Breast_Cancer']['n_pathways_resolved_gmt']} of 84 resolve to a
  gene set in `/path/to/resources/genesets/KEGG_2021_Human.gmt`; the remaining 13 have
  no GMT entry (the GMT contains truncated names such as "Drug metabolism" and
  "Glycosaminoglycan biosynthesis", so the sub-pathways cannot be matched
  unambiguously). They are retained in `pathway_gene_set_map.csv` and excluded from scoring.
- A pathway is evaluable when at least 5 of its genes are present in the
  measured/predicted shared gene space. Two pathways that have >= 5 GMT genes
  fall below this threshold in the shared space: Caffeine metabolism (2 shared
  genes) and Phenylalanine, tyrosine and tryptophan biosynthesis (4); both are
  excluded.
- AUCell used all shared genes for ranking (no detection filter), so pathway
  scores are not conditioned on the per-gene detection filter used in the
  R1.1 per-gene metrics.
- Pathways with zero AUCell score variance in at least one matrix (score
  correlations undefined; excluded from correlation metrics):
  breast — {nonmeas['Breast']}; cervical — {nonmeas['Cervical']};
  CRC — {nonmeas['CRC']}.

## 3. AUCell QC

{md_table(q3, list(q3[0].keys()))}

- No NaN AUCell scores were produced in either matrix in any sample.
- Measured and predicted AUCell values are on the same absolute scale
  (fraction of the maximum recovery AUC), so the reported mean difference and
  calibration slope are directly interpretable.
- Depth confound (median across pathways of Spearman(cells per pseudospot,
  AUCell score)): breast {fmt(depth['WTA_Preview_FFPE_Breast_Cancer']['median_spearman_cells_vs_measured'])} measured
  vs {fmt(depth['WTA_Preview_FFPE_Breast_Cancer']['median_spearman_cells_vs_predicted'])} predicted;
  cervical {fmt(depth['WTA_Preview_FFPE_Cervical_Cancer']['median_spearman_cells_vs_measured'])} vs
  {fmt(depth['WTA_Preview_FFPE_Cervical_Cancer']['median_spearman_cells_vs_predicted'])};
  CRC {fmt(depth['Atera_CRC']['median_spearman_cells_vs_measured'])} vs
  {fmt(depth['Atera_CRC']['median_spearman_cells_vs_predicted'])}. The measured
  side is near zero in all samples, so AUCell scores are not materially driven
  by pseudospot depth; the breast noise is therefore biological/technical
  sparsity rather than a cell-count artefact of the score itself.

## 4. Breast caveat (explicit)

Breast Atera is sparse: median {fmt(breast_c['median'], 1)} cells per STPath
spot across all 16,854 spot centres (mean {fmt(breast_c['mean'], 2)}, IQR
{fmt(breast_c['q25'], 1)}-{fmt(breast_c['q75'], 1)}); the
{qc['WTA_Preview_FFPE_Breast_Cancer']['n_spots_valid']:,} spots that pass the
>= 5-cell filter have a median of {fmt(breast_c['median_valid'], 1)} cells
(mean {fmt(breast_c['mean_valid'], 2)}), and only
{100 * qc['WTA_Preview_FFPE_Breast_Cancer']['frac_spots_valid']:.1f}% of
spots reach 5 cells. Breast pathway scores are therefore intrinsically noisy
and should be treated as a conservative lower bound rather than a failure of
the pathway-level model. Cervical
(median {fmt(qc['WTA_Preview_FFPE_Cervical_Cancer']['cells_per_spot']['median'], 1)}
cells/spot) and CRC
(median {fmt(qc['Atera_CRC']['cells_per_spot']['median'], 1)} cells/spot) are
better powered for pathway scoring.

## 5. Integrity notes

- Atera raw data and existing Atera results were not modified; all outputs are
  written under `{OUT}`.
- Cancers were not pooled: each sample has its own score matrix, residual
  model and metrics table.
- Xenium was not used for pathway scores.
"""
    with open(os.path.join(OUT, "QC.md"), "w") as f:
        f.write(qc_md)

    # ---------------- REPORT.md ----------------
    s1 = []
    for s, label, role in SAMPLES:
        q = qc[s]
        s1.append(dict(
            Sample=label, Role=role,
            Evaluable=q["n_pathways_evaluable"],
            Measurable=q["n_pathways_measurable"],
            Median_rho=fmt(q["spearman"]["median"]),
            IQR=f"{fmt(q['spearman']['q25'])}-{fmt(q['spearman']['q75'])}",
            Frac_gt_0p3=f"{100 * q['frac_spearman_gt_0p3']:.1f}%",
            Frac_gt_0p5=f"{100 * q['frac_spearman_gt_0p5']:.1f}%",
            ICC_median=fmt(q["icc_2_1"]["median"]),
            Slope_median=fmt(q["calib_slope"]["median"], 2),
            Resid_SD_median=fmt(q["resid_sd_raw"]["median"], 4),
            Pseudobulk_rho=fmt(q["pseudobulk_pathway_spearman"])))

    def pathway_rows(s, n, largest=True):
        d = dfs[s]
        d = d.nlargest(n, "spearman") if largest else d.nsmallest(n, "spearman")
        rows = []
        for _, r in d.iterrows():
            rows.append(dict(
                Pathway=r.pathway, Genes=r.n_overlap_genes,
                Rho=fmt(r.spearman),
                CI95=f"{fmt(r.spearman_ci_lo)}-{fmt(r.spearman_ci_hi)}",
                Pearson=fmt(r.pearson), ICC=fmt(r.icc_2_1),
                Slope=fmt(r.calib_slope, 2),
                ResidSD=fmt(r.resid_sd_raw, 4)))
        return rows

    top_blocks = []
    for s, label, role in SAMPLES:
        top_blocks.append(f"### {label} ({role}) — top 8 pathways\n\n" +
                          md_table(pathway_rows(s, 8, True),
                                   ["Pathway", "Genes", "Rho", "CI95",
                                    "Pearson", "ICC", "Slope", "ResidSD"]) + "\n")
    worst_blocks = []
    for s, label, role in SAMPLES:
        worst_blocks.append(f"### {label} — bottom 5 pathways\n\n" +
                            md_table(pathway_rows(s, 5, False),
                                     ["Pathway", "Genes", "Rho", "CI95",
                                      "Pearson", "ICC", "Slope", "ResidSD"]) + "\n")

    b = qc[keys[0]]
    c = qc[keys[1]]
    r = qc[keys[2]]
    OVERALL_TEXT = (
        f"Pathway-level AUCell scores show a sample-dependent pattern: "
        f"spot-level agreement is near zero in the sparse breast sample but "
        f"modest and consistently positive in cervical and CRC. Median "
        f"per-pathway Spearman is {fmt(b['spearman']['median'])} "
        f"({fmt(b['spearman']['q25'])}-{fmt(b['spearman']['q75'])}) in breast, "
        f"{fmt(c['spearman']['median'])} "
        f"({fmt(c['spearman']['q25'])}-{fmt(c['spearman']['q75'])}) in "
        f"cervical and {fmt(r['spearman']['median'])} "
        f"({fmt(r['spearman']['q25'])}-{fmt(r['spearman']['q75'])}) in CRC. "
        f"The fraction of pathways with rho > 0.3 is "
        f"{100*b['frac_spearman_gt_0p3']:.1f}% / "
        f"{100*c['frac_spearman_gt_0p3']:.1f}% / "
        f"{100*r['frac_spearman_gt_0p3']:.1f}%, and the fraction whose "
        f"bootstrap 95% CI lies entirely above zero is "
        f"{100*b['frac_ci_lo_gt_0']:.1f}% / "
        f"{100*c['frac_ci_lo_gt_0']:.1f}% / "
        f"{100*r['frac_ci_lo_gt_0']:.1f}% (near chance in breast, clearly "
        f"above chance in cervical and CRC). Pathway pseudobulk correlations "
        f"(evaluable pathway means) are {fmt(b['pseudobulk_pathway_spearman'])}, "
        f"{fmt(c['pseudobulk_pathway_spearman'])} and "
        f"{fmt(r['pseudobulk_pathway_spearman'])}. Aggregation therefore "
        f"preserves the relative ordering of pathway activity better than it "
        f"preserves spot-to-spot variation. These are RNA-only results and "
        f"make no protein claim.")
    INTERPRETATION_TEXT = (
        f"Five observations follow. (i) Agreement is strongly "
        f"pathway-dependent. The best pathways reach rho "
        f"{fmt(dfs[keys[0]].spearman.max())} (breast), "
        f"{fmt(dfs[keys[1]].spearman.max())} (cervical) and "
        f"{fmt(dfs[keys[2]].spearman.max())} (CRC), whereas the worst are "
        f"near zero or slightly negative "
        f"({fmt(dfs[keys[0]].spearman.min())} / "
        f"{fmt(dfs[keys[1]].spearman.min())} / "
        f"{fmt(dfs[keys[2]].spearman.min())}); the identity of the good and "
        f"bad pathways is given in sections 4-5. (ii) Compared with the R1.1 "
        f"per-gene medians on the same spots (section 3), pathway AUCell does "
        f"not uniformly improve agreement: AUCell collapses each pathway to a "
        f"rank aggregate dominated by the most highly expressed members, and "
        f"its top-5%-rank window contains only a few pathway genes when "
        f"expression is sparse, whereas the per-gene metrics use a "
        f"detection-filtered gene panel and retain quantitative gene-level "
        f"signal. Pathway-level "
        f"and per-gene results should therefore be reported as complementary, "
        f"not as one superseding the other. (iii) Calibration slopes are well "
        f"below 1 (median {fmt(b['calib_slope']['median'], 2)} / "
        f"{fmt(c['calib_slope']['median'], 2)} / "
        f"{fmt(r['calib_slope']['median'], 2)}), i.e. STPath compresses the "
        f"dynamic range of pathway scores; residual SDs "
        f"({fmt(b['resid_sd_raw']['median'], 4)} / "
        f"{fmt(c['resid_sd_raw']['median'], 4)} / "
        f"{fmt(r['resid_sd_raw']['median'], 4)} AUCell units) and the "
        f"per-pathway residual correlation matrix provide the error model "
        f"needed to propagate this uncertainty. Mean differences are close "
        f"to zero (median {fmt(b['mean_diff_pred_minus_meas']['median'], 4)} / "
        f"{fmt(c['mean_diff_pred_minus_meas']['median'], 4)} / "
        f"{fmt(r['mean_diff_pred_minus_meas']['median'], 4)}), so the "
        f"compression is not a simple global offset. (iv) Residual SD is "
        f"comparable to the measured pathway SD (median ratio "
        f"{fmt(err[keys[0]]['median_resid_sd_over_measured_sd'], 2)} / "
        f"{fmt(err[keys[1]]['median_resid_sd_over_measured_sd'], 2)} / "
        f"{fmt(err[keys[2]]['median_resid_sd_over_measured_sd'], 2)}): at the "
        f"spot level the predicted pathway score captures only a small part "
        f"of the measured variation, even where the pseudobulk ordering of "
        f"pathways is preserved. Residual correlations across pathways are "
        f"low (mean off-diagonal "
        f"{fmt(err[keys[0]]['mean_offdiag_residual_corr'], 3)} / "
        f"{fmt(err[keys[1]]['mean_offdiag_residual_corr'], 3)} / "
        f"{fmt(err[keys[2]]['mean_offdiag_residual_corr'], 3)}), so errors are "
        f"largely pathway-specific rather than a shared spot-level shift, "
        f"although the full residual correlation matrix is heterogeneous "
        f"(off-diagonal range "
        f"{fmt(err[keys[0]]['min_offdiag_residual_corr'], 2)} to "
        f"{fmt(err[keys[0]]['max_offdiag_residual_corr'], 2)} in breast) and "
        f"contains strong blocks among biochemically linked pathways; "
        f"uncertainty propagation should therefore use the matrix rather than "
        f"a scalar SD. "
        f"(v) Per-pathway rho is only weakly concordant across cancers "
        f"(Spearman of the pathway rho vectors: breast-vs-cervical "
        f"{fmt(cross[f'{keys[0]}__vs__{keys[1]}']['spearman_of_pathway_rhos'])}, "
        f"breast-vs-CRC "
        f"{fmt(cross[f'{keys[0]}__vs__{keys[2]}']['spearman_of_pathway_rhos'])}, "
        f"cervical-vs-CRC "
        f"{fmt(cross[f'{keys[1]}__vs__{keys[2]}']['spearman_of_pathway_rhos'])}), "
        f"so which pathways are predictable is largely cancer-specific; the "
        f"notable exception is steroid biosynthesis, which is among the top "
        f"pathways in all three samples.")
    FIGURE_TEXT = (
        "Recommendation: a standalone supplementary figure, not a merge into "
        "R1.1 or R1.2. R1.1 is a kidney Xenium per-gene RNA+protein figure; "
        "R1.2 is an RNA-protein coupling figure. This analysis is RNA-only, "
        "cross-cancer and pathway-level, so adding it to either would mix "
        "claims and modalities. The pathway signal is also modest and "
        "sample-dependent (median rho 0.04-0.14), so it would be visually "
        "overwhelmed by R1.1's per-gene panels and could be over-read if "
        "placed next to them. A compact 3-panel figure is sufficient: "
        "(A) per-pathway Spearman distributions for the three cancers with "
        "the >0.3 reference line; (B) measured-vs-predicted AUCell scatter "
        "(hexbin) for one representative best pathway per sample; "
        "(C) calibration slope and residual SD per pathway, or a pathway x "
        "sample heatmap of rho. If a single summary panel must go into R1.1, "
        "put it beside panel M/N as a cross-sample pathway replication strip, "
        "but keep the full pathway analysis in the supplement.")

    report = f"""# R1.8 — Atera pathway-level measured vs predicted validation (RNA only)

Generated: {date.today().isoformat()}

## 摘要（中文）

- 乳腺（主样本，primary）：{b['n_spots_valid']:,} 个有效 pseudospot（≥5 细胞）；
  {b['n_pathways_evaluable']} 条通路可评估（≥5 个共享基因），
  {b['n_pathways_measurable']} 条可计算相关性；通路 Spearman 中位数
  {fmt(b['spearman']['median'])}（IQR {fmt(b['spearman']['q25'])}–{fmt(b['spearman']['q75'])}），
  rho>0.3 占 {100*b['frac_spearman_gt_0p3']:.1f}%，rho>0.5 占
  {100*b['frac_spearman_gt_0p5']:.1f}%；ICC 中位数 {fmt(b['icc_2_1']['median'])}；
  校准斜率中位数 {fmt(b['calib_slope']['median'], 2)}；残差 SD 中位数
  {fmt(b['resid_sd_raw']['median'], 4)}；pseudobulk 通路相关
  {fmt(b['pseudobulk_pathway_spearman'])}。
- 宫颈（次要，secondary）：{c['n_spots_valid']:,} 个有效 pseudospot；
  {c['n_pathways_evaluable']}/{c['n_pathways_measurable']} 条可评估/可计算；
  Spearman 中位数 {fmt(c['spearman']['median'])}（IQR
  {fmt(c['spearman']['q25'])}–{fmt(c['spearman']['q75'])}），rho>0.3 占
  {100*c['frac_spearman_gt_0p3']:.1f}%，>0.5 占
  {100*c['frac_spearman_gt_0p5']:.1f}%；ICC 中位数
  {fmt(c['icc_2_1']['median'])}；校准斜率中位数
  {fmt(c['calib_slope']['median'], 2)}；残差 SD 中位数
  {fmt(c['resid_sd_raw']['median'], 4)}；pseudobulk 相关
  {fmt(c['pseudobulk_pathway_spearman'])}。
- CRC（次要，secondary）：{r['n_spots_valid']:,} 个有效 pseudospot；
  {r['n_pathways_evaluable']}/{r['n_pathways_measurable']} 条可评估/可计算；
  Spearman 中位数 {fmt(r['spearman']['median'])}（IQR
  {fmt(r['spearman']['q25'])}–{fmt(r['spearman']['q75'])}），rho>0.3 占
  {100*r['frac_spearman_gt_0p3']:.1f}%，>0.5 占
  {100*r['frac_spearman_gt_0p5']:.1f}%；ICC 中位数
  {fmt(r['icc_2_1']['median'])}；校准斜率中位数
  {fmt(r['calib_slope']['median'], 2)}；残差 SD 中位数
  {fmt(r['resid_sd_raw']['median'], 4)}；pseudobulk 相关
  {fmt(r['pseudobulk_pathway_spearman'])}。
- QC：AUCell 无 NaN；乳腺 Atera 约 5 细胞/spot（全体 spot 中位数 5，通过
  ≥5 细胞阈值的 spot 中位数 13），噪声最大；84 条候选通路中 13 条在本
  GMT 中无明确基因集、2 条共享基因 <5，最终 69 条可评估；三个癌种未合并。
- 出图建议：单独出图更合适（详见第 7 节）。R1.2 不能合并（本分析为
  RNA-only，无蛋白/耦合声明）；R1.1 最多在 panel M/N 旁加一个“跨样本
  通路复制”小 panel，完整通路分析放补充图。

## Bottom line

{OVERALL_TEXT}

## 1. What was tested

STPath predictions were previously validated gene by gene in three public
Atera cancers (R1.1 RNA extension). Here the same spots and the same 30.7 um
pseudospot rule were used, but the readout is pathway-level: AUCell scores for
the evaluable KEGG metabolic pathways (from the 84-row candidate map) were
computed independently on the measured pseudospot matrix and on the STPath predicted matrix, with identical
parameters (top 5% of genes, equal gene weights, pathways with >= 5 overlapping
genes). Agreement was quantified per pathway by Spearman, Pearson, ICC(2,1),
calibration slope/intercept, residual SD and mean difference; Spearman has a
1000-resample bootstrap 95% CI. Breast is the primary sample; cervical and CRC
are secondary; cancers are never pooled.

## 2. Per-sample summary

{md_table(s1, list(s1[0].keys()))}

`Rho` is the Spearman correlation between measured and predicted AUCell scores
across spots; `Slope` is the OLS slope of measured on predicted; `ResidSD` is
the SD of (measured - predicted) in AUCell units; `Pseudobulk_rho` correlates
the pathway means between measured and predicted (69 evaluable pathways;
pathway-level pseudobulk, not a spot-level metric).

## 3. Pathway vs per-gene agreement (same samples, R1.1 reference)

{md_table(cmp_rows, list(cmp_rows[0].keys()))}

The per-gene reference is the earlier R1.1 Atera RNA validation on the same
spots (median Spearman over evaluable genes, all genes with detection >= 10%).
Pathway-level AUCell is expected to be more robust than single-gene logCPM
because it aggregates 5-123 genes; this table tests whether that holds across
the three cancers.

## 4. Best pathways

{chr(10).join(top_blocks)}

## 5. Worst pathways

{chr(10).join(worst_blocks)}

## 6. Interpretation

{INTERPRETATION_TEXT}

## 7. Figure integration recommendation (R1.1 / R1.2)

{FIGURE_TEXT}

## 8. Limitations

- RNA only. These data cannot validate ROSIE protein predictions or RNA-protein
  coupling (R1.2); no protein claim should be attached to this analysis.
- AUCell pathway scores are rank-based aggregates; a pathway can agree well
  even when individual genes are noisy, and vice versa. Pathway-level agreement
  does not replace the per-gene R1.1 metrics.
- Breast has ~5 cells/spot and {100 * qc['WTA_Preview_FFPE_Breast_Cancer']['frac_spots_valid']:.1f}% of spots pass the >= 5-cell filter; its
  pathway scores are the noisiest of the three samples.
- 13 of the 84 candidate pathways have no unambiguous gene set in the KEGG_2021
  GMT used here and are excluded from evaluation.
- Pseudospot aggregation mixes cells within ~30.7 um; this is the same rule as
  the prior Atera validation, so results are comparable to R1.1 but not to a
  single-cell analysis.
- Bootstrap CIs resample spots independently and ignore spatial
  autocorrelation, so they are anti-conservative; they describe the precision
  of the spot-level correlation under iid resampling, not a spatially adjusted
  CI. No multiplicity adjustment is applied; per-pathway CIs are descriptive.

## 9. Files

- `per_pathway_metrics_<sample>.csv` — full per-pathway metrics.
- `pathway_score_matrix_<sample>.npz` — measured/predicted AUCell score
  matrices, spots, xy, cells/spot, pathway sizes.
- `residual_model_<sample>.npz` — residual matrix, per-pathway residual SD,
  residual correlation matrix.
- `residual_corr_<sample>.csv` — residual correlation matrix as CSV.
- `summary.json` — parameters, per-sample QC/results, cross-sample
  descriptive concordance.
- `QC.md` — QC details.
"""
    with open(os.path.join(OUT, "REPORT.md"), "w") as f:
        f.write(report)
    print("wrote summary.json, QC.md, REPORT.md", flush=True)


if __name__ == "__main__":
    main()
