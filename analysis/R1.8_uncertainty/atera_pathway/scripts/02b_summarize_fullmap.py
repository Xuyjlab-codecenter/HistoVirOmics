#!/usr/bin/env python3
"""Summarise the R1.8 Atera pathway validation run scored with the production
KEGG dictionary (kegg_metabolic_genesets_hsa.csv).

The previous run (01_pathway_validation.py) mapped the 84 production pathway
names to KEGG_2021_Human.gmt; 13 names were absent/truncated in that GMT and
were never scored.  This run maps all 84 names directly to the production
dictionary that 11_aucell.py uses, so the only exclusions are pathways with
fewer than five genes in the shared measured/predicted gene space.
"""
import json
import os
from datetime import date

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

OUT = os.environ.get(
    "ATERA_PATHWAY_OUT",
    "/path/to/histoviriomics/analysis/R1.8_uncertainty/atera_pathway_fullmap")
SAMPLES = [
    ("WTA_Preview_FFPE_Breast_Cancer", "Breast", "primary"),
    ("WTA_Preview_FFPE_Cervical_Cancer", "Cervical", "secondary"),
    ("Atera_CRC", "CRC", "secondary"),
]
GENE_SETS = "/path/to/histoviriomics/辅助材料/kegg_metabolic_genesets_hsa.csv"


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
    qc, dfs, maps = {}, {}, {}
    for s, _, _ in SAMPLES:
        qc[s] = json.load(open(os.path.join(OUT, f"qc_{s}.json")))
        dfs[s] = pd.read_csv(os.path.join(OUT, f"per_pathway_metrics_{s}.csv"))
        maps[s] = pd.read_csv(os.path.join(OUT, f"pathway_map_{s}.csv"))

    params = dict(
        gene_sets=GENE_SETS,
        gene_sets_note="production dictionary used by pipeline/stages/"
                       "11_aucell.py; pathway names normalised for the three "
                       "' _ ' slash placeholders in the HEST map",
        aucell="pyscenic aucell, equal gene weights",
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
        modality="RNA only; no protein claims",
    )

    # ---- exclusions ----
    excl = maps[SAMPLES[0][0]]
    excl = excl[~excl.evaluable.astype(bool)].copy()

    def exclusion_reason(r):
        if r.n_genes_gmt < 5:
            return (f"KEGG pathway itself has {int(r.n_genes_gmt)} genes "
                    f"(<5), so the >=5-gene rule cannot be met")
        return (f"{int(r.n_overlap_genes)} of {int(r.n_genes_gmt)} pathway "
                f"genes are in the Atera shared gene space")

    excl_rows = [dict(Pathway=r.pathway, Dict_genes=int(r.n_genes_gmt),
                      Shared=int(r.n_overlap_genes),
                      Reason=exclusion_reason(r)) for _, r in excl.iterrows()]

    # ---- cross-sample concordance ----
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

    # ---- depth confound ----
    depth = {}
    for s, _, _ in SAMPLES:
        z = np.load(os.path.join(OUT, f"pathway_score_matrix_{s}.npz"),
                    allow_pickle=False)
        nc = z["n_cells"].astype(float)
        ma = z["measured_auc"].astype(float)
        pa = z["predicted_auc"].astype(float)
        rm, rp = [], []
        for j in range(ma.shape[1]):
            if ma[:, j].std() > 1e-12 and nc.std() > 0:
                rm.append(spearmanr(nc, ma[:, j]).statistic)
            if pa[:, j].std() > 1e-12 and nc.std() > 0:
                rp.append(spearmanr(nc, pa[:, j]).statistic)
        depth[s] = dict(median_spearman_cells_vs_measured=float(np.median(rm)),
                        median_spearman_cells_vs_predicted=float(np.median(rp)),
                        n_pathways=int(ma.shape[1]))

    # ---- error model ----
    err = {}
    for s, _, _ in SAMPLES:
        det = dfs[s][dfs[s].measurable]
        ratio = (det.resid_sd_raw / det.measured_sd).to_numpy()
        rc = pd.read_csv(os.path.join(OUT, f"residual_corr_{s}.csv"),
                         index_col=0).to_numpy()
        off = rc[np.triu_indices(rc.shape[0], 1)]
        err[s] = dict(
            median_resid_sd=float(det.resid_sd_raw.median()),
            median_measured_sd=float(det.measured_sd.median()),
            median_resid_sd_over_measured_sd=float(np.median(ratio)),
            mean_offdiag_residual_corr=float(
                qc[s]["residual_corr_mean_offdiag"]),
            min_offdiag_residual_corr=float(off.min()),
            max_offdiag_residual_corr=float(off.max()))

    summary = dict(
        title="R1.8 Atera pathway-level validation scored with the production "
              "KEGG dictionary (RNA only)",
        generated=date.today().isoformat(),
        parameters=params,
        pathway_map=dict(
            n_rows=84,
            n_resolved_dictionary=84,
            n_evaluable=int(qc[keys[0]]["n_pathways_evaluable"]),
            n_excluded=int(len(excl)),
            exclusions=excl_rows,
            note="All 84 production metabolic pathway names resolve to the "
                 "production gene dictionary. Four pathways are not "
                 "evaluable in Atera: two have fewer than five genes in KEGG "
                 "itself and two have fewer than five pathway genes on the "
                 "Atera panel."),
        score_depth_confound=depth,
        error_model=err,
        samples={s: qc[s] for s, _, _ in SAMPLES},
        cross_sample_descriptive=cross,
        notes=[
            "RNA only: Atera samples have no protein measurements; nothing "
            "here validates ROSIE protein predictions or RNA-protein coupling.",
            "Cancers are not pooled; breast is the primary replication sample, "
            "cervical and CRC are secondary.",
        ],
    )
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=2)

    # ---- tables for the report ----
    s1 = []
    for s, label, role in SAMPLES:
        q = qc[s]
        det = dfs[s][dfs[s].measurable]
        s1.append(dict(
            Sample=label, Role=role,
            Evaluable=q["n_pathways_evaluable"],
            Measurable=q["n_pathways_measurable"],
            Median_rho=fmt(q["spearman"]["median"]),
            IQR=f"{fmt(q['spearman']['q25'])}-{fmt(q['spearman']['q75'])}",
            Frac_gt_0p3=f"{100 * q['frac_spearman_gt_0p3']:.1f}%",
            Frac_gt_0p5=f"{100 * q['frac_spearman_gt_0p5']:.1f}%",
            CI_lo_gt0=f"{100 * q['frac_ci_lo_gt_0']:.1f}%",
            ICC_median=fmt(q["icc_2_1"]["median"]),
            Slope_median=fmt(q["calib_slope"]["median"], 2),
            ResidSD_ratio=fmt(err[s]["median_resid_sd_over_measured_sd"], 2),
            Pseudobulk_rho=fmt(q["pseudobulk_pathway_spearman"])))

    nonmeas = {}
    for s, label, _ in SAMPLES:
        d = dfs[s]
        nonmeas[label] = ", ".join(
            f"{r.pathway} ({int(r.n_overlap_genes)} genes)"
            for _, r in d[~d.measurable].iterrows()) or "none"

    b, c, r = (qc[keys[0]], qc[keys[1]], qc[keys[2]])
    report = f"""# R1.8 Atera pathway-level validation — production dictionary run (RNA only)

Generated: {date.today().isoformat()}

## What changed relative to the first run

The first R1.8 run mapped the 84 production pathway names onto
`KEGG_2021_Human.gmt`. Thirteen names were absent or truncated in that GMT
(`Glycosaminoglycan biosynthesis - ...`, `Drug metabolism - ...`,
`Glycolysis _ Gluconeogenesis`, etc.), so those pathways were never scored.
The present run uses the same gene-set file as the production pipeline
(`kegg_metabolic_genesets_hsa.csv`; `pipeline/stages/11_aucell.py`), so all
84 names resolve. Only four pathways fail the >=5-shared-gene rule:

{md_table(excl_rows, ["Pathway", "Dict_genes", "Shared", "Reason"])}

## Per-sample summary

{md_table(s1, list(s1[0].keys()))}

- Evaluable: >=5 pathway genes in the measured/predicted shared gene space.
- Measurable: non-zero AUCell score variance in both matrices.
- Non-measurable pathways — breast: {nonmeas['Breast']}; cervical:
  {nonmeas['Cervical']}; CRC: {nonmeas['CRC']}.
- Rho is the spot-level Spearman correlation between measured and predicted
  AUCell scores; Pseudobulk_rho correlates pathway means across the 80
  evaluable pathways.

## Bottom line

With the production dictionary, pathway-level spot agreement is near zero in
the sparse breast sample (median rho {fmt(b['spearman']['median'])}, IQR
{fmt(b['spearman']['q25'])}-{fmt(b['spearman']['q75'])};
{100*b['frac_spearman_gt_0p3']:.1f}% of pathways >0.3;
{100*b['frac_ci_lo_gt_0']:.1f}% with a bootstrap CI entirely above zero) and
modest but consistently positive in cervical (median {fmt(c['spearman']['median'])};
{100*c['frac_ci_lo_gt_0']:.1f}% CI>0) and CRC (median {fmt(r['spearman']['median'])};
{100*r['frac_ci_lo_gt_0']:.1f}% CI>0). Calibration slopes remain well below 1
({fmt(b['calib_slope']['median'], 2)} / {fmt(c['calib_slope']['median'], 2)} /
{fmt(r['calib_slope']['median'], 2)}), and residual SD is comparable to measured
pathway SD (ratios {fmt(err[keys[0]]['median_resid_sd_over_measured_sd'], 2)} /
{fmt(err[keys[1]]['median_resid_sd_over_measured_sd'], 2)} /
{fmt(err[keys[2]]['median_resid_sd_over_measured_sd'], 2)}). Pathway pseudobulk
ordering is better preserved ({fmt(b['pseudobulk_pathway_spearman'])} /
{fmt(c['pseudobulk_pathway_spearman'])} / {fmt(r['pseudobulk_pathway_spearman'])}).
Per-pathway rho vectors are only weakly concordant across cancers
({fmt(cross[f'{keys[0]}__vs__{keys[1]}']['spearman_of_pathway_rhos'])} /
{fmt(cross[f'{keys[0]}__vs__{keys[2]}']['spearman_of_pathway_rhos'])} /
{fmt(cross[f'{keys[1]}__vs__{keys[2]}']['spearman_of_pathway_rhos'])}), so which
pathways are predictable is largely cancer-specific.

## Files

- `per_pathway_metrics_<sample>.csv`
- `pathway_score_matrix_<sample>.npz`
- `residual_model_<sample>.npz`, `residual_corr_<sample>.csv`
- `pathway_map_<sample>.csv` — the 84-name map with dictionary size, shared
  genes and the evaluable flag.
- `summary.json`, `QC.md`
"""
    open(os.path.join(OUT, "REPORT.md"), "w").write(report)

    qc_md = f"""# QC — production-dictionary pathway validation

Generated: {date.today().isoformat()}

## Coverage

- Pathway rows: 84
- Resolved to production dictionary: 84
- Evaluable (>=5 shared genes): {qc[keys[0]]['n_pathways_evaluable']}
- Measurable: {b['n_pathways_measurable']} / {c['n_pathways_measurable']} / {r['n_pathways_measurable']} (breast/cervical/CRC)

Excluded pathways and reasons are listed in `REPORT.md` and in
`pathway_map_<sample>.csv`.

## Spot matching

{md_table([dict(Sample=label, Role=role,
                Predicted=q['n_spots_predicted'],
                Valid=q['n_spots_valid'],
                Valid_pct=f"{100*q['frac_spots_valid']:.1f}%",
                Cells_median=fmt(q['cells_per_spot']['median'], 1),
                Cells_valid_median=fmt(q['cells_per_spot']['median_valid'], 1))
           for s, label, role in SAMPLES for q in [qc[s]]],
           ['Sample', 'Role', 'Predicted', 'Valid', 'Valid_pct',
            'Cells_median', 'Cells_valid_median'])}

## AUCell

{md_table([dict(Sample=label,
                NaN_measured=q['aucell_nan_measured'],
                NaN_predicted=q['aucell_nan_predicted'],
                Measured_range=f"{fmt(q['measured_score_range'][0],4)}-{fmt(q['measured_score_range'][1],4)}",
                Predicted_range=f"{fmt(q['predicted_score_range'][0],4)}-{fmt(q['predicted_score_range'][1],4)}")
           for s, label, _ in SAMPLES for q in [qc[s]]],
           ['Sample', 'NaN_measured', 'NaN_predicted', 'Measured_range',
            'Predicted_range'])}

No NaN scores. Scores are on the same absolute AUCell scale in both matrices.

## Depth confound (median Spearman of cells/spot vs score)

{md_table([dict(Sample=label,
                Measured=fmt(depth[s]['median_spearman_cells_vs_measured']),
                Predicted=fmt(depth[s]['median_spearman_cells_vs_predicted']))
           for s, label, _ in SAMPLES],
           ['Sample', 'Measured', 'Predicted'])}

The measured side is near zero in all samples, so scores are not materially
driven by pseudospot depth.

## Provenance

All outputs are under `{OUT}`. The original 69-pathway run in
`atera_pathway/` is unchanged. Cancers are never pooled.
"""
    open(os.path.join(OUT, "QC.md"), "w").write(qc_md)
    print("wrote summary.json, QC.md, REPORT.md")


if __name__ == "__main__":
    main()
