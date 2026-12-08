#!/usr/bin/env python3
"""Build Figure 3 (coupling, uncertainty, clinical and threshold boundary) source CSVs."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sd_common import (OUT, P, R, fnum, read, write_csv)

FIG = "F3"


def fig3_a():
    d = read(P["coup_random"])
    rows = []
    for r in d:
        rows.append(R(
            figure=FIG, panel="A", unit_type="pair",
            unit_id=f"{r['protein']}|{r['gene']}",
            unit_label=f"{r['protein']}-{r['gene']}", group=r["type"],
            metric="local_r", value=r["median_r"], n=r["n"],
            status="validated", source_file=P["coup_random"],
            note="measured co-coupling control; cognate mappings vs 20 random genes per mapping",
            pair_type=r["type"], frac_positive=r["frac_positive"],
            protein=r["protein"], gene=r["gene"],
        ))
    write_csv(os.path.join(OUT, "Fig3_A_coupling_control.csv"), rows)


def fig3_b():
    d = read(P["coup_pair"])
    rows = []
    for r in d:
        rows.append(R(
            figure=FIG, panel="B", unit_type="pair",
            unit_id=f"{r['protein']}|{r['gene']}",
            unit_label=f"{r['protein']}-{r['gene']}", group="pair",
            metric="concordance_spearman",
            value=r["r_pred_vs_meas_spearman"], n=r["n_spots"],
            status="not_supported", source_file=P["coup_pair"],
            note="predicted local co-coupling maps not recovered; five-category agreement near the majority-class baseline",
            class_accuracy=r["class_accuracy"],
            f1_positive=r["f1_positive"],
            frac_positive_meas=r["frac_positive_meas"],
            frac_null_meas=r["frac_null_meas"],
            pearson=r["r_pred_vs_meas_pearson"],
        ))
    write_csv(os.path.join(OUT, "Fig3_B_local_coupling.csv"), rows)


def fig3_c():
    rows = []
    for r in read(P["coup_global"]):
        rows.append(R(
            figure=FIG, panel="C", unit_type="pair",
            unit_id=f"{r['protein']}|{r['gene']}|global",
            unit_label=f"{r['protein']}-{r['gene']}", group="global",
            metric="cor_pair", value=r["cor_pred"], n=16002,
            status="exploratory", source_file=P["coup_global"],
            note="global co-coupling partially recovered; exploratory",
            level="global", bin="NA", measured_r=r["cor_meas"],
            predicted_r=r["cor_pred"],
        ))
    for r in read(P["coup_regional"]):
        rows.append(R(
            figure=FIG, panel="C", unit_type="pair",
            unit_id=f"{r['protein']}|{r['gene']}|region{r['bin']}",
            unit_label=f"{r['protein']}-{r['gene']}", group="regional",
            metric="cor_pair", value=r["cor_pred"], n=r["n"],
            status="exploratory", source_file=P["coup_regional"],
            note="regional co-coupling partially recovered; 4x4 equal-area bins; exploratory",
            level="regional", bin=r["bin"], measured_r=r["cor_meas"],
            predicted_r=r["cor_pred"],
        ))
    write_csv(os.path.join(OUT, "Fig3_C_global_regional_coupling.csv"), rows)


def fig3_d():
    diag = read(P["coup_diag"])
    null = {(r["protein"], r["gene"]): r for r in read(P["coup_null"])}
    rows = []
    for r in diag:
        key = (r["protein"], r["gene"])
        nr = null.get(key, {})
        obs = fnum(r["r_pred_vs_meas_spearman"])
        q95 = fnum(nr.get("null_q95"))
        above = "NA" if (obs is None or q95 is None) else ("TRUE" if obs > q95 else "FALSE")
        p = fnum(nr.get("null_p"))
        emp = "NA" if p is None else ("TRUE" if p < 0.05 else "FALSE")
        rows.append(R(
            figure=FIG, panel="D", unit_type="pair",
            unit_id=f"{r['protein']}|{r['gene']}",
            unit_label=f"{r['protein']}-{r['gene']}", group="pair",
            metric="coupling_concordance", value=r["r_pred_vs_meas_spearman"],
            n=16002, status="exploratory", source_file=P["coup_diag"] + ";" + P["coup_null"],
            note=("accuracy-product ceiling; observed above permutation null q95"
                  if above == "TRUE" else
                  "accuracy-product ceiling; not above permutation null q95"),
            rna_accuracy=r["rho_rna"], protein_accuracy=r["rho_protein"],
            error_product=r["accuracy_product"],
            coupling_concordance=r["r_pred_vs_meas_spearman"],
            null_q95=nr.get("null_q95", "NA"), null_p=nr.get("null_p", "NA"),
            above_null_q95=above, empirical_p_lt_0_05=emp,
            reliability_k9_k17=r["reliability_k9_k17"],
            reliability_k9_k25=r["reliability_k9_k25"],
            measured_frac_positive=r["measured_frac_positive"],
            measured_frac_null=r["measured_frac_null"],
        ))
    write_csv(os.path.join(OUT, "Fig3_D_coupling_mechanism.csv"), rows)


def fig3_e():
    src = "/path/to/histoviriomics/analysis/R1.4_dependency/R1.4_wording_plan.md"
    rows = []
    base = dict(figure=FIG, panel="E", unit_type="score", metric="construction",
                value="NA", source_file=src,
                note="construction/boundary panel; no new effect size; no perturbation; no causal claim")
    rows.append(R(**base, unit_id="mechanical_score_predicted",
                  unit_label="Predicted mechanical score",
                  group="predicted layers",
                  input_layer="predicted RNA (PIEZO1/YAP1/WWTR1 and related genes)",
                  shared_input="predicted transcriptome",
                  evidence="construction diagram",
                  independence="not independent of metabolic score",
                  causal_claim_allowed="FALSE", status="not_supported"))
    rows.append(R(**base, unit_id="metabolic_score_predicted",
                  unit_label="Predicted metabolic AUCell score",
                  group="predicted layers",
                  input_layer="predicted RNA (AUCell, KEGG metabolic pathways)",
                  shared_input="same predicted transcriptome",
                  evidence="construction diagram",
                  independence="not independent of mechanical score",
                  causal_claim_allowed="FALSE", status="not_supported"))
    rows.append(R(**base, unit_id="mechanical_metabolic_association_database",
                  unit_label="Predicted mechanical-metabolic co-coupling",
                  group="predicted layers",
                  input_layer="shared predicted RNA",
                  shared_input="both scores derived from the same predicted transcriptome",
                  evidence="spatial co-coupling only",
                  independence="shared construction may generate the association",
                  causal_claim_allowed="FALSE", status="not_supported"))
    rows.append(R(**base, unit_id="measured_pressure_score_xenium",
                  unit_label="Measured Xenium pressure score",
                  group="measured Xenium section",
                  input_layer="measured mRNA + measured protein + cell morphology",
                  shared_input="none with predicted layers",
                  evidence="single-section measured association",
                  independence="independent of shared predicted input",
                  causal_claim_allowed="FALSE", status="exploratory", n=1))
    rows.append(R(**base, unit_id="measured_metabolic_score_xenium",
                  unit_label="Measured Xenium metabolic AUCell score",
                  group="measured Xenium section",
                  input_layer="measured Xenium transcripts",
                  shared_input="none with predicted layers",
                  evidence="single-section measured association",
                  independence="independent of shared predicted input",
                  causal_claim_allowed="FALSE", status="exploratory", n=1))
    rows.append(R(**base, unit_id="measured_high_vs_low_pressure_pathways",
                  unit_label="High- vs low-pressure pathway comparison",
                  group="measured Xenium section",
                  input_layer="measured transcripts and protein",
                  shared_input="none with predicted layers",
                  evidence="single-section correlational observation",
                  independence="independent of shared predicted input",
                  causal_claim_allowed="FALSE", status="exploratory", n=1))
    write_csv(os.path.join(OUT, "Fig3_E_mechanical_metabolic_dependency.csv"), rows)


def fig3_f():
    d = json.load(open(P["prop_summary"]))
    labels = {"WTA_Preview_FFPE_Breast_Cancer": "Breast",
              "WTA_Preview_FFPE_Cervical_Cancer": "Cervical",
              "Atera_CRC": "CRC"}
    rows = []
    for key, lab in labels.items():
        s = d["samples"][key]
        a = s["attenuation"]
        strong = a["attenuation_by_measured_strength"]["absRmeas_ge_0.3"]
        rows.append(R(
            figure=FIG, panel="F", unit_type="cancer", unit_id=lab,
            unit_label=lab, group=lab, metric="attenuation_slope",
            value=a["slope_r_pred_on_r_meas_through_origin"], n=a["n_pairs"],
            status="exploratory", source_file=P["prop_summary"],
            note="through-origin slope of r_pred on r_meas; residual covariance Monte Carlo; exploratory",
            strong_pair_retention=strong["median_magnitude_ratio"],
            residual_sd_ratio="NA",
            median_ci_width=s["score_ci"]["median_mean_ci_width"],
            n_pairs=a["n_pairs"],
            corr_r_pred_vs_r_meas=a["corr_r_pred_vs_r_meas"],
            frac_sign_concordant=a["frac_sign_concordant"],
        ))
    # residual SD / measured SD comes from the pathway summary error model
    ps = json.load(open(P["path_summary"]))["error_model"]
    ratio = {"Breast": ps["WTA_Preview_FFPE_Breast_Cancer"]["median_resid_sd_over_measured_sd"],
             "Cervical": ps["WTA_Preview_FFPE_Cervical_Cancer"]["median_resid_sd_over_measured_sd"],
             "CRC": ps["Atera_CRC"]["median_resid_sd_over_measured_sd"]}
    for r in rows:
        r["residual_sd_ratio"] = ratio[r["unit_id"]]
    write_csv(os.path.join(OUT, "Fig3_F_pathway_uncertainty.csv"), rows)

    pairs = []
    for key, lab, path in [
        ("WTA_Preview_FFPE_Breast_Cancer", "Breast", P["atten_breast"]),
        ("WTA_Preview_FFPE_Cervical_Cancer", "Cervical", P["atten_cervical"]),
        ("Atera_CRC", "CRC", P["atten_crc"]),
    ]:
        for r in read(path):
            pairs.append(R(
                figure=FIG, panel="F", unit_type="pathway_pair",
                unit_id=f"{r['pathway_a']}|{r['pathway_b']}",
                unit_label=f"{r['pathway_a']} vs {r['pathway_b']}",
                group=lab, metric="cor_pair", value=r["r_pred"], n=r["n_spots"],
                status="exploratory", source_file=path,
                note="pathway-pathway correlation attenuation; full table",
                cancer=lab, r_pred=r["r_pred"], r_meas=r["r_meas"],
                r_propagated=r["r_propagated"],
                attenuation_ratio=r["attenuation_ratio"],
                reliability_a=r["reliability_a"], reliability_b=r["reliability_b"],
                focus_pair=r["focus_pair"],
            ))
    write_csv(os.path.join(OUT, "Fig3_F_pathway_attenuation_pairs.csv"), pairs)


def fig3_f_roi():
    """ROI-level validation source data for the compressed panel F."""
    import json
    import pandas as pd
    rv = "/path/to/histoviriomics/analysis/R1.8_uncertainty/region_validation"
    sc = json.load(open(os.path.join(rv, "region_size_curve.json")))
    rows = []
    for mod, label in [("rna", "RNA"), ("protein", "Protein")]:
        for x in sc[mod]["curve"]:
            rows.append(dict(metric="roi_size", modality=label,
                             n_spots=x["n_per_region"], value=x["median"],
                             q05=x["q05"], q95=x["q95"],
                             n_features=sc[mod]["n_features"]))
    write_csv(os.path.join(OUT, "Fig3_F_roi_size.csv"), rows)

    c = pd.read_csv(os.path.join(rv, "rna_region_contrasts.csv"))
    c = c[(c.region_a == "Tumor") & (c.region_b == "Immune")]
    write_csv(os.path.join(OUT, "Fig3_F_roi_rna_contrast.csv"),
              [dict(feature=r.feature, delta_measured=r.delta_measured,
                    delta_predicted=r.delta_predicted) for _, r in c.iterrows()])

    null = json.load(open(os.path.join(rv, "region_null.json")))
    pu = json.load(open(os.path.join(rv, "protein_region_uncertainty.json")))
    d = json.load(open(os.path.join(rv, "atera_density_regions.json")))
    dn = json.load(open(os.path.join(rv, "atera_density_null.json")))
    pp = json.load(open(os.path.join(rv, "protein_panel.json")))
    srows = [
        dict(metric="rna_region_rho", value=null["rna"]["observed"],
             p=null["rna"]["p_empirical"], label="RNA ROI"),
        dict(metric="protein_panel_rho", value=pp["spot_correlation"],
             p=pp["permutation_p"], label="protein 8-marker panel"),
        dict(metric="pathway_breast_rho", value=d["Breast"]["contrast_spearman"],
             p=dn["Breast"]["p_empirical"], label="pathway breast"),
        dict(metric="pathway_cervical_rho", value=d["Cervical"]["contrast_spearman"],
             p=dn["Cervical"]["p_empirical"], label="pathway cervical"),
        dict(metric="pathway_crc_rho", value=d["CRC"]["contrast_spearman"],
             p=dn["CRC"]["p_empirical"], label="pathway CRC"),
    ]
    write_csv(os.path.join(OUT, "Fig3_F_roi_summary.csv"), srows)


def fig3_g():
    mr = read(P["model_results"])
    adj = {r["score"]: r for r in mr if r["analysis"] == "prentice_weighted"
           and r["covariate_set"] == "age+sex+stage+chemotherapy"}
    unadj = {r["score"]: r for r in mr if r["analysis"] == "prentice_weighted"
             and r["covariate_set"] == "unadjusted"}
    rows = []
    for s in ["S0", "S1", "S2"]:
        r = adj[s]
        u = unadj[s]
        direction = ("direction-inconsistent (expected HR>1; observed HR<1)" if s == "S2"
                     else "no evidence of association")
        rows.append(R(
            figure=FIG, panel="G", unit_type="score", unit_id=s, unit_label=s,
            group="primary clinical", metric="hr", value=r["hr_per_sd"],
            ci_low=r["ci_low"], ci_high=r["ci_high"], n=r["n"],
            status="not_supported", source_file=P["model_results"],
            note="Prentice-weighted Cox; association analysis only; not prognostic utility",
            score=s, p_value=r["p_wald"], q_bh=r["p_BH"],
            events=r["events"], weighting="prentice",
            cindex_score_only=u["c_index"],
            cindex_adjusted=r["c_index"],
            direction_status=direction,
            covariates_used=r["covariates_used"],
        ))
    b = {r["score"]: r for r in read(P["bulk_control"])}
    for score in ["G2M_z", "MKI67_log2TPM"]:
        r = b[score]
        rows.append(R(
            figure=FIG, panel="G", unit_type="score", unit_id=score,
            unit_label=score, group="bulk positive control", metric="hr",
            value=r["hr"], ci_low=r["ci_low"], ci_high=r["ci_high"],
            n=r["n"], status="exploratory", source_file=P["bulk_control"],
            note="bulk whole-tissue positive control; not a validation of predicted RNA",
            score=score, p_value=r["p"], q_bh="NA", events=r["events"],
            weighting="unweighted", cindex_score_only="NA",
            cindex_adjusted=r["c_index"],
            direction_status="bulk positive control; nominal at the 0.05 boundary",
            covariates_used=r["covariates_used"],
        ))
    write_csv(os.path.join(OUT, "Fig3_G_primary_clinical.csv"), rows)


def fig3_h():
    sig = read(P["sig_panel"])
    smap = {(r["analysis_id"], r["panel"]): r for r in sig if r["model"] == "adjusted"}
    ip = {r["gene"]: r for r in read(P["imm_pred"])}
    ib = {r["gene"]: r for r in read(P["imm_bulk"])}
    tp = {r["target"]: r for r in read(P["target_pred"])}
    tb = {r["target"]: r for r in read(P["target_bulk"])}
    rows = []

    def add(uid, label, group, modality, r, status, note, panel_id):
        rows.append(R(
            figure=FIG, panel="H", unit_type="score", unit_id=uid,
            unit_label=label, group=group, metric="hr", value=r["hr"],
            ci_low=r["ci_low"], ci_high=r["ci_high"], n=r["n"],
            status=status, source_file=(P["sig_panel"] if modality == "predicted"
                                        and panel_id.startswith("P") else P["imm_pred"]),
            note=note, modality=modality, panel_id=panel_id,
            p_value=r["p"], q_bh=r.get("q_bh", "NA"), events=r["events"],
            direction_status=r.get("direction_status", r.get("direction_flag", "NA")),
        ))

    for p in ["P1", "P2", "P3"]:
        r = smap[("predicted_tumor_primary", p)]
        add(f"predicted_{p}", f"Predicted proliferation panel {p}", "predicted panel",
            "predicted", r, "not_supported",
            "predicted clinical panel null; BH q approx 0.99", p)
    for p in ["P1", "P2", "P3"]:
        r = smap[("bulk_primary", p)]
        rows.append(R(
            figure=FIG, panel="H", unit_type="score", unit_id=f"bulk_{p}",
            unit_label=f"Bulk proliferation panel {p}", group="bulk positive control",
            metric="hr", value=r["hr"], ci_low=r["ci_low"], ci_high=r["ci_high"],
            n=r["n"], status="exploratory", source_file=P["sig_panel"],
            note="bulk positive control at the 0.05 boundary; not cross-modality replication",
            modality="bulk", panel_id=p, p_value=r["p"], q_bh=r["q_bh"],
            events=r["events"], direction_status=r["direction_status"],
        ))
    r = ip["PDCD1"]
    rows.append(R(
        figure=FIG, panel="H", unit_type="gene", unit_id="predicted_PDCD1",
        unit_label="Predicted PDCD1", group="predicted panel", metric="hr",
        value=r["hr"], ci_low=r["ci_low"], ci_high=r["ci_high"], n=r["n"],
        status="not_supported", source_file=P["imm_pred"],
        note="predicted immune panel null; PDCD1 direction-inconsistent",
        modality="predicted", panel_id="immune", p_value=r["p"], q_bh=r["q_bh"],
        events=r["events"], direction_status=r["direction_flag"],
    ))
    r = ib["PDCD1"]
    rows.append(R(
        figure=FIG, panel="H", unit_type="gene", unit_id="bulk_PDCD1",
        unit_label="Bulk PDCD1", group="bulk positive control", metric="hr",
        value=r["hr"], ci_low=r["ci_low"], ci_high=r["ci_high"], n=r["n"],
        status="exploratory", source_file=P["imm_bulk"],
        note="bulk immune panel benchmark; null",
        modality="bulk", panel_id="immune", p_value=r["p"], q_bh=r["q_bh"],
        events=r["events"], direction_status=r["direction_flag"],
    ))
    r = tp["PIK3CA"]
    rows.append(R(
        figure=FIG, panel="H", unit_type="target", unit_id="predicted_PIK3CA",
        unit_label="Predicted PIK3CA", group="predicted panel", metric="hr",
        value=r["hr"], ci_low=r["ci_low"], ci_high=r["ci_high"], n=r["n"],
        status="not_supported", source_file=P["target_pred"],
        note="predicted drug-target null; PIK3CA is a bulk positive control only",
        modality="predicted", panel_id="drug_target", p_value=r["p"], q_bh=r["q_bh"],
        events=r["events"], direction_status=r["direction_flag"],
    ))
    r = tb["PIK3CA"]
    rows.append(R(
        figure=FIG, panel="H", unit_type="target", unit_id="bulk_PIK3CA",
        unit_label="Bulk PIK3CA", group="bulk positive control", metric="hr",
        value=r["hr"], ci_low=r["ci_low"], ci_high=r["ci_high"], n=r["n"],
        status="exploratory", source_file=P["target_bulk"],
        note="bulk positive control only; not cross-modality replication",
        modality="bulk", panel_id="drug_target", p_value=r["p"], q_bh=r["q_bh"],
        events=r["events"], direction_status=r["direction_flag"],
    ))
    write_csv(os.path.join(OUT, "Fig3_H_clinical_panel_summary.csv"), rows)


def fig3_i():
    rows = []

    def add(uid, group, metric, value, n, src, note, **extra):
        parameter = extra.get("parameter", "NA")
        rows.append(R(figure=FIG, panel="I", unit_type="analysis",
                      unit_id=f"{uid}|{parameter}", unit_label=uid,
                      group=group, metric=metric, value=value,
                      n=n, status="exploratory", source_file=src, note=note, **extra))

    ts = {(r["threshold"], r["metric"]): r for r in read(P["thr_summary"])}
    thr3 = ["0.05", "0.1", "0.15", "0.2", "0.3"]
    for t in thr3:
        for m in ["frac_pos_3c", "frac_neg_3c", "frac_null_3c",
                  "majority_change_3c", "retention_pos_3c", "retention_neg_3c",
                  "retention_null_3c", "mean_pair_agreement_3c"]:
            r = ts.get((t, m), {})
            if not r:
                continue
            add(f"threshold_{m}", "threshold", m, r["median"], r["n_samples"],
                P["thr_summary"],
                "t = |r| class threshold; three-class labels; 1,007 samples",
                parameter=t, n_samples=r["n_samples"], n_spots_total=r["n_spots_total"],
                q25=r["q25"], q75=r["q75"], pre_specified=("TRUE" if t == "0.1" else "FALSE"))
    thr5 = ["0.05", "0.1", "0.15", "0.2", "0.3"]
    for t in thr5:
        for m in ["frac_pos_5c", "frac_mrnaP_protN_5c", "frac_mrnaN_protP_5c",
                  "frac_null_5c", "majority_change_5c", "mean_pair_agreement_5c"]:
            r = ts.get((t, m), {})
            if not r:
                continue
            add(f"threshold_{m}", "threshold", m, r["median"], r["n_samples"],
                P["thr_summary"],
                "t = |r| class threshold; five-class labels; 1,007 samples",
                parameter=t, n_samples=r["n_samples"], n_spots_total=r["n_spots_total"],
                q25=r["q25"], q75=r["q75"], pre_specified=("TRUE" if t == "0.1" else "FALSE"))
    kk = read(P["k_key"])
    kmet = {"pair_pearson_median_median": "r_map_pearson",
            "pair_spearman_median_median": "spearman",
            "label_agreement_median": "class_agreement",
            "majority_agreement_median": "majority_agreement",
            "frac_samples_pairpearson_ge_90": "frac_samples_r_ge_90",
            "frac_samples_majority_ge_80": "frac_samples_majority_ge_80"}
    for r in kk:
        for col, m in kmet.items():
            add(f"k_{m}", "k", m, r[col], r["n_samples"], P["k_key"],
                "k-neighbour stability sweep; k=9 is pre-specified, not optimal",
                parameter=r["k"], n_samples=r["n_samples"],
                pre_specified=("TRUE" if r["k"] == "9" else "FALSE"))
    for r in read(P["xen_cont"]):
        for m in ["spearman_median", "spearman_ci_low", "spearman_ci_high",
                  "frac_spearman_gt0", "median_diff_vs_k9"]:
            if r.get(m, "") == "":
                continue
            add(f"xenium_{m}", "xenium_continuous", m, r[m], r["n_pairs"],
                P["xen_cont"],
                "Xenium continuous concordance vs k; AUROC/five-class near chance",
                parameter=r["k"], pre_specified=("TRUE" if r["k"] == "9" else "FALSE"))
    for r in read(P["xen_grid"]):
        if r["k"] == "9" and r["threshold"] == "0.1":
            for m in ["class_accuracy_median", "class_kappa_median",
                      "auroc_median", "accuracy_minus_majority_median"]:
                add(f"xenium_grid_{m}", "performance_grid", m, r[m], r["n_pairs"],
                    P["xen_grid"],
                    "k=9, t=0.1 pre-specified grid cell; accuracy below majority baseline",
                    parameter="k=9;t=0.1", auroc_ci_low=r["auroc_ci_low"],
                    auroc_ci_high=r["auroc_ci_high"], pre_specified="TRUE")
    # balanced accuracy across the full k x t grid (median across 24 pairs);
    # the legend quotes the range 0.202-0.216 against five-class chance 0.20.
    for r in read(P["xen_grid"]):
        add("xenium_grid_balanced_accuracy_median", "performance_grid",
            "balanced_accuracy_median", r["balanced_accuracy_median"],
            r["n_pairs"], P["xen_grid"],
            "balanced accuracy (median across 24 pairs); five-class chance = 0.20",
            parameter=f"k={int(float(r['k']))};t={float(r['threshold']):g}",
            pre_specified=("TRUE" if r["k"] == "9" and r["threshold"] == "0.1"
                           else "FALSE"))
    for r in read(P["density"]):
        for m in ["pair_pearson_median_k15", "majority_change_3c_t0.2"]:
            add(f"density_{m}", "cell_density", m, r[m], 1007, P["density"],
                "cell-density quartile; no clear performance gain with density",
                parameter=r["density_quartile"], pre_specified="FALSE")
    for r in read(P["wasserstein"]):
        for m in ["median_concordance", "q25", "q75"]:
            add(f"wasserstein_{m}", "wasserstein", m, r[m], r["n_pairs"],
                P["wasserstein"],
                "Wasserstein pilot; failed noise gate; do not claim equivalence",
                parameter=r["k"], pre_specified="FALSE")
    write_csv(os.path.join(OUT, "Fig3_I_threshold_sensitivity.csv"), rows)


ROOT_R1_4 = "/path/to/histoviriomics/analysis"

if __name__ == "__main__":
    fig3_a()
    fig3_b()
    fig3_c()
    fig3_d()
    fig3_e()
    fig3_f()
    fig3_f_roi()
    fig3_g()
    fig3_h()
    fig3_i()
