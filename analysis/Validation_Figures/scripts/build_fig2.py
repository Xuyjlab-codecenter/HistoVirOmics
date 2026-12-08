#!/usr/bin/env python3
"""Build Figure 2 (protein) source CSVs."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sd_common import (OUT, P, R, bin_centres, fnum, med, read, write_csv)

FIG = "F2"


def fig2_a():
    d = read(P["protein_metrics"])
    morph = {r["protein"]: r for r in read(P["protein_morph"])}
    met = ["spearman", "pearson", "accuracy", "sensitivity", "specificity",
           "precision", "f1", "pas", "rank_pas", "auroc", "auprc", "measured_mean"]
    rows = []
    for r in d:
        pr = r["protein"]
        for m in met:
            rows.append(R(
                figure=FIG, panel="A", unit_type="protein", unit_id=pr,
                unit_label=pr, group="protein_channel", metric=m, value=r[m],
                n=r["n_spots"], status="validated",
                source_file=P["protein_metrics"],
                note="top-quartile classification and PAS vs measured protein; 22 comparable channels",
                spearman_morphology=morph.get(pr, {}).get("spearman", "NA"),
                source_file_morphology=P["protein_morph"],
            ))
    write_csv(os.path.join(OUT, "Fig2_A_protein_per_channel_metrics.csv"), rows)


def fig2_b():
    z = np.load(P["protein_npz"], allow_pickle=True)
    names = z["names"].astype(str)
    ni = {n: i for i, n in enumerate(names)}
    xy = z["xy"]
    yt = z["yt"]
    yp = z["yp"]
    rho = {r["protein"]: fnum(r["spearman"]) for r in read(P["protein_metrics"])}
    sel = ["CD45", "CD45RO", "PanCK", "CD4"]
    rows = []
    for pr in sel:
        j = ni[pr]
        a = yt[:, j].astype(float)
        b = yp[:, j].astype(float)
        za = (a - a.mean()) / (a.std() + 1e-12)
        zb = (b - b.mean()) / (b.std() + 1e-12)
        for i in range(len(xy)):
            rows.append(R(
                figure=FIG, panel="B", unit_type="protein", unit_id=pr,
                unit_label=pr, x=float(xy[i, 0]), y=float(xy[i, 1]),
                metric="spatial_z", value=float(zb[i]), n=16002,
                status="validated", source_file=P["protein_npz"],
                note="illustrative channel; z-scored separately per measured/predicted map",
                z_measured=float(za[i]), z_predicted=float(zb[i]),
                rho=rho.get(pr), spot_index=i,
            ))
    write_csv(os.path.join(OUT, "Fig2_B_protein_spatial_maps.csv"), rows)


def fig2_c_metrics():
    d = read(P["protein_de_metrics"])
    met = {"n_spots": "n_spots", "n_channels": "n_channels",
           "n_measured_sig": "n_measured_sig", "n_predicted_sig": "n_predicted_sig",
           "n_overlap_sig": "n_overlap", "jaccard": "jaccard",
           "precision": "precision", "recall": "recall", "f1": "f1",
           "logfc_spearman_z": "logfc_spearman_z",
           "logfc_spearman_raw": "logfc_spearman_raw",
           "logfc_pearson_z": "logfc_pearson_z",
           "sign_agreement_all": "sign_agreement_all",
           "direction_agreement_measured_sig": "direction_agreement",
           "direction_agreement_both_sig": "direction_agreement_both_sig"}
    rows = []
    for r in d:
        cl = r["cluster"]
        for col, m in met.items():
            rows.append(R(
                figure=FIG, panel="C", unit_type="cluster", unit_id=cl,
                unit_label=f"Cluster {cl}", group=cl, metric=m, value=r[col],
                n=r["n_spots"], status="exploratory",
                source_file=P["protein_de_metrics"],
                note="Wilcoxon cluster-vs-rest on channel z-scores; 22 channels; scale-sensitive",
            ))
    for m, col in [("logfc_spearman_z", "logfc_spearman_z"), ("f1", "f1"),
                   ("direction_agreement", "direction_agreement_measured_sig"),
                   ("jaccard", "jaccard"), ("precision", "precision"),
                   ("recall", "recall")]:
        rows.append(R(
            figure=FIG, panel="C", unit_type="cluster_summary",
            unit_id="All clusters", unit_label="All clusters (median)",
            group="summary", metric=m,
            value=med([fnum(r[col]) for r in d]), n=16002,
            status="exploratory", source_file=P["protein_de_metrics"],
            note="median of the four cluster-level values",
        ))
    write_csv(os.path.join(OUT, "Fig2_C_protein_DE_cluster_metrics.csv"), rows)


def fig2_c_logfc():
    d = read(P["protein_de_full"])
    rows = []
    for r in d:
        rows.append(R(
            figure=FIG, panel="C", unit_type="protein", unit_id=r["channel"],
            unit_label=r["channel"], group=r["cluster"], metric="logfc_z",
            value=r["predicted_logFC_z"], n=16002, status="exploratory",
            source_file=P["protein_de_full"],
            note="paired cluster-vs-rest logFC-z; q BH within cluster; sig=q<0.05 & |logFC_z|>0.25",
            cluster=r["cluster"], rosie_index=r["rosie_index"],
            official_name=r["official_name"],
            logfc_measured_z=r["measured_logFC_z"],
            logfc_predicted_z=r["predicted_logFC_z"],
            logfc_measured_raw=r["measured_logFC_raw"],
            logfc_predicted_raw=r["predicted_logFC_raw"],
            q_measured=r["measured_q"], q_predicted=r["predicted_q"],
            p_measured=r["measured_p"], p_predicted=r["predicted_p"],
            sig_measured=r["measured_sig"], sig_predicted=r["predicted_sig"],
            sign_concordant=r["sign_concordant"], both_sig=r["both_sig"],
        ))
    write_csv(os.path.join(OUT, "Fig2_C_protein_DE_logfc.csv"), rows)


def fig2_d():
    d = [r for r in read(P["regional"]) if r["modality"] == "Protein"]
    centres = bin_centres()
    met = ["accuracy", "sensitivity", "specificity", "f1", "pas"]
    rows = []
    for r in d:
        b = int(r["bin"])
        cx, cy = centres[b]
        for m in met:
            rows.append(R(
                figure=FIG, panel="D", unit_type="region",
                unit_id=f"y{r['y_region']}_x{r['x_region']}",
                unit_label=f"y{r['y_region']}_x{r['x_region']}", group="Protein",
                x=cx, y=cy, metric=m, value=r[m], n=r["n_spots"],
                status="exploratory", source_file=P["regional"],
                note="equal-area 4x4 grid; same global thresholds; x/y are mean spot coordinates in um",
                bin=b, y_region=r["y_region"], x_region=r["x_region"],
                n_units=r["n_units"],
            ))
    write_csv(os.path.join(OUT, "Fig2_D_regional_protein_metrics.csv"), rows)


def fig2_e():
    d = [r for r in read(P["pp_cox"]) if r["analysis_id"] in ("primary_0.7", "primary_0.5")]
    cidx = {(r["analysis_id"], r["panel"], r["threshold"]): r for r in read(P["pp_cindex"])}
    cov = {(r["panel"], r["threshold"]): r for r in read(P["pp_cindex_cov"])}
    rows = []
    for r in d:
        panel = r["panel"]
        th = r["threshold"]
        is_ph5 = panel.startswith("PH5")
        status = "exploratory" if is_ph5 else "not_supported"
        ca = cidx.get((r["analysis_id"], panel, th), {})
        cs = cidx.get((r["analysis_id"] + "_score_only", panel, th), {})
        cc = cov.get((panel, th), {})
        note = ("no PH1-PH6 panel survives BH; PH5 epithelial is fragile nominal only "
                "(unweighted HR 1.031, p=0.562 at 0.7)" if is_ph5 else
                "no PH1-PH6 panel survives BH at 0.7 or 0.5")
        rows.append(R(
            figure=FIG, panel="E", unit_type="panel", unit_id=f"{panel}_{th}",
            unit_label=f"{panel} ({th})", group=panel, metric="hr",
            value=r["hr"], ci_low=r["ci_low"], ci_high=r["ci_high"],
            n=r["n"], status=status, source_file=P["pp_cox"] + ";" + P["pp_cindex"],
            note=note, threshold=th, model=r["model"], weighting=r["weighting"],
            p_value=r["p"], q_bh=r["q_bh"], bh_family=r["bh_family"],
            events=r["events"], direction_status=r["direction_status"],
            cindex_adjusted=ca.get("cindex", "NA"),
            cindex_adjusted_low=ca.get("boot_low", "NA"),
            cindex_adjusted_high=ca.get("boot_high", "NA"),
            cindex_score_only=cs.get("cindex", "NA"),
            cindex_score_only_low=cs.get("boot_low", "NA"),
            cindex_score_only_high=cs.get("boot_high", "NA"),
            cindex_covariate_only=cc.get("cindex", "NA"),
        ))
    write_csv(os.path.join(OUT, "Fig2_E_protein_panel_cox.csv"), rows)


def fig2_f():
    d = read(P["per_channel"])
    rows = []
    for r in d:
        rows.append(R(
            figure=FIG, panel="F", unit_type="protein_channel",
            unit_id=f"{r['channel']}_{r['threshold']}",
            unit_label=r["channel"], group=r["panel_label"], metric="hr",
            value=r["hr"], ci_low=r["ci_low"], ci_high=r["ci_high"],
            n=r["n"], status="exploratory", source_file=P["per_channel"],
            note="BH across 22 channels within threshold; PanCK 0.5 is the only BH-significant result and is threshold-dependent",
            channel=r["channel"], threshold=r["threshold"], protein_panel=r["panel"],
            p_value=r["p"], q_global=r["bh_q_global"],
            bh_significant_global=r["bh_significant_global"],
            bh_family_n=r["bh_family_n"],
            direction_status=r["direction_status"],
            events=r["events"], cindex_weighted=r["cindex_weighted"],
            cindex_low=r["cindex_boot_low"], cindex_high=r["cindex_boot_high"],
            p_unweighted=r["p_unweighted"], hr_unweighted=r["hr_unweighted"],
            ci_low_unweighted=r["ci_low_unweighted"],
            ci_high_unweighted=r["ci_high_unweighted"],
            result_category=r["result_category"],
        ))
    write_csv(os.path.join(OUT, "Fig2_F_per_channel_cox.csv"), rows)


def fig2_g():
    d = read(P["remaining"])
    rows = []
    for r in d:
        tech = r["channel"] == "DAPI"
        rows.append(R(
            figure=FIG, panel="G", unit_type="protein_channel",
            unit_id=r["channel"], unit_label=r["channel"], group=r["category"],
            metric="hr", value=r["hr"], ci_low=r["ci_low"], ci_high=r["ci_high"],
            n=r["n"], status="exploratory",
            source_file=P["remaining"],
            note=("DAPI is a technical channel; outside the 27-channel BH family"
                  if tech else
                  "TP63/BCL2 are BH-significant at 0.7 but not robust to weighting; CD79a direction-inconsistent"),
            threshold=r["threshold"], category=r["category"],
            p_value=r["p"], q_global=r["bh_q_global"],
            bh_significant_global=r["bh_significant_global"],
            in_biological_BH=r["in_biological_BH"],
            bh_family=r["bh_family"], bh_family_m=r["bh_family_m"],
            direction_status=r["direction_status_report"],
            events=r["events"], p_unweighted=r["p_unweighted"],
            hr_unweighted=r["hr_unweighted"],
            ci_low_unweighted=r["ci_low_unweighted"],
            ci_high_unweighted=r["ci_high_unweighted"],
            technical=("TRUE" if tech else "FALSE"),
        ))
    write_csv(os.path.join(OUT, "Fig2_G_remaining_channels_cox.csv"), rows)


def fig2_h():
    cox = {r["analysis_id"]: r for r in read(P["ph7_cox"])}
    rppa = {r["analysis_id"]: r for r in read(P["pp_cox"])
            if r["analysis_id"] == "rppa_primary_adjusted"}
    rr = read(P["ph7_rppa"])
    rows = []
    for aid, note in [("primary_0.7", "PH7 primary at threshold 0.7"),
                      ("primary_0.5", "PH7 sensitivity at threshold 0.5"),
                      ("unweighted_cox_0.7", "PH7 unweighted sensitivity at threshold 0.7")]:
        r = cox[aid]
        rows.append(R(
            figure=FIG, panel="H", unit_type="score", unit_id=f"PH7_{r['threshold']}_{aid}",
            unit_label="PH7 RPPA-matched score", group="PH7", metric="hr",
            value=r["hr"], ci_low=r["ci_low"], ci_high=r["ci_high"], n=r["n"],
            status="not_supported", source_file=P["ph7_cox"], note=note,
            threshold=r["threshold"], model=r["model"], weighting=r["weighting"],
            p_value=r["p"], events=r["events"], direction_status=r["direction_status"],
        ))
    r = rppa["rppa_primary_adjusted"]
    rows.append(R(
        figure=FIG, panel="H", unit_type="score", unit_id="RPPA_immune_hot",
        unit_label="Measured RPPA immune-hot (partial control)", group="RPPA",
        metric="hr", value=r["hr"], ci_low=r["ci_low"], ci_high=r["ci_high"],
        n=r["n"], status="exploratory", source_file=P["pp_cox"],
        note="measured-protein partial positive control; three-channel score; does not validate PH7",
        threshold="NA", model=r["model"], weighting=r["weighting"],
        p_value=r["p"], events=r["events"], direction_status=r["direction_status"],
    ))
    for r in rr:
        rows.append(R(
            figure=FIG, panel="H", unit_type="pair",
            unit_id=f"PH7|{r['rppa_score']}|{r['threshold']}",
            unit_label=f"PH7 vs {r['rppa_score']}", group="PH7-RPPA",
            metric="spearman", value=r["spearman_rho"], n=r["n_overlap"],
            status="exploratory", source_file=P["ph7_rppa"],
            note="descriptive correlation in overlapping cases only; not a validation test",
            threshold=r["threshold"], rppa_score=r["rppa_score"],
            p_value=r["p"], events_overlap=r["events_overlap"],
            direction=r["direction"],
        ))
    write_csv(os.path.join(OUT, "Fig2_H_PH7_RPPA.csv"), rows)


def fig2_i():
    off = {r["protein"]: r for r in read(P["protein_metrics"])}
    reg = [r for r in read(P["regional"]) if r["modality"] == "Protein"]
    pp = read(P["pp_cox"])
    pch = read(P["per_channel"])
    rem = read(P["remaining"])
    pdm = read(P["protein_de_metrics"])
    ph7 = {r["analysis_id"]: r for r in read(P["ph7_cox"])}
    rppa = [r for r in pp if r["analysis_id"] == "rppa_primary_adjusted"][0]
    rows = []
    rows.append(R(
        figure=FIG, panel="I", unit_type="analysis", unit_id="per_channel_abundance",
        unit_label="Per-channel abundance", group="abundance", metric="spearman_median",
        value=med([fnum(r["spearman"]) for r in off.values()]), n=len(off),
        status="validated", source_file=P["protein_metrics"],
        note="22 comparable channels; median Spearman rho",
        evidence_type="per-channel abundance", n_units="22 channels",
    ))
    illust = ["CD45", "CD45RO", "PanCK", "CD4"]
    rows.append(R(
        figure=FIG, panel="I", unit_type="analysis", unit_id="spatial_maps",
        unit_label="Representative spatial maps", group="spatial", metric="spearman_min",
        value=min(fnum(off[p]["spearman"]) for p in illust), n=len(illust),
        status="validated", source_file=P["protein_npz"] + ";" + P["protein_metrics"],
        note="CD45 0.574, CD45RO 0.512, PanCK 0.461, CD4 0.458",
        evidence_type="spatial maps", n_units="4 illustrative channels",
    ))
    rows.append(R(
        figure=FIG, panel="I", unit_type="analysis", unit_id="cluster_DE",
        unit_label="Cluster DE", group="DE", metric="logfc_spearman_z",
        value=med([fnum(r["logfc_spearman_z"]) for r in pdm]), n=len(pdm),
        status="exploratory", source_file=P["protein_de_metrics"],
        note="direction agreement 0.810; F1 0.686; 22 channels only",
        evidence_type="cluster DE", n_units="22 channels x 4 clusters",
    ))
    rows.append(R(
        figure=FIG, panel="I", unit_type="analysis", unit_id="regional",
        unit_label="Regional grid", group="regional", metric="sensitivity_min",
        value=min(fnum(r["sensitivity"]) for r in reg), n=len(reg),
        status="exploratory", source_file=P["regional"],
        note="left-edge sensitivity 0.04 while specificity remains high",
        evidence_type="regional", n_units="16 bins",
    ))
    prim = [r for r in pp if r["analysis_id"] in ("primary_0.7", "primary_0.5")]
    rows.append(R(
        figure=FIG, panel="I", unit_type="analysis", unit_id="PH1_PH6",
        unit_label="PH1-PH6 compartment panels", group="clinical",
        metric="q_bh_min", value=min(fnum(r["q_bh"]) for r in prim), n=len(prim),
        status="not_supported", source_file=P["pp_cox"],
        note="no panel BH-significant at 0.7 or 0.5; PH5 exploratory",
        evidence_type="compartment panels", n_units="6 panels x 2 thresholds",
    ))
    rows.append(R(
        figure=FIG, panel="I", unit_type="analysis", unit_id="per_channel_screen",
        unit_label="Per-channel screen", group="clinical", metric="q_bh_min",
        value=min(fnum(r["bh_q_global"]) for r in pch), n=len(pch),
        status="exploratory", source_file=P["per_channel"],
        note="PanCK at 0.5 is the only BH-significant result; threshold-dependent",
        evidence_type="per-channel screen", n_units="22 channels x 2 thresholds",
    ))
    bio = [r for r in rem if r["in_biological_BH"] == "TRUE"]
    rows.append(R(
        figure=FIG, panel="I", unit_type="analysis", unit_id="remaining_channels",
        unit_label="Remaining channels", group="clinical", metric="q_bh_min",
        value=min(fnum(r["bh_q_global"]) for r in bio), n=len(bio),
        status="exploratory", source_file=P["remaining"],
        note="TP63/BCL2 BH-significant at 0.7 but not robust to weighting; DAPI technical",
        evidence_type="remaining channels", n_units="28 channels (27 biological)",
    ))
    rows.append(R(
        figure=FIG, panel="I", unit_type="analysis", unit_id="PH7",
        unit_label="PH7 RPPA-matched score", group="clinical", metric="hr",
        value=ph7["primary_0.7"]["hr"], n=ph7["primary_0.7"]["n"],
        status="not_supported", source_file=P["ph7_cox"],
        note="HR 1.017 (0.713-1.452), p=0.924",
        evidence_type="PH7", n_units="1 score",
    ))
    rows.append(R(
        figure=FIG, panel="I", unit_type="analysis", unit_id="RPPA_control",
        unit_label="Measured RPPA immune-hot control", group="clinical", metric="hr",
        value=rppa["hr"], n=rppa["n"], status="exploratory", source_file=P["pp_cox"],
        note="partial positive control only; does not validate PH7",
        evidence_type="RPPA control", n_units="843 cases",
    ))
    write_csv(os.path.join(OUT, "Fig2_I_protein_status_summary.csv"), rows)


if __name__ == "__main__":
    fig2_a()
    fig2_b()
    fig2_c_metrics()
    fig2_c_logfc()
    fig2_d()
    fig2_e()
    fig2_f()
    fig2_g()
    fig2_h()
    fig2_i()
