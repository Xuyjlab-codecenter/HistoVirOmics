#!/usr/bin/env python3
"""Build Figure 1 (gene / RNA / target / DEG / pathway) source CSVs."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sd_common import (OUT, P, R, bin_centres, fnum, med, read, write_csv)

FIG = "F1"
SRC = {
    "A": P["gene_metrics"] + ";" + P["rna_emp_p"],
    "B": P["rna_group"],
    "C": P["rna_npz"],
    "D": P["atera_multi"],
    "E": P["rna_de_metrics"],
    "E2": P["rna_de_full"],
    "F": P["path_breast"] + ";" + P["path_cervical"] + ";" + P["path_crc"],
    "G": P["target_conc"],
    "H": P["regional"],
}

# gene classes exactly as in R1.1 scripts/07_stats_tables.py
CLS = {
    "Vascular": ["PECAM1", "VWF", "CD93", "CLEC14A", "ADGRL4", "PDGFRB", "THBS2"],
    "Immune": ["PTPRC", "CD3E", "CD3D", "CD2", "CD8A", "CD4", "MS4A1", "CD79A",
               "CD68", "CD163", "CD14", "ITGAX", "GZMB", "PDCD1", "CD274",
               "LAG3", "VSIR", "HLA-DRA", "HLA-DRB1", "CD38", "CD40", "ICOS",
               "TIGIT", "FOXP3"],
    "Stromal/ECM": ["VIM", "VCAN", "CAV1", "COL4A1", "COL4A2", "COL1A1",
                    "COL1A2", "FN1", "SPARC", "LGALS3"],
}
GENE2CLS = {}
for _c, _genes in CLS.items():
    for _g in _genes:
        GENE2CLS[_g] = _c


def fig1_a():
    d = read(P["gene_metrics"])
    emp = {r["gene"]: r for r in read(P["rna_emp_p"])}
    met = ["spearman", "pearson", "accuracy", "sensitivity", "specificity",
           "precision", "f1", "pas", "rank_pas", "auroc", "auprc",
           "det_auroc", "det_f1", "measured_mean_logcpm",
           "measured_detection_frac"]
    rows = []
    for r in d:
        g = r["gene"]
        gcls = GENE2CLS.get(g, "Other")
        for m in met:
            e = emp.get(g, {})
            rows.append(R(
                figure=FIG, panel="A", unit_type="gene", unit_id=g, unit_label=g,
                group=gcls, metric=m, value=r[m],
                n=r["n_spots"], status="validated", source_file=SRC["A"],
                note=("per-gene five-metric set against measured top quartile; "
                      "permutation null 100x; q_bh BH across 324 genes"
                      if m == "spearman" else
                      "PAS = fraction of spots with |z_pred - z_meas| > 2"
                      if m == "pas" else
                      "per-gene metric against measured reference"),
                q_bh=(e.get("q_bh", "NA") if m == "spearman" else "NA"),
                p_value=(e.get("p_emp", "NA") if m == "spearman" else "NA"),
                gene_class=gcls,
                measured_mean_logcpm=r["measured_mean_logcpm"],
                measured_detection_frac=r["measured_detection_frac"],
            ))
    write_csv(os.path.join(OUT, "Fig1_A_RNA_per_gene_metrics.csv"), rows)


def fig1_b():
    d = read(P["rna_group"])
    met = {"spearman_median": "spearman", "pearson_median": "pearson",
           "auroc_median": "auroc", "f1_median": "f1",
           "accuracy_median": "accuracy", "sensitivity_median": "sensitivity",
           "specificity_median": "specificity", "pas_median": "pas",
           "det_auroc_median": "det_auroc", "det_f1_median": "det_f1"}
    rows = []
    for r in d:
        grp = r["group"]
        is_stromal = grp == "Stromal/ECM"
        for col, m in met.items():
            rows.append(R(
                figure=FIG, panel="B", unit_type="gene_class", unit_id=grp,
                unit_label=grp, group=grp, metric=m, value=r[col],
                n=r["n_genes"],
                status=("not_supported" if is_stromal else "validated"),
                source_file=SRC["B"],
                note=("only 3 stromal/ECM genes; median rho = -0.230; do not build a biological story"
                      if is_stromal else
                      "median across genes in class/expression stratum"),
                n_genes=r["n_genes"],
            ))
    write_csv(os.path.join(OUT, "Fig1_B_RNA_class_summary.csv"), rows)


def fig1_c():
    z = np.load(P["rna_npz"], allow_pickle=True)
    genes = z["genes"].astype(str)
    gi = {g: i for i, g in enumerate(genes)}
    xy = z["xy"]
    yt = z["y_true"]
    yp = z["y_pred"]
    rho = {r["gene"]: fnum(r["spearman"]) for r in read(P["gene_metrics"])}
    sel = ["CD93", "PECAM1", "VWF", "CD3E"]
    rows = []
    for g in sel:
        j = gi[g]
        a = yt[:, j].astype(float)
        b = yp[:, j].astype(float)
        za = (a - a.mean()) / (a.std() + 1e-12)
        zb = (b - b.mean()) / (b.std() + 1e-12)
        for i in range(len(xy)):
            rows.append(R(
                figure=FIG, panel="C", unit_type="gene", unit_id=g, unit_label=g,
                x=float(xy[i, 0]), y=float(xy[i, 1]), metric="spatial_z",
                value=float(zb[i]), n=16002, status="validated",
                source_file=SRC["C"],
                note="illustrative gene; z-scored separately per measured/predicted map",
                z_measured=float(za[i]), z_predicted=float(zb[i]),
                rho=rho.get(g), spot_index=i,
            ))
    write_csv(os.path.join(OUT, "Fig1_C_RNA_spatial_maps.csv"), rows)


def fig1_d():
    d = read(P["atera_multi"])
    met = ["spearman", "accuracy", "sensitivity", "specificity", "f1", "pas", "auroc"]
    rows = []
    for r in d:
        sample = r["sample"]
        subset = r["subset"]
        if sample == "Kidney":
            status = "validated"
            note = "Xenium kidney matched RNA; same 16,002 spots"
        elif subset == "top-100 var":
            status = "validated"
            note = "Atera RNA-only; one sample per cancer; never pool cancers"
        else:
            status = "exploratory"
            note = ("Atera RNA-only; one sample per cancer; all-gene CRC is exploratory"
                    if sample == "CRC" else
                    "Atera RNA-only; one sample per cancer; never pool cancers")
        for m in met:
            rows.append(R(
                figure=FIG, panel="D", unit_type="sample_subset",
                unit_id=f"{sample}|{subset}", unit_label=f"{sample} {subset}",
                group=sample, metric=m, value=r[m], n=r["n_genes"],
                status=status, source_file=SRC["D"], note=note,
                sample=sample, subset=subset, n_genes=r["n_genes"],
            ))
    write_csv(os.path.join(OUT, "Fig1_D_RNA_cross_sample.csv"), rows)


def fig1_e_metrics():
    d = read(P["rna_de_metrics"])
    met = {"n_spots": "n_spots", "n_genes": "n_genes",
           "n_measured_sig": "n_measured_sig", "n_predicted_sig": "n_predicted_sig",
           "n_overlap_sig": "n_overlap", "jaccard": "jaccard",
           "precision": "precision", "recall": "recall", "f1": "f1",
           "logfc_spearman": "logfc_spearman", "logfc_pearson": "logfc_pearson",
           "sign_agreement_all": "sign_agreement_all",
           "direction_agreement_measured_sig": "direction_agreement",
           "direction_agreement_both_sig": "direction_agreement_both_sig"}
    rows = []
    for r in d:
        cl = r["cluster"]
        for col, m in met.items():
            rows.append(R(
                figure=FIG, panel="E", unit_type="cluster", unit_id=cl,
                unit_label=f"Cluster {cl}", group=cl, metric=m, value=r[col],
                n=r["n_spots"], status="validated", source_file=SRC["E"],
                note="Wilcoxon cluster-vs-rest; q<0.05 and |logFC|>0.25; single section",
            ))
    # aggregate medians used in the caption
    for m, col, val in [
        ("logfc_spearman", "logfc_spearman", med([fnum(r["logfc_spearman"]) for r in d])),
        ("f1", "f1", med([fnum(r["f1"]) for r in d])),
        ("direction_agreement", "direction_agreement_measured_sig",
         med([fnum(r["direction_agreement_measured_sig"]) for r in d])),
        ("jaccard", "jaccard", med([fnum(r["jaccard"]) for r in d])),
        ("precision", "precision", med([fnum(r["precision"]) for r in d])),
        ("recall", "recall", med([fnum(r["recall"]) for r in d])),
    ]:
        rows.append(R(
            figure=FIG, panel="E", unit_type="cluster_summary",
            unit_id="All clusters", unit_label="All clusters (median)",
            group="summary", metric=m, value=val, n=16002, status="validated",
            source_file=SRC["E"], note="median of the four cluster-level values",
        ))
    write_csv(os.path.join(OUT, "Fig1_E_RNA_DE_cluster_metrics.csv"), rows)


def fig1_e_logfc():
    d = read(P["rna_de_full"])
    rows = []
    for r in d:
        rows.append(R(
            figure=FIG, panel="E", unit_type="gene", unit_id=r["gene"],
            unit_label=r["gene"], group=r["cluster"], metric="logfc",
            value=r["predicted_logFC"], n=16002, status="validated",
            source_file=SRC["E2"],
            note="paired cluster-vs-rest logFC; q BH within cluster; sig=q<0.05 & |logFC|>0.25",
            cluster=r["cluster"], logfc_measured=r["measured_logFC"],
            logfc_predicted=r["predicted_logFC"], q_measured=r["measured_q"],
            q_predicted=r["predicted_q"], p_measured=r["measured_p"],
            p_predicted=r["predicted_p"], sig_measured=r["measured_sig"],
            sig_predicted=r["predicted_sig"], sign_concordant=r["sign_concordant"],
            both_sig=r["both_sig"], measured_detection_frac=r["measured_detection_frac"],
        ))
    write_csv(os.path.join(OUT, "Fig1_E_RNA_DE_logfc.csv"), rows)


def fig1_f():
    files = [("Breast", P["path_breast"]), ("Cervical", P["path_cervical"]),
             ("CRC", P["path_crc"])]
    rows = []
    for label, path in files:
        rr = read(path)
        measurable = [r for r in rr if r["measurable"] == "True"]
        measurable.sort(key=lambda r: -(fnum(r["spearman"]) or -9))
        rank = {r["pathway"]: i + 1 for i, r in enumerate(measurable)}
        for r in rr:
            rk = rank.get(r["pathway"])
            rows.append(R(
                figure=FIG, panel="F", unit_type="pathway", unit_id=f"{label}|{r['pathway']}",
                unit_label=r["pathway"], group=label, metric="spearman",
                value=r["spearman"], ci_low=r["spearman_ci_lo"],
                ci_high=r["spearman_ci_hi"], n=r["n_spots"],
                status="exploratory", source_file=path,
                note="AUCell top 5%, equal gene weights; one sample per cancer; cancers never pooled",
                cancer=label, measurable=r["measurable"],
                n_overlap_genes=r["n_overlap_genes"], n_genes_gmt=r["n_genes_gmt"],
                pearson=r["pearson"], icc_2_1=r["icc_2_1"],
                calib_slope=r["calib_slope"], calib_intercept=r["calib_intercept"],
                resid_sd_calib=r["resid_sd_calib"],
                measured_mean=r["measured_mean"], measured_sd=r["measured_sd"],
                predicted_mean=r["predicted_mean"], predicted_sd=r["predicted_sd"],
                rank_within_cancer=(rk if rk is not None else "NA"),
                top3=("TRUE" if rk is not None and rk <= 3 else "FALSE"),
            ))
    write_csv(os.path.join(OUT, "Fig1_F_pathway_metrics.csv"), rows)


def fig1_g():
    d = read(P["target_conc"])
    pred = {r["target"]: r for r in read(P["target_pred"])}
    bulk = {r["target"]: r for r in read(P["target_bulk"])}
    rows = []
    for r in d:
        t = r["target"]
        pr = pred.get(t, {})
        br = bulk.get(t, {})
        is_pik = t == "PIK3CA"
        if is_pik:
            status = "exploratory"
            note = "bulk positive control only; not cross-modality replication"
        else:
            status = "not_supported"
            note = "predicted target ranking not supported; no predicted target BH-significant"
        if r.get("predicted_estimable") != "yes":
            note = "target not estimable in predicted panel; retained for completeness"
        rows.append(R(
            figure=FIG, panel="G", unit_type="target", unit_id=t, unit_label=t,
            group=r["category"], metric="predicted_hr", value=r["predicted_hr"],
            ci_low=pr.get("ci_low", "NA"), ci_high=pr.get("ci_high", "NA"),
            n=r["n_predicted"], status=status,
            source_file=SRC["G"] + ";" + P["target_pred"] + ";" + P["target_bulk"],
            note=note,
            predicted_hr=r["predicted_hr"], predicted_q=r["predicted_q"],
            predicted_ci_low=pr.get("ci_low", "NA"),
            predicted_ci_high=pr.get("ci_high", "NA"),
            bulk_hr=r["bulk_hr"], bulk_q=r["bulk_q"],
            bulk_ci_low=br.get("ci_low", "NA"), bulk_ci_high=br.get("ci_high", "NA"),
            bulk_n_cox=br.get("n", "NA"), bulk_events=br.get("events", "NA"),
            spearman_rho=r["spearman_rho"], rho_ci_low=r["ci_low"],
            rho_ci_high=r["ci_high"], rho_p_value=r["p_value"],
            concordance_flag=r["concordance_flag"],
            concordance_description=r["concordance_description"],
            predicted_estimable=r["predicted_estimable"],
            predicted_bh_significant=r["predicted_bh_significant"],
            bulk_bh_significant=r["bulk_bh_significant"],
            direction_agree=r["direction_agree"], n_bulk=r["n_bulk"],
        ))
    write_csv(os.path.join(OUT, "Fig1_G_drug_target_concordance.csv"), rows)


def fig1_h():
    d = [r for r in read(P["regional"]) if r["modality"] == "RNA"]
    centres = bin_centres()
    met = ["accuracy", "sensitivity", "specificity", "f1", "pas"]
    rows = []
    for r in d:
        b = int(r["bin"])
        cx, cy = centres[b]
        for m in met:
            rows.append(R(
                figure=FIG, panel="H", unit_type="region", unit_id=f"y{r['y_region']}_x{r['x_region']}",
                unit_label=f"y{r['y_region']}_x{r['x_region']}", group="RNA",
                x=cx, y=cy, metric=m, value=r[m], n=r["n_spots"],
                status="exploratory", source_file=SRC["H"],
                note="equal-area 4x4 grid; same global thresholds; x/y are mean spot coordinates in um",
                bin=b, y_region=r["y_region"], x_region=r["x_region"],
                n_units=r["n_units"],
            ))
    write_csv(os.path.join(OUT, "Fig1_H_regional_RNA_metrics.csv"), rows)


if __name__ == "__main__":
    fig1_a()
    fig1_b()
    fig1_c()
    fig1_d()
    fig1_e_metrics()
    fig1_e_logfc()
    fig1_f()
    fig1_g()
    fig1_h()
