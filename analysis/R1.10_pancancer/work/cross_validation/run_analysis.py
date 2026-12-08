#!/usr/bin/env python3
"""Cross-cancer predicted-vs-bulk concordance for the R1.10 80-slide cohort.

Predicted RNA  : median over all STPath spots per gene, per slide.
Predicted prot.: median over all ROSIE patches per channel, per slide.
Reference      : bulk RNA log2(TPM+1) and TCGA RPPA (log2 normalized).

This is cross-modal bulk concordance, NOT spatial validation.
"""

import gc
import hashlib
import json
import os
import sys
import time
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

BASE = "/path/to/histoviriomics/analysis/R1.10_pancancer"
OUT = os.path.join(BASE, "analysis")
WORK = os.path.join(BASE, "work", "cross_validation")
CACHE = os.path.join(WORK, "predicted_slide_medians.npz")
os.makedirs(OUT, exist_ok=True)
os.makedirs(WORK, exist_ok=True)

CANCER_ORDER = ["BRCA", "COAD", "KIRC", "LGG", "LUAD", "SKCM", "STAD", "UCEC"]
CLASS_ORDER = ["Epithelial", "Immune", "Vascular", "Stromal", "Proliferation", "Other"]
QUART_ORDER = ["Q1", "Q2", "Q3", "Q4"]

# The 11 ROSIE channels whose names match RPPA peptide targets exactly
# (case-insensitive), the established pilot overlap.
PROTEIN_CHANNELS = ["ATM", "BCL2", "CD20", "CD31", "CD38", "CD4",
                    "CD44", "CD45", "GATA3", "PCNA", "PDL1"]
# 7 of those measured in all 80 RPPA samples (sensitivity profile).
PROTEIN_CHANNELS_COMPLETE = ["ATM", "BCL2", "CD20", "CD31", "GATA3", "PCNA", "PDL1"]

# ----------------------------------------------------------------------------
# Curated cell-compartment marker panels.  Genes are assigned exclusively with
# priority Epithelial > Immune > Vascular > Stromal > Proliferation > Other.
# ----------------------------------------------------------------------------
MARKERS = {
    "Epithelial": """
        EPCAM KRT8 KRT18 KRT19 KRT7 KRT5 KRT14 KRT13 KRT17 KRT6A KRT6B KRT15
        KRT80 KRT23 KRT20 KRT81 KRT4 KRT78 KRT79 KRT16 CDH1 CLDN3 CLDN4 CLDN7
        OCLN TJP1 TJP2 MUC1 MUC5AC MUC5B MUC6 MUC2 TFF1 TFF2 TFF3 PIGR ELF3
        ESRP1 ESRP2 GRHL1 GRHL2 IRF6 SFN DSP JUP PKP1 PKP3 DSG2 DSG3 LGALS4
        CEACAM5 CEACAM6 AGR2 FOXA1 GATA3 TP63 SOX2 CD24 PROM1 MUC16 MUC17
        KRT10 KRT9 KRT1 KRT2 KRT75 KRT6C KRT72 KRT73 KRT74 KRT3 KRT12
        CLDN6 CLDN10 CLDN15 CLDN16 CLDN18 CLDN23 MARVELD2 CRB3 PATJ
        EPCAM2 CDH3 PCDH1
    """,
    "Immune": """
        PTPRC CD3D CD3E CD3G CD2 CD4 CD8A CD8B TRAC TRBC1 TRBC2 LCK ZAP70 ITK
        IL7R CCR7 SELL CD27 CD28 ICOS CTLA4 PDCD1 LAG3 HAVCR2 TIGIT FOXP3
        IL2RA CD40LG CD19 MS4A1 CD79A CD79B IGHM IGHD IGHG1 IGKC JCHAIN MZB1
        CD14 LYZ CD68 CD163 CSF1R FCGR3A FCGR1A ITGAM ITGAX TLR2 TLR4 TLR8
        S100A8 S100A9 S100A12 C1QA C1QB C1QC HLA-DRA HLA-DRB1 HLA-DRB5
        HLA-DPA1 HLA-DPB1 CD74 CIITA NCR1 KLRD1 KLRF1 NKG7 GNLY GZMA GZMB
        GZMH PRF1 CXCL9 CXCL10 CXCL13 CCL5 CCL19 CCL21 IFNG IRF1 CD69 CD48
        CD52 CD53 CORO1A ARHGDIB PTPN22 CD96 CD226 SH2D1A CD244 SLAMF7
        TNFRSF17 TNFRSF13B TNFRSF13C CPA3 TPSAB1 TPSB2 FCER1A MS4A2
        CD1C CLEC9A CLEC10A LILRA4 LILRB4 CSF2RA CSF3R FCGR2A FCGR2B
        SELPLG CD300A
    """,
    "Vascular": """
        PECAM1 VWF CDH5 CLDN5 EGFL7 ESAM SOX17 SOX18 ERG FLT1 KDR FLT4 TEK
        TIE1 ANGPT1 ANGPT2 PLVAP RAMP2 RAMP3 GJA4 GJA5 EMCN PTPRB ROBO4 S1PR1
        ADGRL4 CLEC14A MMRN2 LDB2 NOTCH4 DLL4 HEY1 HEY2 EFNB2 NRP1 NRP2
        ACVRL1 ENG LAMA4 PDGFRB RGS5 CSPG4 NOTCH3 KCNJ8 ABCC9 MYH11 DES CNN1
        TAGLN LMOD1 MYOCD CAV1 SMTN HIGD1B COX4I2 ACTA2 MCAM LYVE1 PDPN
        FLI1 TAL1 GATA2 KLF2 KLF4
    """,
    "Stromal": """
        COL1A1 COL1A2 COL3A1 COL5A1 COL5A2 COL6A1 COL6A2 COL6A3 COL11A1
        COL12A1 COL14A1 COL15A1 COL16A1 COL8A1 COL8A2 COL10A1 COL13A1 COL21A1
        COL28A1 FN1 DCN LUM POSTN FAP THY1 PDGFRA SPARC SPARCL1 MMP2 MMP11
        MMP14 TIMP1 TIMP2 TIMP3 LOX LOXL1 LOXL2 TGFB1 TGFB2 TGFBR2 CCN2 CCN1
        CCN5 SFRP1 SFRP2 SFRP4 FBN1 ELN MFAP2 MFAP4 MFAP5 ASPN OGN PRELP FMOD
        KERA LAMA1 LAMB1 LAMC1 NID1 NID2 HSPG2 VCAN BGN CHI3L1 CTHRC1 ISLR
        PRRX1 TWIST1 SNAI2 ZEB1 MGP GSN CALD1 DPT LEPR CFD PLA2G2A MYL9
        PDLIM3 TGFB3 TGFBR1 ACVR1 CTGF SRPX2 INHBA FSTL1 GREM1
    """,
    "Proliferation": """
        MKI67 PCNA TOP2A MCM2 MCM3 MCM4 MCM5 MCM6 MCM7 CCNB1 CCNB2 CCNA2 CDK1
        CCNE1 CCNE2 E2F1 E2F2 E2F3 BUB1 BUB1B BUB3 MAD2L1 AURKA AURKB PLK1
        KIF11 KIF20A KIF23 CENPE CENPF CENPA NDC80 NUF2 SPC24 SPC25 TRIP13 RRM2
        TYMS TK1 SMC2 SMC4 NCAPG NCAPH ESPL1 POLA1 POLD1 POLE FEN1 LIG1 UBE2C
        UBE2S CDKN3 CKS1B CKS2 HMMR TPX2 DIAPH3 PRC1 ANLN KIF14 KIF15 KIF18A
        KIF2C KIF4A KNL1 ZWINT HJURP CDCA8 CDCA5 CDCA3 DLGAP5 MELK TTK BIRC5
        STMN1 NUSAP1 ASPM CEP55 ECT2 KIFC1 SGO1 SGO2 PTTG1 CDCA2 KIF18B
        DEPDC1 RAD51AP1 SPAG5 RACGAP1
    """,
}


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------
# 1. Per-slide predicted medians
# ----------------------------------------------------------------------------
def compute_slide_medians():
    if os.path.exists(CACHE):
        log(f"Using cached medians {CACHE}")
        z = np.load(CACHE, allow_pickle=True)
        return (z["slide_ids"].tolist(), z["projects"].tolist(),
                z["genes"].tolist(), z["rna_medians"], z["proteins"].tolist(),
                z["protein_medians"], z["n_spots"], z["n_patches"])

    cohort = pd.read_csv(os.path.join(BASE, "cohort", "cohort_80_adapter.csv"))
    qc = pd.read_csv(os.path.join(BASE, "work", "qc_verify_slides.csv"))
    order = {s: i for i, s in enumerate(cohort["slide_submitter_id"])}
    qc = qc.sort_values("slide_submitter_id", key=lambda x: x.map(order)).reset_index(drop=True)
    assert len(qc) == 80

    canonical_genes = None
    proteins = None
    slide_ids, projects = [], []
    rna_rows, prot_rows, n_spots, n_patches = [], [], [], []

    for i, r in qc.iterrows():
        sid = r.slide_submitter_id
        comp = int(r.comp_id)
        t0 = time.time()
        p = os.path.join(BASE, "stpath", "results", sid, f"comp{comp}",
                         "pred_gene_expression.npz")
        z = np.load(p, allow_pickle=True)
        genes = z["genes"]
        if canonical_genes is None:
            canonical_genes = genes.copy()
            med = np.median(z["X"], axis=0)
        elif not np.array_equal(genes, canonical_genes):
            # align by symbol (should not happen; QC says identical vocabulary)
            idx = pd.Index(canonical_genes).get_indexer(genes)
            if (idx < 0).any():
                raise RuntimeError(f"gene vocabulary mismatch on {sid}")
            X = np.empty((z["X"].shape[0], len(canonical_genes)), dtype=np.float32)
            X[:, idx] = z["X"]
            med = np.median(X, axis=0)
            del X
        else:
            med = np.median(z["X"], axis=0)
        rna_rows.append(med.astype(np.float32))
        nspots = int(z["X"].shape[0])
        n_spots.append(nspots)
        del z
        gc.collect()

        p = os.path.join(BASE, "rosie", "results", sid, f"comp{comp}",
                         "protein_predictions.npz")
        z = np.load(p, allow_pickle=True)
        prot = z["proteins"]
        if proteins is None:
            proteins = prot.copy()
        elif not np.array_equal(prot, proteins):
            raise RuntimeError(f"protein vocabulary mismatch on {sid}")
        prot_rows.append(np.median(z["X"], axis=0).astype(np.float32))
        n_patches.append(int(z["X"].shape[0]))
        del z
        gc.collect()

        slide_ids.append(sid)
        projects.append(r.project)
        log(f"{i+1:02d}/80 {sid} comp{comp} spots={nspots} "
            f"patches={n_patches[-1]} ({time.time()-t0:.1f}s)")

    rna_medians = np.vstack(rna_rows)
    protein_medians = np.vstack(prot_rows)
    np.savez_compressed(
        CACHE, slide_ids=np.array(slide_ids), projects=np.array(projects),
        genes=canonical_genes, rna_medians=rna_medians,
        proteins=proteins, protein_medians=protein_medians,
        n_spots=np.array(n_spots), n_patches=np.array(n_patches))
    return (slide_ids, projects, canonical_genes.tolist(), rna_medians,
            proteins.tolist(), protein_medians,
            np.array(n_spots), np.array(n_patches))


# ----------------------------------------------------------------------------
# 2. Correlation helpers
# ----------------------------------------------------------------------------
def spearman_vectors(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = len(x)
    if n < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan, np.nan, n
    rho, p = stats.spearmanr(x, y)
    return float(rho), float(p), n


def spearman_cols(A, B):
    """Spearman rho for every column of A (n x G) vs B (n x G)."""
    RA = stats.rankdata(A, axis=0).astype(np.float64)
    RB = stats.rankdata(B, axis=0).astype(np.float64)
    RA -= RA.mean(axis=0)
    RB -= RB.mean(axis=0)
    num = np.sum(RA * RB, axis=0)
    den = np.sqrt(np.sum(RA ** 2, axis=0) * np.sum(RB ** 2, axis=0))
    with np.errstate(invalid="ignore", divide="ignore"):
        rho = num / den
    rho[den == 0] = np.nan
    return rho


def rho_pvalue(rho, n):
    rho = np.asarray(rho, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        t = rho * np.sqrt((n - 2) / (1 - rho ** 2))
    p = 2 * stats.t.sf(np.abs(t), n - 2)
    p[np.abs(rho) == 1] = 0.0
    p[np.isnan(rho)] = np.nan
    return p


def bh_fdr(p):
    p = np.asarray(p, dtype=float)
    q = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    pv = p[ok]
    n = len(pv)
    if n == 0:
        return q
    order = np.argsort(pv)
    ranks = np.empty(n, dtype=int)
    ranks[order] = np.arange(1, n + 1)
    qv = pv * n / ranks
    qv_order = qv[order]
    qv_order = np.minimum.accumulate(qv_order[::-1])[::-1]
    qv = np.empty(n)
    qv[order] = np.minimum(qv_order, 1.0)
    q[ok] = qv
    return q


def summarize_rho(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return dict(n=0, median=np.nan, q1=np.nan, q3=np.nan,
                    mean=np.nan, min=np.nan, max=np.nan)
    return dict(n=len(x), median=float(np.median(x)),
                q1=float(np.percentile(x, 25)), q3=float(np.percentile(x, 75)),
                mean=float(np.mean(x)), min=float(np.min(x)), max=float(np.max(x)))


def main():
    t_start = time.time()
    log("Computing / loading per-slide predicted medians")
    (slide_ids, projects, genes, rna_med, proteins, prot_med,
     n_spots, n_patches) = compute_slide_medians()
    slide_ids = list(slide_ids)
    projects = list(projects)
    genes = list(genes)
    proteins = list(proteins)
    log(f"Predicted matrices: RNA {rna_med.shape}, protein {prot_med.shape}")
    pd.DataFrame(rna_med, index=slide_ids, columns=genes).rename_axis(
        "slide_submitter_id").to_csv(
        os.path.join(OUT, "predicted_rna_slide_medians.csv"))
    pd.DataFrame(prot_med, index=slide_ids, columns=proteins).rename_axis(
        "slide_submitter_id").to_csv(
        os.path.join(OUT, "predicted_protein_slide_medians.csv"))

    cohort = pd.read_csv(os.path.join(BASE, "cohort", "cohort_80_adapter.csv"))
    meta = pd.DataFrame({
        "slide_submitter_id": slide_ids,
        "project": projects,
    }).merge(cohort[["slide_submitter_id", "case_submitter_id", "project",
                     "organ"]], on=["slide_submitter_id", "project"],
            how="left", validate="one_to_one")
    assert meta["case_submitter_id"].notna().all()
    meta["cancer_type"] = meta["project"].str.replace("TCGA-", "", regex=False)
    meta["n_spots"] = n_spots
    meta["n_patches"] = n_patches
    assert meta["cancer_type"].isin(CANCER_ORDER).all()

    # ---------------- reference matrices ----------------
    bulk_df = pd.read_csv(os.path.join(BASE, "reference", "bulk_rna_80.csv"))
    rppa_df = pd.read_csv(os.path.join(BASE, "reference", "rppa_80.csv"))
    bulk = bulk_df.set_index("slide_submitter_id")
    rppa = rppa_df.set_index("slide_submitter_id")
    assert set(slide_ids) == set(bulk.index) == set(rppa.index)
    bulk = bulk.loc[slide_ids]
    rppa = rppa.loc[slide_ids]
    bulk_genes = bulk.columns[2:].tolist()  # drop case_submitter_id, project
    assert len(bulk_genes) == 59427

    # map slide order to pred rows
    sid_to_row = {s: i for i, s in enumerate(slide_ids)}

    # ---------------- RNA overlap ----------------
    overlap = [g for g in genes if g in set(bulk_genes)]
    log(f"RNA exact overlap: {len(overlap)} genes")
    gidx = np.array([genes.index(g) for g in overlap])
    bidx = np.array([bulk_genes.index(g) for g in overlap])
    P = rna_med[:, gidx]
    B = bulk.iloc[:, 2:].to_numpy(dtype=np.float64)[:, bidx]

    # alias-extended sensitivity set
    miss = pd.read_csv(os.path.join(BASE, "reference",
                                    "stpath_genes_missing_in_rna.csv"))
    alias = miss[(miss["present_in_rna_alias"] == 1)
                 & miss["alias_gene"].notna()].copy()
    alias = alias[alias["alias_gene"].isin(bulk_genes)
                  & ~alias["stpath_gene"].isin(overlap)]
    ext_genes_sp = list(alias["stpath_gene"])
    ext_genes_bulk = list(alias["alias_gene"])
    log(f"RNA alias-extended adds {len(ext_genes_sp)} genes "
        f"(total {len(overlap)+len(ext_genes_sp)})")
    gidx_ext = np.array([genes.index(g) for g in ext_genes_sp])
    bidx_ext = np.array([bulk_genes.index(g) for g in ext_genes_bulk])
    P_ext = np.hstack([P, rna_med[:, gidx_ext]])
    B_ext = np.hstack([B, bulk.iloc[:, 2:].to_numpy(dtype=np.float64)[:, bidx_ext]])

    # gene annotation (mean bulk expression, quartile)
    mean_bulk = B.mean(axis=0)
    qdf = pd.DataFrame({"gene": overlap, "mean_bulk_log2tpm": mean_bulk})
    qdf["expression_quartile"] = pd.qcut(
        qdf["mean_bulk_log2tpm"], 4, labels=QUART_ORDER, duplicates="drop")
    # exclusive class assignment
    assigned = {}
    for cls in CLASS_ORDER:
        if cls == "Other":
            continue
        for g in MARKERS[cls].split():
            if g not in assigned:
                assigned[g] = cls
    qdf["gene_class"] = qdf["gene"].map(assigned).fillna("Other")
    gene_ann = qdf.set_index("gene")

    # ---------------- RNA per-patient profile correlations ----------------
    rows = []
    for i, sid in enumerate(slide_ids):
        rho, p, n = spearman_vectors(P[i], B[i])
        rho_ext, _, _ = spearman_vectors(P_ext[i], B_ext[i])
        rows.append(dict(slide_submitter_id=sid,
                         case_submitter_id=meta.loc[i, "case_submitter_id"],
                         project=meta.loc[i, "project"],
                         cancer_type=meta.loc[i, "cancer_type"],
                         n_genes_exact=len(overlap),
                         spearman_rho=rho, p_value=p,
                         n_genes_alias_extended=len(overlap) + len(ext_genes_sp),
                         spearman_rho_alias_extended=rho_ext))
    rna_patient = pd.DataFrame(rows)
    rna_patient.to_csv(os.path.join(OUT, "rna_patient_profile_correlations.csv"),
                       index=False)

    rna_patient_by_cancer = {}
    for c in CANCER_ORDER:
        s = summarize_rho(rna_patient.loc[rna_patient.cancer_type == c,
                                          "spearman_rho"])
        s_ext = summarize_rho(rna_patient.loc[rna_patient.cancer_type == c,
                                              "spearman_rho_alias_extended"])
        s["median_alias_extended"] = s_ext["median"]
        rna_patient_by_cancer[c] = s

    # ---------------- RNA per-gene correlations within cancer ----------------
    log("Computing per-gene Spearman across 10 patients within each cancer")
    gene_frames = []
    for c in CANCER_ORDER:
        idx = np.where(meta["cancer_type"].values == c)[0]
        assert len(idx) == 10
        rho = spearman_cols(P[idx], B[idx])
        p = rho_pvalue(rho, len(idx))
        q = bh_fdr(p)
        df = pd.DataFrame({
            "cancer_type": c,
            "gene": overlap,
            "n_patients": len(idx),
            "spearman_rho": rho,
            "p_value": p,
            "fdr_bh": q,
            "mean_bulk_log2tpm": mean_bulk,
            "expression_quartile": qdf["expression_quartile"].astype(str).values,
            "gene_class": qdf["gene_class"].values,
        })
        gene_frames.append(df)
        log(f"  {c}: finite rho {np.isfinite(rho).sum()}/{len(rho)}, "
            f"median {np.nanmedian(rho):.3f}")
    rna_gene = pd.concat(gene_frames, ignore_index=True)
    rna_gene.to_csv(os.path.join(OUT, "rna_gene_correlations.csv"), index=False)

    # class and quartile summaries
    sum_rows = []
    for c in CANCER_ORDER:
        d = rna_gene[rna_gene.cancer_type == c]
        for cls in CLASS_ORDER:
            s = summarize_rho(d.loc[d.gene_class == cls, "spearman_rho"])
            sum_rows.append(dict(summary_type="gene_class", cancer_type=c,
                                 group=cls, n_genes_total=int((d.gene_class == cls).sum()),
                                 n_genes_finite=s["n"], median_rho=s["median"],
                                 q1_rho=s["q1"], q3_rho=s["q3"], mean_rho=s["mean"]))
        for qt in QUART_ORDER:
            s = summarize_rho(d.loc[d.expression_quartile == qt, "spearman_rho"])
            sum_rows.append(dict(summary_type="expression_quartile", cancer_type=c,
                                 group=qt,
                                 n_genes_total=int((d.expression_quartile == qt).sum()),
                                 n_genes_finite=s["n"], median_rho=s["median"],
                                 q1_rho=s["q1"], q3_rho=s["q3"], mean_rho=s["mean"]))
    rna_summary = pd.DataFrame(sum_rows)
    rna_summary.to_csv(os.path.join(OUT, "rna_class_summary.csv"), index=False)

    # gene annotation table (reproducibility)
    gene_ann_out = qdf.copy()
    gene_ann_out["in_stpath_overlap"] = 1
    gene_ann_out.to_csv(os.path.join(OUT, "rna_gene_class_annotation.csv"),
                        index=False)

    # ---------------- Protein ----------------
    log("Protein concordance")
    assert set(PROTEIN_CHANNELS) <= set(proteins)
    pidx = np.array([proteins.index(c) for c in PROTEIN_CHANNELS])
    pidx7 = np.array([proteins.index(c) for c in PROTEIN_CHANNELS_COMPLETE])
    Pp = prot_med[:, pidx]
    Pp7 = prot_med[:, pidx7]
    R = rppa[PROTEIN_CHANNELS].to_numpy(dtype=np.float64)
    R7 = rppa[PROTEIN_CHANNELS_COMPLETE].to_numpy(dtype=np.float64)

    rows = []
    for i, sid in enumerate(slide_ids):
        rho, p, n = spearman_vectors(Pp[i], R[i])
        rho7, p7, n7 = spearman_vectors(Pp7[i], R7[i])
        rows.append(dict(slide_submitter_id=sid,
                         case_submitter_id=meta.loc[i, "case_submitter_id"],
                         project=meta.loc[i, "project"],
                         cancer_type=meta.loc[i, "cancer_type"],
                         n_channels_available=n,
                         spearman_rho=rho, p_value=p,
                         n_channels_complete7=n7,
                         spearman_rho_complete7=rho7, p_value_complete7=p7))
    prot_patient = pd.DataFrame(rows)
    prot_patient.to_csv(os.path.join(OUT,
                                     "protein_patient_profile_correlations.csv"),
                        index=False)
    prot_patient_by_cancer = {}
    for c in CANCER_ORDER:
        d = prot_patient[prot_patient.cancer_type == c]
        s = summarize_rho(d["spearman_rho"])
        s7 = summarize_rho(d["spearman_rho_complete7"])
        s["median_complete7"] = s7["median"]
        prot_patient_by_cancer[c] = s

    # per-channel x cancer
    rows = []
    for c in CANCER_ORDER:
        idx = np.where(meta["cancer_type"].values == c)[0]
        for j, ch in enumerate(PROTEIN_CHANNELS):
            x = Pp[idx, j]
            y = R[idx, j]
            rho, p, n = spearman_vectors(x, y)
            rows.append(dict(cancer_type=c, channel=ch, n_patients=n,
                             spearman_rho=rho, p_value=p,
                             low_n=bool(n < 5)))
    prot_channel = pd.DataFrame(rows)
    prot_channel.to_csv(os.path.join(OUT, "protein_channel_correlations.csv"),
                        index=False)

    # ---------------- Figures ----------------
    log("Making figures")
    sns.set_theme(style="white", context="talk")
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "axes.linewidth": 1.0,
        "axes.spines.top": False, "axes.spines.right": False,
        "figure.dpi": 120, "savefig.dpi": 300, "savefig.bbox": "tight",
    })
    palette = dict(zip(CANCER_ORDER, sns.color_palette("colorblind", 8)))

    def boxplot(df, value, ylabel, title, fname, ylim=None):
        fig, ax = plt.subplots(figsize=(9.0, 5.2))
        data = [df.loc[df.cancer_type == c, value].dropna().values
                for c in CANCER_ORDER]
        bp = ax.boxplot(data, positions=range(len(CANCER_ORDER)), widths=0.55,
                        patch_artist=True, showfliers=False,
                        medianprops=dict(color="black", lw=1.6),
                        whiskerprops=dict(color="#555555"),
                        capprops=dict(color="#555555"),
                        boxprops=dict(edgecolor="#555555"))
        for patch, c in zip(bp["boxes"], CANCER_ORDER):
            patch.set_facecolor(palette[c])
            patch.set_alpha(0.75)
        rng = np.random.default_rng(7)
        for i, (c, vals) in enumerate(zip(CANCER_ORDER, data)):
            jitter = rng.uniform(-0.14, 0.14, len(vals))
            ax.scatter(i + jitter, vals, s=22, color="#222222", alpha=0.75,
                       linewidth=0, zorder=3)
        ax.set_xticks(range(len(CANCER_ORDER)))
        ax.set_xticklabels([f"{c}\n{np.median(v):.3f}" if len(v) else c
                            for c, v in zip(CANCER_ORDER, data)], fontsize=10)
        ax.set_xlabel("")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=11)
        ax.axhline(0, color="#999999", lw=0.8, ls=":")
        if ylim:
            ax.set_ylim(*ylim)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(OUT, f"{fname}.{ext}"))
        plt.close(fig)

    boxplot(rna_patient, "spearman_rho",
            "Spearman rho",
            "RNA: per-patient profile concordance (predicted vs bulk RNA, 15,273 genes)",
            "fig_rna_profile_boxplot", ylim=(-0.05, 1.02))
    boxplot(prot_patient, "spearman_rho",
            "Spearman rho",
            "Protein: per-patient profile concordance (predicted vs RPPA, 11 channels)",
            "fig_protein_profile_boxplot", ylim=(-1.02, 1.02))

    # combined 2-panel
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.0), sharey=False)
    for ax, df, value, ylab, title in [
        (axes[0], rna_patient, "spearman_rho",
         "Spearman rho", "RNA (15,273 genes)"),
        (axes[1], prot_patient, "spearman_rho",
         "Spearman rho", "Protein (11 channels)")]:
        data = [df.loc[df.cancer_type == c, value].dropna().values
                for c in CANCER_ORDER]
        bp = ax.boxplot(data, positions=range(len(CANCER_ORDER)), widths=0.55,
                        patch_artist=True, showfliers=False,
                        medianprops=dict(color="black", lw=1.5),
                        whiskerprops=dict(color="#555555"),
                        capprops=dict(color="#555555"),
                        boxprops=dict(edgecolor="#555555"))
        for patch, c in zip(bp["boxes"], CANCER_ORDER):
            patch.set_facecolor(palette[c]); patch.set_alpha(0.75)
        rng = np.random.default_rng(7)
        for i, vals in enumerate(data):
            ax.scatter(i + rng.uniform(-0.14, 0.14, len(vals)), vals, s=14,
                       color="#222222", alpha=0.7, linewidth=0, zorder=3)
        ax.set_xticks(range(len(CANCER_ORDER)))
        ax.set_xticklabels(CANCER_ORDER, fontsize=10)
        ax.set_ylabel(ylab)
        ax.set_title(title, fontsize=11)
        ax.axhline(0, color="#999999", lw=0.8, ls=":")
    axes[0].set_ylim(-0.05, 1.02); axes[1].set_ylim(-1.02, 1.02)
    fig.suptitle("Per-patient predicted-vs-bulk profile concordance "
                 "(n = 10 per cancer)", fontsize=12)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"fig_profile_correlations_combined.{ext}"))
    plt.close(fig)

    # RNA class heatmap
    def heatmap_pivot(summary, stype, groups):
        d = summary[summary.summary_type == stype]
        mat = d.pivot(index="group", columns="cancer_type", values="median_rho")
        mat = mat.reindex(index=groups, columns=CANCER_ORDER)
        nmat = d.pivot(index="group", columns="cancer_type",
                       values="n_genes_finite").reindex(index=groups,
                                                        columns=CANCER_ORDER)
        return mat, nmat

    mat, nmat = heatmap_pivot(rna_summary, "gene_class", CLASS_ORDER)
    ntot = (rna_summary[rna_summary.summary_type == "gene_class"]
            .groupby("group")["n_genes_total"].max())
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    sns.heatmap(mat, cmap="RdBu_r", center=0, vmin=-0.6, vmax=0.6,
                annot=True, fmt=".2f", annot_kws={"fontsize": 8.5},
                linewidths=0.5, linecolor="white", ax=ax,
                cbar_kws={"label": "median Spearman rho"})
    ax.set_xlabel(""); ax.set_ylabel("")
    ax.set_yticklabels([f"{g} (n={int(ntot.loc[g])})"
                        for g in mat.index], rotation=0, fontsize=10)
    ax.set_xticklabels(mat.columns, rotation=0, fontsize=10)
    ax.set_title("RNA per-gene concordance by gene class and cancer\n"
                 "(median Spearman rho across 10 patients per cancer)",
                 fontsize=11)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"fig_rna_class_heatmap.{ext}"))
    plt.close(fig)

    mat_q, nq = heatmap_pivot(rna_summary, "expression_quartile", QUART_ORDER)
    ntot_q = (rna_summary[rna_summary.summary_type == "expression_quartile"]
              .groupby("group")["n_genes_total"].max())
    fig, ax = plt.subplots(figsize=(8.8, 3.6))
    sns.heatmap(mat_q, cmap="RdBu_r", center=0, vmin=-0.6, vmax=0.6,
                annot=True, fmt=".2f", annot_kws={"fontsize": 8.5},
                linewidths=0.5, linecolor="white", ax=ax,
                cbar_kws={"label": "median Spearman rho"})
    ax.set_xlabel(""); ax.set_ylabel("")
    ax.set_yticklabels([f"{g} (n={int(ntot_q.loc[g])})"
                        for g in mat_q.index], rotation=0, fontsize=10)
    ax.set_xticklabels(mat_q.columns, rotation=0, fontsize=10)
    ax.set_title("RNA per-gene concordance by bulk expression quartile",
                 fontsize=11)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"fig_rna_expression_quartile_heatmap.{ext}"))
    plt.close(fig)

    # protein channel heatmap
    mat_p = prot_channel.pivot(index="channel", columns="cancer_type",
                               values="spearman_rho").reindex(
        index=PROTEIN_CHANNELS, columns=CANCER_ORDER)
    n_p = prot_channel.pivot(index="channel", columns="cancer_type",
                             values="n_patients").reindex(
        index=PROTEIN_CHANNELS, columns=CANCER_ORDER)
    fig, ax = plt.subplots(figsize=(9.4, 5.6))
    mask = n_p < 5
    annot = mat_p.copy().astype(object)
    for r_ in range(mat_p.shape[0]):
        for c_ in range(mat_p.shape[1]):
            if mask.iloc[r_, c_]:
                annot.iloc[r_, c_] = f"n={int(n_p.iloc[r_, c_])}"
            elif pd.notna(mat_p.iloc[r_, c_]):
                annot.iloc[r_, c_] = f"{mat_p.iloc[r_, c_]:.2f}"
            else:
                annot.iloc[r_, c_] = ""
    sns.heatmap(mat_p, cmap="RdBu_r", center=0, vmin=-1, vmax=1, mask=mask,
                annot=annot, fmt="", annot_kws={"fontsize": 8.0},
                linewidths=0.5, linecolor="white", ax=ax,
                cbar_kws={"label": "Spearman rho"})
    ax.set_xlabel(""); ax.set_ylabel("")
    ax.set_yticklabels(PROTEIN_CHANNELS, rotation=0, fontsize=9.5)
    ax.set_xticklabels(mat_p.columns, rotation=0, fontsize=10)
    for r_ in range(mat_p.shape[0]):
        for c_ in range(mat_p.shape[1]):
            if mask.iloc[r_, c_]:
                ax.text(c_ + 0.5, r_ + 0.5, f"n={int(n_p.iloc[r_, c_])}",
                        ha="center", va="center", fontsize=8, color="#666666")
    ax.set_title("Protein per-channel concordance by cancer\n"
                 "(Spearman rho across 10 patients; grey = n < 5)",
                 fontsize=11)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"fig_protein_channel_heatmap.{ext}"))
    plt.close(fig)

    # ---------------- summary JSON ----------------
    def tidy_summary(summary):
        return {k: {kk: (None if isinstance(vv, float) and np.isnan(vv) else vv)
                    for kk, vv in v.items()} for k, v in summary.items()}

    strongest_class = {}
    weakest_class = {}
    for c in CANCER_ORDER:
        d = rna_summary[(rna_summary.summary_type == "gene_class")
                        & (rna_summary.cancer_type == c)
                        & (rna_summary.group != "Other")]
        strongest_class[c] = str(d.loc[d.median_rho.idxmax(), "group"])
        weakest_class[c] = str(d.loc[d.median_rho.idxmin(), "group"])
    chan_med = (prot_channel[~prot_channel.low_n]
                .groupby("channel")["spearman_rho"].median().sort_values(
                    ascending=False))
    strongest_channels = chan_med.head(3).round(3).to_dict()
    weakest_channels = chan_med.tail(3).round(3).to_dict()

    summary = dict(
        generated=datetime.now().isoformat(timespec="seconds"),
        n_slides=len(slide_ids),
        rna_overlap_genes=len(overlap),
        rna_alias_extended_genes=len(overlap) + len(ext_genes_sp),
        protein_channels=PROTEIN_CHANNELS,
        rna_patient_by_cancer=tidy_summary(rna_patient_by_cancer),
        protein_patient_by_cancer=tidy_summary(prot_patient_by_cancer),
        rna_class_median_by_cancer={
            c: {cls: (None if np.isnan(v) else round(float(v), 4))
                for cls, v in rna_summary[(rna_summary.summary_type == "gene_class")
                                          & (rna_summary.cancer_type == c)]
                .set_index("group")["median_rho"].items()}
            for c in CANCER_ORDER},
        rna_quartile_median_by_cancer={
            c: {qt: (None if np.isnan(v) else round(float(v), 4))
                for qt, v in rna_summary[
                    (rna_summary.summary_type == "expression_quartile")
                    & (rna_summary.cancer_type == c)]
                .set_index("group")["median_rho"].items()}
            for c in CANCER_ORDER},
        protein_channel_median_by_cancer={
            c: {ch: (None if pd.isna(v) else round(float(v), 4))
                for ch, v in prot_channel[prot_channel.cancer_type == c]
                .set_index("channel")["spearman_rho"].items()}
            for c in CANCER_ORDER},
        strongest_class_by_cancer=strongest_class,
        weakest_class_by_cancer=weakest_class,
        strongest_channels_overall=strongest_channels,
        weakest_channels_overall=weakest_channels,
        runtime_s=round(time.time() - t_start, 1),
    )
    with open(os.path.join(OUT, "analysis_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    log(f"Done in {time.time()-t_start:.1f}s")
    return summary


if __name__ == "__main__":
    main()
