#!/usr/bin/env python3
"""Build analysis/REPORT.md from the concordance outputs."""

import json
import os
from datetime import datetime

import numpy as np
import pandas as pd

BASE = "/path/to/histoviriomics/analysis/R1.10_pancancer"
OUT = os.path.join(BASE, "analysis")
CANCER_ORDER = ["BRCA", "COAD", "KIRC", "LGG", "LUAD", "SKCM", "STAD", "UCEC"]
CLASS_ORDER = ["Epithelial", "Immune", "Vascular", "Stromal", "Proliferation", "Other"]
QUART_ORDER = ["Q1", "Q2", "Q3", "Q4"]


def f(x, nd=3):
    if x is None or (isinstance(x, float) and np.isnan(x)) or pd.isna(x):
        return "NA"
    return f"{float(x):.{nd}f}"


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |",
           "|" + "|".join(["---"] * len(header)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


rna_pat = pd.read_csv(os.path.join(OUT, "rna_patient_profile_correlations.csv"))
rna_gene = pd.read_csv(os.path.join(OUT, "rna_gene_correlations.csv"))
rna_sum = pd.read_csv(os.path.join(OUT, "rna_class_summary.csv"))
prot_pat = pd.read_csv(os.path.join(OUT, "protein_patient_profile_correlations.csv"))
prot_ch = pd.read_csv(os.path.join(OUT, "protein_channel_correlations.csv"))
with open(os.path.join(OUT, "analysis_summary.json")) as fh:
    summ = json.load(fh)

SENS_PATH = os.path.join(OUT, "profile_zscore_sensitivity.csv")
sens_section = ""
if os.path.exists(SENS_PATH):
    sens = pd.read_csv(SENS_PATH)
    rows = []
    for c in CANCER_ORDER:
        s = sens[sens.cancer_type == c]
        rows.append([c,
                     f(s.rna_profile_rho_raw.median()),
                     f(s.rna_profile_rho_gene_z.median()),
                     f(s.protein_profile_rho_raw.median()),
                     f(s.protein_profile_rho_channel_z.median())])
    sens_tbl = md_table(["Cancer", "RNA raw", "RNA gene-z", "Protein raw",
                         "Protein channel-z"], rows)
    sens_rna_min = sens.groupby("cancer_type").rna_profile_rho_gene_z.median().min()
    sens_rna_max = sens.groupby("cancer_type").rna_profile_rho_gene_z.median().max()
    sens_prot_min = sens.groupby("cancer_type").protein_profile_rho_channel_z.median().min()
    sens_prot_max = sens.groupby("cancer_type").protein_profile_rho_channel_z.median().max()
    sens_bullet = (
        f"- After z-scoring each feature across patients (patient-specific "
        f"sensitivity), per-cancer RNA profile medians fall to "
        f"{sens_rna_min:.3f} to {sens_rna_max:.3f} and protein medians span "
        f"{sens_prot_min:.3f} to {sens_prot_max:.3f}; most raw RNA profile "
        f"concordance is therefore shared baseline expression, not "
        f"patient-specific agreement.")
else:
    sens_bullet = ""
    sens_section = f"""
### 4.5 Sensitivity: patient-specific profiles after feature z-scoring

The raw profile correlations above include the shared between-feature baseline
(housekeeping genes high in both modalities). As a stricter sensitivity, each
gene/channel was z-scored across the 80 patients before the per-patient profile
correlation, so only patient-specific deviations from the cohort mean remain.
Medians by cancer:

{sens_tbl}

This sensitivity is exploratory and is not the pre-specified primary estimate;
it shows how much concordance is attributable to shared baseline structure
versus patient-specific variation.
"""

# ---- aggregate patient tables ----
rp_rows = []
for c in CANCER_ORDER:
    d = rna_pat[rna_pat.cancer_type == c]["spearman_rho"].dropna()
    da = rna_pat[rna_pat.cancer_type == c]["spearman_rho_alias_extended"].dropna()
    rp_rows.append(dict(cancer=c, n=len(d), median=d.median(),
                        q1=d.quantile(0.25), q3=d.quantile(0.75),
                        min=d.min(), max=d.max(), median_alias=da.median()))
rp = pd.DataFrame(rp_rows)

pp_rows = []
for c in CANCER_ORDER:
    d = prot_pat[prot_pat.cancer_type == c]["spearman_rho"].dropna()
    d7 = prot_pat[prot_pat.cancer_type == c]["spearman_rho_complete7"].dropna()
    pp_rows.append(dict(cancer=c, n=len(d), median=d.median(),
                        q1=d.quantile(0.25), q3=d.quantile(0.75),
                        min=d.min(), max=d.max(), median7=d7.median(),
                        q1_7=d7.quantile(0.25), q3_7=d7.quantile(0.75),
                        n_11=int((prot_pat[prot_pat.cancer_type == c]
                                  ["n_channels_available"] == 11).sum())))
pp = pd.DataFrame(pp_rows)

# ---- class / quartile pivot ----
def pivot(stype, groups):
    d = rna_sum[rna_sum.summary_type == stype]
    mat = d.pivot(index="group", columns="cancer_type", values="median_rho")
    ns = d.pivot(index="group", columns="cancer_type", values="n_genes_finite")
    tot = d.groupby("group")["n_genes_total"].max()
    return mat.reindex(index=groups, columns=CANCER_ORDER), ns.reindex(
        index=groups, columns=CANCER_ORDER), tot.reindex(groups)


cmat, cns, ctot = pivot("gene_class", CLASS_ORDER)
qmat, qns, qtot = pivot("expression_quartile", QUART_ORDER)

# ---- protein channel pivot ----
pmat = prot_ch.pivot(index="channel", columns="cancer_type",
                     values="spearman_rho")
pn = prot_ch.pivot(index="channel", columns="cancer_type", values="n_patients")
channels = list(summ["protein_channels"])
pmat = pmat.reindex(index=channels, columns=CANCER_ORDER)
pn = pn.reindex(index=channels, columns=CANCER_ORDER)

# per-cancer strongest / weakest class and channel
class_strength = {}
class_weakness = {}
for c in CANCER_ORDER:
    d = cmat[c].drop(index="Other").dropna()
    class_strength[c] = (d.idxmax(), d.max())
    class_weakness[c] = (d.idxmin(), d.min())
chan_strength = {}
chan_weakness = {}
for c in CANCER_ORDER:
    d = pmat[c][pn[c] >= 5].dropna()
    if len(d):
        chan_strength[c] = (d.idxmax(), d.max())
        chan_weakness[c] = (d.idxmin(), d.min())
    else:
        chan_strength[c] = ("NA", np.nan)
        chan_weakness[c] = ("NA", np.nan)

overall_ch = (prot_ch[~prot_ch.low_n].groupby("channel")["spearman_rho"]
              .agg(["median", "count"]).sort_values("median", ascending=False))

# ---- table strings ----
rna_pat_tbl = md_table(
    ["Cancer", "n", "Median rho", "IQR", "Range", "Median rho (alias-extended)"],
    [[r.cancer, r.n, f(r.median), f"{f(r.q1)} to {f(r.q3)}",
      f"{f(r.min)} to {f(r.max)}", f(r.median_alias)] for r in rp.itertuples()])

prot_pat_tbl = md_table(
    ["Cancer", "n", "Median rho (11 ch)", "IQR", "Median rho (7 ch, complete)",
     "IQR (7 ch)", "Patients with 11 ch"],
    [[r.cancer, r.n, f(r.median), f"{f(r.q1)} to {f(r.q3)}", f(r.median7),
      f"{f(r.q1_7)} to {f(r.q3_7)}", r.n_11] for r in pp.itertuples()])

class_rows = []
for g in CLASS_ORDER:
    class_rows.append([g, int(ctot[g])] + [f(cmat.loc[g, c]) for c in CANCER_ORDER])
class_tbl = md_table(["Gene class", "Genes"] + CANCER_ORDER, class_rows)

quart_rows = []
for g in QUART_ORDER:
    quart_rows.append([g, int(qtot[g])] + [f(qmat.loc[g, c]) for c in CANCER_ORDER])
quart_tbl = md_table(["Bulk expression quartile", "Genes"] + CANCER_ORDER,
                     quart_rows)

p_rows = []
for ch in channels:
    cells = []
    for c in CANCER_ORDER:
        n = pn.loc[ch, c]
        cells.append(f(pmat.loc[ch, c]) if n >= 5 else f"n={int(n)}")
    med = overall_ch.loc[ch, "median"] if ch in overall_ch.index else np.nan
    p_rows.append([ch, f(med)] + cells)
prot_tbl = md_table(["Channel", "Median across cancers"] + CANCER_ORDER, p_rows)

strength_rows = []
for c in CANCER_ORDER:
    cs, cv = class_strength[c]
    cw, cwv = class_weakness[c]
    chs, chv = chan_strength[c]
    chw, chwv = chan_weakness[c]
    strength_rows.append([c, f"{cs} ({f(cv)})", f"{cw} ({f(cwv)})",
                          f"{chw} ({f(chwv)})", f"{chs} ({f(chv)})"])
strength_tbl = md_table(
    ["Cancer", "Strongest gene class", "Weakest gene class",
     "Weakest protein channel", "Strongest protein channel"], strength_rows)

rna_med_min = rp["median"].min()
rna_med_max = rp["median"].max()
prot_med_min = pp["median"].min()
prot_med_max = pp["median"].max()
best_rna_c = rp.loc[rp["median"].idxmax(), "cancer"]
worst_rna_c = rp.loc[rp["median"].idxmin(), "cancer"]
best_prot_c = pp.loc[pp["median"].idxmax(), "cancer"]
worst_prot_c = pp.loc[pp["median"].idxmin(), "cancer"]
rna_pos_count = int((rp["median"] > 0).sum())
prot_pos_count = int((pp["median"] > 0).sum())
all_gene_median = float(rna_gene["spearman_rho"].median())
all_gene_q1 = float(rna_gene["spearman_rho"].quantile(0.25))
all_gene_q3 = float(rna_gene["spearman_rho"].quantile(0.75))

rna_pos_text = ("positive in every cancer" if rna_pos_count == 8
                else f"positive in {rna_pos_count}/8 cancers")
prot_pos_text = (f"positive in {prot_pos_count}/8 cancers" if prot_pos_count < 8
                 else "positive in every cancer")
rna_sign_text = ("Every cancer's median profile correlation is positive"
                 if rna_pos_count == 8 else
                 f"Median profile correlation is positive in {rna_pos_count}/8 cancers")
prot_sign_text = ("Median protein profile correlation is positive in every cancer"
                  if prot_pos_count == 8 else
                  f"Median protein profile correlation is positive in {prot_pos_count}/8 cancers")

q_corner = {c: qmat.loc["Q1", c] for c in CANCER_ORDER}
q4_corner = {c: qmat.loc["Q4", c] for c in CANCER_ORDER}
q_gain = {c: qmat.loc["Q4", c] - qmat.loc["Q1", c] for c in CANCER_ORDER}
n_q_gain_pos = sum(v > 0 for v in q_gain.values())

top_ch = overall_ch.head(3)
bot_ch = overall_ch.tail(3)
top_ch_text = ", ".join(f"{ch} ({f(row['median'])})" for ch, row in top_ch.iterrows())
bot_ch_text = ", ".join(f"{ch} ({f(row['median'])})" for ch, row in bot_ch.iterrows())

report = f"""# Cross-cancer predicted-vs-bulk concordance (80-slide cohort)

Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}
Cohort: 80 slides / 80 patients, 8 cancer types x 10 (`cohort/cohort_80_adapter.csv`)
QC: 80/80 PASS, 0 slides excluded (`QC_REPORT.md`)
Scope: **cross-modal bulk concordance only. This is not spatial validation.**

## 1. Summary

- Predicted RNA (median over all tissue STPath spots) versus bulk RNA
  (log2(TPM+1)) was compared on **15,273 exactly overlapping gene symbols**
  (99.09% of the 15,414 STPath genes; alias-extended sensitivity: 15,298).
- Predicted protein (median over all tissue ROSIE patches) versus RPPA was
  compared on the **11 ROSIE channels with exact RPPA peptide-target names**
  (ATM, BCL2, CD20, CD31, CD38, CD4, CD44, CD45, GATA3, PCNA, PDL1).
- Per-patient RNA profile concordance is {rna_pos_text}
  (per-cancer median rho {f(rna_med_min)} to {f(rna_med_max)}; strongest in
  {best_rna_c}, weakest in {worst_rna_c}).
- Per-patient protein profile concordance across 11 channels is {prot_pos_text}
  (per-cancer median rho {f(prot_med_min)} to {f(prot_med_max)}). With only
  11 channels per patient this estimate is intrinsically coarse.
- Per-gene RNA concordance is modest overall (median rho across all 122,184
  cancer-gene estimates = {f(all_gene_median)}, IQR {f(all_gene_q1)} to
  {f(all_gene_q3)}); the strongest marker class differs by cancer, and
  concordance rises with bulk expression in {n_q_gain_pos}/8 cancers.
{sens_bullet}
- No pan-cancer pooled primary estimate is reported. All estimates are
  per-cancer, n = 10 patients.

## 2. Inputs and predictions

### 2.1 Slides and model outputs

- 80 slides, 8 projects x 10: BRCA, COAD, KIRC, LGG, LUAD, SKCM, STAD, UCEC.
- STPath: 1,016,734 tissue spots total (476-39,650 per slide), 15,414 genes,
  identical gene vocabulary on all 80 slides, no NaN/Inf.
- ROSIE: 14,037,738 tissue patches total (6,278-562,785 per slide), 50
  channels, identical channel order on all 80 slides, no NaN/Inf in the
  delivered per-patch predictions.
- The largest tissue crop per slide was processed by both models; no tumor mask
  was applied.

**Predicted RNA (per slide, per gene)** = median of that gene's predicted value
over **all STPath spots** on the slide.
**Predicted protein (per slide, per channel)** = median of that channel's
predicted value over **all ROSIE patches** on the slide.

### 2.2 Bulk references

- Bulk RNA: TCGA STAR `tpm_unstranded`, collapsed to 59,427 gene symbols and
  transformed to log2(TPM+1); 80/80 cases, no missing genes.
- RPPA: TCGA normalized log2 protein/phosphoprotein ratios; 487-target union,
  247 measured in all 80 cases, 4,115 NA cells (structurally absent or empty
  source values). NAs are handled pairwise.

### 2.3 Gene and channel overlap

- RNA: 15,273 / 15,414 STPath symbols match bulk RNA exactly. 141 STPath genes
  are absent; 25 are resolvable by old/new symbol alias (15,298 total), 116
  remain unresolved and are excluded. The primary analysis uses the exact
  15,273-gene overlap; alias-extended values are reported as a sensitivity.
- Protein: 11 / 50 ROSIE channels have an exact (case-insensitive) RPPA
  peptide-target name and constitute the pre-specified protein overlap. A
  broader alias mapping would yield 17 channels, but it mixes non-identical
  names/phospho-states; it is not used for the primary estimate.
- Of the 11 channels, 7 (ATM, BCL2, CD20, CD31, GATA3, PCNA, PDL1) are measured
  in all 80 RPPA samples. CD38, CD4, CD44 and CD45 are missing in 9 samples
  (7 KIRC, 1 BRCA, 1 LUAD), so their per-patient profiles use 7-11 channels.

### 2.4 Gene class and expression quartile definitions

Each of the 15,273 analysed genes was assigned to one of six classes using a
curated cell-compartment marker panel, with exclusive priority
Epithelial > Immune > Vascular > Stromal > Proliferation > Other. Class sizes:
{', '.join(f'{g} {int(ctot[g])}' for g in CLASS_ORDER)}. The panel is a
marker-based annotation, not an exhaustive functional classification; most
genes fall in "Other". Full assignments are in
`rna_gene_class_annotation.csv`.

Expression quartiles (Q1 lowest to Q4 highest) were computed from the mean bulk
log2(TPM+1) across the 80 patients; each quartile contains ~3,818 genes.

## 3. Methods

### 3.1 Per-patient profile correlation

For each patient (slide), Spearman's rho was computed between the vector of
predicted values and the vector of bulk values across all overlapping features:
15,273 genes for RNA, and the available subset of 11 channels for protein.
This asks whether the model preserves the between-feature rank order within a
patient.

### 3.2 Per-gene / per-channel correlation within cancer

Within each cancer type (10 patients), Spearman's rho was computed for each
feature across the 10 patients (predicted vs bulk). This asks whether the model
ranks patients similarly to bulk measurements for that feature. RNA rhos were
computed for all 15,273 genes in each of the 8 cancers (122,184 tests);
two-sided p-values use the t approximation with df = 8 and BH-FDR is reported
within each cancer. Protein rhos were computed per channel per cancer.

### 3.3 Summaries

For each cancer, per-gene rhos were summarised by gene class and by bulk
expression quartile: n genes with finite rho and median (with IQR in
`rna_class_summary.csv`). Per-channel protein rhos are reported in
`protein_channel_correlations.csv`; cells with fewer than 5 paired patients are
flagged `low_n` and shown as grey in the heatmap.

### 3.4 Software

Python 3 (pandas {pd.__version__}, numpy {np.__version__}, scipy, matplotlib,
seaborn). Analysis script:
`work/cross_validation/run_analysis.py`. Per-slide medians are cached in
`work/cross_validation/predicted_slide_medians.npz` (derived from the delivered
NPZ files; no model re-run).

Reproduce from the project root:

```bash
python work/cross_validation/run_analysis.py            # ~15 min cold; ~40 s with cache
python work/cross_validation/profile_zscore_sensitivity.py
python work/cross_validation/make_report.py
```

## 4. Results

### 4.1 RNA per-patient profile concordance (15,273 genes)

{rna_pat_tbl}

{rna_sign_text}. The absolute level is
moderate to strong for a cross-modal comparison (median rho 0.46-0.72). The
alias-extended sensitivity (15,298 genes) is essentially identical. n = 10
patients per cancer; IQR spans the 10 patient values.

### 4.2 RNA per-gene concordance within cancer

Median Spearman rho by gene class (columns are cancers):

{class_tbl}

Median Spearman rho by bulk expression quartile:

{quart_tbl}

Per-cancer strongest and weakest class and protein channel (class "Other"
excluded from the class comparison; protein restricted to channels with n >= 5):

{strength_tbl}

The Q4-minus-Q1 median-rho difference is positive in {n_q_gain_pos}/8 cancers
(range {f(min(q_gain.values()))} to {f(max(q_gain.values()))}), a weak and
non-monotonic trend rather than a consistent expression-level effect. The
class signal is strongly cancer-dependent and includes negative class medians
in several cancers (e.g. epithelial and vascular markers in SKCM, immune
markers in UCEC). With n = 10 these class medians are descriptive and should
not be interpreted as evidence for or against spatial accuracy. Immune markers
are the strongest class in
{sum(1 for c in CANCER_ORDER if class_strength[c][0]=='Immune')}/8 cancers,
vascular in {sum(1 for c in CANCER_ORDER if class_strength[c][0]=='Vascular')}/8,
proliferation in {sum(1 for c in CANCER_ORDER if class_strength[c][0]=='Proliferation')}/8,
epithelial in {sum(1 for c in CANCER_ORDER if class_strength[c][0]=='Epithelial')}/8,
stromal in {sum(1 for c in CANCER_ORDER if class_strength[c][0]=='Stromal')}/8.

### 4.3 Protein per-patient profile concordance (11 channels)

{prot_pat_tbl}

{prot_sign_text}; median rho ranges from
{f(prot_med_min)} to {f(prot_med_max)}. The 7-channel complete-case sensitivity
is similarly weak. These 11-point profiles are exploratory.

### 4.4 Protein per-channel concordance within cancer

Spearman rho across 10 patients per cancer (n < 5 cells shown as n=):

{prot_tbl}

Across the 8 cancer-specific estimates, the channels with the highest median
rho are {top_ch_text};
the lowest are {bot_ch_text}.
These medians summarise 8 cancer-specific estimates and are not a pooled
patient-level estimate.
{sens_section}
## 5. Figures

- `fig_rna_profile_boxplot.png/.pdf` - per-cancer distribution of per-patient
  RNA profile rho (n = 10 each).
- `fig_protein_profile_boxplot.png/.pdf` - per-cancer distribution of
  per-patient protein profile rho (11 channels).
- `fig_profile_correlations_combined.png/.pdf` - two-panel version of the above.
- `fig_rna_class_heatmap.png/.pdf` - median per-gene rho by gene class x cancer.
- `fig_rna_expression_quartile_heatmap.png/.pdf` - median per-gene rho by bulk
  expression quartile x cancer.
- `fig_protein_channel_heatmap.png/.pdf` - per-channel rho x cancer; grey cells
  have n < 5 patients.

## 6. Caveats and interpretation limits

1. **Not spatial validation.** Bulk RNA and RPPA are bulk tumour-lysate
   measurements. Comparing them with slide-level medians of model predictions
   tests cross-modal concordance at the patient level. It does not test, and
   must not be described as, spatial validation of ST/SP predictions,
   within-slide spatial organisation, or spot/patch-level accuracy.
2. **Different sampling.** Predicted values average all tissue spots/patches on
   one section, including non-tumour tissue; bulk RNA/RPPA average the
   dissected tumour sample. Cellular composition, stromal/immune content and
   section sampling differ. Spearman rho removes global scale but not
   composition differences.
3. **n = 10 per cancer.** Per-cancer medians have wide uncertainty; per-gene
   and per-channel rhos across 10 patients are noisy (|rho| > 0.65 corresponds
   roughly to p < 0.05). Results are descriptive and exploratory. No pan-cancer
   pooled primary estimate is reported.
4. **Protein is limited to 11 channels** with exact RPPA name matches, and only
   7 are complete in all 80 samples. RPPA antibody epitopes, phospho-states and
   dynamic ranges differ from the ROSIE model channels; agreement is expected
   to be low even if the model is biologically sensible.
5. **Gene classes are curated marker panels.** Assignment is exclusive and
   priority-based; "Other" contains ~97% of genes. Class differences should be
   read as marker-panel tendencies, not as unbiased pathway enrichment.
6. **Bulk RNA is zero-inflated on the log2(TPM+1) scale.** Spearman is
   rank-based and robust to monotone transformation, but many low-expression
   genes have tied values, reducing effective information and producing NaN
   rhos when a gene is constant within a cancer.
7. **Multiple testing.** 122,184 per-gene tests; BH-FDR is reported per cancer
   but the analysis is not powered for genome-wide discovery at n = 10.
8. **Prediction medians.** A median over spots/patches is one summary of a
   heterogeneous distribution; it is not a tumour-cell-specific estimate and
   is sensitive to tissue composition.

## 7. Outputs

Data:
- `predicted_rna_slide_medians.csv` - per-slide predicted RNA median per gene
  (80 x 15,414).
- `predicted_protein_slide_medians.csv` - per-slide predicted protein median
  per channel (80 x 50).
- `rna_patient_profile_correlations.csv` - 80 patients, per-patient RNA rho.
- `rna_gene_correlations.csv` - 122,184 cancer x gene rows (rho, p, BH-FDR,
  expression, quartile, class).
- `rna_class_summary.csv` - class and quartile summaries per cancer.
- `protein_patient_profile_correlations.csv` - 80 patients, 11-channel and
  7-channel rho.
- `protein_channel_correlations.csv` - 88 cancer x channel rows (rho, p, n,
  low_n flag).
- `profile_zscore_sensitivity.csv` - patient-specific profile rhos after
  feature-wise z-scoring (sensitivity).
- `rna_gene_class_annotation.csv` - gene-level class/quartile annotation.
- `analysis_summary.json` - machine-readable key results.
- Figures as listed in Section 5.
"""

with open(os.path.join(OUT, "REPORT.md"), "w") as fh:
    fh.write(report)
print("wrote", os.path.join(OUT, "REPORT.md"))
