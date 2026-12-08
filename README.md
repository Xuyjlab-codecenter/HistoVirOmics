# HistoVirOmics evaluation and visualization code

Code-only release accompanying the HistoVirOmics manuscript. The repository
contains the scripts used to evaluate the platform on matched Xenium data, on
external TCGA and Atera cohorts, and to assemble the manuscript and
supplementary figures.

It deliberately contains **no patient-level data, slide images, zarr stores,
model weights, or generated figures**. The JSP/Java web application is
distributed separately from this repository.

## Repository layout

| Path | Analysis | Main readouts |
|---|---|---|
| `analysis/R1.1_Xenium_validation/` | Matched Xenium RNA, protein and RNA–protein coupling validation | Supplementary Figs. S7–S9; Tables S1–S7, S10, S12 |
| `analysis/R1.3_sensitivity/` | Correlation-threshold, neighbourhood-size and Wasserstein sensitivity | Supplementary Fig. S9i–j; Table S13 |
| `analysis/R1.3_threshold_variants/` | Four-threshold and Wasserstein store generation and full-cohort statistics | Supplementary Fig. S9i–j; Table S13 |
| `analysis/R1.6_annotation_validation/` | Loki annotation versus the official 10x pathology annotation | Supplementary Fig. S4a; Table S11 |
| `analysis/R1.8_uncertainty/` | Pathway uncertainty propagation, region-level validation and mechanical propagation | Supplementary Fig. S9f; Tables S14–S15 |
| `analysis/R1.10_pancancer/` | Eighty-slide, eight-cancer TCGA external validation | Supplementary Fig. S10; Table S16 |
| `analysis/Atera_validation/` | Atera breast, cervical and colorectal validation | Supplementary Fig. S15 |
| `analysis/R2.5_validation/` | TCGA-BRCA construct-validity and cross-slide reproducibility analyses | Supplementary Figs. S8e–i, S9g–h; Table S17 |
| `analysis/R2.8_mpp/` | Slide-level micrometres-per-pixel table | Supplementary Table S18 |
| `analysis/resource_scale_density/` | Resource-scale and cell-density summaries | Main Fig. 2f |
| `analysis/Validation_Figures/` | Manuscript figure assembly and source-data export | Main Figs. 1–3 and supplementary figure assembly |

`visualization/README.md` points to the figure-generation entry points.

## Data and model inputs

The scripts expect the following public resources, obtained by the user:

- 10x Genomics Xenium Human Kidney FFPE Protein data, including the H&E image
  and the official pathology annotation.
- TCGA diagnostic WSIs, bulk RNA-seq and RPPA data from the GDC, together with
  the corresponding open clinical attributes.
- HEST-1k breast samples.
- Atera WTA Preview FFPE breast and cervical samples and the Atera CRC sample.
- HCMI-CMDC, CGCI-BLGSP and CCG-CUPP slides and metadata from the GDC.
- MSigDB Hallmark 2020 and KEGG 2021 Human gene sets in GMT format.

STPath, ROSIE and Loki model checkpoints are **not** included. Install them
from their original repositories and set the corresponding roots in the
scripts.

See `docs/DATA_LAYOUT.md` for the expected directory tree.

## Python environment

Python 3.10 or 3.11 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

A CUDA-enabled PyTorch build is required for the STPath/ROSIE scripts. The
`stpath` and `loki` packages are model repositories rather than PyPI
dependencies; add their checkout roots to `sys.path` or install them in
editable mode.

## R environment

The clinical and panel scripts use R 4.3 or later with:

```r
install.packages(c("survival", "ggplot2", "patchwork", "jsonlite",
                   "digest", "scales", "data.table"))
```

## Path configuration

All machine-specific absolute paths were replaced at release time with neutral
placeholders such as:

```text
/path/to/histoviriomics/analysis
/path/to/models
/path/to/tcga
/path/to/resources
/path/to/software
```

Edit the constants at the top of each script, or create the same directory
layout under your own root. A few scripts also retain scratch paths under
`/tmp/` from the analysis environment; these are listed in `docs/PATHS.md`.

## Running the analyses

Each analysis directory is self-contained apart from shared local modules such
as `sd_common.py`, `wa_common.py`, `kcore.py` and the model checkouts. The
numbered scripts are intended to be run in numeric order.

Matched-Xenium entry point:

```bash
bash analysis/R1.1_Xenium_validation/run_all.sh
```

The other analyses are run from their `scripts/`, `code/` or `src/`
subdirectories. Figure scripts write to the local `figures/` directory, which
is ignored by git.

## Figure and table mapping

`docs/FIGURE_TABLE_MAP.md` maps each manuscript figure/table to the scripts
that generate its underlying values or panels. Script filenames also carry the
relevant analysis identifier (for example `make_fig_R1.6.py` or
`10_figure_R1.8_pathway_uncertainty.py`).

## Excluded content

The following are intentionally not part of this repository:

- patient-level clinical tables and any individually identifying metadata;
- slide images, thumbnails, zarr stores and other runtime data;
- trained model weights;
- generated PDF/PNG figures and manuscript files.

The code is provided for reproducibility of the reported analyses; data access
remains governed by the original public or controlled-access repositories.
