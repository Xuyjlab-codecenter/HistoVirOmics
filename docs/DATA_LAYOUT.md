# Expected data layout

The scripts use absolute path constants. At release time the original analysis
paths were replaced with neutral placeholders, so the layout below is the
recommended target. Any root can be used as long as the corresponding constants
are edited.

```text
/path/to/histoviriomics/
├── analysis/
│   ├── R1.1_Xenium_validation/
│   │   ├── data/                 # Xenium inputs, annotation, alignment assets
│   │   ├── results/              # generated metrics and tables
│   │   └── scripts/              # numbered analysis/figure scripts
│   ├── R1.3_sensitivity/
│   │   ├── r_threshold/          # r-threshold sweep
│   │   ├── k_sweep/              # neighbourhood-size sweep
│   │   ├── wasserstein/          # Wasserstein coupling/stress variants
│   │   └── xenium_perf/          # Xenium performance grid
│   ├── R1.3_threshold_variants/
│   │   ├── lixue_wa/             # mechanical-stress Wasserstein stores
│   │   ├── statistics/           # full-cohort threshold statistics
│   │   ├── statistics_wa/        # Wasserstein statistics
│   │   ├── threshold_zarr/       # four-threshold zarr generation
│   │   └── wasserstein_zarr/     # Wasserstein zarr generation
│   ├── R1.6_annotation_validation/
│   │   ├── data/                 # 10x annotation GeoJSON
│   │   ├── results/              # patch-level annotations
│   │   └── scripts/
│   ├── R1.8_uncertainty/
│   │   ├── propagation/          # pathway residual models and Monte Carlo
│   │   ├── region_validation/    # ROI-like region and null analyses
│   │   └── figure_integration/   # pathway uncertainty figure
│   ├── R1.10_pancancer/
│   │   ├── cohort/               # cohort selection
│   │   ├── work/                 # extraction, aliases, QC
│   │   ├── analysis_17ch/        # 17-channel analysis
│   │   ├── figures/              # pancancer figure
│   │   └── scripts/              # production and pilot scripts
│   ├── Atera_validation/
│   │   ├── data/                 # Atera slides
│   │   ├── stpath/               # STPath outputs
│   │   └── scripts/
│   ├── R2.5_validation/
│   │   ├── tcga_pilot/           # cohort selection and pilot runs
│   │   ├── production_200/       # 200-case TCGA-BRCA production
│   │   ├── protein_panel/        # per-channel and panel scores
│   │   ├── signature_panel/      # transcript-panel scores
│   │   ├── immune_rna_panel/     # immune RNA analyses
│   │   ├── spot_set_comparison/  # spot-set sensitivity
│   │   ├── de_concordance/       # differential-expression concordance
│   │   └── stats/                # case-cohort statistics
│   ├── R2.8_mpp/
│   ├── resource_scale_density/
│   └── Validation_Figures/
│       ├── figures/              # generated, not tracked
│       ├── source_data/          # generated, not tracked
│       └── scripts/              # assembly and export
├── slices/                       # platform outputs (not included)
├── slices_threshold_staging/     # threshold variants (not included)
├── slices_wa_staging/            # Wasserstein variants (not included)
└── resources/                    # MSigDB/KEGG GMT files (not included)
```

## Inputs by analysis

### R1.1 — matched Xenium kidney section

- 10x Xenium Human Kidney FFPE Protein H&E image and Xenium outputs.
- Official 10x pathology annotation (GeoJSON).
- Measured transcript and protein matrices.
- STPath and ROSIE predictions for the same section.

Key generated products: spot mapping, measured pseudospot matrices, five-metric
RNA/protein tables, coupling tables, random-pair controls and regional metrics.

### R1.3 — sensitivity

- Platform outputs for the Xenium section under several correlation thresholds
  and neighbourhood sizes.
- Wasserstein variants of coupling and mechanical-stress distance.
- The 20-setting Xenium performance grid.

### R1.6 — annotation

- Loki patch-level annotations.
- Official 10x pathology polygons and class mapping.

### R1.8 — uncertainty and regions

- Three Atera samples (breast, cervical, colorectal) and their pathway score
  matrices.
- Fitted pathway residual models.
- Region definitions and the matched Xenium section for ROI-like validation.

### R1.10 — pancancer

- Eighty TCGA diagnostic WSIs from eight cancer types (ten patients each).
- Same-case bulk RNA-seq and RPPA.
- GDC manifest and open clinical attributes.
- No HCMI/CGCI samples are used in this cohort.

### Atera

- Atera WTA Preview FFPE breast and cervical samples and the Atera CRC sample.
- STPath predictions and measured pathway/protein readouts.

### R2.5 — clinical and reproducibility

- Two hundred TCGA-BRCA cases with ER status and PAM50 labels.
- HCMI/CGCI tumours with two or more slides for ICC/replicate analyses.
- Per-case virtual scores (S0, S1, S2 and gene-based virtual-protein channels).

Clinical tables are not included; obtain them from the GDC or the original
publication and keep them outside this repository.

### R2.8 — mpp

- Slide metadata sufficient to recover micrometres per pixel for all 1,007
  resource slides.

### Resource scale/density

- Per-slide cell counts, pixel dimensions and tissue area summaries.

### Validation_Figures

- Intermediate CSVs and source-data tables produced by the analyses above.
- The scripts read these intermediates and write the manuscript figures.
