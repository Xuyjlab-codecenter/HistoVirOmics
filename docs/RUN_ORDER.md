# Run order

The scripts are numbered within each analysis. A typical order is:

## 1. Matched Xenium validation (R1.1)

```bash
cd analysis/R1.1_Xenium_validation
bash run_all.sh
```

The shell script chains the numbered Python steps: spot mapping, pseudospot
construction, RNA metrics, measured-protein extraction, protein metrics,
coupling and regional analyses, followed by figure and table export.

## 2. Annotation comparison (R1.6)

```bash
cd analysis/R1.6_annotation_validation
python scripts/compare_loki_10x_annotation.py
python scripts/make_annotation_class_mapping.py
python scripts/make_fig_R1.6.py
```

## 3. Sensitivity analyses (R1.3)

Run the sub-analyses independently:

```bash
cd analysis/R1.3_sensitivity/r_threshold/scripts
bash run_all.sh

cd ../../k_sweep/code
python runner.py

cd ../../xenium_perf/scripts
python 01_k_r_performance_grid.py
python 02_figures_performance_grid.py
python 03_make_report_tables.py
```

The Wasserstein variants are run from `wasserstein/scripts/` and the
`v2_morphology/` and `v2_spatial/` subdirectories.

Four-threshold and Wasserstein stores/statistics are generated separately:

```bash
cd analysis/R1.3_threshold_variants/statistics/scripts
bash run_all.sh

cd ../../statistics_wa/scripts
bash run_all.sh
```

## 4. Uncertainty and region validation (R1.8)

```bash
cd analysis/R1.8_uncertainty
python propagation/propagate_pathway.py
python region_validation/20_region_level_validation.py
# ... subsequent numbered region scripts
python figure_integration/10_figure_R1.8_pathway_uncertainty.py
```

## 5. External pancancer validation (R1.10)

```bash
cd analysis/R1.10_pancancer
python cohort/scripts/select_cohort.py
bash scripts/launch_production_80.sh
python analysis_17ch/run_analysis_17ch.py
python figures/make_fig_R1.10.py
```

## 6. Atera validation

```bash
cd analysis/Atera_validation
bash scripts/run_one_atera.sh
python scripts/03b_atera_metrics_fast.py
python scripts/04_atera_compare_figure.py
```

## 7. Clinical and reproducibility analyses (R2.5)

```bash
cd analysis/R2.5_validation
# cohort selection
python tcga_pilot/select_tcga_brca.py
# production scoring
bash production_200/scripts/launch_production_200.sh
python production_200/scripts/run_scoring_200_all.py
# summary statistics
Rscript stats/casecohort_stats.R
```

## 8. mpp table (R2.8)

```bash
python analysis/R2.8_mpp/scripts/build_mpp_table.py
```

## 9. Manuscript figures

```bash
cd analysis/Validation_Figures/scripts
python build_fig1.py
python build_fig2.py
python build_fig3.py
python build_supplementary.py
python build_manifest_readme_qa.py
```

The figure scripts expect the intermediate tables from the analyses above and
write to `../figures/` and `../source_data/`.
