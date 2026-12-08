# Figure and table map

The mapping below follows the final manuscript numbering. Panel-level detail is
in the script docstrings and in the manuscript legends.

## Main figures

| Item | Content | Code |
|---|---|---|
| Fig. 1 | Platform overview and study design | `analysis/Validation_Figures/scripts/build_fig1.py`, `fig1_build_figure.py`, `fig1_export_source_data.py` |
| Fig. 2 | Resource composition and scale; panel f is cell-density/resource scale | `analysis/Validation_Figures/scripts/build_fig2.py`, `02_build_fig2.py`; `analysis/resource_scale_density/scripts/plot_density.py`, `plot_density_rotated.py` |
| Fig. 3 | Validation and coupling overview | `analysis/Validation_Figures/scripts/build_fig3.py`, `fig3_render.py`, `fig3_export_five_class_grid.py`, `fig3_export_spearman_null.py` |

## Supplementary figures

| Item | Content | Code |
|---|---|---|
| Fig. S4a | Loki versus 10x annotation | `analysis/R1.6_annotation_validation/scripts/make_fig_R1.6.py` |
| Fig. S7a–h | RNA validation: per-gene, gene-class, cross-sample, cluster-DE and regional metrics | `analysis/R1.1_Xenium_validation/scripts/06_figure_rna.py`, `17_figure_R1.1_RNA_protein.py` |
| Fig. S8a–i | Protein validation: per-channel, cluster-DE, regional, compartment and clinical panels | `analysis/R1.1_Xenium_validation/scripts/08_figure_protein.py`, `17_figure_R1.1_RNA_protein.py`, `19_regional_five_metrics.py`; clinical panels via `analysis/R2.5_validation/` and `analysis/Validation_Figures/scripts/build_S11.py` |
| Fig. S9a–e | Measured versus predicted coupling, five-category labels, random-pair control and error ceiling | `analysis/R1.1_Xenium_validation/scripts/05_coupling_validation.py`, `09_figure_coupling.py`, `11_coupling_diagnostics.py`, `12_coupling_random_control.py`, `13_coupling_diagnostics_figure.py`, `16_global_coupling_figure.py`, `18_figure_R1.2_coupling.py` |
| Fig. S9f | Pathway uncertainty propagation | `analysis/R1.8_uncertainty/figure_integration/10_figure_R1.8_pathway_uncertainty.py` |
| Fig. S9g–h | Cross-slide reproducibility and construct-validity panels | `analysis/R2.5_validation/` statistics; assembly in `analysis/Validation_Figures/scripts/build_S11.py` (legacy filename) |
| Fig. S9i–j | Threshold and neighbourhood sensitivity | `analysis/R1.3_sensitivity/scripts/20_R1.3_summary_figure.py`–`25_R1.3_full_composite.py`; `analysis/R1.3_sensitivity/r_threshold/scripts/`, `k_sweep/code/`, `xenium_perf/scripts/`; `analysis/R1.3_threshold_variants/statistics/`, `statistics_wa/` |
| Fig. S10a–f | External pancancer validation | `analysis/R1.10_pancancer/figures/make_fig_R1.10.py`; `analysis/R1.10_pancancer/work/cross_validation/` |
| Fig. S11 | Annotation agreement summary (final numbering) | `analysis/R1.6_annotation_validation/scripts/make_fig_R1.6.py` |
| Fig. S15 | Region-level and Atera validation panels | `analysis/Atera_validation/scripts/04_atera_compare_figure.py`, `14_multi_sample_figure.py`; `analysis/R1.8_uncertainty/region_validation/` |

## Supplementary tables

| Item | Content | Code |
|---|---|---|
| Tables S1–S7 | Per-gene, per-channel, per-pair coupling, modality summary, coupling diagnostics, random controls and representative examples | `analysis/R1.1_Xenium_validation/scripts/07_stats_tables.py`, `14_export_tables.py`, `05c_coupling_binary_metrics.py`, `12_coupling_random_control.py` |
| Tables S8–S9 | Resource composition and quantitative coverage | Resource manifests; no standalone analysis script in this release |
| Table S10 | Per-bin and per-region accuracy on the matched Xenium section | `analysis/R1.1_Xenium_validation/scripts/19_regional_five_metrics.py`, `14_export_tables.py` |
| Table S11 | Loki versus 10x annotation agreement | `analysis/R1.6_annotation_validation/scripts/compare_loki_10x_annotation.py`, `make_annotation_class_mapping.py` |
| Table S12 | Random-pair control for measured co-coupling | `analysis/R1.1_Xenium_validation/scripts/12_coupling_random_control.py` |
| Table S13 | Neighbourhood-size and correlation-threshold sensitivity | `analysis/R1.3_sensitivity/`; `analysis/R1.3_threshold_variants/statistics/`, `statistics_wa/` |
| Table S14 | Pathway-score uncertainty propagation | `analysis/R1.8_uncertainty/propagation/propagate_pathway.py`, `figure_integration/` |
| Table S15 | Region-level validation and uncertainty | `analysis/R1.8_uncertainty/region_validation/20_region_level_validation.py`–`27_density_null.py`; `analysis/Atera_validation/scripts/` |
| Table S16 | External cohort identity and per-patient concordance | `analysis/R1.10_pancancer/analysis_17ch/run_analysis_17ch.py`, `work/cross_validation/` |
| Table S17 | Virtual-Ki67 construct validity and cross-slide reproducibility | `analysis/R2.5_validation/stats/`, `production_200/scripts/`, `protein_panel/`, `signature_panel/` |
| Table S18 | Slide-level mpp values | `analysis/R2.8_mpp/scripts/build_mpp_table.py` |

## Notes

- `build_S11.py` keeps its historical filename; it assembles the
  reproducibility/construct-validity panels that appear in the final figure
  set under S9g–h. Its `/tmp/agent_*` inputs must be regenerated from the R2.5
  statistics.
- Tables S8–S9 are resource-description tables assembled from the resource
  manifest rather than from a single script committed here.
- Generated figures, source-data CSVs and supplementary workbooks are not
  tracked; the scripts recreate them from the inputs listed in
  `docs/DATA_LAYOUT.md`.
