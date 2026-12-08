# Visualization code

The manuscript figure assembly code is in:

- `../analysis/Validation_Figures/scripts/` — main Figs. 1–3, supplementary
  figure assembly, source-data export and manifest/QA generation.

Validation figure scripts are kept next to the analysis that produces their
values:

| Figure | Script location |
|---|---|
| Supplementary Fig. S7 (RNA validation) | `../analysis/R1.1_Xenium_validation/scripts/06_figure_rna.py`, `17_figure_R1.1_RNA_protein.py` |
| Supplementary Fig. S8 (protein validation) | `../analysis/R1.1_Xenium_validation/scripts/08_figure_protein.py`, `17_figure_R1.1_RNA_protein.py`, `19_regional_five_metrics.py` |
| Supplementary Fig. S9 (coupling, sensitivity, uncertainty, clinical) | `../analysis/R1.1_Xenium_validation/scripts/05_coupling_validation.py`, `09_figure_coupling.py`, `11_coupling_diagnostics.py`, `12_coupling_random_control.py`, `13_coupling_diagnostics_figure.py`, `16_global_coupling_figure.py`, `18_figure_R1.2_coupling.py`; `../analysis/R1.3_sensitivity/scripts/20_R1.3_summary_figure.py`–`25_R1.3_full_composite.py`; `../analysis/R1.8_uncertainty/figure_integration/10_figure_R1.8_pathway_uncertainty.py` |
| Supplementary Fig. S10 (pancancer) | `../analysis/R1.10_pancancer/figures/make_fig_R1.10.py` |
| Supplementary Fig. S11 (annotation) | `../analysis/R1.6_annotation_validation/scripts/make_fig_R1.6.py` |
| Main Fig. 2f (resource scale/density) | `../analysis/resource_scale_density/scripts/plot_density.py`, `plot_density_rotated.py` |
| Supplementary Fig. S15 (Atera/region validation) | `../analysis/Atera_validation/scripts/04_atera_compare_figure.py`, `14_multi_sample_figure.py`; `../analysis/R1.8_uncertainty/region_validation/` |

Scripts write figures and source data relative to their analysis directory;
those outputs are not tracked.
