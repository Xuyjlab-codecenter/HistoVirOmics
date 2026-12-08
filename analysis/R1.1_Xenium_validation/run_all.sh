#!/usr/bin/env bash
# R1.1 reproducible pipeline. Run from the workspace root.
set -euo pipefail
cd "$(dirname "$0")"

PY=python3
HP=/path/to/software/anaconda3/envs/histoplexer/bin/python

echo "[1/12] map spots and build measured RNA pseudospots"
$PY scripts/01_map_spots.py 2>&1 | tee logs/01_map_spots.log

echo "[2/12] official 405-gene / 27-protein pseudospots"
$PY scripts/01b_official_pseudospots.py 2>&1 | tee logs/01b_official_pseudospots.log

echo "[3/12] predicted ROSIE protein (needed 22 channels; reads 73 GB TIFF)"
$HP scripts/03e_extract_needed_tiff.py 2>&1 | tee logs/03e_predicted_protein_needed.log

echo "[4/12] measured protein from morphology channels (sensitivity)"
$HP scripts/03b_extract_measured_protein.py 2>&1 | tee logs/03b_measured_protein.log

echo "[5/12] RNA metrics + permutation null + regions"
$PY scripts/02b_fast_metrics_rna.py 2>&1 | tee logs/02b_fast_metrics_rna.log

echo "[6/12] protein metrics"
$PY scripts/04_metrics_protein.py 2>&1 | tee logs/04_protein_metrics.log

echo "[7/12] coupling validation (continuous + five-class)"
$PY scripts/05_coupling_validation.py 2>&1 | tee logs/05_coupling.log

echo "[8/12] coupling region concordance"
$PY scripts/05b_coupling_regions.py 2>&1 | tee logs/05b_coupling_regions.log

echo "[9/12] coupling binary metrics (same format as RNA/protein)"
$PY scripts/05c_coupling_binary_metrics.py 2>&1 | tee logs/05c_coupling_binary.log

echo "[10/12] RNA statistics tables"
$PY scripts/07_stats_tables.py 2>&1 | tee logs/07_stats_tables.log

echo "[11/12] coupling diagnostics + random control"
$PY scripts/11_coupling_diagnostics.py 2>&1 | tee logs/11_coupling_diagnostics.log
$PY scripts/12_coupling_random_control.py 2>&1 | tee logs/12_coupling_random_control.log

echo "[12/12] figures + tables"
$PY scripts/06_figure_rna.py 2>&1 | tee logs/06_figure_rna.log
$PY scripts/08_figure_protein.py 2>&1 | tee logs/08_figure_protein.log
$PY scripts/09_figure_coupling.py 2>&1 | tee logs/09_figure_coupling.log
$PY scripts/10_composite_figure.py 2>&1 | tee logs/10_composite_figure.log
$PY scripts/13_coupling_diagnostics_figure.py 2>&1 | tee logs/13_coupling_diagnostics_figure.log
$PY scripts/15_region_and_null.py 2>&1 | tee logs/15_region_and_null.log
$PY scripts/19_regional_five_metrics.py 2>&1 | tee logs/19_regional_five_metrics.log
$PY scripts/14_export_tables.py 2>&1 | tee logs/14_export_tables.log
$PY scripts/17_figure_R1.1_RNA_protein.py 2>&1 | tee logs/17_figure_R1.1.log
$PY scripts/18_figure_R1.2_coupling.py 2>&1 | tee logs/18_figure_R1.2.log

echo "done"
