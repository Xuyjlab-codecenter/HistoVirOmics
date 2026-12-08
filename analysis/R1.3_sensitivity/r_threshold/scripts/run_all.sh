#!/usr/bin/env bash
# Reproduce the R1.3 r-threshold sensitivity analysis from scratch.
set -euo pipefail
cd "$(dirname "$0")/.."

python scripts/01_compute_metrics.py --workers "${WORKERS:-16}"
python scripts/02_summarize.py
python scripts/03_figures.py
python scripts/04_boundary_diagnostic.py
