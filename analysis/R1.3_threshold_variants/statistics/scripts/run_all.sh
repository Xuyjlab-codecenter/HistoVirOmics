#!/usr/bin/env bash
# Reproduce the R1.3 threshold-variant statistics (t = 0.1, 0.3, 0.5, 0.7).
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PY:-/path/to/software/anaconda3/envs/vitessce/bin/python}"

"$PY" -I scripts/01_compute_fullcohort.py --workers "${WORKERS:-24}"
"$PY" -I scripts/02_summarize_fullcohort.py
"$PY" -I scripts/03_figures_fullcohort.py
"$PY" -I scripts/04_xenium_perf_ext.py
"$PY" -I scripts/05_figures_xenium.py
"$PY" -I scripts/06_key_table.py
"$PY" -I scripts/07_pilot_crosscheck.py
