#!/usr/bin/env bash
# Reproduce the EXPLORATORY geneXprotein_wa threshold-variant statistics
# (t = 0.1, 0.3, 0.5, 0.7) for the full 1,007-sample cohort.
#
# The v2 morphology-Wasserstein metric failed its pre-registered reliability
# gate G1; every output of this pipeline is exploratory, not confirmatory.
#
# Matched-Xenium performance is NOT extended to the WA stores: the Xenium
# pipeline does not consume the Visium geneXprotein maps (it recomputes
# predicted/measured local r inside Xenium kNN neighbourhoods from the R1.1
# Xenium inputs), so there is no WA map to reuse at Xenium spots.
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PY:-/path/to/software/anaconda3/envs/vitessce/bin/python}"

"$PY" -I scripts/01_compute_fullcohort_wa.py --workers "${WORKERS:-24}"
"$PY" -I scripts/02_summarize_wa.py
"$PY" -I scripts/03_figures_wa.py
"$PY" -I scripts/04_crosscheck_threshold_stats.py
