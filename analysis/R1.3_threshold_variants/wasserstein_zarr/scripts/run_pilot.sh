#!/bin/bash
# Reproduce the exploratory v2 morphology-Wasserstein geneXprotein_wa pilot.
# Writes only under R1.3_threshold_variants/wasserstein_zarr.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
PY=/path/to/software/anaconda3/envs/vitessce/bin/python
SAMPLES=(
  0f71fe6d-ffbd-489d-a378-e4d73057f828
  5a8b25d2-c646-40aa-b9c7-f87de4a4757d
)
for S in "${SAMPLES[@]}"; do
  "$PY" "$HERE/build_v2_base.py" "$S" | tee "$ROOT/logs/build_${S:0:8}.log"
  "$PY" "$HERE/make_threshold_stores.py" "$S" | tee "$ROOT/logs/thresholds_${S:0:8}.log"
done
"$PY" "$HERE/verify_stores.py" | tee "$ROOT/logs/verify.log"
"$PY" "$HERE/benchmark_extrapolate.py" | tee "$ROOT/logs/benchmark.log"
"$PY" "$HERE/write_status.py" | tee "$ROOT/logs/status.log"
