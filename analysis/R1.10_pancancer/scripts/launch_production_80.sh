#!/usr/bin/env bash
# R1.10 pan-cancer 80-slide production launch (crop -> STPath -> ROSIE).
#
#   bash /path/to/histoviriomics/analysis/R1.10_pancancer/scripts/launch_production_80.sh
#   DRY_RUN=1 bash .../launch_production_80.sh      # print the dry-run plan only
#
# Wraps scripts/run_pancancer_80.py: 7 concurrent crop processes, then STPath
# on GPU 0 and ROSIE on GPU 1 concurrently.  The runner is resumable; rerunning
# this script skips every slide whose outputs are already valid.
set -euo pipefail

ROOT="/path/to/histoviriomics/analysis/R1.10_pancancer"
COHORT="$ROOT/cohort/cohort_80_adapter.csv"
PY="/path/to/software/anaconda3/bin/python"

ARGS=(
  "$ROOT/scripts/run_pancancer_80.py"
  --cohort-csv "$COHORT"
  --crop-root "$ROOT/tissue_crops"
  --out-root "$ROOT"
  --scripts-dir "$ROOT/scripts"
  --stages crop,stpath,rosie
  --crop-workers 7
  --stpath-gpu 0
  --rosie-gpu 1
)

mkdir -p "$ROOT/logs"
cd "$ROOT"

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  exec "$PY" "${ARGS[@]}" --dry-run
fi

PYTHONUNBUFFERED=1 nohup "$PY" "${ARGS[@]}" \
  > "$ROOT/logs/pancancer_80_console.log" 2>&1 &

echo "launched pid=$!"
echo "console: $ROOT/logs/pancancer_80_console.log"
echo "qc:      $ROOT/qc_pancancer_80.csv"
echo "fails:   $ROOT/failures_pancancer_80.csv"
