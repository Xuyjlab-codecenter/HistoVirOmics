#!/usr/bin/env bash
# R2.5 200-slide production launch (TCGA-BRCA case-cohort).
# This file does NOT run on its own; execute it to start the 200-slide run.
#
#   bash /path/to/histoviriomics/analysis/R2.5_validation/production_200/scripts/launch_production_200.sh
#
# GPU plan: Loki on GPU 1; STPath then ROSIE on GPU 0 (Loki overlaps the
# GPU-0 chain by default). Crop uses 7 workers.
set -euo pipefail

ROOT="/path/to/histoviriomics/analysis/R2.5_validation/production_200"
COHORT="/path/to/histoviriomics/analysis/R2.5_validation/tcga_pilot/cohort_200_casecohort.csv"

cd "$ROOT"
PYTHONUNBUFFERED=1 nohup /path/to/software/anaconda3/bin/python \
  "$ROOT/scripts/run_production_200.py" \
  --cohort-csv "$COHORT" \
  --crop-root "$ROOT/tissue_crops" \
  --out-root "$ROOT" \
  --stages crop,loki,stpath,rosie \
  --crop-workers 7 \
  --loki-gpu 1 \
  --other-gpu 0 \
  > "$ROOT/logs/production_200_console.log" 2>&1 &

echo "launched pid=$!"
echo "console: $ROOT/logs/production_200_console.log"
echo "qc:      $ROOT/qc_production.csv"
echo "fails:   $ROOT/failures.csv"
