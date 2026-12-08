#!/bin/bash
# Run one Atera sample: tile features -> chunked STPath -> metrics.
# Usage: ./run_one_atera.sh <sample> <he_tif> <organ> <meta_json>
set -euo pipefail
cd "$(dirname "$0")/.."

SAMPLE="$1"
HE="$2"
ORGAN="$3"
META="$4"
SPOT_DIR="stpath/$SAMPLE"

mkdir -p "$SPOT_DIR" logs results
echo "[$(date)] $SAMPLE stage1"
python -I scripts/11_stage1_generic.py --he "$HE" --out-dir "$SPOT_DIR" \
  > "logs/${SAMPLE}_stage1.log" 2>&1
echo "[$(date)] $SAMPLE stage2"
python -I scripts/12_stage2_generic.py --spot-dir "$SPOT_DIR" --organ "$ORGAN" \
  > "logs/${SAMPLE}_stage2.log" 2>&1
echo "[$(date)] $SAMPLE metrics"
python -I scripts/13_metrics_generic.py --sample "$SAMPLE" --data-dir data \
  --spot-dir "$SPOT_DIR" --out-dir results --meta "$META" \
  > "logs/${SAMPLE}_metrics.log" 2>&1
echo "[$(date)] $SAMPLE done"
