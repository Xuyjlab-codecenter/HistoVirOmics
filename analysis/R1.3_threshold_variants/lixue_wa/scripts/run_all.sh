#!/bin/bash
set -u
ROOT=/path/to/histoviriomics/analysis/R1.3_threshold_variants/lixue_wa
PY=/path/to/software/anaconda3/envs/vitessce/bin/python
OUT=/path/to/histoviriomics/slices_lixue_wa_staging
mkdir -p "$OUT" "$ROOT/logs"
one() {
  s="$1"
  d="$OUT/$s/lixue_wa"
  if [ -d "$d/lixue.zarr" ] && [ -f "$d/mechanical_pressure_scores.csv" ] && [ -f "$d/mechanical_pressure_3d_original.html" ]; then
    echo "SKIP $s" >> "$ROOT/logs/status.tsv"; return 0
  fi
  if "$PY" "$ROOT/scripts/build_lixue_wa.py" "$s" --out-root "$OUT" > "$ROOT/logs/$s.log" 2>&1; then
    echo "OK $s" >> "$ROOT/logs/status.tsv"
  else
    echo "FAIL $s" >> "$ROOT/logs/status.tsv"
  fi
}
export -f one; export ROOT PY OUT
cat "$ROOT/scripts/samples.txt" | xargs -P4 -I{} bash -c 'one "$@"' _ {}
echo DONE >> "$ROOT/logs/status.tsv"
