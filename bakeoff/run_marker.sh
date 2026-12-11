#!/bin/bash
# Marker auf allen Testseiten, mit Seitentrennern. Aufruf: bash bakeoff/run_marker.sh [mode]
set -e
cd "$(dirname "$0")/.." && source .cache/env.sh
MODE="${1:-auto}"
OUT="bakeoff/results/marker_$MODE"; mkdir -p "$OUT"
for pdf in bakeoff/samples/*.pdf; do
  name=$(basename "$pdf" .pdf)
  [ -f "$OUT/$name.md" ] && continue  # schon verarbeitet
  start=$(date +%s)
  .venvs/marker/bin/marker_single "$pdf" --output_dir "$OUT/raw" --output_format markdown \
      --paginate_output --mode "$MODE" > "$OUT/$name.log" 2>&1
  echo "$name $(( $(date +%s) - start ))s" | tee -a "$OUT/timing.txt"
  cp "$OUT/raw/$name/$name.md" "$OUT/$name.md"
done
