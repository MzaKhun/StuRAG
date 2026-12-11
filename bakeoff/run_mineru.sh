#!/bin/bash
# MinerU (nur lokal: parse_server.local.mode=managed, remote.url auf 127.0.0.1:9 umgebogen)
set -e
cd "$(dirname "$0")/.." && source .cache/env.sh
M=.venvs/mineru/bin/mineru
$M config show | grep -q "127.0.0.1:9" || { echo "ABBRUCH: Remote-URL nicht blockiert"; exit 1; }
OUT=bakeoff/results/mineru; mkdir -p "$OUT"
for pdf in bakeoff/samples/*.pdf; do
  name=$(basename "$pdf" .pdf)
  [ -f "$OUT/$name.md" ] && continue  # schon verarbeitet
  start=$(date +%s)
  $M parse "$(pwd)/$pdf" -p all --tier standard --force --wait 1800 -o "$OUT/$name.md" > "$OUT/$name.log" 2>&1
  echo "$name $(( $(date +%s) - start ))s" | tee -a "$OUT/timing.txt"
done
