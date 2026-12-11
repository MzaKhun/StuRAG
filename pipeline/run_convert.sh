#!/bin/bash
# Startet die Konvertierung aller Vault-PDFs im Hintergrund und hält den Mac wach.
# Fortsetzbar: einfach erneut starten. Fortschritt: data/convert_log.jsonl, Ausgabe: data/convert.out
cd "$(dirname "$0")/.." && source .cache/env.sh
mkdir -p data
nohup caffeinate -ims .venvs/tools/bin/python pipeline/convert_pdfs.py "$@" >> data/convert.out 2>&1 &
echo "gestartet, PID $!"
