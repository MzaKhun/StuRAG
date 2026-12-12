"""Bewertete Antworten zusammenfassen.

Bewertungen liegen in data/antworten/bewertung_*.json (je Lauf: Frage -> [Punkte 0-2, Flags, Notiz]),
die Antworten mit Zeiten in data/antworten/<lauf>.jsonl.

Flags: A = abgelehnt obwohl relevanter Chunk im Kontext, F = sachlicher Fehler,
       R = relevanter Chunk nicht im Kontext (Suchfehler), E = Lücke ehrlich benannt
"""
import json
import statistics as st
from pathlib import Path

DIR = Path(__file__).resolve().parent.parent / "data" / "antworten"


def main():
    grades = {}
    for f in sorted(DIR.glob("bewertung_*.json")):
        grades.update({k: v for k, v in json.loads(f.read_text()).items() if not k.startswith("_")})
    print("| Lauf | Punkte | richtig | teilweise | falsch | davon Suchfehler | falsch abgelehnt | Fehler | Zeit Median | Tokens/s |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for run, g in grades.items():
        jl = DIR / f"{run}.jsonl"
        recs = [json.loads(line) for line in jl.open()] if jl.exists() else []
        pts = [v[0] for v in g.values()]
        flags = [v[1] for v in g.values()]
        t = st.median(r["sek_gesamt"] for r in recs) if recs else float("nan")
        tps = st.median(r["tokens_pro_sek"] for r in recs if r["tokens_pro_sek"]) if recs else float("nan")
        print(f"| {run} | {sum(pts)}/{2 * len(pts)} | {pts.count(2)} | {pts.count(1)} | {pts.count(0)} | "
              f"{sum('R' in f for f in flags)} | {sum('A' in f for f in flags)} | {sum('F' in f for f in flags)} | "
              f"{t:.0f} s | {tps:.1f} |")


if __name__ == "__main__":
    main()
