"""Prüft, wie die Quellen der Testfragen in Chunks landen (data/chunks.jsonl).

Pro Quelle: Anzahl Chunks, die die angegebenen Seiten/Zeilen/den Abschnitt abdecken,
und deren Größe. Ziel: Die Antwort steckt in wenigen (idealerweise 1–2) Chunks.

Aufruf: python eval/chunk_abdeckung.py
"""
import json
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
chunks = [json.loads(line) for line in (ROOT / "data" / "chunks.jsonl").open()]
by_src: dict[str, list[dict]] = {}
for c in chunks:
    by_src.setdefault(c["quelle"], []).append(c)


def rng(s) -> tuple[int, int] | None:
    if s in (None, ""):
        return None
    nums = [int(x) for x in re.findall(r"\d+", str(s))]
    return (min(nums), max(nums)) if nums else None


def overlaps(a, b) -> bool:
    return a is not None and b is not None and a[0] <= b[1] and b[0] <= a[1]


def words(s: str) -> set[str]:
    return {w for w in re.findall(r"\w{4,}", s.lower())}


fragen = yaml.safe_load((ROOT / "eval" / "testfragen.yaml").read_text())
for f in fragen:
    print(f"\n{f['id']}: {f['frage'][:90]}")
    for q in f.get("quellen") or []:
        datei = q["datei"]
        cs = by_src.get(datei, [])
        if not cs:
            print(f"   – {datei}: keine Chunks (noch nicht konvertiert?)")
            continue
        hit = cs
        if q.get("seite"):
            hit = [c for c in cs if overlaps(rng(c["seiten"]), rng(q["seite"]))]
        elif q.get("zeilen"):
            parts = [rng(z) for z in str(q["zeilen"]).split(",")]
            hit = [c for c in cs if any(overlaps(rng(c["zeilen"]), p) for p in parts)]
        elif q.get("abschnitt"):
            w = words(q["abschnitt"])
            scored = sorted(cs, key=lambda c: -len(w & words(c["embed_text"])))
            best = len(w & words(scored[0]["embed_text"]))
            hit = [c for c in scored if best and len(w & words(c["embed_text"])) == best]
        sizes = ", ".join(str(c["zeichen"]) for c in hit[:6])
        where = q.get("seite") and f"S. {q['seite']}" or q.get("zeilen") and f"Z. {q['zeilen']}" or q.get("abschnitt", "")[:40]
        print(f"   {'✓' if 0 < len(hit) <= 3 else '!'} {datei.split('/')[-1]} [{where}]: "
              f"{len(hit)} von {len(cs)} Chunks (Zeichen: {sizes})")
