"""Prüft, wie die Quellen der Testfragen in Chunks landen (data/chunks.jsonl).

Pro Quelle: Anzahl Chunks, die die angegebenen Seiten/Zeilen/den Abschnitt abdecken,
und deren Größe. Ziel: Die Antwort steckt in wenigen (idealerweise 1–2) Chunks.
`relevant_chunks` wird auch von eval/retrieval.py benutzt.

Aufruf: python eval/chunk_abdeckung.py
"""
import json
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_chunks() -> list[dict]:
    return [json.loads(line) for line in (ROOT / "data" / "chunks.jsonl").open()]


def load_questions() -> list[dict]:
    return yaml.safe_load((ROOT / "eval" / "testfragen.yaml").read_text())


def by_source(chunks: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for c in chunks:
        out.setdefault(c["quelle"], []).append(c)
    return out


def rng(s) -> tuple[int, int] | None:
    if s in (None, ""):
        return None
    nums = [int(x) for x in re.findall(r"\d+", str(s))]
    return (min(nums), max(nums)) if nums else None


def overlaps(a, b) -> bool:
    return a is not None and b is not None and a[0] <= b[1] and b[0] <= a[1]


def words(s: str) -> set[str]:
    return {w for w in re.findall(r"\w{4,}", s.lower())}


def relevant_chunks(q: dict, src: dict[str, list[dict]]) -> list[dict] | None:
    """Chunks, die eine Quellenangabe abdecken; None, wenn die Datei (noch) keine Chunks hat."""
    cs = src.get(q["datei"])
    if not cs:
        return None
    if q.get("seite"):
        return [c for c in cs if overlaps(rng(c["seiten"]), rng(q["seite"]))]
    if q.get("zeilen"):
        parts = [rng(z) for z in str(q["zeilen"]).split(",")]
        return [c for c in cs if any(overlaps(rng(c["zeilen"]), p) for p in parts)]
    if q.get("abschnitt"):
        w = words(q["abschnitt"])
        best = max(len(w & words(c["embed_text"])) for c in cs)
        return [c for c in cs if best and len(w & words(c["embed_text"])) == best]
    return cs


if __name__ == "__main__":
    src = by_source(load_chunks())
    for f in load_questions():
        print(f"\n{f['id']}: {f['frage'][:90]}")
        for q in f.get("quellen") or []:
            hit = relevant_chunks(q, src)
            if hit is None:
                print(f"   – {q['datei']}: keine Chunks (noch nicht konvertiert?)")
                continue
            sizes = ", ".join(str(c["zeichen"]) for c in hit[:6])
            where = q.get("seite") and f"S. {q['seite']}" or q.get("zeilen") and f"Z. {q['zeilen']}" or q.get("abschnitt", "")[:40]
            print(f"   {'✓' if 0 < len(hit) <= 3 else '!'} {q['datei'].split('/')[-1]} [{where}]: "
                  f"{len(hit)} von {len(src[q['datei']])} Chunks (Zeichen: {sizes})")
