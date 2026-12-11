"""Bakeoff: MinerU-Ausgaben der Testseiten nachbearbeiten (pipeline/mineru_post.py).

Eingabe:  bakeoff/samples/<name>.pdf, bakeoff/results/mineru/<name>.md
Ausgabe:  bakeoff/results/mineru_text/<name>.md
Aufruf:   python bakeoff/mineru_plus_text.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT.parent / "pipeline"))
from mineru_post import postprocess  # noqa: E402

SRC = ROOT / "results" / "mineru"
OUT = ROOT / "results" / "mineru_text"

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for md in sorted(SRC.glob("*.md")):
        text, st = postprocess(ROOT / "samples" / f"{md.stem}.pdf", md.read_text())
        (OUT / md.name).write_text(text)
        print(f"{md.stem}: {st}")
