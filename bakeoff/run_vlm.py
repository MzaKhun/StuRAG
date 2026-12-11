"""Lokales Vision-Modell (Ollama) wandelt jede Testseite als Bild in Markdown um, inkl. Diagrammbeschreibung.

Aufruf: python bakeoff/run_vlm.py [modell]   (Standard: qwen3-vl:4b)
"""
import base64
import json
import sys
import time
import urllib.request
from pathlib import Path

MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen3-vl:4b"
ROOT = Path(__file__).parent
OUT = ROOT / "results" / f"vlm_{MODEL.replace(':', '_')}"
OUT.mkdir(parents=True, exist_ok=True)

PROMPT = """Wandle diese Vorlesungsfolie in sauberes Markdown um.
Regeln:
- Übernimm den gesamten Text wörtlich, in Originalsprache. Nichts zusammenfassen, nichts erfinden.
- Folientitel als '## Titel'. Fußzeilen, Logos und Seitenzahlen weglassen.
- Formeln als LaTeX ($...$ inline, $$...$$ abgesetzt).
- Code als Codeblock mit Sprache, Zeilenumbrüche und Einrückung erhalten, Zeilennummern weglassen.
- Tabellen als Markdown-Tabelle.
- Für jedes Diagramm oder Bild: '> [Abbildung] ' gefolgt von 1–3 Sätzen, was es inhaltlich zeigt (Achsen, Beschriftungen, Aussage).
Gib nur das Markdown aus."""


def ask(img_path: Path) -> str:
    body = {
        "model": MODEL,
        "prompt": PROMPT,
        "images": [base64.b64encode(img_path.read_bytes()).decode()],
        "stream": False,
        "think": False,
        "options": {"temperature": 0, "num_ctx": 8192},
    }
    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/generate",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.loads(r.read())["response"].strip()


for deck in sorted(p for p in (ROOT / "samples").iterdir() if p.is_dir()):
    t = time.time()
    pages = [ask(png) for png in sorted(deck.glob("*.png"))]
    (OUT / f"{deck.name}.md").write_text("\n\n<!-- SEITE -->\n\n".join(pages))
    line = f"{deck.name} {time.time() - t:.0f}s"
    print(line, flush=True)
    with open(OUT / "timing.txt", "a") as f:
        f.write(line + "\n")
