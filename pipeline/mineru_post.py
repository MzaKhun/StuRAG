"""MinerU-Markdown + Textebene des PDFs für Abbildungen + Störtext-Bereinigung.

MinerU ersetzt Abbildungen (image, chart) durch einen Platzhalter
`![Image block](doc:<id>/tier:<tier>/page:<P>/block:<N>)` und verliert dabei
Beschriftungen, die als Text im PDF stehen (z. B. IP-Adressen in Netzwerkdiagrammen).
Dieses Modul ersetzt jeden Platzhalter durch den Text, den die PDF-Textebene
innerhalb der Bounding Box des Blocks enthält.

Außerdem werden Blöcke, die MinerU als header/footer/page_number/aside_text
einstuft, bereinigt (siehe `classify`):
  - entfernt: Seitenzahlen, Logos/leere Blöcke, Klausur-Codes, „Seite leer“, Punktekästchen
  - Folientitel (header oben links, kurz) -> `## Titel`
  - übriger Kopf-/Fußzeilentext -> `<!-- kontext: … -->` am Seitenanfang

Einstieg: `postprocess(pdf, md)` mit
  - pdf: Original-PDF (genau die Seiten, die MinerU geparst hat)
  - md:  MinerU-Markdown
Benötigt das MinerU-Zwischenformat mit Block-Koordinaten unter
~/.mineru/doclib/parsed/<sha256>/<tier>/*.json (Dateiname <von>-<bis>_<zeitstempel>.json).
Verwendet von pipeline/convert_pdfs.py und bakeoff/mineru_plus_text.py.
"""
import hashlib
import json
import math
import re
from pathlib import Path

import pdfplumber

PARSED = Path.home() / ".mineru" / "doclib" / "parsed"

PLACEHOLDER = re.compile(r"!\[[^\]]*\]\(doc:[0-9a-f]+/tier:(\w+)/page:(\d+)/block:(\d+)\)")
FIGURE_TYPES = {"image", "chart"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_blocks(pdf: Path, tier: str) -> dict[tuple[int, int], dict]:
    """(Seite 1-basiert, Platzhalter-Blocknummer) -> Block aus dem MinerU-Zwischenformat."""
    digest = sha256(pdf)
    runs = sorted((PARSED / digest[:2] / digest / tier).glob("*.json"), key=lambda p: p.stat().st_mtime)
    if not runs:
        raise FileNotFoundError(f"Kein MinerU-Zwischenformat für {pdf.name} ({tier})")
    blocks = {}
    for run in runs:  # ältere zuerst, neuere überschreiben
        start = int(re.match(r"(\d+)", run.name).group(1))
        data = json.loads(run.read_text())
        idxs = [pg["page_idx"] for pg in data["pages"]]
        # page_idx kann relativ zum Teilbereich oder absolut sein
        offset = start - 1 if idxs and min(idxs) == 0 and start > 1 else 0
        for page in data["pages"]:
            for b in page.get("blocks", []):   # leere Seiten haben keine Blöcke
                # Platzhalter zählen Blöcke ab 1, das Zwischenformat ab 0
                blocks[(page["page_idx"] + offset + 1, b["index"] + 1)] = b
    return blocks


MIN_ALNUM = 8  # weniger Buchstaben/Ziffern = Punktekästchen o. Ä., kein Inhalt


def not_diagonal(obj: dict) -> bool:
    """Schräg gesetzte Zeichen (Wasserzeichen wie „Lösungsvorschlag“, ca. 45°) verwerfen.
    Waagerechter, um 90° gedrehter und leicht geneigter Text (Pfeilbeschriftungen in
    Ablaufdiagrammen wie „SYN, SEQ=x“, wenige Grad) bleibt erhalten."""
    if obj.get("object_type") != "char":
        return True
    a, b = obj["matrix"][0], obj["matrix"][1]
    angle = abs(math.degrees(math.atan2(b, a))) % 90
    return angle < 20 or angle > 70


PAGE_MARK = re.compile(r"^<!-- page \d+ of \d+ -->[ \t]*$", re.M)
EXAM_CODE = re.compile(r"\d{4}-\d{2}-\d{4}-E\d{4}-\d{2}")
EMPTY_PAGE = re.compile(r"Seite leer|Page empty")
RUNNING_TYPES = {"header", "footer", "page_number", "aside_text"}


def flat(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(flat(c) for c in content)
    if isinstance(content, dict):
        return flat(content.get("content", ""))
    return ""


def norm(text: str) -> str:
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)  # Markdown-Links -> Linktext
    return re.sub(r"\s+", " ", text).strip()


def classify(block: dict) -> str | None:
    """drop | title | context | None (unverändert lassen)."""
    kind = block["type"]
    text = norm(flat(block["content"]))
    alnum = sum(ch.isalnum() for ch in text)
    if kind == "page_number":
        return "drop"
    if kind == "aside_text":
        # Randnotizen nur entfernen, wenn eindeutig Klausur-Code oder Punktekästchen
        if EXAM_CODE.search(text) or not any(ch.isalpha() for ch in text):
            return "drop"
        return None
    if kind in ("header", "footer"):
        if alnum < 4 or EXAM_CODE.search(text) or EMPTY_PAGE.search(text):
            return "drop"  # Logo („TUM“), leere Blöcke, Klausur-Metadaten
        x0, y0 = block["bbox"][0], block["bbox"][1]
        if kind == "header" and x0 < 0.2 and y0 < 0.12 and len(text) <= 60:
            return "title"  # Beamer-Folientitel oben links
        return "context"
    return None


def clean_running_text(md: str, blocks: dict[tuple[int, int], dict]) -> tuple[str, dict[str, int]]:
    """Kopf-/Fußzeilen, Seitenzahlen und Randnotizen im MinerU-Markdown bereinigen."""
    stats = {"drop": 0, "title": 0, "context": 0, "nicht_gefunden": 0}
    marks = list(PAGE_MARK.finditer(md))
    if marks:
        head = md[: marks[0].start()]
        sections = [(m.group(0), md[m.end(): marks[i + 1].start() if i + 1 < len(marks) else len(md)])
                    for i, m in enumerate(marks)]
    else:
        head, sections = "", [("", md)]

    out = [head]
    for page_no, (mark, body) in enumerate(sections, start=1):
        paras = re.split(r"\n\s*\n", body.strip("\n"))
        context = []
        page_blocks = sorted((b for (p, _), b in blocks.items() if p == page_no), key=lambda b: b["index"])
        for block in page_blocks:
            if block["type"] not in RUNNING_TYPES:
                continue
            action = classify(block)
            text = norm(flat(block["content"]))
            if action is None or not text:
                continue
            # Fußzeilen/Seitenzahlen stehen am Seitenende -> von hinten suchen
            order = range(len(paras)) if block["type"] == "header" else range(len(paras) - 1, -1, -1)
            hit = next((i for i in order if paras[i] is not None and norm(paras[i]) == text), None)
            if hit is None:
                stats["nicht_gefunden"] += 1
                continue
            stats[action] += 1
            if action == "title":
                paras[hit] = f"## {text}"
            else:
                paras[hit] = None
                if action == "context" and text not in context:
                    context.append(text)
        kept = [p for p in paras if p is not None]
        if context:
            kept.insert(0, "<!-- kontext: " + " | ".join(c.replace("--", "–") for c in context) + " -->")
        out.append((mark + "\n\n" if mark else "") + "\n\n".join(kept) + "\n\n")
    return "".join(out).rstrip() + "\n", stats


def text_in_bbox(page: pdfplumber.page.Page, bbox: list[float]) -> str:
    """Text der PDF-Textebene innerhalb einer normierten Bounding Box [x0, y0, x1, y1] (oben links = 0)."""
    x0, y0, x1, y1 = bbox
    w, h = page.width, page.height
    box = (max(0, x0 * w - 1), max(0, y0 * h - 1), min(w, x1 * w + 1), min(h, y1 * h + 1))
    region = page.crop(box).filter(not_diagonal)
    text = region.extract_text(x_tolerance=1.5, y_tolerance=3) or ""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if sum(ch.isalnum() for ch in "".join(lines)) < MIN_ALNUM:
        return ""
    return "\n".join(lines)


def postprocess(pdf: Path, md: str) -> tuple[str, dict[str, int]]:
    """MinerU-Markdown bereinigen und Abbildungen mit Text aus der PDF-Textebene füllen."""
    tiers = set(t for t, _, _ in PLACEHOLDER.findall(md)) or {"standard"}
    blocks_by_tier: dict[str, dict] = {t: load_blocks(pdf, t) for t in tiers}
    md, stats = clean_running_text(md, blocks_by_tier[sorted(tiers)[0]])
    stats.update(abb_gefuellt=0, abb_leer=0)

    with pdfplumber.open(pdf) as doc:
        def replace(m: re.Match) -> str:
            tier, page_no, block_no = m.group(1), int(m.group(2)), int(m.group(3))
            block = blocks_by_tier[tier].get((page_no, block_no))
            if block is None or block["type"] not in FIGURE_TYPES or page_no > len(doc.pages):
                stats["abb_leer"] += 1
                return "<!-- Abbildung ohne Textebene -->"
            text = text_in_bbox(doc.pages[page_no - 1], block["bbox"])
            if not text:
                stats["abb_leer"] += 1
                return "<!-- Abbildung ohne Textebene -->"
            stats["abb_gefuellt"] += 1
            quoted = "\n".join(f"> {ln}" for ln in text.splitlines())
            return f"> **[Abbildung – Text aus der Grafik]**\n{quoted}"

        result = PLACEHOLDER.sub(replace, md)
    return result, stats
