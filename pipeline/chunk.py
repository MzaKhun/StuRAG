"""Strukturbewusstes Chunking aller Quellen -> data/chunks.jsonl

Quellen:
  - Vault-Notizen (.md) in `20 Berreiche/` und `40 Archiv/` (ohne `Folien_md/`, `CLAUDE.md`)
  - konvertierte PDFs aus data/markdown/ (Quelle = Original-PDF im Vault)
  - Code-Repos ~/Informatik/{FPV,GBS_Repos,PGDP}

Regeln je Dokumenttyp: siehe docs/DOKUMENTATION.md, Abschnitt „Chunking“.
Jeder Chunk hat `text` (Inhalt) und `embed_text` (Kopfzeile mit Kurs, Typ,
Dokument und Überschriftenpfad + Inhalt; das wird eingebettet).

Aufruf: python pipeline/chunk.py
"""
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

HOME = Path.home()
VAULT = HOME / "Informatik" / "Vault"
PROJECT = Path(__file__).resolve().parent.parent
CONVERTED = PROJECT / "data" / "markdown"
OUT = PROJECT / "data" / "chunks.jsonl"
REPOS = {"FPV": HOME / "Informatik" / "FPV", "GBS": HOME / "Informatik" / "GBS_Repos",
         "PGDP": HOME / "Informatik" / "PGDP"}
CODE_EXT = {".ml": "ocaml", ".mli": "ocaml", ".c": "c", ".h": "c", ".S": "asm", ".java": "java", ".py": "python"}

MAX = 1500        # Zeichen pro Text-Chunk (weich: atomare Blöcke dürfen bis HARD_MAX)
HARD_MAX = 3000
MIN = 200         # kleinere Abschnitte werden mit dem nächsten zusammengelegt
CARD_MAX = 4000   # Karteikarte bleibt bis hier ein Chunk
CODE_MAX = 2000

TYP_LABEL = {"karteikarte": "Karteikarte", "zusammenfassung": "Zusammenfassung", "kochrezept": "Kochrezept",
             "notiz": "Notiz", "folien": "Folien", "tutorfolien": "Tutorfolien", "skript": "Skript",
             "klausur": "Altklausur", "loesung": "Musterlösung", "cheatsheet": "Cheatsheet",
             "uebung": "Übung", "aufgabe": "Aufgabenstellung", "code": "Code", "sonstig": "Dokument"}


# ------------------------------------------------------------------ Klassifikation

def doc_type(rel: str) -> str:
    r = rel.lower()
    name = r.rsplit("/", 1)[-1]
    if "/flashcards/" in r:
        return "karteikarte"
    if "/zusammenfassungen/" in r:
        return "zusammenfassung"
    if "/kochrezepte/" in r:
        return "kochrezept"
    if "cheatsheet" in r:
        return "cheatsheet"
    if name.startswith("tut-") or "tutor" in name:
        return "tutorfolien"
    if "solution" in name or "loesung" in name or "lösung" in name:
        return "loesung"
    if "/altklausuren/" in r or re.search(r"(endterm|midterm|klausur|exam)", name):
        return "klausur"
    if "skript" in name or "script" in name:
        return "skript"
    if "/folien" in r or "slides" in name or "vorlesung" in name:
        return "folien"
    if "/aufgabenstellungen/" in r or name == "problem.md":
        return "aufgabe"
    if "/übungen/" in r or "/homework/" in r or "uebung" in r or "tutorial" in name:
        return "uebung"
    if "/notizen/" in r or "/notes/" in r:
        return "notiz"
    return "sonstig"


def course_of(rel: str) -> str:
    parts = rel.split("/")
    return parts[1] if len(parts) > 2 else "?"


# ------------------------------------------------------------------ Markdown -> Blöcke

@dataclass
class Block:
    kind: str            # heading | text | page
    text: str = ""
    level: int = 0
    page: int | None = None


FENCE = re.compile(r"^(```|~~~)")
SUBTASK = re.compile(r"^(\*\*)?([a-z])\)")   # „a)“ in Klausuren; „(a)“ sind Antwortoptionen
GENERIC_TITLE = re.compile(r"^(examples?|beispiele?|example \d+|beispiel \d+|fortsetzung|forts\.|\(?cont(inued|\.)?\)?|"
                           r"übung|exercise|aufgabe|quiz|zusammenfassung|summary|recap|wiederholung)\b", re.I)
PAGE = re.compile(r"^<!-- page (\d+) of \d+ -->\s*$")
CONTEXT = re.compile(r"^<!-- kontext: .* -->\s*$")
HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")


def clean_note(text: str) -> str:
    text = re.sub(r"\A---\n.*?\n---\n", "", text, flags=re.S)          # Frontmatter
    text = re.sub(r"%%.*?%%", "", text, flags=re.S)                     # Obsidian-Kommentare, Decks-Marker
    return text


def frontmatter(text: str) -> dict:
    m = re.match(r"\A---\n(.*?)\n---\n", text, flags=re.S)
    if not m:
        return {}
    return dict(re.findall(r"^(\w+):[ \t]*(.+)$", m.group(1), flags=re.M))   # [ \t]: leeres Feld nimmt nicht die nächste Zeile


def to_blocks(md: str) -> list[Block]:
    """Absätze, Überschriften und Seitenwechsel; Code-, Formel- und Tabellenblöcke bleiben atomar."""
    blocks: list[Block] = []
    buf: list[str] = []
    fence = None
    math = False

    def flush():
        if buf and "".join(buf).strip():
            blocks.append(Block("text", "\n".join(buf).strip()))
        buf.clear()

    for line in md.splitlines():
        if fence:
            buf.append(line)
            if line.strip().startswith(fence):
                fence = None
            continue
        if math:
            buf.append(line)
            if line.strip() == "$$":
                math = False
            continue
        if m := FENCE.match(line.strip()):
            flush()
            fence = m.group(1)
            buf.append(line)
            continue
        if line.strip() == "$$":
            math = True
            buf.append(line)
            continue
        if m := PAGE.match(line):
            flush()
            blocks.append(Block("page", page=int(m.group(1))))
            continue
        if CONTEXT.match(line) or line.strip() in ("<!-- Abbildung ohne Textebene -->",):
            continue
        if (m := HEADING.match(line)) and not re.search(r"[^\W\d_]", m.group(2)):
            continue  # „## 01“, „## 0 1 2“: als Überschrift erkannte Punktekästchen
        if (m := HEADING.match(line)) and SUBTASK.match(m.group(2)):
            line = m.group(2)  # „## b) …“: Teilaufgabe ist Text, keine neue Überschrift
        if m := HEADING.match(line):
            flush()
            blocks.append(Block("heading", m.group(2).strip(), level=len(m.group(1))))
            continue
        if not line.strip():
            flush()
            continue
        buf.append(line)
    flush()
    return blocks


# ------------------------------------------------------------------ Abschnitte -> Chunks

@dataclass
class Section:
    path: list[str]
    parts: list[str] = field(default_factory=list)
    pages: set = field(default_factory=set)

    @property
    def size(self) -> int:
        return sum(len(p) + 2 for p in self.parts)




def sections(blocks: list[Block], split_level: int, page_split: bool) -> list[Section]:
    out: list[Section] = []
    stack: list[tuple[int, str]] = []
    page = None
    cur = Section([])
    for b in blocks:
        if b.kind == "page":
            page = b.page
            if page_split:
                out.append(cur)
                cur = Section([t for _, t in stack])
            continue
        if b.kind == "heading":
            text = b.text
            if page_split and GENERIC_TITLE.match(text):
                prev = next((t for lvl, t in reversed(stack) if lvl == b.level), None)
                if prev:
                    text = f"{prev.split(' – ')[0]} – {text}"   # „Newton's Interpolation Formula – Example“
            if page_split and cur.parts:
                # Folien: nur die erste Überschrift einer Seite ist der Folientitel,
                # weitere (z. B. „TCP-Header:“) bleiben als Text in derselben Folie
                cur.parts.append(f"**{b.text}**")
                continue
            stack = [(lvl, t) for lvl, t in stack if lvl < b.level] + [(b.level, text)]
            if b.level <= split_level or page_split:
                out.append(cur)
                cur = Section([t for _, t in stack])
            else:
                cur.parts.append(f"{'#' * b.level} {b.text}")
            if page is not None:
                cur.pages.add(page)
            continue
        cur.parts.append(b.text)
        if page is not None:
            cur.pages.add(page)
    out.append(cur)
    return [s for s in out if s.parts]


def split_big(text: str, limit: int) -> list[str]:
    """Einzelner Block über HARD_MAX: an Zeilen, notfalls an Sätzen trennen."""
    if len(text) <= HARD_MAX:
        return [text]
    units = text.splitlines() if "\n" in text else re.split(r"(?<=[.!?])\s+", text)
    out, cur = [], ""
    for u in units:
        if cur and len(cur) + len(u) + 1 > limit:
            out.append(cur)
            cur = ""
        cur = f"{cur}\n{u}" if cur else u
    if cur:
        out.append(cur)
    return out


def pack(sec: Section, limit: int, subtask_breaks: bool) -> list[Section]:
    """Abschnitt in Stücke <= limit packen, nur an Blockgrenzen."""
    if sec.size <= limit:
        return [sec]
    pieces, cur = [], Section(sec.path, pages=set(sec.pages))
    for part in sec.parts:
        for unit in split_big(part, limit):
            # neue Teilaufgabe beginnt neuen Chunk, aber Einleitung bleibt bei der ersten Teilaufgabe
            new_subtask = (subtask_breaks and SUBTASK.match(unit) and cur.size >= MIN
                           and any(SUBTASK.match(x) for x in cur.parts))
            if cur.parts and (cur.size + len(unit) > limit or new_subtask):
                pieces.append(cur)
                cur = Section(sec.path, pages=set(sec.pages))
            cur.parts.append(unit)
    pieces.append(cur)
    return pieces


def merge_small(secs: list[Section], limit: int) -> list[Section]:
    """Zu kleine Abschnitte mit dem Nachfolger zusammenlegen (gemeinsamer Pfad bleibt)."""
    out: list[Section] = []
    for s in secs:
        if out and out[-1].size < MIN and out[-1].size + s.size <= limit:
            prev = out.pop()
            common = [a for a, b in zip(prev.path, s.path) if a == b]
            title = s.path[len(common):]
            body = ([f"**{' › '.join(title)}**"] if title and title != prev.path[len(common):] else [])
            prev_title = prev.path[len(common):]
            head = [f"**{' › '.join(prev_title)}**"] if prev_title else []
            out.append(Section(common, head + prev.parts + body + s.parts, prev.pages | s.pages))
        else:
            out.append(s)
    return out


def dedupe_animation(secs: list[Section]) -> list[Section]:
    """Folien-Animationsschritte: Seite fällt weg, wenn ihr Inhalt fast ganz in der nächsten steckt."""
    def words(s):
        return set(re.findall(r"\w+", " ".join(s.parts).lower()))
    out = []
    for i, s in enumerate(secs):
        if i + 1 < len(secs) and s.path == secs[i + 1].path:
            a, b = words(s), words(secs[i + 1])
            if a and len(a & b) / len(a) >= 0.9:
                secs[i + 1].pages |= s.pages
                continue
        out.append(s)
    return out


def chunk_markdown(md: str, typ: str) -> list[Section]:
    blocks = to_blocks(md)
    if typ == "karteikarte":
        secs = sections(blocks, split_level=2, page_split=False)
        return [p for s in secs for p in pack(s, CARD_MAX, False)]
    if typ in ("folien", "tutorfolien"):
        secs = dedupe_animation(sections(blocks, split_level=6, page_split=True))
        # aufeinanderfolgende Folien mit gleichem Titel zusammen, solange <= MAX
        merged: list[Section] = []
        for s in secs:
            if merged and merged[-1].path == s.path and merged[-1].size + s.size <= MAX:
                merged[-1].parts += s.parts
                merged[-1].pages |= s.pages
            else:
                merged.append(s)
        secs = merge_small(merged, MAX)
        return [p for s in secs for p in pack(s, MAX, False)]
    secs = sections(blocks, split_level=3, page_split=False)
    secs = merge_small(secs, MAX)
    pieces = [p for s in secs for p in pack(s, MAX, typ in ("klausur", "loesung", "uebung"))]
    if typ in ("klausur", "loesung", "uebung"):
        for p in pieces:   # „Aufgabe 5 …“ + Teil „a)“ -> zusätzlich „Aufgabe 5a“ im Pfad
            nr = next((m.group(1) for t in reversed(p.path) if (m := re.match(r"Aufgabe\s+(\d+)", t))), None)
            letters = [m.group(2) for x in p.parts if (m := SUBTASK.match(x))]
            if nr and letters:
                p.path = p.path + [f"Aufgabe {nr}{', '.join(letters)}"]
    return pieces


# ------------------------------------------------------------------ Code

DEF_START = {
    "java": re.compile(r"^\s{0,4}(?:@\w+|/\*\*|(?:public|private|protected|static|final|abstract|class|interface|enum|record)\b|[\w<>\[\], ?]+\s+\w+\s*\([^;]*$)"),
    "c": re.compile(r"^(?:/\*|//|#define|static|struct|typedef|enum|union|[A-Za-z_][\w \*]*\s\**\w+\s*\()"),
    "ocaml": re.compile(r"^(?:let|and|type|module|exception|open|\(\*)\b"),
    "python": re.compile(r"^(?:def|class|@|#)"),
    "asm": re.compile(r"^[\w.]+:|^#|^\s*\.globl"),
}


def chunk_code(src: str, lang: str) -> list[tuple[int, int, str]]:
    """Code an Definitionsgrenzen (nach Leerzeile) trennen und bis CODE_MAX packen; liefert (von, bis, text)."""
    lines = src.splitlines()
    starts = [0] + [i for i in range(1, len(lines))
                    if not lines[i - 1].strip() and lines[i].strip() and DEF_START[lang].match(lines[i])]
    units = [(a, b) for a, b in zip(starts, starts[1:] + [len(lines)])]
    out, cur_a, cur_b = [], None, None
    for a, b in units:
        size = sum(len(lines[i]) + 1 for i in range(a, b))
        if cur_a is not None and sum(len(lines[i]) + 1 for i in range(cur_a, cur_b)) + size > CODE_MAX:
            out.append((cur_a, cur_b))
            cur_a = None
        if cur_a is None:
            cur_a = a
        cur_b = b
        if size > CODE_MAX:                       # sehr lange Funktion: zeilenweise teilen
            out.append((cur_a, a)) if cur_a < a else None
            i = a
            while i < b:
                j, n = i, 0
                while j < b and n + len(lines[j]) + 1 <= CODE_MAX:
                    n += len(lines[j]) + 1
                    j += 1
                j = max(j, i + 1)
                out.append((i, j))
                i = j
            cur_a = None
    if cur_a is not None:
        out.append((cur_a, cur_b))
    res = []
    for a, b in out:
        text = "\n".join(lines[a:b]).strip("\n")
        if text.strip():
            first = next(k for k in range(a, b) if lines[k].strip())
            last = max(k for k in range(a, b) if lines[k].strip())
            res.append((first + 1, last + 1, text))
    return res


STUDENT_ID = re.compile(r"-[a-z]{2}\d{2}[a-z]{3}\b")   # Repo-Suffix mit TUM-Kennung


def code_title(path: Path, root: Path) -> str:
    rel = STUDENT_ID.sub("", str(path.relative_to(root)))
    rel = re.sub(r"w(\d+)h(\d+)", lambda m: f"w{m.group(1)}h{m.group(2)} (Woche {int(m.group(1))} Hausaufgabe {int(m.group(2))})", rel)
    return rel.replace("_", " ")


def skip_code(path: Path) -> bool:
    s = str(path)
    return ("/.git/" in s or "-tests/assignment/" in s or "/build/" in s or "/target/" in s
            or "/out/" in s or "/.idea/" in s)


# ------------------------------------------------------------------ Ausgabe

KURSE_FILE = Path(__file__).parent / "kurse.local.json"   # {"ANA": "Analysis", ...}; in .gitignore
KURSE = json.loads(KURSE_FILE.read_text()) if KURSE_FILE.exists() else {}


def record(kurs, typ, quelle, titel, path, text, seiten=None, zeilen=None, extra=None):
    trail = [p for p in path if p != titel]
    kname = f"{kurs} ({KURSE[kurs]})" if kurs in KURSE else kurs
    head = f"{kname} · {TYP_LABEL[typ]} · {titel}" + (f" · {' › '.join(trail)}" if trail else "")
    rid = hashlib.sha1(f"{quelle}|{seiten}|{zeilen}|{text[:200]}".encode()).hexdigest()[:12]
    rec = {"id": rid, "kurs": kurs, "typ": typ, "quelle": quelle, "titel": titel, "pfad": trail,
           "seiten": seiten, "zeilen": zeilen, "zeichen": len(text), "text": text,
           "embed_text": f"{head}\n\n{text}"}
    if extra:
        rec.update(extra)
    return rec


EXAM_LABEL = re.compile(r"\b(Endterm|Midterm|Retake|Wiederholungsklausur|Probeklausur|Klausur|Exam)\b", re.I)
DATE = re.compile(r"\b(\d{1,2}\.\s?\d{1,2}\.\s?\d{4}|\d{1,2}\.\s?(?:Januar|Februar|März|April|Mai|Juni|Juli|August|September|Oktober|November|Dezember)\s\d{4}|\d{4}-\d{2}-\d{2})\b")


def exam_title(stem: str, md: str) -> str:
    """Klausur-PDFs heißen oft nur assignment/solution: Art und Datum vom Deckblatt in den Titel."""
    head = md[:4000]
    label = EXAM_LABEL.search(head)
    date = DATE.search(head)
    extra = " ".join(x.group(1) for x in (label, date) if x)
    return f"{stem} ({extra})" if extra and extra.lower() not in stem.lower() else stem


def page_range(pages: set) -> str | None:
    if not pages:
        return None
    a, b = min(pages), max(pages)
    return str(a) if a == b else f"{a}-{b}"


def iter_chunks():
    seen_code: set[str] = set()
    # Notizen
    for p in sorted(VAULT.rglob("*.md")):
        rel = str(p.relative_to(VAULT))
        if not rel.startswith(("20 Berreiche/", "40 Archiv/")) or "/Folien_md/" in rel or p.name == "CLAUDE.md":
            continue
        raw = p.read_text(errors="ignore")
        fm = frontmatter(raw)
        typ, kurs = doc_type(rel), (fm.get("kurs") or course_of(rel)).strip()
        titel = p.stem.replace("_", " ")
        for s in chunk_markdown(clean_note(raw), typ):
            yield record(kurs, typ, rel, titel, s.path, "\n\n".join(s.parts))
    # konvertierte PDFs
    for p in sorted(CONVERTED.rglob("*.md")):
        rel = str(p.relative_to(CONVERTED).with_suffix(".pdf"))
        typ, kurs = doc_type(rel), course_of(rel)
        md = p.read_text()
        titel = p.stem.replace("_", " ")
        if typ in ("klausur", "loesung"):
            titel = exam_title(titel, md)
        for s in chunk_markdown(md, typ):
            yield record(kurs, typ, rel, titel, s.path, "\n\n".join(s.parts), seiten=page_range(s.pages))
    # Code
    for kurs, root in REPOS.items():
        for p in sorted(root.rglob("*")):
            if not p.is_file() or skip_code(p):
                continue
            rel = "~/Informatik/" + str(p.relative_to(HOME / "Informatik"))
            if p.suffix == ".md":
                typ = doc_type(rel) if doc_type(rel) != "sonstig" else "aufgabe"
                for s in chunk_markdown(clean_note(p.read_text(errors="ignore")), typ):
                    yield record(kurs, typ, rel, code_title(p, root), s.path, "\n\n".join(s.parts))
                continue
            lang = CODE_EXT.get(p.suffix)
            if not lang:
                continue
            src = p.read_text(errors="ignore")
            digest = hashlib.sha1(src.encode()).hexdigest()
            if digest in seen_code:          # identische Kopien (z. B. Vorlagen in mehreren Repos)
                continue
            seen_code.add(digest)
            for a, b, text in chunk_code(src, lang):
                yield record(kurs, "code", rel, code_title(p, root), [], f"```{lang}\n{text}\n```",
                             zeilen=f"{a}-{b}", extra={"sprache": lang})


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with OUT.open("w") as f:
        for rec in iter_chunks():
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    print(f"{n} Chunks -> {OUT}")
