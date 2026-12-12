"""Alle PDFs aus dem Vault mit MinerU (nur lokal) nach Markdown konvertieren.

Pro PDF:
  1. Datenschutz-Prüfung: MinerU muss lokal parsen (local.mode=managed) und die
     Remote-URL muss auf 127.0.0.1:9 umgebogen sein, sonst Abbruch des ganzen Laufs.
  2. `mineru parse` -> data/mineru_raw/<Vault-Pfad>.md   (Roh-Ausgabe, für Nachbearbeitung ohne Neu-Parsen)
  3. pipeline/mineru_post.postprocess -> data/markdown/<Vault-Pfad>.md
  4. eine Zeile in data/convert_log.jsonl (Seiten, Dauer, Status, Statistik)

Fortsetzbar: PDFs mit vorhandener Ausgabe in data/markdown/ werden übersprungen.
Der Vault wird nur gelesen.

Aufruf: pipeline/run_convert.sh (setzt Umgebung, hält den Mac wach)
"""
import fcntl
import json
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

from pypdf import PdfReader

sys.path.insert(0, str(Path(__file__).parent))
from mineru_post import PAGE_MARK, postprocess  # noqa: E402

PROJECT = Path(__file__).resolve().parent.parent
VAULT = Path.home() / "Informatik" / "Vault"
RAW = PROJECT / "data" / "mineru_raw"
OUT = PROJECT / "data" / "markdown"
LOG = PROJECT / "data" / "convert_log.jsonl"
MINERU = PROJECT / ".venvs" / "mineru" / "bin" / "mineru"


def log(entry: dict) -> None:
    entry["zeit"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with LOG.open("a") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(json.dumps(entry, ensure_ascii=False), flush=True)


def check_local_only() -> None:
    cfg = subprocess.run([MINERU, "config", "show"], capture_output=True, text=True, timeout=120).stdout
    rows = {}
    for line in cfg.splitlines():
        cells = [c.strip() for c in line.split("│") if c.strip()]
        if len(cells) >= 2:
            rows[cells[0]] = cells[1]
    if rows.get("parse_server.remote.url") != "http://127.0.0.1:9" or rows.get("parse_server.local.mode") != "managed":
        log({"status": "ABBRUCH", "grund": "MinerU nicht auf lokal festgelegt", "config": rows})
        sys.exit(1)


def parse(pdf: Path, raw: Path, pages: int) -> None:
    # Grafikseiten laufen bei MinerU zusätzlich durch ein Bildmodell und brauchen deutlich länger
    wait = 600 + 180 * pages
    cmd = [MINERU, "parse", str(pdf), "-p", "all", "--tier", "standard", "--wait", str(wait), "-o", str(raw)]
    for attempt in range(8):
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=wait + 300)
        if res.returncode == 0 and raw.exists():
            return
        msg = (res.stderr or res.stdout)[-500:]
        if "not ready" in msg or "not running" in msg:  # Parse-Server startet gerade neu
            time.sleep(90)
            continue
        if "still in progress" in msg:  # Parse läuft im Server weiter; erneuter Aufruf hängt sich an
            continue
        raise RuntimeError(f"mineru parse rc={res.returncode}: {msg}")
    raise RuntimeError("mineru parse nach 8 Versuchen ohne Ergebnis")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)
    lock = open(PROJECT / "data" / ".convert.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("Es läuft bereits eine Konvertierung.")

    only = sys.argv[1:]  # optional: einzelne Vault-relative Pfade
    if only:
        pdfs = [VAULT / p for p in only]
    else:
        # PDFs, auf die sich Testfragen beziehen, zuerst (Evaluation früh möglich)
        fragen = (PROJECT / "eval" / "testfragen.yaml").read_text()
        quellen = set(re.findall(r'datei:\s*"([^"~][^"]*\.pdf)"', fragen))
        pdfs = sorted(VAULT.rglob("*.pdf"), key=lambda p: (str(p.relative_to(VAULT)) not in quellen, str(p)))
    todo = [p for p in pdfs if not (OUT / p.relative_to(VAULT)).with_suffix(".md").exists()]
    print(f"{len(pdfs)} PDFs, davon {len(todo)} offen", flush=True)

    for n, pdf in enumerate(todo, 1):
        rel = pdf.relative_to(VAULT)
        raw = (RAW / rel).with_suffix(".md")
        out = (OUT / rel).with_suffix(".md")
        raw.parent.mkdir(parents=True, exist_ok=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        start = time.time()
        try:
            check_local_only()
            pages = len(PdfReader(str(pdf)).pages)
            if not raw.exists():
                parse(pdf, raw, pages)
            md = raw.read_text()
            marks = PAGE_MARK.findall(md)
            text, stats = postprocess(pdf, md)
            out.write_text(text)
            log({"nr": f"{n}/{len(todo)}", "pdf": str(rel), "seiten": pages, "sekunden": round(time.time() - start),
                 "status": "ok" if len(marks) == pages else "seiten_fehlen",
                 "seiten_im_md": len(marks), **stats})
        except SystemExit:
            raise
        except Exception as e:
            log({"nr": f"{n}/{len(todo)}", "pdf": str(rel), "status": "fehler",
                 "sekunden": round(time.time() - start), "fehler": f"{type(e).__name__}: {e}"[:800],
                 "trace": traceback.format_exc()[-800:]})


def repost() -> None:
    """Nur die Nachbearbeitung erneut ausführen (nach Änderungen an mineru_post), ohne neu zu parsen."""
    raws = sorted(RAW.rglob("*.md"))
    for n, raw in enumerate(raws, 1):
        rel = raw.relative_to(RAW)
        pdf = (VAULT / rel).with_suffix(".pdf")
        out = OUT / rel
        if not pdf.exists():
            continue
        try:
            text, _ = postprocess(pdf, raw.read_text())
        except Exception as e:
            print(f"{n}/{len(raws)} FEHLER {rel}: {type(e).__name__}: {e}", flush=True)
            continue
        changed = not out.exists() or out.read_text() != text
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text)
        print(f"{n}/{len(raws)} {'geändert' if changed else 'gleich'}: {rel}", flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--nur-nachbearbeitung"]:
        repost()
    else:
        main()
