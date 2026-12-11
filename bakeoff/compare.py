"""Baut bakeoff/compare.html: pro Testseite das Original-Bild und die Markdown-Ausgabe jedes Tools nebeneinander."""
import html
import json
import re
from pathlib import Path

ROOT = Path(__file__).parent
SAMPLES = ROOT / "samples"
RESULTS = ROOT / "results"

# Seitentrenner je Tool
SPLITTERS = {
    "marker": re.compile(r"^\{\d+\}-{10,}\s*$", re.M),
    "mineru": re.compile(r"^<!-- page \d+ of \d+ -->\s*$", re.M),
    "default": re.compile(r"<!-- SEITE -->"),
}


def split_pages(tool: str, text: str, n_pages: int) -> list[str]:
    key = next((k for k in SPLITTERS if tool.startswith(k)), "default")
    parts = [p.strip() for p in SPLITTERS[key].split(text)]
    if key != "default":  # Trenner steht vor jeder Seite -> leeres erstes Stück entfernen
        parts = [p for p in parts if p]
    if len(parts) != n_pages:  # Tool liefert keine Seitentrenner: alles auf Seite 1, Hinweis auf den anderen
        return [text.strip()] + ["(keine Seitentrennung – siehe Seite 1)"] * (n_pages - 1)
    return parts


def load_timing(tool_dir: Path) -> dict[str, str]:
    f = tool_dir / "timing.txt"
    if not f.exists():
        return {}
    return dict(line.split(" ", 1) for line in f.read_text().splitlines() if " " in line)


def main():
    tools = sorted(d for d in RESULTS.iterdir() if d.is_dir() and any(d.glob("*.md")))
    data = []
    for deck in sorted(p for p in SAMPLES.iterdir() if p.is_dir()):
        imgs = sorted(deck.glob("*.png"))
        outputs, timings = {}, {}
        for t in tools:
            md = t / f"{deck.name}.md"
            if not md.exists():  # Tool lief auf diesem Satz nicht (z. B. nur in Runde 1 getestet)
                continue
            outputs[t.name] = split_pages(t.name, md.read_text(), len(imgs))
            timings[t.name] = load_timing(t).get(deck.name, "?")
        pages = []
        for i, img in enumerate(imgs):
            orig = img.stem.split("orig")[-1]
            pages.append({
                "img": f"samples/{deck.name}/{img.name}",
                "orig": orig,
                "out": {t: outputs[t][i] for t in outputs},
            })
        data.append({"deck": deck.name, "timings": timings, "pages": pages})

    page = TEMPLATE.replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
    (ROOT / "compare.html").write_text(page)
    print(f"compare.html: {len(data)} Foliensätze, Tools: {[t.name for t in tools]}")


TEMPLATE = r"""<!doctype html>
<html lang="de"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Konverter-Vergleich</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<script src="https://cdn.jsdelivr.net/npm/marked@12.0.2/marked.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"></script>
<style>
:root { --bg:#f7f7f5; --card:#fff; --ink:#1d1d1b; --muted:#6b6b66; --line:#e2e2dc; --accent:#2f5d8a; }
@media (prefers-color-scheme: dark) { :root { --bg:#161615; --card:#1f1f1e; --ink:#ececea; --muted:#9a9a94; --line:#33332f; --accent:#7fb0e0; } }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--ink); font:14px/1.5 -apple-system, system-ui, sans-serif; }
header { position:sticky; top:0; z-index:5; background:var(--bg); border-bottom:1px solid var(--line); padding:10px 16px; display:flex; gap:12px; flex-wrap:wrap; align-items:center; }
header h1 { font-size:16px; margin:0 12px 0 0; }
select, button { font:inherit; padding:4px 8px; border:1px solid var(--line); background:var(--card); color:var(--ink); border-radius:6px; }
button.on { border-color:var(--accent); color:var(--accent); }
main { padding:16px; }
.times { color:var(--muted); font-size:12px; }
.pg { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:12px; margin-bottom:20px; }
.pg h2 { font-size:14px; margin:0 0 8px; color:var(--muted); font-weight:500; }
.row { display:grid; grid-template-columns: minmax(0,1fr) minmax(0,1fr); gap:12px; }
.row img { width:100%; border:1px solid var(--line); border-radius:6px; position:sticky; top:60px; }
.outs { display:grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap:10px; }
.out { border:1px solid var(--line); border-radius:6px; overflow:hidden; }
.out h3 { margin:0; padding:4px 8px; font-size:12px; background:var(--bg); border-bottom:1px solid var(--line); }
.out pre { margin:0; padding:8px; white-space:pre-wrap; word-break:break-word; font:12px/1.45 ui-monospace, Menlo, monospace; max-height:520px; overflow:auto; }
.out .rendered { padding:8px; max-height:520px; overflow:auto; font-size:13px; }
.rendered table { border-collapse:collapse; } .rendered td, .rendered th { border:1px solid var(--line); padding:2px 4px; }
.rendered pre { background:var(--bg); padding:6px; }
@media (max-width: 900px) { .row { grid-template-columns: 1fr; } .row img { position:static; } }
</style></head>
<body>
<header><h1>Konverter-Vergleich</h1>
<label>Foliensatz <select id="deck"></select></label>
<button id="raw" class="on">Roh-Markdown</button><button id="ren">Gerendert</button>
<span class="times" id="times"></span></header>
<main id="main"></main>
<script>
const DATA = __DATA__;
let mode = "raw";
const deckSel = document.getElementById("deck");
DATA.forEach((d, i) => deckSel.add(new Option(d.deck, i)));
function esc(s){ return s.replace(/[&<>]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;"}[c])); }
function render(){
  const d = DATA[deckSel.value];
  document.getElementById("times").textContent = "Laufzeit: " + Object.entries(d.timings).map(([t,v]) => t + " " + v).join(" · ");
  const main = document.getElementById("main"); main.innerHTML = "";
  d.pages.forEach(p => {
    const sec = document.createElement("section"); sec.className = "pg";
    let outs = "";
    for (const [tool, md] of Object.entries(p.out)) {
      const body = mode === "raw" ? `<pre>${esc(md)}</pre>` : `<div class="rendered">${marked.parse(md)}</div>`;
      outs += `<div class="out"><h3>${tool}</h3>${body}</div>`;
    }
    sec.innerHTML = `<h2>${d.deck} – Originalseite ${p.orig}</h2><div class="row"><img src="${p.img}" alt="Folie ${p.orig}"><div class="outs">${outs}</div></div>`;
    main.appendChild(sec);
  });
  if (mode === "ren" && window.renderMathInElement) renderMathInElement(main, {delimiters:[{left:"$$",right:"$$",display:true},{left:"$",right:"$",display:false}], throwOnError:false});
}
deckSel.onchange = render;
document.getElementById("raw").onclick = e => { mode="raw"; e.target.classList.add("on"); document.getElementById("ren").classList.remove("on"); render(); };
document.getElementById("ren").onclick = e => { mode="ren"; e.target.classList.add("on"); document.getElementById("raw").classList.remove("on"); render(); };
render();
</script></body></html>
"""

if __name__ == "__main__":
    main()
