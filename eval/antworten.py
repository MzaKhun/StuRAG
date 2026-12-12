"""Antworten der Sprachmodelle auf alle Testfragen erzeugen (für die Bewertung).

Ablauf: erst für alle Fragen die Top-k Chunks mit BGE-M3 holen (gleich für alle Modelle),
dann das Embedding-Modell freigeben und jedes Sprachmodell nacheinander fragen.
Zwischen den Modellen wird das vorige aus dem RAM entladen.

Ausgabe je Modell und k:
  data/antworten/<modell>_k<k>_<prompt>[_think].jsonl   eine Zeile pro Frage (Antwort, Zeiten, Treffer mit Relevanz-Markierung)
  data/antworten/<modell>_k<k>_<prompt>[_think].md      lesbarer Bericht
Fortsetzbar: bereits beantwortete Fragen werden übersprungen.

Aufruf: python eval/antworten.py --modelle qwen3.5:9b,gemma4:e4b,gemma4:12b --k 5 [--prompt v2] [--think] [--fragen GBS-01,NEG-03]
"""
import argparse
import gc
import json
import sys
from pathlib import Path

import requests

from chunk_abdeckung import ROOT, by_source, load_questions, relevant_chunks

sys.path.insert(0, str(ROOT / "pipeline"))
from rag import OLLAMA, Retriever, ask, build_messages, source_label  # noqa: E402

OUT = ROOT / "data" / "antworten"


def unload(model: str) -> None:
    requests.post(f"{OLLAMA}/api/generate", json={"model": model, "keep_alive": 0}, timeout=120)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelle", required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--fragen", default="")
    ap.add_argument("--prompt", default="v2")
    ap.add_argument("--think", action="store_true", help="Denkmodus des Modells einschalten")
    ap.add_argument("--tag", default="", help="Zusatz im Dateinamen, z. B. für einen neuen Chunk-Stand")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    fragen = load_questions()
    if args.fragen:
        wanted = set(args.fragen.split(","))
        fragen = [f for f in fragen if f["id"] in wanted]

    retriever = Retriever()
    src = by_source(retriever.chunks)
    hits = {}
    for f in fragen:
        rel_ids = {c["id"] for q in f.get("quellen") or [] for c in (relevant_chunks(q, src) or [])}
        hits[f["id"]] = [{**c, "relevant": c["id"] in rel_ids} for c in retriever.search(f["frage"], args.k)]
    del retriever
    gc.collect()

    for model in args.modelle.split(","):
        name = model.replace(":", "_")
        jl = OUT / f"{name}_k{args.k}_{args.prompt}{'_think' if args.think else ''}{'_' + args.tag if args.tag else ''}.jsonl"
        done = {json.loads(line)["id"] for line in jl.open()} if jl.exists() else set()
        ask(model, [{"role": "user", "content": "Hallo"}])          # Modell laden (Ladezeit nicht mitmessen)
        for n, f in enumerate(fragen, 1):
            if f["id"] in done:
                continue
            res = ask(model, build_messages(f["frage"], hits[f["id"]], args.prompt), think=args.think,
                      num_ctx=16384 if args.think else 8192)
            rec = {"id": f["id"], "frage": f["frage"], "typ": f["typ"], "kernpunkte": f.get("kernpunkte"),
                   "soll_quellen": [q["datei"] for q in f.get("quellen") or []],
                   "treffer": [{"nr": i, "quelle": source_label(c), "score": round(c["score"], 3),
                                "relevant": c["relevant"]} for i, c in enumerate(hits[f["id"]], 1)],
                   **res}
            with jl.open("a") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"{model} {n}/{len(fragen)} {f['id']}: {res['sek_gesamt']} s, {res['tokens_pro_sek']} tok/s", flush=True)
        unload(model)
        write_report(jl)


def write_report(jl: Path) -> None:
    recs = [json.loads(line) for line in jl.open()]
    lines = [f"# Antworten {jl.stem}\n"]
    for r in recs:
        lines.append(f"## {r['id']}: {r['frage']}\n")
        lines.append(f"*Typ:* {', '.join(r['typ'])} · *Zeit:* {r['sek_gesamt']} s "
                     f"(erstes Token {r['sek_erstes_token']} s, {r['tokens_pro_sek']} Tokens/s)\n")
        lines.append(r["antwort"] + "\n")
        kp = [k if isinstance(k, str) else "; ".join(f"{a}: {b}" for a, b in k.items()) for k in r["kernpunkte"] or []]
        lines.append("**Kernpunkte (Soll):** " + "; ".join(kp) + "\n")
        lines.append("**Gefundene Chunks:** " + "; ".join(
            f"[{t['nr']}]{'✓' if t['relevant'] else ''} {t['quelle']} ({t['score']})" for t in r["treffer"]) + "\n")
    jl.with_suffix(".md").write_text("\n".join(lines))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--nur-bericht"]:
        for jl in sorted(OUT.glob("*.jsonl")):
            write_report(jl)
    else:
        main()
