"""RAG: Frage -> BGE-M3 -> Top-k Chunks -> Prompt -> lokales Sprachmodell (Ollama) -> Antwort mit Quellen.

Alles läuft lokal: Embeddings mit BGE-M3 (sentence-transformers), Sprachmodell über Ollama auf 127.0.0.1.

Aufruf:
  python pipeline/rag.py "Wie funktioniert der TCP-Handshake?" [--modell qwen3.5:9b] [--k 5]
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import requests

PROJECT = Path(__file__).resolve().parent.parent
CHUNKS = PROJECT / "data" / "chunks.jsonl"
EMB_CACHE = PROJECT / "data" / "emb" / "bge-m3.npz"
EMB_MODEL = "BAAI/bge-m3"
OLLAMA = "http://127.0.0.1:11434"

KEINE_ANTWORT = "Dazu steht nichts in deinen Unterlagen."

PROMPTS = {
    # v1: streng „nur aus den Auszügen“ – führte zu vielen falschen Ablehnungen (Code-Fehlersuche, Klausuraufgaben)
    "v1": f"""Du bist ein Lernassistent für die Studienunterlagen eines Informatikstudenten.
Du bekommst nummerierte Auszüge aus seinen Unterlagen (Notizen, Karteikarten, Folien, Skripte, Altklausuren, Lösungen, eigener Code) und eine Frage.

Regeln:
- Antworte ausschließlich mit Informationen aus den Auszügen. Nutze kein Wissen von außerhalb.
- Belege jede Aussage mit der Nummer des Auszugs in eckigen Klammern, z. B. [2] oder [1][3].
- Wenn die Auszüge die Frage nicht beantworten, antworte genau mit dem Satz „{KEINE_ANTWORT}“ und nenne danach in einem Satz, was die Auszüge stattdessen enthalten.
- Wenn die Auszüge die Frage nur teilweise beantworten, beantworte diesen Teil und sage klar, was fehlt.
- Antworte auf Deutsch, klar und so knapp wie möglich, aber vollständig. Formeln in LaTeX ($...$), Code in Codeblöcken.
- Bei Rechenaufgaben: Rechenweg Schritt für Schritt.""",
    # v2: Auszüge sind die Grundlage, aber Schlussfolgern/Rechnen/Code-Analyse ist erlaubt;
    # Ablehnung nur, wenn das Thema in keinem Auszug vorkommt
    "v2": f"""Du bist ein Lernassistent für die Studienunterlagen eines Informatikstudenten.
Du bekommst nummerierte Auszüge aus seinen Unterlagen (Notizen, Karteikarten, Folien, Skripte, Altklausuren mit Lösungen, sein eigener Code) und eine Frage.

So arbeitest du:
- Die Auszüge sind deine Grundlage. Du darfst und sollst mit ihnen arbeiten: Schlüsse ziehen, rechnen, Code Schritt für Schritt nachvollziehen und Fehler darin finden, mehrere Auszüge verbinden.
- Allgemeines Grundwissen darfst du nur nutzen, um einen Schritt zu erklären (z. B. wie ein Header aufgebaut ist oder was eine Codezeile tut). Fakten, Definitionen und Lösungen, die in keinem Auszug stehen, erfindest du nicht.
- Belege Aussagen aus den Auszügen mit der Nummer in eckigen Klammern, z. B. [2] oder [1][3].
- Fragen nach einer Klausuraufgabe („Aufgabe 5a der Klausur 2026“): Suche den Auszug, dessen Kopfzeile genau diese Aufgabe nennt. In Lösungen markiert „×“ oder „Richtig“ die angekreuzte Antwort. Nenne zuerst kurz die Aufgabe, dann die Lösung, dann die Begründung.
- Fragen zu seinem eigenen Code: Lies den Code im Auszug genau und spiele ihn wenn nötig an einem Beispiel durch.
- Nur wenn das Thema der Frage in keinem Auszug vorkommt, antworte genau mit dem Satz „{KEINE_ANTWORT}“ und nenne danach in einem Satz, was die Auszüge stattdessen enthalten.
- Wenn die Auszüge nur einen Teil abdecken, beantworte diesen Teil und sage klar, was fehlt.
- Wenn die Frage eine Erklärung oder ein Beispiel verlangt, gib eines – bevorzugt aus den Auszügen.
- Antworte auf Deutsch, klar und so knapp wie möglich, aber vollständig. Formeln in LaTeX ($...$), Code in Codeblöcken. Rechenwege Schritt für Schritt.""",
}
SYSTEM_PROMPT = PROMPTS["v2"]


def _key(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()


class Retriever:
    """Dichte Suche mit BGE-M3 über alle Chunks; fehlende Embeddings werden beim Laden berechnet."""

    def __init__(self, device: str = "mps"):
        import torch
        from sentence_transformers import SentenceTransformer

        self.chunks = [json.loads(line) for line in CHUNKS.open()]
        self.model = SentenceTransformer(EMB_MODEL, device=device, model_kwargs={"torch_dtype": torch.float16})
        self.model.max_seq_length = 1024
        known: dict[str, np.ndarray] = {}
        if EMB_CACHE.exists():
            z = np.load(EMB_CACHE, allow_pickle=False)
            known = dict(zip(z["ids"].tolist(), z["vecs"]))
        todo = list({_key(c["embed_text"]): c for c in self.chunks if _key(c["embed_text"]) not in known}.values())
        if todo:
            print(f"Bette {len(todo)} neue Chunks ein …", flush=True)
            vecs = self.model.encode([c["embed_text"] for c in todo], batch_size=8,
                                     normalize_embeddings=True, show_progress_bar=True)
            known.update(zip((_key(c["embed_text"]) for c in todo), vecs))
            EMB_CACHE.parent.mkdir(parents=True, exist_ok=True)
            ids = list(known)
            np.savez(EMB_CACHE, ids=np.array(ids), vecs=np.stack([known[i] for i in ids]).astype(np.float32))
        self.matrix = np.stack([known[_key(c["embed_text"])] for c in self.chunks]).astype(np.float32)

    def search(self, question: str, k: int = 5) -> list[dict]:
        q = self.model.encode([question], normalize_embeddings=True)[0].astype(np.float32)
        sims = self.matrix @ q
        top = np.argsort(-sims)[:k]
        return [{**self.chunks[i], "score": float(sims[i])} for i in top]


def source_label(c: dict) -> str:
    where = f", S. {c['seiten']}" if c.get("seiten") else f", Z. {c['zeilen']}" if c.get("zeilen") else ""
    return f"{c['quelle']}{where}"


def build_messages(question: str, chunks: list[dict], prompt: str = "v2") -> list[dict]:
    parts = []
    for n, c in enumerate(chunks, 1):
        head = c["embed_text"].split("\n\n", 1)[0]
        parts.append(f"[{n}] {head}\n(Quelle: {source_label(c)})\n{c['text']}")
    context = "\n\n---\n\n".join(parts)
    user = f"Auszüge aus den Unterlagen:\n\n{context}\n\n---\n\nFrage: {question}"
    return [{"role": "system", "content": PROMPTS[prompt]}, {"role": "user", "content": user}]


def ask(model: str, messages: list[dict], num_ctx: int = 8192, temperature: float = 0.0,
        think: bool | None = False, max_tokens: int | None = None,
        max_sek: float = 900) -> dict:
    """Antwort von Ollama (gestreamt, um die Zeit bis zum ersten Token zu messen).
    think=False schaltet den Denkmodus ab (schneller); None = Modell-Standard.
    max_tokens/max_sek begrenzen Endlosschleifen (Denkmodus bei Temperatur 0)."""
    if max_tokens is None:
        max_tokens = 8192 if think else 4096
    body = {"model": model, "messages": messages, "stream": True,
            "options": {"temperature": temperature, "num_ctx": num_ctx,
                        "num_predict": max_tokens}}
    if think is not None:
        body["think"] = think
    t0 = time.time()
    first = None
    text = []
    stats = {}
    with requests.post(f"{OLLAMA}/api/chat", json=body, stream=True, timeout=1800) as r:
        if r.status_code == 400 and "think" in r.text and think is not None:   # Modell ohne Denkmodus
            return ask(model, messages, num_ctx, temperature, None, max_tokens, max_sek)
        r.raise_for_status()
        for line in r.iter_lines():
            if not line:
                continue
            msg = json.loads(line)
            piece = msg.get("message", {}).get("content", "")
            if piece and first is None:
                first = time.time() - t0
            text.append(piece)
            if msg.get("done"):
                stats = msg
            if time.time() - t0 > max_sek:      # Notbremse, falls das Modell nicht endet
                stats = {"done_reason": "zeit"}
                break
    ev, evd = stats.get("eval_count", 0), stats.get("eval_duration", 1)
    return {"antwort": "".join(text).strip(),
            "sek_erstes_token": round(first or 0, 2),
            "sek_gesamt": round(time.time() - t0, 2),
            "sek_laden": round(stats.get("load_duration", 0) / 1e9, 2),
            "prompt_tokens": stats.get("prompt_eval_count"),
            "antwort_tokens": ev,
            "tokens_pro_sek": round(ev / (evd / 1e9), 1) if evd else None,
            "abgebrochen": stats.get("done_reason") in ("length", "zeit")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frage")
    ap.add_argument("--modell", default="qwen3.5:9b")
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()
    hits = Retriever().search(args.frage, args.k)
    res = ask(args.modell, build_messages(args.frage, hits))
    print(res["antwort"])
    print("\nQuellen:")
    for n, c in enumerate(hits, 1):
        print(f"  [{n}] {source_label(c)}  (Ähnlichkeit {c['score']:.2f})")
    print(f"\n{res['sek_gesamt']} s, erstes Token nach {res['sek_erstes_token']} s, {res['tokens_pro_sek']} Tokens/s")


if __name__ == "__main__":
    main()
