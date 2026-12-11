"""Retrieval-Vergleich: BM25, Embedding-Modelle und Hybrid (RRF) auf den Testfragen.

Relevant = Chunks, die eine Quellenangabe der Frage abdecken (eval/chunk_abdeckung.relevant_chunks).
Gewertet werden nur beantwortbare Fragen, deren Quellen schon Chunks haben.

Kennzahlen pro Verfahren:
  Treffer@k   Anteil Fragen mit mindestens einem relevanten Chunk unter den ersten k
  MRR@10      mittlerer Kehrwert des Rangs des ersten relevanten Chunks (0, wenn nicht in Top 10)
  Quellen@10  Anteil der Quellangaben einer Frage, von denen ein Chunk in den Top 10 ist (gemittelt)

Embeddings werden in data/emb/<modell>.npz zwischengespeichert, Schlüssel = Hash von embed_text
(nur neue oder geänderte Chunks werden berechnet).

Aufruf: python eval/retrieval.py [--modelle bge-m3,qwen3-0.6b] [--details]
"""
import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from chunk_abdeckung import ROOT, by_source, load_chunks, load_questions, relevant_chunks

EMB = ROOT / "data" / "emb"
MODELS = {
    "bge-m3": {"repo": "BAAI/bge-m3", "query_prefix": "", "doc_prefix": ""},
    "qwen3-0.6b": {"repo": "Qwen/Qwen3-Embedding-0.6B",
                   "query_prefix": "Instruct: Given a student's question about their university course material, "
                                   "retrieve passages from lecture notes, slides, scripts, exams or code that answer it\n"
                                   "Query: ",
                   "doc_prefix": ""},
}
KS = (1, 3, 5, 10)


def tokens(s: str) -> list[str]:
    return re.findall(r"\w+", s.lower())


def key(c: dict) -> str:
    return hashlib.sha1(c["embed_text"].encode()).hexdigest()


def embed_all(name: str, chunks: list[dict], questions: list[str]) -> tuple[np.ndarray, np.ndarray]:
    import torch
    from sentence_transformers import SentenceTransformer

    cfg = MODELS[name]
    EMB.mkdir(parents=True, exist_ok=True)
    cache = EMB / f"{name}.npz"
    known: dict[str, np.ndarray] = {}
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        known = dict(zip(z["ids"].tolist(), z["vecs"]))
    model = SentenceTransformer(cfg["repo"], device="mps", model_kwargs={"torch_dtype": torch.float16})
    model.max_seq_length = 1024
    todo = list({key(c): c for c in chunks if key(c) not in known}.values())
    if todo:
        t = time.time()
        vecs = model.encode([cfg["doc_prefix"] + c["embed_text"] for c in todo], batch_size=8,
                            normalize_embeddings=True, show_progress_bar=True, convert_to_numpy=True)
        known.update(zip((key(c) for c in todo), vecs))
        print(f"{name}: {len(todo)} Chunks in {time.time() - t:.0f}s eingebettet")
        ids = list(known)
        np.savez(cache, ids=np.array(ids), vecs=np.stack([known[i] for i in ids]).astype(np.float32))
    q = model.encode([cfg["query_prefix"] + s for s in questions], normalize_embeddings=True, convert_to_numpy=True)
    d = np.stack([known[key(c)] for c in chunks]).astype(np.float32)
    del model
    return d, q.astype(np.float32)


def rrf(*rankings: np.ndarray, k: int = 60, weights: tuple[float, ...] | None = None) -> np.ndarray:
    score: dict[int, float] = {}
    for r, w in zip(rankings, weights or (1.0,) * len(rankings)):
        for pos, idx in enumerate(r[:100]):
            score[int(idx)] = score.get(int(idx), 0.0) + w / (k + pos + 1)
    return np.array(sorted(score, key=lambda i: -score[i]))


def evaluate(rank: dict[str, np.ndarray], items: list[dict]) -> dict:
    res = {f"Treffer@{k}": 0.0 for k in KS} | {"MRR@10": 0.0, "Quellen@10": 0.0}
    for it in items:
        top = [int(i) for i in rank[it["id"]][:10]]
        first = next((p for p, i in enumerate(top) if i in it["rel"]), None)
        for k in KS:
            res[f"Treffer@{k}"] += first is not None and first < k
        res["MRR@10"] += 0 if first is None else 1 / (first + 1)
        res["Quellen@10"] += np.mean([bool(set(top[:10]) & s) for s in it["rel_per_source"]])
    return {k: round(v / len(items), 3) for k, v in res.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelle", default=",".join(MODELS))
    ap.add_argument("--details", action="store_true")
    args = ap.parse_args()

    chunks = load_chunks()
    src = by_source(chunks)
    pos = {c["id"]: i for i, c in enumerate(chunks)}
    items, negatives = [], []
    for f in load_questions():
        if "nicht_beantwortbar" in f["typ"]:
            negatives.append(f)
            continue
        per_source = []
        for q in f.get("quellen") or []:
            hit = relevant_chunks(q, src)
            if hit:
                per_source.append({pos[c["id"]] for c in hit})
        if per_source:
            missing = len(f.get("quellen") or []) - len(per_source)
            items.append({"id": f["id"], "frage": f["frage"], "rel": set().union(*per_source),
                          "rel_per_source": per_source, "fehlend": missing})
    print(f"{len(chunks)} Chunks, {len(items)} auswertbare Fragen "
          f"({sum(it['fehlend'] > 0 for it in items)} davon mit noch nicht konvertierten Quellen)")

    questions = [it["frage"] for it in items] + [f["frage"] for f in negatives]
    bm25 = BM25Okapi([tokens(c["embed_text"]) for c in chunks])
    ranks: dict[str, dict[str, np.ndarray]] = {"BM25": {}}
    for it in items:
        ranks["BM25"][it["id"]] = np.argsort(-bm25.get_scores(tokens(it["frage"])))[:100]

    neg_scores = {}
    for name in args.modelle.split(","):
        d, q = embed_all(name, chunks, questions)
        sims = q @ d.T
        ranks[name] = {it["id"]: np.argsort(-sims[i])[:100] for i, it in enumerate(items)}
        for w in (1.0, 0.5, 0.25):   # Gewicht der Stichwortsuche in der Fusion
            ranks[f"{name} + BM25×{w}"] = {it["id"]: rrf(ranks[name][it["id"]], ranks["BM25"][it["id"]],
                                                        weights=(1.0, w)) for it in items}
        pos_top = [float(sims[i].max()) for i in range(len(items))]
        neg_top = [float(sims[len(items) + j].max()) for j in range(len(negatives))]
        neg_scores[name] = (pos_top, neg_top)

    results = {name: evaluate(r, items) for name, r in ranks.items()}
    cols = list(next(iter(results.values())))
    print("\n| Verfahren | " + " | ".join(cols) + " |\n|---|" + "---|" * len(cols))
    for name, r in results.items():
        print(f"| {name} | " + " | ".join(f"{r[c]:.2f}" for c in cols) + " |")

    print("\nHöchste Ähnlichkeit (beantwortbar vs. nicht beantwortbar):")
    for name, (p, n) in neg_scores.items():
        print(f"  {name}: beantwortbar min/median {min(p):.3f}/{np.median(p):.3f}; "
              f"nicht beantwortbar {', '.join(f'{x:.3f}' for x in n)}")

    if args.details:
        print("\nRang des ersten relevanten Chunks je Frage (– = nicht in Top 10):")
        names = list(ranks)
        print("| Frage | " + " | ".join(names) + " |\n|---|" + "---|" * len(names))
        for it in items:
            row = []
            for n in names:
                top = [int(i) for i in ranks[n][it["id"]][:10]]
                first = next((p + 1 for p, i in enumerate(top) if i in it["rel"]), None)
                row.append(str(first) if first else "–")
            print(f"| {it['id']}{'*' if it['fehlend'] else ''} | " + " | ".join(row) + " |")
        print("* = mindestens eine Quelle noch nicht konvertiert")

    out = ROOT / "data" / "retrieval_ergebnis.json"
    out.write_text(json.dumps({"fragen": len(items), "chunks": len(chunks), "ergebnisse": results}, indent=2))


if __name__ == "__main__":
    main()
