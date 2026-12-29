"""Step 2 — does the disease->symptom table write better retrieval queries than the current bridge?

Compares three query sources on the same 17 disease classes of the silver set:
  hand   : the hand-written evaluation queries (data/eval/silver_queries.json)
  llama  : what the DEPLOYED bridge (Strategy B, Llama-3.1-8B) actually wrote (data/eval/llama_generated_queries.json, §6o)
  table  : the fixed query from data/disease_symptom_table.json (book wording, no crop name)

Retrieval = the deployed pipeline, reproduced locally exactly as scripts/eval_retrieval_local.py does
(bge-large dense top-20 + BM25 top-20 -> RRF k=60 -> bge-reranker-base over the fused pool -> top-5).
No chromadb, no LLM, no API cost.

Metrics per source:
  top-1 cross-encoder score + strong/marginal/none tiers (same thresholds as §6o: 0.35 / 0.15)
  book-level P@5 / MRR / Hit@5 against the silver relevant_books (same as Phase 11)
  DISEASE-PASSAGE hit@5 and P@5: is a retrieved chunk one of the corpus passages that actually describe
  plant diseases or their treatment? The list (DISEASE_PASSAGES below) was fixed from the corpus BEFORE
  running this comparison, so it does not favour any query source.

Usage:  python scripts/eval_symptom_bridge.py
Writes: results/symptom_bridge_eval.json and results/symptom_bridge_passages.md
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.retrieval_metrics import evaluate_retrieval  # project metrics

CHUNKS_DIR = ROOT / "corpus" / "chunks"
SILVER = ROOT / "data" / "eval" / "silver_queries.json"
LLAMA = ROOT / "data" / "eval" / "llama_generated_queries.json"
TABLE = ROOT / "data" / "disease_symptom_table.json"
OUT_JSON = ROOT / "results" / "symptom_bridge_eval.json"
OUT_MD = ROOT / "results" / "symptom_bridge_passages.md"

EMBED_MODEL = "BAAI/bge-large-en-v1.5"
RERANK_MODEL = "BAAI/bge-reranker-base"
TOP_K_DENSE = TOP_K_SPARSE = 20
K = 5
RRF_K = 60
STRONG, MARGINAL = 0.35, 0.15

#: Corpus passages that describe plant diseases / pests or their treatment (book_id, chapter, verse_or_section).
#: Rule: the chunk states a plant disease/pest symptom, its cause, or a remedy for it. Picked by keyword scan +
#: reading each candidate, before the comparison was run (30 chunks).
DISEASE_PASSAGES = {
    ("vrikshayurveda", "full", v) for v in ("155-172", "173-189", "190-206", "207-222", "1.1d", "1.2d", "1.2e")
} | {
    ("vishvavallabha", "8", v) for v in ("1-15", "16-26", "27-39", "40-50", "51-60", "61-72", "73-79")
} | {("vishvavallabha", "6", "1-9"), ("vishvavallabha", "7", "35-46")} | {
    ("upavanavinoda", "pages_77_96", v) for v in ("161-176", "177-187-188", "189-207")
} | {
    ("brihat_samhita", "55", v) for v in ("section_2", "section_3")
} | {
    ("niti_natural_farming", "pages_36_165", f"section_{n}") for n in (4, 10, 11, 12, 21, 22, 23, 24, 25)
}

_TOKEN_RE = re.compile(r"\b[\w-]+\b", re.UNICODE)


def _tok(t: str) -> list[str]:
    return [x.lower() for x in _TOKEN_RE.findall(t or "")]


def main() -> int:
    import numpy as np
    from rank_bm25 import BM25Okapi
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.cross_encoder import CrossEncoder

    chunks = [json.loads(l) for jf in sorted(CHUNKS_DIR.glob("*.jsonl"))
              for l in jf.read_text(encoding="utf-8").splitlines() if l.strip()]
    ids = [c["chunk_id"] for c in chunks]
    texts = [c["text"] for c in chunks]
    book = {c["chunk_id"]: c["book_id"] for c in chunks}
    key = {c["chunk_id"]: (c["book_id"], str(c["chapter"]), str(c["verse_or_section"])) for c in chunks}
    disease_ids = {cid for cid, k in key.items() if k in DISEASE_PASSAGES}
    found_keys = {key[c] for c in disease_ids}
    missing = sorted(DISEASE_PASSAGES - found_keys)
    print(f"corpus {len(chunks)} chunks | disease/treatment passages: {len(disease_ids)}"
          + (f" | NOT FOUND in corpus: {missing}" if missing else ""))

    silver = [q for q in json.loads(SILVER.read_text(encoding="utf-8"))["queries"] if q.get("disease")]
    llama = {q["id"]: q["query"] for q in json.loads(LLAMA.read_text(encoding="utf-8"))["queries"]}
    table = {r["class"]: r for r in json.loads(TABLE.read_text(encoding="utf-8"))["classes"]}
    for q in silver:
        assert q["disease"] in table and not table[q["disease"]]["healthy"], q["disease"]
    sources = {
        "hand": {q["id"]: q["query"] for q in silver},
        "llama": {q["id"]: llama[q["id"]] for q in silver if q["id"] in llama},
        "table": {q["id"]: table[q["disease"]]["query"] for q in silver},
    }
    print(f"disease queries: {len(silver)} | llama queries available: {len(sources['llama'])}")

    embedder = SentenceTransformer(EMBED_MODEL, device="cpu")
    doc = embedder.encode(texts, normalize_embeddings=True, convert_to_numpy=True, batch_size=16)
    bm25 = BM25Okapi([_tok(t) for t in texts])
    reranker = CrossEncoder(RERANK_MODEL, device="cpu")

    def retrieve(query: str):
        qv = embedder.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]
        dense = [ids[i] for i in np.argsort(-(doc @ qv))[:TOP_K_DENSE]]
        sparse = [ids[i] for i in np.argsort(-bm25.get_scores(_tok(query)))[:TOP_K_SPARSE]]
        fused: dict[str, float] = {}
        for lst in (dense, sparse):
            for r, cid in enumerate(lst, 1):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + r)
        pool = [c for c, _ in sorted(fused.items(), key=lambda t: -t[1])]
        scores = reranker.predict([[query, texts[ids.index(c)]] for c in pool])
        order = np.argsort(-np.asarray(scores))[:K]
        return [pool[i] for i in order], [float(scores[i]) for i in order]

    out = {"n_chunks": len(chunks), "n_disease_passages": len(disease_ids), "sources": {}, "per_query": {}}
    for src, qs in sources.items():
        rows, book_results, dis_results = [], [], []
        for q in silver:
            if q["id"] not in qs:
                continue
            top, sc = retrieve(qs[q["id"]])
            rel_books = {c for c in ids if book[c] in set(q["relevant_books"])}
            book_results.append((top, rel_books))
            dis_results.append((top, disease_ids))
            rows.append({"id": q["id"], "disease": q["disease"], "query": qs[q["id"]], "top1": sc[0],
                         "tier": "strong" if sc[0] >= STRONG else ("marginal" if sc[0] >= MARGINAL else "none"),
                         "top5": [{"chunk_id": c, "book": book[c], "where": f"{key[c][1]}:{key[c][2]}",
                                   "score": round(s, 4), "disease_passage": c in disease_ids} for c, s in zip(top, sc)]})
            out["per_query"].setdefault(q["id"], {})[src] = rows[-1]
        b = evaluate_retrieval(book_results, k=K).as_row()
        d = evaluate_retrieval(dis_results, k=K).as_row()
        summ = {"n": len(rows), "mean_top1": round(float(np.mean([r["top1"] for r in rows])), 4),
                "tiers": {t: sum(r["tier"] == t for r in rows) for t in ("strong", "marginal", "none")},
                "book_P@5": b["P@5"], "book_MRR": b["MRR"], "book_Hit@5": b["Hit@5"],
                "disease_P@5": d["P@5"], "disease_MRR": d["MRR"], "disease_Hit@5": d["Hit@5"]}
        out["sources"][src] = summ
        print(f"\n[{src}] {summ}")

    # paired view: table vs the deployed bridge (llama) and vs hand-written
    for other in ("llama", "hand"):
        better = worse = tie = 0
        for qid, per in out["per_query"].items():
            if "table" in per and other in per:
                dlt = per["table"]["top1"] - per[other]["top1"]
                better += dlt > 0.05; worse += dlt < -0.05; tie += abs(dlt) <= 0.05
        out[f"table_vs_{other}"] = {"table_better": better, "other_better": worse, "tie(<=0.05)": tie}
        print(f"table vs {other}: table better {better}, {other} better {worse}, tie {tie}")

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")

    by_id = {c["chunk_id"]: c for c in chunks}
    md = ["# Symptom-table queries: what the books return (top-3 per disease)", ""]
    for q in silver:
        r = out["per_query"][q["id"]]["table"]
        md += [f"## {q['id']} {q['disease']}", f"query: _{r['query']}_", ""]
        for t in r["top5"][:3]:
            txt = re.sub(r"\s+", " ", by_id[t["chunk_id"]]["text"])[:500]
            md += [f"- **{t['book']} {t['where']}** score {t['score']}"
                   f"{' (disease passage)' if t['disease_passage'] else ''}: {txt}..."]
        md.append("")
    OUT_MD.write_text("\n".join(md), encoding="utf-8")
    print(f"\nsaved {OUT_JSON.relative_to(ROOT)} and {OUT_MD.relative_to(ROOT)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
