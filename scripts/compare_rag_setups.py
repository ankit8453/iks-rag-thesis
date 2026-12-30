"""Step 3: compare the four retrieval setups on the final (Strategy S) query set — CPU, no LLM.

Two label sets:
  * book-level ``relevant_books`` on the 27 answerable queries (same scoring as the
    Phase 11 harness; reproduces Colab Cell 2, as a check that this re-implementation
    matches the deployed retriever);
  * passage-level: the 30 disease/treatment passages of §6t, on the 17 disease queries.
    Stricter: it asks whether an actual disease passage was found, not just the book.

Decision rule (fixed before running, EXPERIMENT_LOG §6w): keep ``full`` (hybrid + rerank)
unless another setup beats it on BOTH label sets by more than one query's worth.

    python scripts/compare_rag_setups.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.eval_symptom_bridge import (  # noqa: E402
    CHUNKS_DIR, DISEASE_PASSAGES, EMBED_MODEL, K, RERANK_MODEL, RRF_K, TOP_K_DENSE,
    TOP_K_SPARSE, _tok,
)
from src.eval.query_set import aggregate, load_query_set, score_case  # noqa: E402
from src.eval.retrieval_metrics import evaluate_retrieval  # noqa: E402

OUT = ROOT / "results" / "rag_setup_comparison.json"
VARIANTS = ("full", "keyword_only", "dense_only", "hybrid_no_rerank")


def main() -> int:
    import numpy as np
    from rank_bm25 import BM25Okapi
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.cross_encoder import CrossEncoder

    chunks = [json.loads(line) for jf in sorted(CHUNKS_DIR.glob("*.jsonl"))
              for line in jf.read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = [c["chunk_id"] for c in chunks]
    texts = [c["text"] for c in chunks]
    book = {c["chunk_id"]: c["book_id"] for c in chunks}
    key = {c["chunk_id"]: (c["book_id"], str(c["chapter"]), str(c["verse_or_section"])) for c in chunks}
    disease_ids = {cid for cid, k in key.items() if k in DISEASE_PASSAGES}

    cases = load_query_set(query_source="symptom")
    answerable = [c for c in cases if c.expect_answerable]
    disease = [c for c in cases if c.disease]
    print(f"{len(chunks)} chunks | {len(answerable)} answerable | {len(disease)} disease queries | "
          f"{len(disease_ids)} disease passages", flush=True)

    embedder = SentenceTransformer(EMBED_MODEL, device="cpu")
    doc = embedder.encode(texts, normalize_embeddings=True, convert_to_numpy=True, batch_size=16)
    bm25 = BM25Okapi([_tok(t) for t in texts])
    reranker = CrossEncoder(RERANK_MODEL, device="cpu")

    def retrieve_all(query: str) -> dict[str, list[str]]:
        qv = embedder.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]
        dense = [ids[i] for i in np.argsort(-(doc @ qv))[:TOP_K_DENSE]]
        sparse = [ids[i] for i in np.argsort(-bm25.get_scores(_tok(query)))[:TOP_K_SPARSE]]
        fused: dict[str, float] = {}
        for lst in (dense, sparse):
            for r, cid in enumerate(lst, 1):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + r)
        pool = [c for c, _ in sorted(fused.items(), key=lambda t: -t[1])]
        scores = reranker.predict([[query, texts[ids.index(c)]] for c in pool])
        return {
            "full": [pool[i] for i in np.argsort(-np.asarray(scores))[:K]],
            "keyword_only": sparse[:K],
            "dense_only": dense[:K],
            "hybrid_no_rerank": pool[:K],
        }

    runs = {}
    for n, c in enumerate({c.id: c for c in answerable + disease}.values(), 1):
        runs[c.id] = retrieve_all(c.query)
        print(f"  [{n}] {c.id}", flush=True)

    out: dict = {"n_chunks": len(chunks), "book_level": {}, "disease_passage": {}, "per_query": {}}
    for v in VARIANTS:
        rows = [score_case(c, [(cid, book[cid]) for cid in runs[c.id][v]], k=K) for c in answerable]
        out["book_level"][v] = aggregate(rows, k=K)
        d = evaluate_retrieval([(runs[c.id][v], disease_ids) for c in disease], k=K).as_row()
        out["disease_passage"][v] = {m: d[m] for m in ("P@5", "MRR", "Hit@5")}
    for c in disease:
        out["per_query"][c.id] = {v: sum(x in disease_ids for x in runs[c.id][v]) for v in VARIANTS}

    print("\nbook-level (27 answerable):")
    for v in VARIANTS:
        print(f"  {v:17} {out['book_level'][v]}")
    print("disease-passage (17 disease queries):")
    for v in VARIANTS:
        print(f"  {v:17} {out['disease_passage'][v]}")
    print("per disease query, disease passages in top-5 (full / keyword / dense / hybrid):")
    for qid, r in out["per_query"].items():
        print(f"  {qid}: {r['full']} / {r['keyword_only']} / {r['dense_only']} / {r['hybrid_no_rerank']}")
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("wrote", OUT.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
