"""Does adding the soil reading to the query bring soil passages in, without losing disease ones?

17 disease queries (symptom table) x 4 soil readings that have a clause (soil verse table).
Retrieval = the deployed setup (hybrid + rerank, k=5), CPU, no LLM.

  A  disease query only (today's app)
  B  disease query + "; " + soil clause, one retrieval, top 5
  C  disease query top 3 + soil clause top 2 (separate retrieval, de-duplicated, filled to 5)

Labels: disease passages = §6t set (30). Soil passages = every chunk that discusses that soil
condition (category regex, well-finding chapters excluded), NOT just the table's cited
chunks, so the test is not circular.

    python scripts/eval_soil_in_query.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.eval_symptom_bridge import (  # noqa: E402
    CHUNKS_DIR, DISEASE_PASSAGES, EMBED_MODEL, K, RERANK_MODEL, RRF_K, TOP_K_DENSE,
    TOP_K_SPARSE, _tok,
)

OUT = ROOT / "results" / "soil_in_query_eval.json"
#: chunk discusses this soil condition (same patterns as the 2026-12-30 corpus scan)
SOIL_PATTERNS = {
    "wet": r"\b(marsh(y)?|anupa|anūpa|swamp\w*|water-?logged|wet (land|soil|ground)|excess(ive)? (water|watering)|over-?water\w*)\b",
    "dry": r"\b(jangala|jāṅgala|arid|dry (soil|land|earth|ground)|drought)\b",
    "light": r"\bsand(y)?\b",
    "high": r"\b(stones?|stony|gravel\w*|pebbles?|rocky)\b",
}
#: well-finding / groundwater chapters: soil words there are water signs, not farming advice
WELL_CHAPTERS = {("brihat_samhita", "54"), ("vishvavallabha", "1A"), ("vishvavallabha", "1B"),
                 ("vishvavallabha", "1C"), ("vishvavallabha", "1D"), ("vishvavallabha", "1E"),
                 ("vishvavallabha", "2")}


def main() -> int:
    import numpy as np
    from rank_bm25 import BM25Okapi
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.cross_encoder import CrossEncoder

    chunks = [json.loads(line) for jf in sorted(CHUNKS_DIR.glob("*.jsonl"))
              for line in jf.read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = [c["chunk_id"] for c in chunks]
    texts = [c["text"] for c in chunks]
    key = {c["chunk_id"]: (c["book_id"], str(c["chapter"]), str(c["verse_or_section"])) for c in chunks}
    disease_ids = {cid for cid, k in key.items() if k in DISEASE_PASSAGES}
    soil_ids = {v: {c["chunk_id"] for c in chunks
                    if (c["book_id"], str(c["chapter"])) not in WELL_CHAPTERS
                    and re.search(p, c["text"].lower())} for v, p in SOIL_PATTERNS.items()}
    print({v: len(s) for v, s in soil_ids.items()}, flush=True)

    table = {r["class"]: r for r in json.loads(
        (ROOT / "data" / "disease_symptom_table.json").read_text(encoding="utf-8"))["classes"]}
    diseases = [r for r in table.values() if not r["healthy"] and r.get("query")]
    soil = [r for r in json.loads((ROOT / "data" / "soil_verse_table.json").read_text(
        encoding="utf-8"))["readings"] if r["clause"]]

    embedder = SentenceTransformer(EMBED_MODEL, device="cpu")
    doc = embedder.encode(texts, normalize_embeddings=True, convert_to_numpy=True, batch_size=16)
    bm25 = BM25Okapi([_tok(t) for t in texts])
    reranker = CrossEncoder(RERANK_MODEL, device="cpu")
    cache: dict[str, list[str]] = {}

    def retrieve(query: str, k: int = K) -> list[str]:
        if query not in cache:
            qv = embedder.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]
            dense = [ids[i] for i in np.argsort(-(doc @ qv))[:TOP_K_DENSE]]
            sparse = [ids[i] for i in np.argsort(-bm25.get_scores(_tok(query)))[:TOP_K_SPARSE]]
            fused: dict[str, float] = {}
            for lst in (dense, sparse):
                for r, cid in enumerate(lst, 1):
                    fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + r)
            pool = [c for c, _ in sorted(fused.items(), key=lambda t: -t[1])]
            scores = reranker.predict([[query, texts[ids.index(c)]] for c in pool])
            cache[query] = [pool[i] for i in np.argsort(-np.asarray(scores))]
        return cache[query][:k]

    rows = []
    for d in diseases:
        a = retrieve(d["query"])
        for s in soil:
            b = retrieve(f"{d['query']}; {s['clause']}")
            soil_top = retrieve(s["clause"], k=K)
            c = a[:3] + [x for x in soil_top if x not in a[:3]][:2]
            c += [x for x in a[3:] if x not in c][: K - len(c)]
            sid = soil_ids[s["value"]]
            rows.append({"disease": d["class"], "soil": s["value"],
                         **{f"{n}_disease": sum(x in disease_ids for x in v) for n, v in (("A", a), ("B", b), ("C", c))},
                         **{f"{n}_soil": sum(x in sid for x in v) for n, v in (("A", a), ("B", b), ("C", c))},
                         "B_top": [key[x] for x in b], "C_top": [key[x] for x in c]})
        print(f"  {d['class']}", flush=True)

    def mean(f, sub=None):
        xs = [r[f] for r in rows if sub is None or r["soil"] == sub]
        return round(sum(xs) / len(xs), 2)

    summary = {}
    for sub in [None] + [s["value"] for s in soil]:
        name = sub or "all"
        summary[name] = {f"{v}_{m}": mean(f"{v}_{m}", sub) for v in "ABC" for m in ("disease", "soil")}
        summary[name]["B_any_soil"] = round(sum(r["B_soil"] > 0 for r in rows if sub in (None, r["soil"]))
                                            / sum(1 for r in rows if sub in (None, r["soil"])), 2)
        summary[name]["C_any_soil"] = round(sum(r["C_soil"] > 0 for r in rows if sub in (None, r["soil"]))
                                            / sum(1 for r in rows if sub in (None, r["soil"])), 2)
        print(name, summary[name])
    OUT.write_text(json.dumps({"n": len(rows), "summary": summary, "rows": rows}, indent=1), encoding="utf-8")
    print("wrote", OUT.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
