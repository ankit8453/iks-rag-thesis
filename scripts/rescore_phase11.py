"""Re-score saved Phase 11 answers with the current scorer — no LLM, no GPU.

Every answer is saved as generated (``results/phase11_answers_<source>.jsonl``), so
a scoring fix can be applied to the same answers for free. Used for §6v (citation
of one verse inside a retrieved passage span).

    python scripts/rescore_phase11.py --source symptom
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.harness import run_generation_eval  # noqa: E402
from src.eval.query_set import load_query_set  # noqa: E402
from src.rag.generator import _match_citations_to_chunks, extract_citations  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="symptom")
    args = ap.parse_args()

    meta = {}
    for f in glob.glob(str(ROOT / "corpus" / "chunks" / "*.jsonl")):
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            meta[r["chunk_id"]] = r.get("metadata", r)

    saved = {}
    for line in open(ROOT / "results" / f"phase11_answers_{args.source}.jsonl", encoding="utf-8"):
        r = json.loads(line)
        saved[r["id"]] = r  # last write wins if a run was resumed

    class _Replay:
        """Returns the saved answer and the passages that were retrieved for it."""

        def __init__(self) -> None:
            self.by_query = {r["query"]: r for r in saved.values()}

        def answer(self, query, k=5):
            r = self.by_query[query]
            chunks = [SimpleNamespace(chunk_id=c, text="", metadata=meta[c])
                      for c in r["retrieved_ids"]]
            cites = extract_citations(r["answer"])
            return SimpleNamespace(answer=r["answer"], retrieved=chunks, citations=cites,
                                   used_chunk_ids=_match_citations_to_chunks(cites, chunks))

    cases = load_query_set(query_source=args.source)
    missing = [c.id for c in cases if c.id not in saved]
    if missing:
        raise SystemExit(f"no saved answer for {missing}")
    run = run_generation_eval(cases, _Replay(), k=5, progress=False)

    out = {
        "note": "re-scored from saved answers (scripts/rescore_phase11.py); §6v",
        "grounded_answer_rate": run.grounded_answer_rate,
        "valid_citation_rate": run.valid_citation_rate,
        "honest_refusal_rate": run.honest_refusal_rate,
        "over_refusal_rate": run.over_refusal_rate,
        "partial_rate": run.partial_rate,
        "outcomes_answerable": run.outcomes_answerable,
        "outcomes_unanswerable": run.outcomes_unanswerable,
        "per_query": [{k: v for k, v in r.items() if k != "answer"} for r in run.per_query],
    }
    path = ROOT / "results" / f"phase11_rescored_{args.source}.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    for k in ("grounded_answer_rate", "valid_citation_rate", "honest_refusal_rate",
              "over_refusal_rate", "partial_rate", "outcomes_answerable",
              "outcomes_unanswerable"):
        print(f"{k:24} {out[k]}")
    print("wrote", path.relative_to(ROOT))


if __name__ == "__main__":
    main()
