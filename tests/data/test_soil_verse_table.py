"""Every book phrase in the soil -> verse table must occur verbatim in its cited passage."""

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TABLE = json.loads((ROOT / "data" / "soil_verse_table.json").read_text(encoding="utf-8"))


def _chunks() -> dict:
    out = {}
    for f in (ROOT / "corpus" / "chunks").glob("*.jsonl"):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                c = json.loads(line)
                out[(c["book_id"], str(c["chapter"]), str(c["verse_or_section"]))] = c["text"]
    return out


def test_every_phrase_is_verbatim_in_its_passage() -> None:
    chunks = _chunks()
    if not chunks:
        pytest.skip("corpus/chunks not present")
    for r in TABLE["readings"]:
        for p in r["book_phrases"]:
            text = chunks[(p["book_id"], p["chapter"], p["verse"])]
            assert p["phrase"].lower() in re.sub(r"\s+", " ", text).lower(), (r["value"], p["phrase"])


def test_clause_only_where_the_books_speak() -> None:
    for r in TABLE["readings"]:
        assert (r["clause"] is None) == (not r["book_phrases"]), r["value"]
        assert (r["clause"] is None) == (not r.get("observation")), r["value"]


def test_each_head_lists_every_class_once() -> None:
    heads: dict[str, list[str]] = {}
    for r in TABLE["readings"]:
        heads.setdefault(r["head"], []).append(r["value"])
    assert heads == {"moisture": ["wet", "moist", "dry"], "texture": ["light", "medium", "heavy"],
                     "stoniness": ["low", "medium", "high"]}
