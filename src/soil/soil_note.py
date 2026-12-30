"""Soil note: what the classical texts say about the soil in the photo (no LLM).

Decided 2026-12-30 (EXPERIMENT_LOG §6aa Part B): putting the soil into the generator's question made
Llama-8B unstable (same disease evidence, answers flipped; sandy soil -> 14/17 refusals). So the disease
answer stays exactly as evaluated, and the soil gets its own note, built only from the checked
``data/soil_verse_table.json``: the book phrases are verbatim and each carries its citation.

A reading is used only when the model is confident enough (gates from the v4 test set, §6aa).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

TABLE = Path(__file__).resolve().parents[2] / "data" / "soil_verse_table.json"

#: minimum confidence to show a reading (v4 test: moisture 0.6 -> 97 %, soil type 0.6 -> 94 %,
#: texture 0.7 -> 87 %, stoniness 0.7 -> 77 % of the photos kept are right)
GATES: dict[str, float] = {"soil_type": 0.6, "moisture": 0.6, "texture": 0.7, "stoniness": 0.7}

#: farmer-facing words for the model's class names
SHOW: dict[str, dict[str, str]] = {
    "moisture": {"dry": "dry", "moist": "moist", "wet": "wet / waterlogged"},
    "texture": {"light": "sandy (light)", "medium": "medium (loamy)", "heavy": "clayey (heavy)"},
    "stoniness": {"low": "few stones", "medium": "some stones", "high": "many stones / gravel"},
}
HEAD_NAMES = {"soil_type": "Soil type", "moisture": "Moisture", "texture": "Texture", "stoniness": "Stones"}


@dataclass
class SoilLine:
    head: str
    label: str            # model class name, or "" when below the gate
    shown: str            # farmer-facing text
    confidence: float
    confident: bool
    book_phrases: list[dict] = field(default_factory=list)   # [{phrase, cite, ...}] verbatim


@dataclass
class SoilNote:
    lines: list[SoilLine]
    #: book line linking excess water to disease; only when soil is wet AND the leaf is diseased
    disease_link: dict | None = None


def load_table(path: Path = TABLE) -> dict[tuple[str, str], dict]:
    return {(r["head"], r["value"]): r for r in json.loads(path.read_text(encoding="utf-8"))["readings"]}


def build_soil_note(readings: dict[str, tuple[str, float]], *, diseased: bool,
                    table: dict[tuple[str, str], dict] | None = None,
                    gates: dict[str, float] = GATES) -> SoilNote:
    """``readings`` = SoilV4Engine.predict output: {head: (class name, confidence)}."""
    table = table if table is not None else load_table()
    lines: list[SoilLine] = []
    for head in ("soil_type", "moisture", "texture", "stoniness"):
        if head not in readings:
            continue
        label, conf = readings[head]
        ok = conf >= gates.get(head, 0.0)
        row = table.get((head, label)) if ok else None
        phrases = list(row["book_phrases"]) if row and row.get("clause") else []
        lines.append(SoilLine(head=head, label=label if ok else "",
                              shown=SHOW.get(head, {}).get(label, label) if ok else "not sure",
                              confidence=float(conf), confident=ok, book_phrases=phrases))
    link = None
    wet = next((ln for ln in lines if ln.head == "moisture" and ln.label == "wet"), None)
    if diseased and wet is not None:
        link = next((p for p in wet.book_phrases if "disease" in p["phrase"].lower()), None)
    return SoilNote(lines=lines, disease_link=link)


#: v4 names -> the words of data/crop_soil_suitability.csv and the legacy SoilPrediction
LEGACY_TEXTURE = {"light": "coarse", "medium": "mixed", "heavy": "fine"}
LEGACY_MOISTURE = {"dry": "dry", "moist": "moderate", "wet": "wet"}


def to_legacy(readings: dict[str, tuple[str, float]], gates: dict[str, float] = GATES) -> dict[str, str]:
    """soil_type / moisture / texture in the old vocabulary; "" when below the gate (= unknown)."""
    def get(head, mapping=None):
        label, conf = readings.get(head, ("", 0.0))
        if conf < gates.get(head, 0.0):
            return ""
        return mapping.get(label, label) if mapping else label
    return {"soil_type": get("soil_type"), "moisture": get("moisture", LEGACY_MOISTURE),
            "texture": get("texture", LEGACY_TEXTURE)}


__all__ = ["GATES", "HEAD_NAMES", "SHOW", "SoilLine", "SoilNote", "build_soil_note", "load_table", "to_legacy"]
