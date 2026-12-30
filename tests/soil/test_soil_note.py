"""Soil note: only checked book lines, gated by confidence, wet+disease cause link."""

from src.soil import soil_note as N


def test_confident_wet_soil_quotes_the_table_and_links_disease() -> None:
    note = N.build_soil_note({"soil_type": ("Black", 0.9), "moisture": ("wet", 0.95),
                              "texture": ("medium", 0.8), "stoniness": ("low", 0.9)}, diseased=True)
    by = {ln.head: ln for ln in note.lines}
    assert [p["cite"] for p in by["moisture"].book_phrases][0] == "Vrikshayurveda 110-125"
    assert by["texture"].book_phrases == [] and by["soil_type"].book_phrases == []   # no clause in table
    assert note.disease_link["phrase"] == "the disease caused by excessive watering"


def test_no_cause_link_on_a_healthy_leaf() -> None:
    assert N.build_soil_note({"moisture": ("wet", 0.95)}, diseased=False).disease_link is None


def test_below_gate_is_not_sure_and_gets_no_book_lines() -> None:
    note = N.build_soil_note({"stoniness": ("high", 0.65), "texture": ("light", 0.71)}, diseased=True)
    by = {ln.head: ln for ln in note.lines}
    assert by["stoniness"].shown == "not sure" and not by["stoniness"].book_phrases
    assert by["texture"].confident and by["texture"].book_phrases            # sandy passes 0.7


def test_every_quoted_phrase_comes_from_the_table() -> None:
    table = N.load_table()
    allowed = {p["phrase"] for r in table.values() for p in r["book_phrases"]}
    for head, labels in {"moisture": ("dry", "moist", "wet"), "texture": ("light", "medium", "heavy"),
                         "stoniness": ("low", "medium", "high")}.items():
        for lab in labels:
            for ln in N.build_soil_note({head: (lab, 1.0)}, diseased=True).lines:
                assert {p["phrase"] for p in ln.book_phrases} <= allowed


def test_legacy_mapping_and_unknown_when_unsure() -> None:
    leg = N.to_legacy({"soil_type": ("Red", 0.9), "moisture": ("moist", 0.9), "texture": ("heavy", 0.5)})
    assert leg == {"soil_type": "Red", "moisture": "moderate", "texture": ""}
