"""The inference engine's class names must follow the training data's index order."""

from pathlib import Path

import yaml

from src.soil.infer import DEFAULT_MOISTURE_CLASSES

ROOT = Path(__file__).resolve().parents[2]


def test_moisture_names_follow_training_index_order() -> None:
    cfg = yaml.safe_load((ROOT / "configs" / "data" / "soil_moisture_classes.yaml").read_text())
    trained = [cfg["classes"][i] for i in range(cfg["num_classes"])]   # ["wet", "moist", "dry"]
    app_word = {"moist": "moderate"}
    assert DEFAULT_MOISTURE_CLASSES == [app_word.get(c, c) for c in trained]
