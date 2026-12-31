"""Guardrail behavior for the Phase 10 UI.

Two paths in ``app.guardrail.is_leaf``:

* Native: ``HAS_NO_LEAF_CLASS=True`` — the disease model's own
  ``no_leaf`` class drives the verdict.
* Fallback: ``HAS_NO_LEAF_CLASS=False`` — at least ``green_min`` of the
  photo must be green (EXPERIMENT_LOG §6ad).

The engine is stubbed; the green check needs no model, GPU or HF Hub.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
from PIL import Image


# --------------------------------------------------------------------- #
# Native path — has_no_leaf_class=True
# --------------------------------------------------------------------- #


@dataclass
class _FakePrediction:
    class_name: str
    confidence: float = 0.9
    class_index: int = 0


@dataclass
class _FakeInfResult:
    prediction: _FakePrediction
    top_k: list = None
    gradcam_overlay: Any = None


class _FakeEngine:
    """Just enough surface for ``guardrail.is_leaf`` to call."""

    def __init__(self, class_name: str) -> None:
        self._class_name = class_name

    def predict(self, image: Any) -> _FakeInfResult:
        return _FakeInfResult(prediction=_FakePrediction(class_name=self._class_name))


def test_native_rejects_no_leaf_prediction() -> None:
    from app.guardrail import is_leaf

    img = Image.new("RGB", (64, 64), (10, 200, 30))
    engine = _FakeEngine(class_name="no_leaf")
    ok, reason = is_leaf(img, has_no_leaf_class=True, disease_engine=engine)
    assert ok is False
    assert "no_leaf" in reason.lower()


def test_native_accepts_normal_leaf_prediction() -> None:
    from app.guardrail import is_leaf

    img = Image.new("RGB", (64, 64), (10, 200, 30))
    engine = _FakeEngine(class_name="Tomato leaf")
    ok, reason = is_leaf(img, has_no_leaf_class=True, disease_engine=engine)
    assert ok is True
    assert reason == ""


def test_native_requires_engine() -> None:
    from app.guardrail import is_leaf

    img = Image.new("RGB", (64, 64))
    with pytest.raises(ValueError):
        is_leaf(img, has_no_leaf_class=True, disease_engine=None)


# --------------------------------------------------------------------- #
# Fallback path — green-pixel check
# --------------------------------------------------------------------- #


def _half_green(green_share: float) -> Image.Image:
    """Brown soil-coloured image whose top ``green_share`` rows are leaf green."""
    a = np.zeros((100, 100, 3), dtype=np.uint8)
    a[...] = (120, 85, 55)                       # soil brown
    a[: int(round(green_share * 100))] = (60, 140, 40)
    return Image.fromarray(a)


def test_green_fraction_counts_green_rows() -> None:
    from app.guardrail import green_fraction

    assert green_fraction(_half_green(0.0)) == 0.0
    assert green_fraction(_half_green(0.30)) == pytest.approx(0.30, abs=0.02)
    assert green_fraction(Image.new("RGB", (64, 64), (60, 140, 40))) == 1.0


def test_green_fraction_ignores_grey_and_faint_green() -> None:
    """Grey sky / grey-green dust (G only a little above R, B) is not leaf green."""
    from app.guardrail import green_fraction

    assert green_fraction(Image.new("RGB", (64, 64), (128, 128, 128))) == 0.0
    assert green_fraction(Image.new("RGB", (64, 64), (100, 106, 100))) == 0.0


def test_fallback_rejects_soil_photo() -> None:
    from app.guardrail import is_leaf

    ok, reason = is_leaf(_half_green(0.0), has_no_leaf_class=False, green_min=0.05)
    assert ok is False
    assert "green" in reason.lower()


def test_fallback_accepts_leaf_in_busy_photo() -> None:
    """The §6ad failure: a leaf filling only part of a cluttered frame must pass."""
    from app.guardrail import is_leaf

    ok, reason = is_leaf(_half_green(0.20), has_no_leaf_class=False, green_min=0.05)
    assert ok is True
    assert reason == ""


def test_fallback_threshold_edge() -> None:
    from app.guardrail import is_leaf

    assert is_leaf(_half_green(0.03), has_no_leaf_class=False, green_min=0.05)[0] is False
    assert is_leaf(_half_green(0.07), has_no_leaf_class=False, green_min=0.05)[0] is True


def test_fallback_ignores_engine_argument() -> None:
    """When ``has_no_leaf_class`` is False the engine is never consulted —
    a passed-in engine that would crash on call must not block the path."""
    from app.guardrail import is_leaf

    class _ExplodingEngine:
        def predict(self, *_a: Any, **_kw: Any) -> Any:  # pragma: no cover
            raise AssertionError("fallback path must not call engine.predict")

    ok, _ = is_leaf(
        _half_green(0.40), has_no_leaf_class=False, disease_engine=_ExplodingEngine(),
    )
    assert ok is True
