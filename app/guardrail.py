"""No-leaf guardrail for the Phase 10 UI.

Two implementations, picked by ``HAS_NO_LEAF_CLASS`` in ``app.config``:

* **Native (Phase 5-R, 28 classes)** — the model itself has a ``no_leaf``
  reject class; we trust its prediction. If the top-1 label is
  ``no_leaf``, reject.

* **Fallback (OLD Phase 5, 27 classes)** — reject when less than
  ``LEAF_GREEN_MIN`` of the photo is green (see :func:`green_fraction`).
  Measured on 236 official PlantDoc test photos vs 208 soil photos
  (``scripts/guardrail_eval.py``, EXPERIMENT_LOG §6ad): green >= 5 % passes
  232/236 leaves and refuses 200/208 soil photos. The earlier rembg
  foreground band (8-92 %) passed only 197/236 leaves (busy field photos
  segment to ~0 % foreground) and refused 191/208 soil photos.

Both paths return ``(is_leaf: bool, reason: str)``. ``reason`` is human-
readable; the Streamlit handler shows it to the user when ``is_leaf`` is
False.

This module is import-safe: it touches no GPU, model weight, or HF Hub.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.utils.logging_setup import get_logger

if TYPE_CHECKING:
    from PIL import Image as PILImage  # noqa: F401

    from src.disease.infer import DiseaseInferenceEngine  # noqa: F401

_LOGGER = get_logger(__name__)


#: Class name the Phase 5-R model uses for the reject class. Matches the
#: 28th entry the trainer appended; keep in sync.
NO_LEAF_CLASS_NAME: str = "no_leaf"


def green_fraction(image: Any) -> float:
    """Share of pixels that are clearly green (G > R, G > B and G exceeds
    max(R, B) by more than 8), on a 256x256 RGB resize."""
    import numpy as np
    from PIL import Image

    if not isinstance(image, Image.Image):
        image = Image.fromarray(np.asarray(image))
    a = np.asarray(image.convert("RGB").resize((256, 256))).astype(np.int16)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    return float(((g > r) & (g > b) & (g - np.maximum(r, b) > 8)).mean())


def is_leaf(
    image: Any,
    *,
    has_no_leaf_class: bool,
    disease_engine: "DiseaseInferenceEngine | None" = None,
    green_min: float = 0.05,
) -> tuple[bool, str]:
    """Return ``(is_leaf, reason)`` for an uploaded image.

    Parameters
    ----------
    image
        PIL.Image / numpy / torch tensor / path — anything the underlying
        engine or segmenter accepts.
    has_no_leaf_class
        ``True`` when ``disease_engine`` has a native ``no_leaf`` class
        (Phase 5-R). When ``True``, ``disease_engine`` MUST be supplied
        and is consulted directly. When ``False``, ``disease_engine`` is
        ignored and the green-pixel fallback runs.
    disease_engine
        Required when ``has_no_leaf_class`` is True. Pass-through to its
        ``.predict(image)`` method; we read ``prediction.class_name``.
    green_min
        Fallback path: minimum green-pixel fraction to accept the upload.
        Default matches ``app.config.LEAF_GREEN_MIN``.

    Returns
    -------
    (is_leaf, reason)
        ``is_leaf`` is True when the upload passes. ``reason`` is a short
        English explanation; it's empty on the happy path.
    """
    if has_no_leaf_class:
        if disease_engine is None:
            raise ValueError(
                "has_no_leaf_class=True requires a disease_engine to consult."
            )
        result = disease_engine.predict(image)
        class_name = getattr(result.prediction, "class_name", "") or ""
        if class_name.strip().lower() == NO_LEAF_CLASS_NAME:
            _LOGGER.info("Guardrail (native): rejected as %s", class_name)
            return False, (
                f"The disease model classified this upload as "
                f"'{NO_LEAF_CLASS_NAME}'."
            )
        return True, ""

    # ------------------------------------------------------------- #
    # Fallback path — green-pixel check.
    # ------------------------------------------------------------- #
    frac = green_fraction(image)
    if frac < green_min:
        _LOGGER.info("Guardrail (fallback): rejected, green=%.3f < %.2f", frac, green_min)
        return False, (
            f"This does not look like a leaf photo "
            f"(only {frac:.0%} of the image is green)."
        )
    return True, ""


__all__ = ["NO_LEAF_CLASS_NAME", "green_fraction", "is_leaf"]
