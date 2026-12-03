"""Layout types and parsing for unified dataset exports."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

LayoutKind = Literal["classification", "detection", "unified"]

SUPPORTED_LAYOUTS: frozenset[str] = frozenset({"classification", "detection", "unified"})


class Layout(StrEnum):
    """A layout is the on-disk mentalité for a unified dataset.

    - ``classification``: images in ``dataset/{split}/{label}/`` plus
      ``annotations/labels.csv`` with the AgriFed contract.
    - ``detection``: images in ``detection/{split}/images/`` plus
      YOLO ``.txt`` labels and the same ``annotations/labels.csv``.
    - ``unified``: both layouts in the same bundle, selected per-sample
      from its ``task_type``.
    """

    CLASSIFICATION = "classification"
    DETECTION = "detection"
    UNIFIED = "unified"


def parse_layout(value: str) -> Layout:
    """Parse a layout name, raising a descriptive error on unknown values."""
    normalized = (value or "").strip().lower()
    if not normalized:
        raise ValueError(
            "Layout vacío. Permitidos: " + ", ".join(sorted(SUPPORTED_LAYOUTS))
        )
    if normalized not in SUPPORTED_LAYOUTS:
        raise ValueError(
            f"Layout inválido: '{normalized}'. "
            f"Permitidos: {', '.join(sorted(SUPPORTED_LAYOUTS))}"
        )
    return Layout(normalized)
