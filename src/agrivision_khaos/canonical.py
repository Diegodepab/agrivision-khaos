"""Canonical sample-field helpers shared by the pipeline and exporters.

These functions read the canonical FiftyOne schema defined in
``AGENTS.md`` §4. They are pure (no FiftyOne state) so they can be imported
from the ``exports`` subpackage without triggering a circular import with
``pipeline.py``.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any


def slugify(value: str, default: str = "unknown") -> str:
    """Normalize a label or path segment into a filesystem-safe slug."""
    normalized = normalize_text(value)
    normalized = re.sub(r"[^a-z0-9]+", "_", normalized).strip("_")
    return normalized or default


def normalize_text(value: str | None) -> str:
    """Lowercase, strip accents, collapse whitespace, unify separators."""
    if not value:
        return ""
    decomposed = unicodedata.normalize("NFKD", str(value))
    ascii_text = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", ascii_text.replace("_", " ").replace("-", " ")).strip().lower()


def sample_field(sample: Any, field_name: str, default: Any = None) -> Any:
    """Read a sample field by name, tolerating missing fields."""
    try:
        value = sample[field_name]
    except (KeyError, Exception):
        return default
    return default if value is None else value


def assigned_split(sample: Any) -> str | None:
    """The unique ``train``/``val``/``test`` tag of a sample, if any.

    Mirrors the pipeline's export rule: a sample without a split tag is
    not exported (the pipeline raises on such samples).
    """
    for tag in sample.tags or []:
        if tag in {"train", "val", "test"}:
            return str(tag)
    return None


def format_report_value(value: object) -> str:
    if value is None or value == "":
        return "n/a"
    if isinstance(value, bool):
        return "sí" if value else "no"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)

