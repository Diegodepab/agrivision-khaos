"""AgriFed-compatible ``annotations/labels.csv`` writer.

The column set is the strict contract consumed by
``agrifed_khaos/data.py::load_records``. Do not add or remove columns
without a matching ADR and a coordinated change on the AgriFed side.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

LABELS_CSV_COLUMNS: tuple[str, ...] = (
    "filename",
    "split",
    "disease",
    "condition",
    "task",
    "source_dataset",
    "source_url",
)


@dataclass(frozen=True)
class LabelRecord:
    """One row of ``annotations/labels.csv``.

    - ``filename``: basename of the image as stored under the layout
      (e.g. ``sample_abc123.jpg``).
    - ``split``: ``train`` | ``val`` | ``test``.
    - ``disease``: normalized class label for classification, or the
      normalized primary detection label. Empty string is allowed.
    - ``condition``: human-readable condition (e.g. ``healthy`` /
      ``diseased``). Empty string when unknown.
    - ``task``: ``classification`` | ``detection`` | ``unlabeled``.
    - ``source_dataset``: source folder name.
    - ``source_url``: homepage from ``source.yaml`` (empty when absent).
    """

    filename: str
    split: str
    disease: str
    condition: str
    task: str
    source_dataset: str
    source_url: str


def write_labels_csv(path: Path, records: Iterable[LabelRecord]) -> int:
    """Write records to ``path`` using the AgriFed contract. Returns count."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=LABELS_CSV_COLUMNS)
        writer.writeheader()
        count = 0
        for record in records:
            writer.writerow(record.__dict__)
            count += 1
    return count


def infer_condition(task_type: str, normalized_label: str) -> str:
    """Derive the ``condition`` column from task type and label.

    Rules:
    - ``unlabeled`` -> ``""``
    - ``classification`` + label ``healthy`` -> ``healthy``
    - ``classification`` + any other label -> ``diseased``
    - ``detection`` -> ``detected`` (the label itself is the disease)
    """
    normalized = (task_type or "").strip().lower()
    if normalized in {"unlabeled", ""}:
        return ""
    if "detection" in normalized:
        return "detected"
    label = (normalized_label or "").strip().lower()
    if label in {"healthy", "sano", "sağlam", "saglam"}:
        return "healthy"
    return "diseased"
