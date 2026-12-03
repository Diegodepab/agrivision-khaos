"""Unified layout: classification + detection in a single bundle.

Each sample is routed to the classification or detection layout based on
its ``task_type``. Samples whose ``task_type`` contains both are written
to **both** layouts (the same image is hard-linked into both trees, the
labels differ). Samples with ``task_type == "unlabeled"`` are only
recorded in ``annotations/labels.csv`` with no image under either tree.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

from agrivision_khaos.exports.classification_layout import (
    ClassificationRow,
    export_classification_layout,
)
from agrivision_khaos.exports.detection_layout import (
    DetectionBox,
    DetectionRow,
    export_detection_layout,
)
from agrivision_khaos.exports.labels_csv import LabelRecord, infer_condition


def export_unified_layout(
    export_dir: Path,
    images_dir: Path,
    classification_rows: Iterable[ClassificationRow],
    detection_rows: Iterable[DetectionRow],
    label_mapping: dict[str, Any],
    summary: dict[str, Any],
) -> dict[str, str]:
    """Compose both layouts in the same bundle.

    Returns a merged dict of written artifacts. If neither layout has
    rows, an empty ``annotations/labels.csv`` is still written so the
    bundle has the expected entry point.
    """
    classification_rows = list(classification_rows)
    detection_rows = list(detection_rows)
    artifacts: dict[str, str] = {}

    if classification_rows:
        artifacts.update(
            export_classification_layout(
                export_dir, images_dir, classification_rows, label_mapping, summary
            )
        )
    if detection_rows:
        artifacts.update(
            export_detection_layout(
                export_dir, images_dir, detection_rows, label_mapping, summary
            )
        )

    # If neither layout wrote a labels.csv, write an empty one so the
    # AgriFed contract is always satisfied.
    labels_csv = export_dir / "annotations" / "labels.csv"
    if not labels_csv.exists():
        _write_empty_labels_csv(labels_csv)

    summary.setdefault("export", {})
    summary["export"]["unified_layout"] = {
        "classification_images": len(classification_rows),
        "detection_images": len(detection_rows),
    }
    return artifacts


def _write_empty_labels_csv(path: Path) -> None:
    import csv

    from agrivision_khaos.exports.labels_csv import LABELS_CSV_COLUMNS

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=LABELS_CSV_COLUMNS)
        writer.writeheader()
