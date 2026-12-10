"""Classification layout exporter.

Produces the on-disk contract consumed by AgriFed-khaos:

::

    {export_dir}/
      dataset/{split}/{label}/{filename}
      annotations/labels.csv
      label_mapping.json
      manifest.csv / manifest.jsonl / checksums.sha256
      curation_summary.json

The images are hard-linked from the shared ``images/`` copy (created by
the caller) to avoid duplicating bytes.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from agrivision_khaos.canonical import slugify
from agrivision_khaos.export_assets import link_export_asset
from agrivision_khaos.exports.labels_csv import (
    LabelRecord,
    infer_condition,
    write_labels_csv,
)


@dataclass(frozen=True)
class ClassificationRow:
    """One row of the classification layout (subset of the unified manifest)."""

    sample_id: str
    filename: str
    split: str
    normalized_label: str
    task_type: str = "classification"
    source_dataset: str = ""
    source_url: str = ""
    source_path: str = ""
    asset_sha256: str = ""
    size_bytes: int = 0
    source_label: str = ""


def _row_to_label_record(row: ClassificationRow) -> LabelRecord:
    return LabelRecord(
        filename=row.filename,
        split=row.split,
        disease=row.normalized_label,
        condition=infer_condition(row.task_type, row.normalized_label),
        task="classification",
        source_dataset=row.source_dataset,
        source_url=row.source_url,
    )


def export_classification_layout(
    export_dir: Path,
    images_dir: Path,
    rows: Iterable[ClassificationRow],
    label_mapping: dict[str, Any],
    summary: dict[str, Any],
) -> dict[str, str]:
    """Write the classification layout under ``export_dir``.

    ``images_dir`` is the shared ``images/`` directory already populated
    with one file per sample. Each row is hard-linked into
    ``dataset/{split}/{label}/``.

    Returns a dict of written artifacts (paths) so the caller can record
    them in the run summary.
    """
    rows = list(rows)
    classification_root = export_dir / "dataset"
    labels_csv = export_dir / "annotations" / "labels.csv"

    for row in rows:
        label_dir = classification_root / row.split / slugify(row.normalized_label or "unlabeled")
        source = images_dir / row.filename
        target = label_dir / row.filename
        if source.exists() and not target.exists():
            link_export_asset(source, target)

    write_labels_csv(labels_csv, (_row_to_label_record(r) for r in rows))
    (export_dir / "label_mapping.json").write_text(
        json.dumps(label_mapping, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    summary.setdefault("export", {})
    summary["export"]["classification_layout"] = {
        "images": len(rows),
        "labels_csv": labels_csv.relative_to(export_dir).as_posix(),
        "dataset_root": classification_root.relative_to(export_dir).as_posix(),
    }

    return {
        "dataset": str(classification_root),
        "labels_csv": str(labels_csv),
        "label_mapping": str(export_dir / "label_mapping.json"),
    }
