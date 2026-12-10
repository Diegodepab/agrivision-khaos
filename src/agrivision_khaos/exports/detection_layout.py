"""Detection layout exporter.

Produces the on-disk contract consumed by AgriFed-khaos:

::

    {export_dir}/
      detection/{split}/images/{filename}
      detection/{split}/labels/{filename_stem}.txt   (YOLO format)
      annotations/labels.csv
      label_mapping.json
      manifest.csv / manifest.jsonl / checksums.sha256
      curation_summary.json

YOLO ``.txt`` lines: ``<class_id> <cx> <cy> <w> <h>`` (normalized).
The class index in the ``.txt`` files is **not** the same as the integer
in ``label_mapping.json``: the txt uses the position in the per-split
``classes`` list, which is rebuilt from the sorted labels actually
present in that split (to keep ``names`` stable per split).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from agrivision_khaos.export_assets import link_export_asset
from agrivision_khaos.exports.labels_csv import (
    LabelRecord,
    infer_condition,
    write_labels_csv,
)

SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class DetectionBox:
    """One YOLO box in normalized coordinates."""

    class_label: str
    cx: float
    cy: float
    w: float
    h: float


@dataclass(frozen=True)
class DetectionRow:
    """One row of the detection layout.

    ``boxes`` is populated by the caller from the FiftyOne snapshot (see
    ``pipeline._populate_detection_boxes``); the dataclass itself carries
    no FiftyOne dependency.
    """

    sample_id: str
    filename: str
    split: str
    normalized_labels: tuple[str, ...]
    boxes: tuple[DetectionBox, ...] = ()
    task_type: str = "detection"
    source_dataset: str = ""
    source_url: str = ""
    source_path: str = ""
    asset_sha256: str = ""
    size_bytes: int = 0


def _row_to_label_record(row: DetectionRow) -> LabelRecord:
    disease = row.normalized_labels[0] if row.normalized_labels else ""
    return LabelRecord(
        filename=row.filename,
        split=row.split,
        disease=disease,
        condition=infer_condition("detection", disease),
        task="detection",
        source_dataset=row.source_dataset,
        source_url=row.source_url,
    )


def _yolo_lines(
    boxes: Iterable[DetectionBox], class_to_id: dict[str, int]
) -> str:
    lines = []
    for box in boxes:
        class_id = class_to_id.get(box.class_label)
        if class_id is None:
            continue
        lines.append(
            f"{class_id} {box.cx:.6f} {box.cy:.6f} {box.w:.6f} {box.h:.6f}"
        )
    return "\n".join(lines) + ("\n" if lines else "")


def export_detection_layout(
    export_dir: Path,
    images_dir: Path,
    rows: Iterable[DetectionRow],
    label_mapping: dict[str, Any],
    summary: dict[str, Any],
) -> dict[str, str]:
    """Write the detection layout under ``export_dir``.

    ``images_dir`` is the shared ``images/`` directory already populated
    with one file per sample. Each row is hard-linked into
    ``detection/{split}/images/`` and its boxes are written to
    ``detection/{split}/labels/{stem}.txt``.
    """
    rows = list(rows)
    detection_root = export_dir / "detection"
    labels_csv = export_dir / "annotations" / "labels.csv"

    # Per-split class list, sorted, so YOLO indices are stable within a split.
    split_to_classes: dict[str, list[str]] = {split: [] for split in SPLITS}
    for row in rows:
        if row.split not in split_to_classes:
            continue
        for label in row.normalized_labels:
            if label and label not in split_to_classes[row.split]:
                split_to_classes[row.split].append(label)
    for split in SPLITS:
        split_to_classes[split] = sorted(split_to_classes[split])

    for row in rows:
        if row.split not in split_to_classes:
            continue
        images_split_dir = detection_root / row.split / "images"
        labels_split_dir = detection_root / row.split / "labels"
        source = images_dir / row.filename
        target_image = images_split_dir / row.filename
        if source.exists() and not target_image.exists():
            link_export_asset(source, target_image)

        class_to_id = {name: idx for idx, name in enumerate(split_to_classes[row.split])}
        label_path = labels_split_dir / (Path(row.filename).stem + ".txt")
        label_path.parent.mkdir(parents=True, exist_ok=True)
        label_path.write_text(_yolo_lines(row.boxes, class_to_id), encoding="utf-8")

    write_labels_csv(labels_csv, (_row_to_label_record(r) for r in rows))
    (export_dir / "label_mapping.json").write_text(
        json.dumps(label_mapping, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    # Per-split YOLO config (names + paths), matching the layout contract.
    yolo_config: dict[str, Any] = {"path": ".", "train": "train", "val": "val", "test": "test"}
    for split in SPLITS:
        if split_to_classes[split]:
            yolo_config[f"names_{split}"] = dict(enumerate(split_to_classes[split]))
    (export_dir / "yolo_dataset.yaml").write_text(
        _yaml_dump(yolo_config), encoding="utf-8"
    )

    summary.setdefault("export", {})
    summary["export"]["detection_layout"] = {
        "images": len(rows),
        "labels_csv": labels_csv.relative_to(export_dir).as_posix(),
        "detection_root": detection_root.relative_to(export_dir).as_posix(),
        "per_split_classes": {k: len(v) for k, v in split_to_classes.items()},
    }

    return {
        "detection": str(detection_root),
        "labels_csv": str(labels_csv),
        "label_mapping": str(export_dir / "label_mapping.json"),
        "yolo_dataset": str(export_dir / "yolo_dataset.yaml"),
    }


def _yaml_dump(payload: dict[str, Any]) -> str:
    import yaml

    return yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
