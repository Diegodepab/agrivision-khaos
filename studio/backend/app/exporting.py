"""AgriVision Studio: on-demand dataset export (the "Exportar" flow).

Builds the AgriFed-compatible bundle (``annotations/labels.csv`` plus the
classification/detection trees) directly from the live FiftyOne dataset,
exporting only samples whose curation status is ``kept``.

The row dataclasses and the layout writers live in ``agrivision_khaos.exports``
and are reused verbatim, so the Studio export honours the exact same on-disk
contract as the CLI pipeline (verified by ``tests/test_studio_backend.py``).

Images are copied into the bundle's ``images/`` directory with the same
``{sample_id}{suffix}`` naming the CLI uses, so the layout writers can
hard-link them into the per-split trees.
"""

from __future__ import annotations

import hashlib
import logging
import os
import threading
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import fiftyone as fo

from agrivision_khaos.canonical import assigned_split, sample_field
from agrivision_khaos.export_assets import copy_verified_asset, export_filename
from agrivision_khaos.exports import (
    ClassificationRow,
    DetectionBox,
    DetectionRow,
    Layout,
    export_classification_layout,
    export_detection_layout,
    export_unified_layout,
    parse_layout,
)
from agrivision_khaos.reporting import write_json

logger = logging.getLogger(__name__)


class ExportError(RuntimeError):
    """Raised when an export cannot be produced (maps to HTTP 409/500)."""


@dataclass
class ExportJob:
    """In-memory state of one export request.

    Jobs live only for the lifetime of the backend process; the bundle on
    disk is the durable artifact.
    """

    id: str
    dataset: str
    layout: str
    target_dir: str
    status: str = "running"  # running | completed | failed
    created_at: str = ""
    finished_at: str | None = None
    error: str | None = None
    result: dict[str, Any] | None = None


_jobs: dict[str, ExportJob] = {}
_jobs_lock = threading.Lock()


def export_root() -> Path:
    """Base directory for Studio-produced bundles (overridable via env)."""
    return Path(os.environ.get("AGRIVISION_STUDIO_EXPORT_ROOT", "/tmp/agrivision-studio-exports"))


def build_label_mapping(dataset: fo.Dataset) -> dict[str, Any]:
    """A minimal ``label_mapping.json`` derived from the live dataset.

    The pipeline builds a richer, human-reviewed mapping; for a Studio
    export the mapping is the normalized label -> itself, plus the observed
    class counts, so the bundle is self-describing.
    """
    counts: Counter = Counter()
    for sample in dataset:
        curation = sample_field(sample, "curation")
        if str(getattr(curation, "status", "") or "") != "kept":
            continue
        label = str(sample_field(sample, "normalized_label", "") or "")
        if label:
            counts[label] += 1
        for det_label in sample_field(sample, "normalized_labels", []) or []:
            det_label = str(det_label or "")
            if det_label:
                counts[det_label] += 1
    return {
        "applied": {label: label for label in sorted(counts)},
        "class_counts": dict(sorted(counts.items())),
        "generated_by": "agrivision-studio",
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def _export_dataset(dataset: fo.Dataset, export_dir: Path, layout: Layout) -> dict[str, Any]:
    """Write the bundle for ``layout`` into ``export_dir`` (must be empty)."""
    if export_dir.exists() and any(export_dir.iterdir()):
        raise ExportError(f"El directorio de exportación no está vacío: {export_dir}")
    export_dir.mkdir(parents=True, exist_ok=True)
    images_dir = export_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    classification_rows: list[ClassificationRow] = []
    detection_rows: list[DetectionRow] = []
    skipped = 0
    label_mapping = build_label_mapping(dataset)

    for sample in dataset:
        curation = sample_field(sample, "curation")
        if str(getattr(curation, "status", "") or "") != "kept":
            continue
        split = assigned_split(sample)
        if split is None:
            skipped += 1
            continue

        task = str(sample_field(sample, "task_type", "unlabeled") or "unlabeled").lower()
        source_path = Path(sample.filepath or "")
        if not source_path.exists():
            skipped += 1
            continue

        # Stable, dedup-friendly filename (same convention as the CLI).
        filename = export_filename(sample.id, source_path)
        target = images_dir / filename
        sha256, size = copy_verified_asset(source_path, target, None)

        source_dataset = str(sample_field(sample, "source_dataset", "") or "")
        source_url = str(sample_field(sample, "source_url", "") or "")
        source_path_str = str(sample_field(sample, "source_path", "") or "")
        source_label = str(sample_field(sample, "source_label", "") or "")
        normalized_label = str(sample_field(sample, "normalized_label", "") or "")
        normalized_labels = tuple(
            str(x) for x in (sample_field(sample, "normalized_labels", []) or []) if x
        )

        if "classification" in task:
            classification_rows.append(
                ClassificationRow(
                    sample_id=sample.id,
                    filename=filename,
                    split=split,
                    normalized_label=normalized_label,
                    task_type="classification",
                    source_dataset=source_dataset,
                    source_url=source_url,
                    source_path=source_path_str,
                    asset_sha256=sha256,
                    size_bytes=size,
                    source_label=source_label,
                )
            )
        if "detection" in task:
            detections = sample_field(sample, "ground_truth_detections")
            boxes: list[DetectionBox] = []
            for det in getattr(detections, "detections", None) or []:
                bbox = list(getattr(det, "bounding_box", None) or [])
                if len(bbox) != 4:
                    continue
                x, y, w, h = (float(v) for v in bbox)
                det_label = str(getattr(det, "label", "") or "")
                boxes.append(
                    DetectionBox(class_label=det_label, cx=x + w / 2.0, cy=y + h / 2.0, w=w, h=h)
                )
            detection_rows.append(
                DetectionRow(
                    sample_id=sample.id,
                    filename=filename,
                    split=split,
                    normalized_labels=normalized_labels,
                    boxes=tuple(boxes),
                    task_type="detection",
                    source_dataset=source_dataset,
                    source_url=source_url,
                    source_path=source_path_str,
                    asset_sha256=sha256,
                    size_bytes=size,
                )
            )

    summary: dict[str, Any] = {
        "dataset": dataset.name,
        "exported_by": "agrivision-studio",
        "exported_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "counts": {
            "classification_images": len(classification_rows),
            "detection_images": len(detection_rows),
            "skipped": skipped,
        },
    }

    if layout is Layout.UNIFIED:
        artifacts = export_unified_layout(
            export_dir, images_dir, classification_rows, detection_rows, label_mapping, summary
        )
    elif layout is Layout.CLASSIFICATION:
        artifacts = export_classification_layout(
            export_dir, images_dir, classification_rows, label_mapping, summary
        )
    else:  # Layout.DETECTION
        artifacts = export_detection_layout(
            export_dir, images_dir, detection_rows, label_mapping, summary
        )

    write_json(export_dir / "curation_summary.json", summary)

    checksum = hashlib.sha256(
        (export_dir / "annotations" / "labels.csv").read_bytes()
    ).hexdigest()[:12]
    return {
        "export_dir": str(export_dir),
        "checksum": checksum,
        "layout": layout.value,
        "classification_images": len(classification_rows),
        "detection_images": len(detection_rows),
        "skipped": skipped,
        "artifacts": artifacts,
        "summary": summary,
    }


def run_export(dataset: fo.Dataset, export_dir: Path, layout: str) -> dict[str, Any]:
    """Write the bundle synchronously (used by the job thread and tests)."""
    try:
        parsed = parse_layout(layout)
    except ValueError as exc:
        raise ExportError(str(exc)) from exc
    return _export_dataset(dataset, export_dir, parsed)


def start_export(dataset: fo.Dataset, layout: str, target_dir: str | None) -> ExportJob:
    """Create and launch an export job in a background thread.

    The job is tracked in memory (``get_job``); the durable artifact is the
    bundle written under ``target_dir`` (or ``export_root()``).
    """
    try:
        parsed = parse_layout(layout)
    except ValueError as exc:
        raise ExportError(str(exc)) from exc

    if not fo.dataset_exists(dataset.name):
        raise ExportError(f"Dataset '{dataset.name}' no existe")

    job_id = uuid4().hex
    if target_dir:
        dest = Path(target_dir) / dataset.name / f"studio-{job_id}"
    else:
        dest = export_root() / dataset.name / f"studio-{job_id}"

    job = ExportJob(
        id=job_id,
        dataset=dataset.name,
        layout=parsed.value,
        target_dir=str(dest),
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )
    with _jobs_lock:
        _jobs[job_id] = job

    def _run() -> None:
        try:
            job.result = _export_dataset(dataset, dest, parsed)
            job.status = "completed"
        except Exception as exc:  # pragma: no cover - surfaced via get_job
            logger.exception("Studio export failed for %s", dataset.name)
            job.status = "failed"
            job.error = str(exc)
        finally:
            job.finished_at = datetime.now(UTC).isoformat(timespec="seconds")

    threading.Thread(target=_run, name=f"studio-export-{job_id}", daemon=True).start()
    return job


def get_job(job_id: str) -> ExportJob | None:
    """Return the in-memory job state, or None when unknown."""
    with _jobs_lock:
        return _jobs.get(job_id)
