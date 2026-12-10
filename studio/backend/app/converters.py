"""FiftyOne -> Studio payload converters."""

from __future__ import annotations

from typing import Any

import fiftyone as fo

from agrivision_khaos.canonical import sample_field
from studio.backend.app.schemas import (
    CurationState,
    DetectionBox,
    SampleDetail,
    SampleSummary,
)


def _curation_state(sample: fo.Sample) -> CurationState:
    curation = sample_field(sample, "curation")
    if curation is None:
        return CurationState(status="review")
    status = str(getattr(curation, "status", "review") or "review")
    if status not in {"kept", "review", "removed"}:
        status = "review"
    return CurationState(
        status=status,
        phase=str(getattr(curation, "phase", "") or ""),
        reason=str(getattr(curation, "reason", "") or ""),
        confidence=float(getattr(curation, "confidence", 0.0) or 0.0),
        review_reasons=list(getattr(curation, "review_reasons", []) or []),
        representative_id=str(getattr(curation, "representative_id", "") or ""),
        evidence_level=str(getattr(curation, "evidence_level", "") or ""),
    )


def _detections(sample: fo.Sample) -> list[DetectionBox]:
    detections = sample_field(sample, "ground_truth_detections")
    if detections is None:
        return []
    boxes: list[DetectionBox] = []
    for det in getattr(detections, "detections", None) or []:
        bbox = list(getattr(det, "bounding_box", None) or [])
        if len(bbox) != 4:
            continue
        boxes.append(
            DetectionBox(
                label=str(getattr(det, "label", "") or ""),
                source_label=str(getattr(det, "source_label", "") or ""),
                bbox=tuple(float(x) for x in bbox),
                blur_variance=(
                    float(getattr(det, "blur_variance"))
                    if getattr(det, "blur_variance", None) is not None
                    else None
                ),
                validation_error=str(getattr(det, "validation_error", "") or "") or None,
            )
        )
    return boxes


def _assigned_split(sample: fo.Sample) -> str:
    for tag in sample.tags or []:
        if tag in {"train", "val", "test"}:
            return tag
    return "train"


def to_summary(sample: fo.Sample, base_url: str = "", dataset_name: str = "") -> SampleSummary:
    return SampleSummary(
        id=sample.id,
        filepath=str(sample.filepath or ""),
        assigned_split=_assigned_split(sample),
        task_type=str(sample_field(sample, "task_type", "unlabeled") or "unlabeled"),
        normalized_label=str(sample_field(sample, "normalized_label", "") or ""),
        normalized_labels=list(sample_field(sample, "normalized_labels", []) or []),
        curation_status=_curation_state(sample).status,
        source_dataset=str(sample_field(sample, "source_dataset", "") or ""),
        source_label=str(sample_field(sample, "source_label", "") or ""),
        thumbnail_url=(
            f"{base_url}/api/datasets/{dataset_name}/samples/{sample.id}/thumbnail"
            if base_url
            else None
        ),
        blur_variance=_maybe_float(sample_field(sample, "blur_variance")),
        brightness=_maybe_float(sample_field(sample, "brightness")),
        ocr_watermark_detected=_maybe_bool(sample_field(sample, "ocr_watermark_detected")),
        annotation_valid=bool(sample_field(sample, "annotation_valid", True)),
    )


def to_detail(sample: fo.Sample, base_url: str = "", dataset_name: str = "") -> SampleDetail:
    curation = _curation_state(sample)
    annotations: dict[str, Any] = {}
    classification = sample_field(sample, "ground_truth_classification")
    if classification is not None:
        annotations["classification"] = {
            "label": str(getattr(classification, "label", "") or ""),
            "source_label": str(getattr(classification, "source_label", "") or ""),
        }
    final_label = sample_field(sample, "final_label")
    if final_label is not None:
        annotations["final_label"] = {
            "label": str(getattr(final_label, "label", "") or ""),
            "source_label": str(getattr(final_label, "source_label", "") or ""),
        }
    quality = {
        "blur_variance": _maybe_float(sample_field(sample, "blur_variance")),
        "brightness": _maybe_float(sample_field(sample, "brightness")),
        "ocr_watermark_detected": _maybe_bool(sample_field(sample, "ocr_watermark_detected")),
        "ocr_confidence": _maybe_float(sample_field(sample, "ocr_confidence")),
        "smearing_score": _maybe_float(sample_field(sample, "smearing_score")),
        "augmentation_sharpness": _maybe_float(sample_field(sample, "augmentation_sharpness")),
    }
    return SampleDetail(
        id=sample.id,
        filepath=str(sample.filepath or ""),
        assigned_split=_assigned_split(sample),
        task_type=str(sample_field(sample, "task_type", "unlabeled") or "unlabeled"),
        normalized_label=str(sample_field(sample, "normalized_label", "") or ""),
        normalized_labels=list(sample_field(sample, "normalized_labels", []) or []),
        source_label=str(sample_field(sample, "source_label", "") or ""),
        source_dataset=str(sample_field(sample, "source_dataset", "") or ""),
        source_url=str(sample_field(sample, "source_url", "") or ""),
        source_license=str(sample_field(sample, "source_license", "") or ""),
        source_version=str(sample_field(sample, "source_version", "") or ""),
        source_path=str(sample_field(sample, "source_path", "") or ""),
        curation=curation,
        curation_history=list(sample_field(sample, "curation_history", []) or []),
        annotations=annotations,
        detections=_detections(sample),
        quality=quality,
        thumbnail_url=(
            f"{base_url}/api/datasets/{dataset_name}/samples/{sample.id}/thumbnail"
            if base_url
            else None
        ),
        image_url=(
            f"{base_url}/api/datasets/{dataset_name}/samples/{sample.id}/image"
            if base_url
            else None
        ),
    )


def _maybe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _maybe_bool(value: Any) -> bool | None:
    if value is None:
        return None
    return bool(value)
