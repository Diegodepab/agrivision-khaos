"""Pydantic response schemas for the Studio backend.

Field names mirror the canonical FiftyOne schema (AGENTS.md §4) so the
frontend can use them directly without a translation layer.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

SplitName = Literal["train", "val", "test"]
CurationStatus = Literal["kept", "review", "removed"]
TaskType = Literal["classification", "detection", "unlabeled", "classification,detection"]


class DetectionBox(BaseModel):
    """One bounding box in normalized FiftyOne coordinates [x, y, w, h]."""

    label: str
    source_label: str = ""
    bbox: tuple[float, float, float, float]
    blur_variance: float | None = None
    validation_error: str | None = None


class CurationState(BaseModel):
    status: CurationStatus
    phase: str = ""
    reason: str = ""
    confidence: float = 0.0
    review_reasons: list[str] = Field(default_factory=list)
    representative_id: str = ""
    evidence_level: str = ""


class SampleSummary(BaseModel):
    """Lightweight per-sample payload for the dataset tree / list view."""

    id: str
    filepath: str
    assigned_split: SplitName
    task_type: TaskType
    normalized_label: str = ""
    normalized_labels: list[str] = Field(default_factory=list)
    curation_status: CurationStatus
    source_dataset: str = ""
    source_label: str = ""
    thumbnail_url: str | None = None
    blur_variance: float | None = None
    brightness: float | None = None
    ocr_watermark_detected: bool | None = None
    annotation_valid: bool = True


class SampleDetail(BaseModel):
    """Full per-sample payload for the inspector panel."""

    id: str
    filepath: str
    assigned_split: SplitName
    task_type: TaskType
    normalized_label: str = ""
    normalized_labels: list[str] = Field(default_factory=list)
    source_label: str = ""
    source_dataset: str = ""
    source_url: str = ""
    source_license: str = ""
    source_version: str = ""
    source_path: str = ""
    curation: CurationState
    curation_history: list[dict] = Field(default_factory=list)
    annotations: dict = Field(default_factory=dict)
    detections: list[DetectionBox] = Field(default_factory=list)
    quality: dict = Field(default_factory=dict)
    thumbnail_url: str | None = None
    image_url: str | None = None


class DatasetSummary(BaseModel):
    """Top-level dataset payload for the home / dataset tree view."""

    name: str
    total: int
    kept: int
    review: int
    removed: int
    splits: dict[str, int] = Field(default_factory=dict)
    classes: dict[str, int] = Field(default_factory=dict)
    task_types: dict[str, int] = Field(default_factory=dict)
    sources: dict[str, int] = Field(default_factory=dict)


class FilterQuery(BaseModel):
    """Query parameters shared by list endpoints."""

    split: SplitName | None = None
    task_type: TaskType | None = None
    status: CurationStatus | None = None
    class_name: str | None = None
    source: str | None = None
    search: str | None = None
    page: int = Field(default=1, ge=1)
    page_size: int = Field(default=50, ge=1, le=500)


class PageResponse(BaseModel):
    items: list[SampleSummary]
    page: int
    page_size: int
    total: int


class MutationResult(BaseModel):
    """Response for PATCH /samples/{id}."""

    id: str
    curation_status: CurationStatus
    updated_at: str


class LabelUpdate(BaseModel):
    """Payload for PATCH /samples/{id}/labels."""

    classification_label: str | None = None
    detections: list[DetectionBox] | None = None


class ClassReorder(BaseModel):
    """Payload for POST /datasets/{name}/reorder-classes."""

    classes: list[str]
    new_names: dict[str, str] = Field(default_factory=dict)


class ExportPreview(BaseModel):
    """What the unified export would produce, without writing to disk."""

    layout: str
    classification_images: int
    detection_images: int
    labels_csv_preview: list[dict] = Field(default_factory=list)
    class_counts: dict[str, int] = Field(default_factory=dict)


class ExportRequest(BaseModel):
    """Payload for POST /datasets/{name}/export."""

    layout: str = "unified"
    target_dir: str | None = None


class ExportResult(BaseModel):
    """Response for a finished export job."""

    id: str
    dataset: str
    layout: str
    status: Literal["running", "completed", "failed"]
    target_dir: str
    created_at: str
    finished_at: str | None = None
    error: str | None = None
    export_dir: str | None = None
    checksum: str | None = None
    classification_images: int = 0
    detection_images: int = 0
    skipped: int = 0


class HealthResponse(BaseModel):
    status: str
    version: str
    database: str
    datasets: int
