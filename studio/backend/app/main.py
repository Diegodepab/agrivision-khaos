"""AgriVision Studio FastAPI application.

Single-file backend: read-mostly panel over the FiftyOne canonical schema.
The frontend (studio/frontend) talks to this API; all FiftyOne I/O stays
server-side.
"""

from __future__ import annotations

import os
from collections import Counter
from pathlib import Path

import fiftyone as fo
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response

from agrivision_khaos.canonical import sample_field
from studio.backend.app.converters import to_detail, to_summary
from studio.backend.app.deps import _ensure_config, get_dataset, get_db_uri
from studio.backend.app.exporting import ExportError, get_job, start_export
from studio.backend.app.schemas import (
    ClassReorder,
    DatasetSummary,
    ExportPreview,
    ExportRequest,
    ExportResult,
    HealthResponse,
    LabelUpdate,
    MutationResult,
    PageResponse,
    SampleDetail,
)

app = FastAPI(
    title="AgriVision Studio API",
    description="Read-mostly panel over the FiftyOne canonical schema.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------------------------------
# Health
# --------------------------------------------------------------------------
@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    _ensure_config()
    names = list(fo.list_datasets())
    return HealthResponse(
        status="ok",
        version="0.1.0",
        database=get_db_uri(),
        datasets=len(names),
    )


# --------------------------------------------------------------------------
# Datasets
# --------------------------------------------------------------------------
@app.get("/api/datasets")
def list_datasets() -> list[str]:
    _ensure_config()
    return list(fo.list_datasets())


@app.get("/api/datasets/{name}", response_model=DatasetSummary)
def dataset_summary(name: str) -> DatasetSummary:
    ds = get_dataset(name)
    kept = review = removed = 0
    splits: Counter = Counter()
    classes: Counter = Counter()
    task_types: Counter = Counter()
    sources: Counter = Counter()
    for sample in ds:
        curation = sample_field(sample, "curation")
        status = str(getattr(curation, "status", "") or "review")
        if status == "kept":
            kept += 1
        elif status == "removed":
            removed += 1
        else:
            review += 1
        for tag in sample.tags or []:
            if tag in {"train", "val", "test"}:
                splits[tag] += 1
                break
        labels = sample_field(sample, "normalized_labels") or []
        for label in labels:
            classes[label] += 1
        task_types[str(sample_field(sample, "task_type", "unlabeled"))] += 1
        src = str(sample_field(sample, "source_dataset", "") or "")
        if src:
            sources[src] += 1
    return DatasetSummary(
        name=name,
        total=len(ds),
        kept=kept,
        review=review,
        removed=removed,
        splits=dict(splits),
        classes=dict(sorted(classes.items())),
        task_types=dict(sorted(task_types.items())),
        sources=dict(sorted(sources.items())),
    )


@app.post("/api/datasets/{name}/reorder-classes")
def reorder_classes(name: str, payload: ClassReorder) -> dict:
    """Rename classes and persist the new order. The order is recorded in
    the dataset metadata so exporters can honour it."""
    ds = get_dataset(name)
    meta = ds.info.get("class_order", []) if hasattr(ds.info, "get") else []
    meta = list(meta) if isinstance(meta, list) else []
    # Remove classes that no longer exist.
    meta = [c for c in meta if c in payload.classes]
    # Append new ones.
    for c in payload.classes:
        if c not in meta:
            meta.append(c)
    ds.info["class_order"] = meta
    # Apply renames to every sample.
    if payload.new_names:
        for sample in ds.iter_samples(autosave=True):
            old = str(sample_field(sample, "normalized_label", "") or "")
            if old in payload.new_names:
                sample["normalized_label"] = payload.new_names[old]
            labels = list(sample_field(sample, "normalized_labels", []) or [])
            labels = [payload.new_names.get(label, label) for label in labels]
            sample["normalized_labels"] = labels
    return {"ok": True, "order": meta, "renamed": payload.new_names}


@app.get("/api/datasets/{name}/export-preview", response_model=ExportPreview)
def export_preview(name: str, layout: str = "unified") -> ExportPreview:
    ds = get_dataset(name)
    kept_view = ds.match(fo.ViewField("curation.status") == "kept")
    cls_count = det_count = 0
    label_counts: Counter = Counter()
    preview_rows: list[dict] = []
    for sample in kept_view:
        task = str(sample_field(sample, "task_type", "") or "").lower()
        split = next((t for t in sample.tags or [] if t in {"train", "val", "test"}), "train")
        filename = Path(sample.filepath or "").name
        if "classification" in task:
            cls_count += 1
            label = str(sample_field(sample, "normalized_label", "") or "")
            label_counts[label] += 1
            if len(preview_rows) < 100:
                preview_rows.append({
                    "filename": filename,
                    "split": split,
                    "disease": label,
                    "task": "classification",
                })
        if "detection" in task:
            det_count += 1
            labels = sample_field(sample, "normalized_labels") or []
            for label in labels:
                label_counts[str(label)] += 1
            if len(preview_rows) < 100:
                preview_rows.append({
                    "filename": filename,
                    "split": split,
                    "disease": str(labels[0]) if labels else "",
                    "task": "detection",
                })
    return ExportPreview(
        layout=layout,
        classification_images=cls_count,
        detection_images=det_count,
        labels_csv_preview=preview_rows,
        class_counts=dict(sorted(label_counts.items())),
    )


@app.post("/api/datasets/{name}/export", response_model=ExportResult, status_code=202)
def export_dataset(name: str, payload: ExportRequest) -> ExportResult:
    """Export the dataset (kept samples only) as an AgriFed-compatible bundle.

    Runs asynchronously: poll ``GET /api/datasets/{name}/export-jobs/{id}``
    for completion. The bundle lands under ``payload.target_dir`` or the
    backend's ``AGRIVISION_STUDIO_EXPORT_ROOT``.
    """
    ds = get_dataset(name)
    try:
        job = start_export(ds, payload.layout, payload.target_dir)
    except ExportError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _export_result(job)


@app.get("/api/datasets/{name}/export-jobs/{job_id}", response_model=ExportResult)
def export_job_status(name: str, job_id: str) -> ExportResult:
    """Poll the state of an export job started via POST .../export."""
    job = get_job(job_id)
    if job is None or job.dataset != name:
        raise HTTPException(status_code=404, detail=f"Export job '{job_id}' not found")
    return _export_result(job)


def _export_result(job) -> ExportResult:
    result = job.result or {}
    return ExportResult(
        id=job.id,
        dataset=job.dataset,
        layout=job.layout,
        status=job.status,  # type: ignore[arg-type]
        target_dir=job.target_dir,
        created_at=job.created_at,
        finished_at=job.finished_at,
        error=job.error,
        export_dir=result.get("export_dir"),
        checksum=result.get("checksum"),
        classification_images=int(result.get("classification_images", 0)),
        detection_images=int(result.get("detection_images", 0)),
        skipped=int(result.get("skipped", 0)),
    )


# --------------------------------------------------------------------------
# Samples
# --------------------------------------------------------------------------
@app.get("/api/datasets/{name}/samples", response_model=PageResponse)
def list_samples(
    name: str,
    split: str | None = None,
    task_type: str | None = None,
    status: str | None = None,
    class_name: str | None = None,
    source: str | None = None,
    search: str | None = None,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=50, ge=1, le=500),
) -> PageResponse:
    ds = get_dataset(name)
    view = ds
    if status:
        view = view.match(fo.ViewField("curation.status") == status)
    if split:
        view = view.match_tags(split)
    if task_type:
        view = view.match(fo.ViewField("task_type").like(f"%{task_type}%"))
    if class_name:
        view = view.match(fo.ViewField("normalized_label") == class_name)
    if source:
        view = view.match(fo.ViewField("source_dataset") == source)
    if search:
        view = view.match(fo.ViewField("source_label").like(f"%{search}%"))
    total = len(view)
    items = [to_summary(s, dataset_name=name) for s in view.skip((page - 1) * page_size).limit(page_size)]
    return PageResponse(items=items, page=page, page_size=page_size, total=total)


@app.get("/api/datasets/{name}/samples/{sample_id}", response_model=SampleDetail)
def sample_detail(name: str, sample_id: str) -> SampleDetail:
    ds = get_dataset(name)
    try:
        sample = ds[sample_id]
    except (KeyError, Exception):
        raise HTTPException(status_code=404, detail=f"Sample {sample_id} not found")
    return to_detail(sample, dataset_name=name)


@app.patch("/api/datasets/{name}/samples/{sample_id}", response_model=MutationResult)
def update_curation(
    name: str, sample_id: str, status: str = Query(..., pattern="^(kept|review|removed)$")
) -> MutationResult:
    """Set the curation status for a sample (kept / review / removed)."""
    ds = get_dataset(name)
    try:
        sample = ds[sample_id]
    except (KeyError, Exception):
        raise HTTPException(status_code=404, detail=f"Sample {sample_id} not found")
    curation = sample_field(sample, "curation") or fo.DynamicEmbeddedDocument()
    curation["status"] = status
    curation["phase"] = "human_review"
    curation["reason"] = "studio_manual"
    curation["confidence"] = 1.0
    curation["review_reasons"] = []
    curation["representative_id"] = ""
    curation["evidence_level"] = "human_review"
    sample["curation"] = curation
    state_tags = {"kept", "removed", "review", "curation_kept", "curation_review", "curation_removed"}
    sample.tags = sorted(set([t for t in (sample.tags or []) if t not in state_tags] + [f"curation_{status}"]))
    sample.save()
    from datetime import UTC, datetime
    return MutationResult(
        id=sample_id,
        curation_status=status,  # type: ignore[arg-type]
        updated_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )


@app.patch("/api/datasets/{name}/samples/{sample_id}/labels")
def update_labels(name: str, sample_id: str, payload: LabelUpdate) -> dict:
    """Update the classification label and/or detections for a sample."""
    ds = get_dataset(name)
    try:
        sample = ds[sample_id]
    except (KeyError, Exception):
        raise HTTPException(status_code=404, detail=f"Sample {sample_id} not found")
    if payload.classification_label is not None:
        label = payload.classification_label
        sample["normalized_label"] = label
        sample["normalized_labels"] = [label]
        existing = sample_field(sample, "ground_truth_classification") or fo.Classification(label=label)
        existing.label = label
        sample["ground_truth_classification"] = existing
        final = sample_field(sample, "final_label") or fo.Classification(label=label)
        final.label = label
        sample["final_label"] = final
    if payload.detections is not None:
        dets = []
        for box in payload.detections:
            det = fo.Detection(
                label=box.label,
                bounding_box=list(box.bbox),
            )
            dets.append(det)
        sample["ground_truth_detections"] = fo.Detections(detections=dets)
    sample.save()
    return {"ok": True, "id": sample_id}


@app.get("/api/datasets/{name}/samples/{sample_id}/image")
def sample_image(name: str, sample_id: str) -> FileResponse:
    ds = get_dataset(name)
    try:
        sample = ds[sample_id]
    except (KeyError, Exception):
        raise HTTPException(status_code=404, detail=f"Sample {sample_id} not found")
    path = Path(sample.filepath or "")
    if not path.exists():
        raise HTTPException(status_code=404, detail="Image file not found on disk")
    return FileResponse(path, media_type=_guess_mime(path))


@app.get("/api/datasets/{name}/samples/{sample_id}/thumbnail")
def sample_thumbnail(name: str, sample_id: str) -> Response:
    """Downscaled JPEG preview of the sample image.

    The grid can show thousands of thumbnails, so serving the original
    bytes per card is too expensive for large datasets. We downscale to
    ``THUMBNAIL_MAX_EDGE`` on first request and cache the result under
    ``AGRIVISION_STUDIO_THUMB_ROOT`` (keyed by sample id), invalidating
    when the source file changes (mtime/size).
    """
    ds = get_dataset(name)
    try:
        sample = ds[sample_id]
    except (KeyError, Exception):
        raise HTTPException(status_code=404, detail=f"Sample {sample_id} not found")
    path = Path(sample.filepath or "")
    if not path.exists():
        raise HTTPException(status_code=404, detail="Image file not found on disk")

    stat = path.stat()
    cache_root = _thumbnail_root()
    cached = cache_root / f"{sample_id}.jpg"
    if cached.is_file():
        marker = cached.with_suffix(".meta")
        if marker.is_file() and marker.read_text() == f"{stat.st_mtime_ns}:{stat.st_size}":
            return Response(content=cached.read_bytes(), media_type="image/jpeg")

    data = _render_thumbnail(path)
    if data is None:
        # Unsupported/undecodable image: fall back to the original bytes.
        return FileResponse(path, media_type=_guess_mime(path))
    cache_root.mkdir(parents=True, exist_ok=True)
    cached.write_bytes(data)
    cached.with_suffix(".meta").write_text(f"{stat.st_mtime_ns}:{stat.st_size}")
    return Response(content=data, media_type="image/jpeg")


THUMBNAIL_MAX_EDGE = int(os.environ.get("AGRIVISION_STUDIO_THUMB_EDGE", "320"))


def _thumbnail_root() -> Path:
    return Path(os.environ.get("AGRIVISION_STUDIO_THUMB_ROOT", "/tmp/agrivision-studio-thumbs"))


def _render_thumbnail(path: Path) -> bytes | None:
    """Decode ``path``, downscale to ``THUMBNAIL_MAX_EDGE`` and re-encode as JPEG."""
    import cv2

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        return None
    height, width = image.shape[:2]
    longest = max(height, width)
    if longest > THUMBNAIL_MAX_EDGE:
        scale = THUMBNAIL_MAX_EDGE / longest
        image = cv2.resize(
            image,
            (max(1, int(width * scale)), max(1, int(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    if not ok:
        return None
    return bytes(encoded)


def _guess_mime(path: Path) -> str:
    suffix = path.suffix.lower()
    return {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".bmp": "image/bmp",
        ".webp": "image/webp",
        ".tif": "image/tiff",
        ".tiff": "image/tiff",
    }.get(suffix, "application/octet-stream")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8321)
