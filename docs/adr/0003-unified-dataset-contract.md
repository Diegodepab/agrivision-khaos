# ADR-0003: Unified dataset contract for AgriFed-khaos

## Status

Accepted (2026-07-12)

## Context

AgriFed-khaos federated nodes consume datasets via
`agrifed_khaos/data.py::load_records`, which expects:
- `annotations/labels.csv` with columns `filename, split, disease, condition,
  task, source_dataset, source_url`.
- Classification images under `dataset/{split}/{label}/`.
- Detection images under `detection/{split}/images/` + YOLO `.txt` labels.

The previous `agrivision-khaos` exporter produced `coco/yolo/classification`
directories but lacked the `annotations/labels.csv` file and the specific
`dataset/` vs `detection/` root directory structure.

## Decision

Introduce a `layout` axis orthogonal to `OUTPUT_FORMATS`:
- `classification` layout: `dataset/{split}/{label}/` + `annotations/labels.csv`.
- `detection` layout: `detection/{split}/images/` + `detection/{split}/labels/` + `annotations/labels.csv`.
- `unified` layout (default): both in the same bundle, selected per-sample from `task_type`.

The `annotations/labels.csv` contract is owned by
`src/agrivision_khaos/exports/labels_csv.py::LABELS_CSV_COLUMNS`.

## Consequences

- `OUTPUT_FORMATS` (legacy axis) remains for COCO/segmentation/masks.
- The `--layout` CLI flag defaults to `unified`.
- AgriFed-khaos can consume the unified bundle directly without transformation.
- `summary["export"]["layout"]` records the active layout for auditability.
