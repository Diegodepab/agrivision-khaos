"""Unified dataset export layouts.

Each layout renders one mentalité (classification or detection) from the
same FiftyOne dataset. The ``unified`` layout composes both in a single
bundle, selected per-sample from its ``task_type``.

The on-disk contract of the classification and detection layouts matches
the schema expected by AgriFed-khaos (``agrifed_khaos/data.py::load_records``):
``annotations/labels.csv`` with columns ``filename, split, disease, condition,
task, source_dataset, source_url``.
"""

from __future__ import annotations

from agrivision_khaos.exports.classification_layout import (
    ClassificationRow,
    export_classification_layout,
)
from agrivision_khaos.exports.detection_layout import (
    DetectionBox,
    DetectionRow,
    export_detection_layout,
)
from agrivision_khaos.exports.labels_csv import (
    LABELS_CSV_COLUMNS,
    write_labels_csv,
)
from agrivision_khaos.exports.layouts import (
    Layout,
    LayoutKind,
    parse_layout,
)
from agrivision_khaos.exports.unified_layout import (
    export_unified_layout,
)

__all__ = [
    "Layout",
    "LayoutKind",
    "parse_layout",
    "LABELS_CSV_COLUMNS",
    "write_labels_csv",
    "ClassificationRow",
    "DetectionBox",
    "DetectionRow",
    "export_classification_layout",
    "export_detection_layout",
    "export_unified_layout",
]
