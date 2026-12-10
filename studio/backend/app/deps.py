"""AgriVision Studio backend dependencies (FastAPI Depends).

FiftyOne 1.x has no ``fo.Database`` object: the MongoDB connection is
configured through ``fo.config`` (``mongodb_uri`` / ``mongo_db_name``) and
the dataset helpers (``list_datasets``, ``dataset_exists``, ``load_dataset``)
connect lazily on first use. ``get_dataset`` is therefore the single
dependency endpoints use to load a dataset by name.
"""

from __future__ import annotations

import os

import fiftyone as fo
from fastapi import HTTPException, Query

_DB_URI = os.environ.get("FIFTYONE_DATABASE_URI", "")
_DB_NAME = os.environ.get("FIFTYONE_DATABASE_NAME", "fiftyone")

_configured = False


def _ensure_config() -> None:
    """Point FiftyOne at the configured MongoDB (idempotent).

    When ``FIFTYONE_DATABASE_URI`` is unset, FiftyOne's own persisted
    config (~/.fiftyone) is used as-is.
    """
    global _configured
    if _configured:
        return
    try:
        if _DB_URI and _DB_URI != fo.config.database_uri:
            # Re-pointing an existing mongoengine connection requires a
            # disconnect first.
            try:
                import mongoengine

                mongoengine.disconnect(alias="default")
            except Exception:  # pragma: no cover - not connected yet
                pass
            fo.config.database_uri = _DB_URI
        if _DB_NAME:
            fo.config.database_name = _DB_NAME
        _configured = True
    except Exception as exc:  # pragma: no cover - defensive
        raise HTTPException(status_code=503, detail=f"MongoDB unavailable: {exc}")


def get_db_uri() -> str:
    """The MongoDB URI the backend is bound to (for /api/health)."""
    _ensure_config()
    return str(fo.config.database_uri)


def get_dataset(
    name: str = Query(..., min_length=1, description="FiftyOne dataset name"),
) -> fo.Dataset:
    """Load a FiftyOne dataset by name, raising 404 when absent."""
    _ensure_config()
    if not fo.dataset_exists(name):
        raise HTTPException(status_code=404, detail=f"Dataset '{name}' not found")
    return fo.load_dataset(name)
