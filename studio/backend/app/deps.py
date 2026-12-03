"""AgriVision Studio backend dependencies (FastAPI Depends)."""

from __future__ import annotations

import os
from functools import lru_cache

import fiftyone as fo
from fastapi import Depends, HTTPException, Query

_DB_URI = os.environ.get("FIFTYONE_DATABASE_URI", "mongodb://localhost:27017")


@lru_cache(maxsize=1)
def _client() -> fo.Database:
    """Singleton FiftyOne client bound to the configured database."""
    try:
        fo.config.mongodb_uri = _DB_URI
        fo.config.mongo_db_name = "fiftyone"
        return fo.Database()
    except Exception as exc:  # pragma: no cover - defensive
        raise HTTPException(status_code=503, detail=f"MongoDB unavailable: {exc}")


def get_db() -> fo.Database:
    return _client()


def get_dataset(
    name: str = Query(..., min_length=1, description="FiftyOne dataset name"),
    db: fo.Database = Depends(get_db),
) -> fo.Dataset:
    """Load a FiftyOne dataset by name, raising 404 when absent."""
    if not fo.dataset_exists(name, database=db):
        raise HTTPException(status_code=404, detail=f"Dataset '{name}' not found")
    return fo.load_dataset(name, database=db)
