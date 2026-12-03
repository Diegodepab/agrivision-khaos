# ADR-0001: FiftyOne as the canonical dataset store

## Status

Accepted (2026-05-09)

## Context

The project needed a dataset management layer that could:
- Store heterogeneous agricultural image datasets (classification + detection).
- Support iterative curation (quality gates, deduplication, human review).
- Provide a stable schema for downstream consumers (AgriFed-khaos, exporters).

## Decision

Adopt FiftyOne as the single source of truth for dataset metadata. The
canonical schema is defined in `src/agrivision_khaos/pipeline.py::ensure_pipeline_schema`
and documented in `AGENTS.md` §4.

## Consequences

- MongoDB is a required runtime dependency.
- The Studio panel talks to FiftyOne via the Python API (server-side only).
- Any schema change requires an ADR and a migration in `ensure_pipeline_schema`.
