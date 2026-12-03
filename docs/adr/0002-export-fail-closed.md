# ADR-0002: Fail-closed publication policy

## Status

Accepted (2026-05-09)

## Context

A pipeline run that fails mid-way (e.g. during deduplication) must not
publish a partial dataset. Consumers (AgriFed-khaos, CKAN bundle) would
otherwise ingest incomplete or inconsistent data.

## Decision

All pipeline phases write to a temporary `attempt` directory. The atomic
rename to the final `run` directory only happens after ALL enabled phases
complete successfully. A `_SUCCESS` marker file is written as the last step.
Consumers MUST check for `_SUCCESS` before reading a run.

## Consequences

- A failed run leaves no consumable output (only logs and intermediate state).
- The `--resume` flag reuses checkpoints within the same attempt directory.
- `make app` (unattended orchestrator) checks `_SUCCESS` before publishing to CKAN.
