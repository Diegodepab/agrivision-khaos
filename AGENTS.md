# AgriVision Khaos — Agent Operational Rules

<!-- This file is canonical for agent rules. Human onboarding lives in docs/USER_GUIDE.md. -->

## 1. Language & Communication Protocol

- **Repository artifacts (English, technical, 100%)**: source code, identifiers,
  comments, docstrings, `README.md`, `docs/**`, `AGENTS.md`, branch names, commit
  messages, PR descriptions, changelog entries, UI copy shipped with the panel.
- **Interactive chat (user's language)**: respond in the language the user uses.
  Spanish by default for this repository.
- **Bilingual UI rule**: the AgriVision Studio panel ships `es` and `en` strings
  side by side. Every user-visible string must have a key in
  `studio/frontend/src/i18n/{es,en}.json`; the active locale is a runtime toggle.

## 2. Zero-Duplication Documentation Contract

Every Markdown file owns a strict, non-overlapping scope. Link to the canonical
owner instead of repeating facts.

| Document | Owns | Must NOT contain |
| :--- | :--- | :--- |
| `AGENTS.md` (this file) | Agent rules, language protocol, doc ownership map, workflow gates. | Human onboarding prose, tutorials, full configuration tables. |
| `README.md` | Project pitch (1–3 sentences), prerequisites, quickstart (`make ...`), top-level layout, links to `docs/`. | Internal architecture diagrams (a 3-node high-level overview is allowed), full flag tables, agent rules. |
| `docs/index.md` | Recommended flow, what "unified" means, navigation. | Per-flag CLI reference, design rationale, ADR history. |
| `docs/ARCHITECTURE.md` | System boundaries, Mermaid diagrams (Context / Component / Sequence), module dependency rules, canonical schema. | Installation steps, CLI flags, `.env` tables. |
| `docs/USER_GUIDE.md` | Detailed configuration, execution modes, CLI/UI/API usage, verification, troubleshooting. | Internal code structure, design rationale, ADR history. |
| `docs/AGENT_GUIDE.md` | Extended agent workflow, active skill inventory, verification playbook. | Human user tutorials, duplicate architecture diagrams. |
| `docs/adr/NNNN-*.md` | Immutable Architecture Decision Records (Context → Decision → Consequences). | Routine changelog entries or mutable status checklists. |
| `docs/workflow/NN_*.md` | Phase-by-phase operational guides (ingest, quality, dedup, unattended, review, publishing). | Cross-phase architecture diagrams. |
| `CHANGELOG.md` | Automated release history managed by `release-please`. | Manual edits or unstructured development notes. |
| `docs/datasets.md` | Catalog of known agricultural sources (provenance table). | Pipeline internals, code references. |

## 3. Mandatory Engineering Workflow

1. **Context first**: read `docs/ARCHITECTURE.md` and `docs/index.md` before
   proposing structural changes. Treat `data/`, `reports/` and `.dvc/` as
   out-of-band state, never as source.
2. **Phased planning for complex work**: when a request spans multiple modules,
   introduces a new subsystem, or requires a large refactor, produce a phased
   implementation plan and get user approval before writing production code.
3. **Topology & zero root clutter**:
   - Python library lives in `src/agrivision_khaos/`. Do not add loose `.py`
     files at the repo root.
   - The Studio web app lives in `studio/backend` (FastAPI) and
     `studio/frontend` (React + Vite). Do not place UI code in `src/`.
   - The numbered `src/01_acquisition` … `src/06_deployment` directories are
     reserved for standalone phase scripts; prefer extending
     `src/agrivision_khaos/` for shared logic.
4. **Branching & conventional commits**:
   - Multi-step work goes on `feat/<slug>`, `fix/<slug>`, `refactor/<slug>`,
     `docs/<slug>` branches.
   - Commit format `<type>(<scope>): <imperative summary>` (target ≤ 69 chars,
     hard cap 72) followed by a detailed bulleted body explaining *what*
     changed and *why*.
5. **Verification gate**: always run `make verify` (`make lint` + `make test`)
   and confirm all checks pass before declaring any implementation complete.
   For changes touching `studio/`, also run `make studio-verify`.
6. **Fail-closed publications**: a run that fails in any enabled phase must not
   publish its output directory. The `_SUCCESS` marker is the only signal that
   a run is consumable. Never weaken this invariant.
7. **Immutability of raw data**: `/datasets/raw` (host `data/raw/`) is mounted
   read-only. Ingest code must never write to it. Any change that requires

## 4. Canonical Data Schema (single source of truth)

The canonical FiftyOne schema is owned by
`src/agrivision_khaos/pipeline.py::ensure_pipeline_schema`. Consumers (Studio
panel, exporters, AgriFed-khaos ingestion) MUST read from these fields and must
not invent new ones without a matching ADR:

- Sample-level strings: `source_dataset`, `source_split`, `source_format`,
  `source_path`, `source_label`, `normalized_label`, `task_type`,
  `schema_version`, `source_version`, `source_license`, `source_url`,
  `source_citation`, `source_sensor`, `source_geography`.
- Sample-level lists: `source_labels`, `normalized_labels`, `annotation_issues`.
- Sample-level flags: `annotation_valid`.
- Curation state: `curation` (DynamicEmbeddedDocument) with keys `status`
  (`kept` | `review` | `removed`), `phase`, `reason`, `confidence`,
  `review_reasons`, `representative_id`, `evidence_level`.
- Canonical annotations: `final_label` (Classification),
  `ground_truth_classification` (Classification),
  `ground_truth_detections` (Detections).
- Human review state: `curation_history` (list of transition records),
  `duplicate_review_history`, `duplicate_family_id`, `split_group_id`.
- Quality metrics (sample-level): `blur_variance`, `brightness`,
  `ocr_watermark_detected`, `ocr_confidence`, `smearing_score`,
  `augmentation_sharpness`, plus per-box `blur_variance`.

Any new field must be added in `ensure_pipeline_schema` and documented in
`docs/ARCHITECTURE.md`.

## 5. Export Contracts

The unified export is defined in `src/agrivision_khaos/exports/` (see
`docs/adr/0003-unified-dataset-contract.md`). Two mentalities coexist:

- **Classification layout**: `dataset/{split}/{label}/` +
  `annotations/labels.csv` with columns `filename, split, disease, condition,
  task, source_dataset, source_url`. This is the exact contract that
  AgriFed-khaos (`agrifed_khaos/data.py::load_records`) expects.
- **Detection layout**: `detection/{split}/images/` +
  `detection/{split}/labels/` (YOLO `.txt`) + `annotations/labels.csv` with the
  same columns. COCO remains available as an explicit `OUTPUT_FORMATS` entry.
- **Unified layout**: both of the above in the same bundle, selected per sample
  from its `task_type`.

`OUTPUT_FORMATS` (legacy axis, `coco,yolo,classification,...`) is orthogonal to
the `layout` axis (`classification | detection | unified`). Default layout is
`unified`.

## 6. Studio (Web Panel) Rules

- The Studio backend (`studio/backend`) is a **read-mostly** FastAPI service
  over the same MongoDB the FiftyOne dataset lives in. Mutations are limited to
  the curation state fields listed in §4.
- The Studio frontend (`studio/frontend`) uses the **Gardevoir palette**
  (see `studio/frontend/src/styles/tokens.css`) and ships light + dark modes.
  The active mode is persisted in `localStorage` and defaults to
  `prefers-color-scheme`.
- The Studio must never call the FiftyOne Python API from the browser. All
  data flows through the FastAPI backend, which talks to FiftyOne server-side.
- Animation policy: motion is for state changes only (hover, focus, route
  transition, toast). No decorative loops, no parallax. Respect
  `prefers-reduced-motion`.

## 7. Local vs. Container

- The `Makefile` drives everything from the host. `make pipeline`,
  `make quality`, `make deduplicate`, `make export`, `make bundle`,
  `make app` and `make studio` all run inside Docker.
- Local `uv` is for development of the Python library only (`make test`,
  `make lint`, `make verify`). It is not a substitute for the Docker workflow
  on real datasets.

## 8. Security & Secrets

- `.env` is gitignored. `.env.example` documents every variable.
- MongoDB runs as a sibling container. The Studio backend connects via
  `FIFTYONE_DATABASE_URI`; never hardcode `localhost:27017` in source.
- The Studio does not store user credentials. Access control is the
  responsibility of the host (Docker network) until a dedicated auth layer is
  added in a future ADR.

## 9. Skills & Agent Hygiene

- Skills are installed under `.agents/skills/` (one level deep). The inventory
  is documented in `docs/AGENT_GUIDE.md`.
- `make verify` and `make studio-verify` are the only gates. Do not introduce
  additional ad-hoc scripts for "quick checks".

   writing under `data/raw/` is a bug, not a feature.