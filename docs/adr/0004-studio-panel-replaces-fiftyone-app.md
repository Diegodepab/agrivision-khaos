# ADR-0004: AgriVision Studio replaces FiftyOne app

## Status

Accepted (2026-07-12)

## Context

The FiftyOne web app was rejected by the user due to UX confusion. The goal
is a lightweight, animation-rich React panel (AgriVision Studio) with a
3-column layout (dataset tree, image/box viewer, decision panel) that
directly manipulates the underlying MongoDB data via a FastAPI backend.

## Decision

- `studio/backend`: FastAPI app (port 8321) that talks to FiftyOne
  server-side. Read-mostly; mutations limited to curation state fields.
- `studio/frontend`: React 18 + Vite + TypeScript with the Gardevoir
  palette (primary #2424FF, neutral #CDCDE6, accent #8BE68B). Light + dark
  mode. Bilingual (es/en) via i18next.
- The FiftyOne `make app` target remains for emergency debugging but is not
  the primary review interface.

## Consequences

- The Studio backend is a new Docker service in `docker-compose.yml`.
- The frontend requires `pnpm` (or `npm`) for development.
- `make studio` starts the backend; `make studio-verify` runs lint + typecheck + tests + build.
- The Studio does not store credentials; access control is the host's responsibility.
