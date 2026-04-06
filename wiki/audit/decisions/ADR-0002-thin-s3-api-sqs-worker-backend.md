---
title: ADR-0002 Thin S3 API SQS Worker Backend
page_type: decision
status: canonical
updated: 2026-04-06
summary: Skillytics uses a thin backend that wraps the canonical batch pipeline instead of replacing it.
decision_id: ADR-0002
decision_date: 2026-04-06
decision_type: infra
decision_status: accepted
supersedes:
superseded_by:
related_pages:
  - wiki/core/api-and-worker-flow.md
  - wiki/core/outputs-and-data-contract.md
  - wiki/current-state.md
source_paths:
  - product_pipeline/PRODUCT_DECISIONS.md
  - product_pipeline/src/product_pipeline/api_service.py
  - product_pipeline/src/product_pipeline/job_worker.py
  - product_pipeline/README.md
artifact_paths:

---

# ADR-0002 Thin S3 API SQS Worker Backend

## Context

Skillytics needs a browser-facing delivery path, but the real product runtime is still a batch analytics job driven by `run_game`.

## Decision

The backend stays thin. The browser uploads inputs to S3, the API creates jobs and places messages onto SQS, the worker polls SQS and runs canonical `run_game`, and outputs plus status files are written back to S3.

## Consequences

- backend changes must preserve `run_game` as the real execution surface
- S3 remains the durable system of record for inputs, outputs, and status
- auth and full multi-tenant hardening remain out of scope until explicitly reopened

## Review Triggers

- revisit if Skillytics adopts real-time serving, a different queue model, or a non-batch product runtime
- update this ADR if the worker contract or storage boundary materially changes

## Read Next

- [[wiki/core/api-and-worker-flow]]
- [[wiki/core/outputs-and-data-contract]]
- [[wiki/audit/infra-change-log]]
