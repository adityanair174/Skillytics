---
type: decision
title: Thin S3 API SQS Worker Backend
slug: brain/decisions/adr-0002-thin-s3-api-sqs-worker-backend
tags:
- skillytics
- brain
- decision
- infra
- accepted
decision_id: ADR-0002
decision_type: infra
decision_status: accepted
updated: 2026-04-20
summary: The cloud/backend layer stays thin and wraps the canonical batch pipeline instead of replacing it.
backup_wiki_path: wiki/audit/decisions/ADR-0002-thin-s3-api-sqs-worker-backend.md
source_paths:
- product_pipeline/src/product_pipeline/api_service.py
- product_pipeline/src/product_pipeline/job_worker.py
- product_pipeline/src/product_pipeline/run_game.py
---

# Thin S3 API SQS Worker Backend

## What We Decided

The browser-facing backend stays thin. Inputs land in S3, the API creates jobs, SQS carries work, and the worker executes canonical `run_game`.

## Why This Won

- it preserves `run_game` as the single execution surface instead of creating a second system of truth
- it keeps cloud orchestration simple while the product is still fundamentally batch-oriented
- it makes local and cloud runs comparable because both still rely on the same pipeline engine

## What We Rejected Or Deferred

- rebuilding product logic inside the API or worker layer
- treating the cloud wrapper as a separate analytics implementation
- full auth and multi-tenant hardening before the core product path stabilizes

## Consequences

- backend changes must preserve `run_game` as the engine of record
- S3 remains the durable boundary for inputs, outputs, and status
- cloud orchestration is allowed to evolve, but not to fork pipeline truth

## Evidence And Anchors

- [Outputs contract backup](../../../wiki/core/outputs-and-data-contract.md)
- [API service](../../../product_pipeline/src/product_pipeline/api_service.py)
- [Worker](../../../product_pipeline/src/product_pipeline/job_worker.py)
- [Runtime engine](../../../product_pipeline/src/product_pipeline/run_game.py)

## Review Triggers

- revisit if Skillytics adopts real-time serving or a non-batch runtime
- update this page if the worker contract, queue model, or storage boundary changes materially
