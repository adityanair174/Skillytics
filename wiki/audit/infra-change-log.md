---
title: Infra Change Log
page_type: log
status: canonical
updated: 2026-07-25
summary: Append-only log of major backend, storage, queue, worker, deployment, and operational changes.
source_paths:
  - product_pipeline/PRODUCT_DECISIONS.md
  - product_pipeline/src/product_pipeline/api_service.py
  - product_pipeline/src/product_pipeline/job_worker.py
  - product_pipeline/README.md
artifact_paths:

---

# Infra Change Log

## What This Page Answers

This page answers what major infrastructure and operational truths changed, when they changed, and where the evidence lives.

## [2026-07-25] repository-health-gate | Canonical local validation before pilot runs

- change_type: `infra`
- summary: Promoted `./scripts/validate_pipeline_health.sh` to the single read-only repository gate. It verifies the pinned development toolchain, Ruff lint/format on the maintained Python surface, all product-pipeline tests, canonical launcher dry-run resolution, and patch whitespace. Tiny MP4 integration fixtures are now tracked, and explicitly externalized evidence paths no longer make the wiki audit depend on one developer machine.
- affected_areas: [[wiki/current-state]], [[wiki/audit/product-change-log]]
- decision_refs: none
- evidence: [pipeline health gate](../../scripts/validate_pipeline_health.sh), [Ruff contract](../../ruff.toml), [development requirements](../../requirements-dev.txt), [wiki verifier](../../product_pipeline/src/product_pipeline/wiki_audit_verify.py)

## [2026-04-06] baseline | Thin backend deployment decision backfilled

- change_type: `infra`
- summary: Recorded the current backend architecture as browser upload to S3, API job creation, SQS dispatch, EC2 worker execution, and S3-backed outputs plus status.
- affected_areas: [[wiki/core/api-and-worker-flow]], [[wiki/core/outputs-and-data-contract]], [[wiki/current-state]]
- decision_refs: [[wiki/audit/decisions/ADR-0002-thin-s3-api-sqs-worker-backend]]
- evidence: [product_pipeline/PRODUCT_DECISIONS.md](../../product_pipeline/PRODUCT_DECISIONS.md), [api_service.py](../../product_pipeline/src/product_pipeline/api_service.py), [job_worker.py](../../product_pipeline/src/product_pipeline/job_worker.py), [product_pipeline/README.md](../../product_pipeline/README.md)

## Read Next

- [[wiki/audit/decision-register]]
- [[wiki/core/api-and-worker-flow]]
- [[wiki/maintenance/change-classification]]
