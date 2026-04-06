---
title: API And Worker Flow
page_type: workflow
status: canonical
updated: 2026-04-06
summary: Thin cloud wrapper around the canonical batch product pipeline.
source_paths:
  - product_pipeline/PRODUCT_DECISIONS.md
  - product_pipeline/src/product_pipeline/api_server.py
  - product_pipeline/src/product_pipeline/api_service.py
  - product_pipeline/src/product_pipeline/job_worker.py
  - product_pipeline/docs/openapi.examples.yaml
  - product_pipeline/web/frontend_reference/README.md
  - product_pipeline/tests/test_api_service.py
  - product_pipeline/tests/test_job_worker_contract.py
---

# API And Worker Flow

## What This Page Answers

This page answers how the browser-facing upload flow, API, queue, worker, and canonical product run connect together.

## Current Truth

Skillytics uses a thin backend. The API does not replace the product pipeline; it wraps it. The worker is responsible for downloading inputs, running `run_game`, and uploading the outputs plus status metadata.

## Why This Approach Won

The repo avoided building a large application platform because the core product is still a batch analytics job. A thin wrapper keeps the system simpler and closer to the real runtime truth.

## Current Flow

```mermaid
flowchart LR
    UI["Browser / UI"] --> PRESIGN["POST /v1/jobs/presign-uploads"]
    PRESIGN --> S3IN["S3 uploads/"]
    UI --> CREATE["POST /v1/jobs"]
    CREATE --> SQS["SQS queue"]
    SQS --> WORKER["EC2 worker / job_worker.py"]
    WORKER --> PIPE["run_game"]
    PIPE --> S3OUT["S3 jobs/<job_id>/outputs/"]
    UI --> STATUS["GET /v1/jobs/{job_id}"]
    STATUS --> S3OUT
```

## Main Entrypoints

- `python -m product_pipeline.api_server`
- `python -m product_pipeline.job_worker`
- `product_pipeline/scripts/run_api.sh`
- `product_pipeline/scripts/run_worker.sh`

## Important Files

- [../../product_pipeline/src/product_pipeline/api_server.py](../../product_pipeline/src/product_pipeline/api_server.py)
- [../../product_pipeline/src/product_pipeline/api_service.py](../../product_pipeline/src/product_pipeline/api_service.py)
- [../../product_pipeline/src/product_pipeline/job_worker.py](../../product_pipeline/src/product_pipeline/job_worker.py)
- [../../product_pipeline/docs/openapi.examples.yaml](../../product_pipeline/docs/openapi.examples.yaml)
- [../../product_pipeline/web/frontend_reference/README.md](../../product_pipeline/web/frontend_reference/README.md)

## Key Constraints

- S3 is the durable system of record for inputs, outputs, and status files
- the worker payload is a transport wrapper around canonical `run_game` arguments
- auth and multi-tenant hardening are still out of scope in the current backend
- the frontend reference demonstrates intended flow, but the API and worker code remain authoritative

## Read Next

- [[outputs-and-data-contract]]
- [[canonical-two-camera-pipeline]]
- [[repo-map]]
