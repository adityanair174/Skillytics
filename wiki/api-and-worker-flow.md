---
title: API And Worker Flow
page_type: operations
status: canonical
updated: 2026-04-05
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

## What It Is

This is the thin cloud-facing wrapper around the canonical batch pipeline. It handles upload preparation, job creation, job polling, and worker execution without turning the product into a large application platform.

## Why It Exists

The main product is batch analytics. The API and worker layer exists to make that batch flow deployable: browser clients upload directly to S3, an API enqueues a job in SQS, and a worker downloads inputs, runs `run_game`, and pushes the outputs back to S3.

## Flow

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

- API app: `python -m product_pipeline.api_server`
- Worker: `python -m product_pipeline.job_worker`
- API helpers: `product_pipeline/src/product_pipeline/api_service.py`
- Example contract: `product_pipeline/docs/openapi.examples.yaml`
- Frontend reference: `product_pipeline/web/frontend_reference/`

## Inputs

### API Environment

- `PRODUCT_PIPELINE_QUEUE_URL`
- `PRODUCT_PIPELINE_BUCKET`
- `AWS_REGION` or `AWS_DEFAULT_REGION`
- optional uploads/jobs prefixes and presign expiry settings

### API Requests

- `POST /v1/jobs/presign-uploads`: filenames and content types for the four required inputs
- `POST /v1/jobs`: S3 URIs for left video, right video, calibration points, and field spec, plus optional runtime settings
- `GET /v1/jobs/{job_id}`: job status lookup, optionally against a provided `output_s3_uri`

## Outputs

- pre-signed upload URLs and a suggested create-job payload
- queued SQS job message
- S3 `job_status.json`
- S3 artifact list under `jobs/<job_id>/outputs/`
- optional download URLs for artifacts
- run manifest surfaced through the status bundle

## Status Lifecycle

The worker/API flow uses a simple status model:

- `QUEUED`: job created and status file written
- `RUNNING`: inputs downloaded and pipeline execution started
- `SUCCEEDED`: outputs uploaded and counts captured
- `FAILED`: worker caught an exception and wrote the error

Status and artifacts are both read back from S3, which makes S3 the durable system of record for job lifecycle inspection.

## Important Constraints

- This is intentionally a thin backend, not a full product platform.
- Auth and multi-tenant hardening are explicitly out of current scope.
- The worker defaults to local scratch space under `/tmp/product_pipeline_jobs`.
- The worker’s payload shape is a transport wrapper around the canonical `run_game` arguments.
- The frontend reference demonstrates the exact intended browser flow; it is not the authoritative business logic.

## Source Anchors

- [../product_pipeline/PRODUCT_DECISIONS.md](../product_pipeline/PRODUCT_DECISIONS.md)
- [../product_pipeline/src/product_pipeline/api_server.py](../product_pipeline/src/product_pipeline/api_server.py)
- [../product_pipeline/src/product_pipeline/api_service.py](../product_pipeline/src/product_pipeline/api_service.py)
- [../product_pipeline/src/product_pipeline/job_worker.py](../product_pipeline/src/product_pipeline/job_worker.py)
- [../product_pipeline/docs/openapi.examples.yaml](../product_pipeline/docs/openapi.examples.yaml)
- [../product_pipeline/web/frontend_reference/README.md](../product_pipeline/web/frontend_reference/README.md)
- [../product_pipeline/tests/test_api_service.py](../product_pipeline/tests/test_api_service.py)
- [../product_pipeline/tests/test_job_worker_contract.py](../product_pipeline/tests/test_job_worker_contract.py)

