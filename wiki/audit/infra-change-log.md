---
title: Infra Change Log
page_type: log
status: canonical
updated: 2026-10-13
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

## [2026-10-13] gpu-image-moves-to-deploy | The GPU worker image moves to deploy/gpu/Dockerfile

- change_type: `infra`
- summary: `product_pipeline/Dockerfile.gpu` is now `deploy/gpu/Dockerfile`, next to the GPU deployment README and the Modal measurement scripts (`deploy/gpu/cloud_tests/`, formerly `product_pipeline/scripts/modal_gpu/`). Build from the repo root with `docker build -f deploy/gpu/Dockerfile -t skillytics-gpu product_pipeline`; the build context and the image's contents are unchanged. The CPU worker image stays at `product_pipeline/Dockerfile`.
- affected_areas: [[wiki/core/api-and-worker-flow]], [[wiki/audit/product-change-log]]
- decision_refs: none
- evidence: [GPU image](../../deploy/gpu/Dockerfile), [GPU deployment](../../deploy/gpu/README.md), [cloud tests](../../deploy/gpu/cloud_tests/README.md)

## [2026-10-13] gpu-worker-image | A GPU worker image and a compute-profile job setting

- change_type: `infra`
- summary: `deploy/gpu/Dockerfile` builds the worker on PyTorch 2.8 + CUDA 12.8 and runs `run_game --compute-profile gpu` by default (batched, traced, half-precision detectors and the ReID model on the GPU; `--compute-profile standard` still works on the same image). cv2 is pinned to 4.10 like the Mac, because supervision and trackers pull the unpinned opencv-python, which would otherwise install the newest cv2. Weights are not baked in: mount them at `/models`. Worker jobs take `"settings": {"compute_profile": "gpu"}` and the launcher takes `compute_profile`. The CPU `Dockerfile` and the `standard` default are unchanged. Measured on Modal with 4 CPUs per GPU: a 30-s two-camera slice took 321 s on a T4 and 299 s on an L4, against 1,000 s on the MacBook.
- affected_areas: [[wiki/core/api-and-worker-flow]], [[wiki/audit/product-change-log]]
- decision_refs: none
- evidence: [GPU image](../../deploy/gpu/Dockerfile), [worker settings](../../product_pipeline/src/product_pipeline/job_worker.py), [record](../../product_pipeline/GPU_COMPUTE_PROFILE_2026_10_13.md), [Modal scripts](../../deploy/gpu/cloud_tests/README.md)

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
