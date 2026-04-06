---
title: Change Classification
page_type: schema
status: canonical
updated: 2026-04-06
summary: Rules for deciding when a change is major and which audit records it must update.
source_paths:
  - product_pipeline/PRODUCT_DECISIONS.md
  - product_pipeline/src/product_pipeline/api_service.py
  - product_pipeline/src/product_pipeline/job_worker.py
  - product_pipeline/src/product_pipeline/run_game.py
  - scripts/verify_wiki_audit.py
---

# Change Classification

## What This Page Answers

This page answers how to decide whether a change is major, and which audit surfaces it must touch.

## Major Product Changes

Treat a change as major product work if it materially changes:

- canonical product behavior
- calibration method
- model or weight defaults
- benchmark of record
- output contract that downstream users rely on

Default audit requirement:

- relevant knowledge pages
- `wiki/audit/product-change-log.md`
- ADR if the product truth itself changed
- `wiki/current-state.md` if the active default changed
- review any auto-generated draft before promotion

## Major Infra Changes

Treat a change as major infra work if it materially changes:

- browser upload flow
- API contract or worker payload
- storage boundary or queueing model
- deployment/runtime responsibilities
- durable output and job-status lifecycle

Default audit requirement:

- relevant infra knowledge pages
- `wiki/audit/infra-change-log.md`
- ADR if the infra truth itself changed
- `wiki/current-state.md` if the live operating model changed
- review any auto-generated draft before promotion

## Minor Changes

Treat a change as minor when it is:

- a refactor without truth change
- local cleanup
- typo or prose polishing
- test-only maintenance that does not change current system truth

Minor changes do not require ADRs or changelog entries.

## Guardrail Paths

The verifier treats these areas as major-change signals:

- canonical product code under `product_pipeline/src/product_pipeline/`
- pipeline configs and calibration assets under `product_pipeline/configs/` and `product_pipeline/calibration/`
- ball baseline and benchmark evidence under `data/finetune/cam1_open_ground_v1/` and `data_output/ball_track_v2_gt/`
- infra code and docs under `api_service.py`, `job_worker.py`, `api_server.py`, `product_pipeline/docs/`, and `product_pipeline/web/frontend_reference/`

## Read Next

- [[wiki/maintenance/definition-of-done]]
- [[wiki/maintenance/wiki-update-playbook]]
- [[wiki/audit/index]]
