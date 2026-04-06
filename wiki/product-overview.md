---
title: Product Overview
page_type: overview
status: canonical
updated: 2026-04-05
source_paths:
  - README.md
  - product_pipeline/README.md
  - product_pipeline/PRODUCT_DECISIONS.md
  - SKILLYTICS_PRODUCT_PIPELINE.skill.md
---

# Product Overview

## What It Is

Skillytics is a football analytics codebase whose current product center is a two-camera batch pipeline. The canonical workspace is `product_pipeline/`, and that path is designed to take left/right match video, calibrate both cameras into shared field coordinates, assign global player identities across cameras, and export distance and overlay artifacts.

## Why It Exists

The repo has many experiments, but the product intent is deliberately narrower:

- process a match from two fixed cameras
- compute player movement in metric field space
- optionally integrate fused ball location and lightweight possession/pass analytics into the same run
- keep the delivery path batch-oriented and operationally simple
- produce artifacts that can be consumed locally or via a thin cloud job flow

This focus avoids mixing the main product with older stitching work, notebook-only experiments, or exploratory ball-tracker tuning.

## Current Defaults

- Canonical path: two-camera batch, no stitching
- Detection/tracking stack: RF-DETR + ByteTrack per camera
- Cross-camera identity: association in shared field space
- Distance metric: meters on the field plane for `person` tracks only
- Output contract: JSON + CSV + overlay MP4, plus field-position artifacts and optional ball/game analytics artifacts
- Cloud path: UI upload -> S3 -> API -> SQS -> worker -> S3 outputs

## Product Boundaries

### In Scope

- match ingestion from `left` and `right` videos
- manual field calibration
- global player identity across both cameras
- player distance and movement exports
- optional ball timeline fusion, team detection, and lightweight possession/pass analytics during the canonical run
- thin backend and worker orchestration

### Out of Scope

- stitching as the canonical product flow
- real-time streaming as the canonical delivery path
- full auth and multi-tenant hardening in the current backend

## Related But Separate

- The single-camera ball tracker is an evaluation and iteration lane. It lives in the same canonical workspace, but it is not the main product entrypoint even though parts of its detector/state-machine logic are now reused by the full run when ball weights are supplied.
- Activity and drill-tracking code under `pipelines/activity/` is adjacent product/R&D work rather than the match analytics core.

## Go Next

- [[repo-map]]
- [[canonical-two-camera-pipeline]]
- [[ball-tracker-baseline-and-gt]]

## Source Anchors

- [../README.md](../README.md)
- [../product_pipeline/README.md](../product_pipeline/README.md)
- [../product_pipeline/PRODUCT_DECISIONS.md](../product_pipeline/PRODUCT_DECISIONS.md)
- [../SKILLYTICS_PRODUCT_PIPELINE.skill.md](../SKILLYTICS_PRODUCT_PIPELINE.skill.md)
