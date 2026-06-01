---
title: Agent Start Here
page_type: moc
status: canonical
updated: 2026-04-12
summary: Minimal viable context for a new agent entering the Skillytics repo.
source_paths:
  - README.md
  - SKILLYTICS_PRODUCT_PIPELINE.skill.md
  - product_pipeline/README.md
  - product_pipeline/PRODUCT_DECISIONS.md
  - product_pipeline/BALL_TRACKER_HYBRID_MODERATE.md
  - wiki/audit/index.md
artifact_paths:
  - product_pipeline/calibration/calibration_points.yaml
  - data/finetune/cam1_open_ground_v1/trained_artifacts/for_colab/cam1_open_ground_v1_phase1_hardneg20_best_ema.pth
  - data_output/ball_track_v2_gt/paired_benchmark_v2/gt_pack_summary.json
aliases:
  - Start Here
  - Program
---

# Agent Start Here

If you only read one page before working in Skillytics, read this one.

## Current Mission

Skillytics is currently building a batch football analytics system that takes two fixed-camera match videos, maps both cameras into a shared field coordinate system, tracks players in metric space, and exports movement plus optional ball/game analytics artifacts.

## Canonical Workspace

The canonical workspace is `product_pipeline/`.

Treat these areas as the main product surface:

- `product_pipeline/src/product_pipeline/`
- `product_pipeline/configs/`
- `product_pipeline/scripts/`
- `product_pipeline/tests/`
- `product_pipeline/calibration/`

## Finalized Defaults

- human-facing local launcher: `./scripts/run_skillytics.sh`
- system-of-record engine: `python -m product_pipeline.run_game`
- canonical path: two-camera batch, not stitching
- detector/tracker stack: RF-DETR + ByteTrack per camera
- cross-camera identity: association in shared field coordinates
- distance metric: meters on the field plane for `person` tracks
- cloud path: browser upload -> S3 -> API -> SQS -> worker -> `run_game`
- ball-tracker baseline: frozen `hybrid_moderate`
- main ball benchmark: `paired_benchmark_v2`

## If You Are Changing System Truth

Before you merge a major product or infra change:

- update or add the relevant page under `brain/decisions/`
- refresh repo memory so gBrain sees the change
- update the relevant wiki backup or explainer pages
- append to the correct audit log under `wiki/audit/`
- create or update an ADR if the change resets a default or decision
- run `python3 scripts/verify_wiki_audit.py --base-ref HEAD`

## Active Weights And Benchmarks

- default product detector family: `rfdetr-large`
- active frozen ball weight:
  `data/finetune/cam1_open_ground_v1/trained_artifacts/for_colab/cam1_open_ground_v1_phase1_hardneg20_best_ema.pth`
- benchmark of record for ball-tracker evaluation:
  `data_output/ball_track_v2_gt/paired_benchmark_v2/gt_pack_summary.json`

## Current Product Boundaries

Out of scope unless explicitly reopened:

- stitching as the main product flow
- real-time streaming as the main delivery path
- full auth and multi-tenant hardening in the API layer

Still relevant but not the main product path:

- single-camera ball-tracker experimentation
- archived activity and drill tracking under `~/Desktop/Footy-videos-Adi/legacy_code/pipelines/activity/`
- old stitching and older association utilities kept for history

## What Already Happened

- the repo moved away from fisheye stitching toward a simpler two-camera metric-space product
- the ball tracker stabilized around `hybrid_moderate` and now uses GT-pack evaluation instead of blind preset tweaking
- calibration moved from loose manual clicking toward seeded guidance plus validation
- the current runtime direction is undistorted 8-point calibration plus dual-camera fused field-map rendering
- the latest tracked fused smoke evidence lives under `evidence/pipeline-runs/smoke_30s_fused/` with the local artifact companion under `output/smoke_30s_fused/`

## Read Next

- for decision truth first: [[brain/decisions/index|Skillytics Decision Index]]
- for backup audit history: [[wiki/audit/index|Audit And Traceability]]
- for product understanding: [[product-overview]]
- for the final architecture choice: [[architecture-and-finalized-approach]]
- for the end-to-end run path: [[canonical-two-camera-pipeline]]
- for the visual system map: [[pipeline-visual-map]]
- for ball-tracker history and current evaluation rules: [[ball-tracker-program]]
- for weights, datasets, and GT packs: [[wiki/catalogs/index|Artifact Catalogs]]

## Source Anchors

- [../README.md](../README.md)
- [../SKILLYTICS_PRODUCT_PIPELINE.skill.md](../SKILLYTICS_PRODUCT_PIPELINE.skill.md)
- [../product_pipeline/README.md](../product_pipeline/README.md)
- [../product_pipeline/PRODUCT_DECISIONS.md](../product_pipeline/PRODUCT_DECISIONS.md)
- [../product_pipeline/BALL_TRACKER_HYBRID_MODERATE.md](../product_pipeline/BALL_TRACKER_HYBRID_MODERATE.md)
