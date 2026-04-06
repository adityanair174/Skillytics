---
title: Glossary
page_type: glossary
status: canonical
updated: 2026-04-06
summary: Fast definitions for the main Skillytics product, experiment, and artifact terms.
source_paths:
  - SKILLYTICS_PRODUCT_PIPELINE.skill.md
  - product_pipeline/README.md
  - product_pipeline/PRODUCT_DECISIONS.md
  - product_pipeline/BALL_TRACKER_HYBRID_MODERATE.md
---

# Glossary

## RF-DETR

The detector family used by the current product and ball-tracker stack. The canonical pipeline defaults to `rfdetr-large`.

## ByteTrack

The per-camera multi-object tracker used after detection. In the current product, player tracking is RF-DETR detections plus ByteTrack per camera.

## `run_game`

The canonical two-camera batch entrypoint. This is the main product system, not the ball-only experimentation runner.

## Field-Plane Calibration

The process of mapping image points in each camera to metric field coordinates so detections can be projected into a shared football pitch space.

## RMSE Hard Fail Gate

The calibration quality gate. If either camera’s reprojection RMSE exceeds the configured threshold, the canonical run fails before exporting product outputs.

## Confidence-Weighted Fusion

The distance and mapping rule used when both cameras observe the same player at the same aligned frame. Same-frame observations are fused in field space rather than double-counted.

## `hybrid_moderate`

The current frozen baseline preset for the single-camera ball tracker. It is the default reference point for evaluation and GT-driven iteration.

## `continuity`

The simplest comparison preset for the ball tracker. It is useful as a debug and comparison reference, but it is not the current default baseline.

## GT Pack

A structured set of labeled frames plus manifest metadata used to evaluate the ball tracker consistently across multiple clips.

## `paired_benchmark_v2`

The current ball-tracker benchmark of record. It contains 10 evaluated clips built from 5 paired clip families across cam0 and cam1.

## Anchor Pair

The January 19 `105-150s` paired cam0/cam1 benchmark clips. These are the key regression-anchor clips for ball-tracker decisions.

## Hard-Negative Pass

A targeted dataset expansion that adds difficult no-ball or ambiguous frames so the detector learns to reject false positives instead of simply seeing more positives.

## `phase2d_anchor_pair_tinyfar_v1`

The focused anchor hard-example candidate program. It improved the anchor pair but regressed the broader GT benchmark, so it was not promoted.

## Local-Only Artifact

A file or directory present in this workspace that is useful context but not part of a stable repo interface. Examples include run outputs, local datasets, downloaded checkpoints, and hand-built benchmark workspaces.

## Read Next

- [[agent-start-here]]
- [[current-state]]
- [[wiki/core/index|Core System]]

## Source Anchors

- [../SKILLYTICS_PRODUCT_PIPELINE.skill.md](../SKILLYTICS_PRODUCT_PIPELINE.skill.md)
- [../product_pipeline/README.md](../product_pipeline/README.md)
- [../product_pipeline/PRODUCT_DECISIONS.md](../product_pipeline/PRODUCT_DECISIONS.md)
- [../product_pipeline/BALL_TRACKER_HYBRID_MODERATE.md](../product_pipeline/BALL_TRACKER_HYBRID_MODERATE.md)
