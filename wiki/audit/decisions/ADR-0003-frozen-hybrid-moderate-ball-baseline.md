---
title: ADR-0003 Frozen Hybrid Moderate Ball Baseline
page_type: decision
status: frozen
updated: 2026-04-06
summary: The Skillytics ball-tracker program treats the hybrid_moderate detector and tracking preset as the frozen baseline for evaluation and comparison.
decision_id: ADR-0003
decision_date: 2026-04-06
decision_type: model
decision_status: accepted
supersedes:
superseded_by:
related_pages:
  - wiki/core/ball-tracker-and-game-analytics.md
  - wiki/research/ball-tracker-program.md
  - wiki/catalogs/models-and-weights.md
source_paths:
  - product_pipeline/BALL_TRACKER_HYBRID_MODERATE.md
  - product_pipeline/README.md
  - data/finetune/cam1_open_ground_v1/ANCHOR_HARDNEG_PASS.md
artifact_paths:
  - data/finetune/cam1_open_ground_v1/trained_artifacts/for_colab/cam1_open_ground_v1_phase1_hardneg20_best_ema.pth
---

# ADR-0003 Frozen Hybrid Moderate Ball Baseline

## Context

The ball-tracker line has many local artifacts, candidate checkpoints, and benchmark traces. Without a frozen baseline, agents can mistake any surviving candidate run for the active default.

## Decision

The `hybrid_moderate` ball-tracker preset and its frozen EMA checkpoint remain the baseline that candidate detectors must beat. This baseline is stable on purpose.

## Consequences

- candidate checkpoints are compared against the frozen baseline, not promoted ad hoc
- workspace artifacts should be labeled `candidate`, `historical`, or `local-only` unless they replace the frozen line through a new decision
- integrated product runs that enable ball tracking should report their exact checkpoint provenance

## Review Triggers

- revisit only if a candidate beats the frozen line on the benchmark of record without broad regression
- update this ADR if the active frozen checkpoint path changes

## Read Next

- [[wiki/audit/decisions/ADR-0004-paired-benchmark-v2-benchmark-of-record]]
- [[wiki/research/ball-tracker-program]]
- [[wiki/catalogs/models-and-weights]]
