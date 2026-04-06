---
title: ADR-0004 Paired Benchmark V2 As Benchmark Of Record
page_type: decision
status: frozen
updated: 2026-04-06
summary: Skillytics uses paired_benchmark_v2 as the benchmark of record for ball-tracker promotion decisions.
decision_id: ADR-0004
decision_date: 2026-04-06
decision_type: benchmark
decision_status: accepted
supersedes:
superseded_by:
related_pages:
  - wiki/research/ball-tracker-program.md
  - wiki/catalogs/benchmarks-and-gt.md
  - wiki/core/ball-tracker-and-game-analytics.md
source_paths:
  - product_pipeline/BALL_TRACKER_HYBRID_MODERATE.md
  - data_output/ball_track_v2_gt/paired_benchmark_v2/README.md
  - data_output/ball_track_v2_gt/paired_benchmark_v2_phase2d_anchor_pair_tinyfar_v1/README.md
artifact_paths:
  - data_output/ball_track_v2_gt/paired_benchmark_v2/gt_pack_summary.json
  - data_output/ball_track_v2_gt/paired_benchmark_v2_phase2d_anchor_pair_tinyfar_v1/gt_pack_summary.compare_vs_baseline.json
---

# ADR-0004 Paired Benchmark V2 As Benchmark Of Record

## Context

Ball-tracker candidate evaluation is easy to overfit when the decision surface is too small or too favorite-clip driven.

## Decision

`paired_benchmark_v2` is the benchmark of record for ball-tracker promotion decisions. Candidates are judged on the paired GT pack, not on isolated wins or intuition. A candidate that improves one weak family but regresses the broader pack does not advance.

## Consequences

- benchmark summaries outrank anecdotal clip quality when the program chooses defaults
- the `phase2d_anchor_pair_tinyfar_v1` candidate remains preserved but non-promoted because it regressed full-pack visible recall
- future candidate evaluations should reuse this decision surface unless a newer written decision replaces it

## Review Triggers

- revisit if the benchmark pack grows, changes shape materially, or is replaced by a stronger benchmark of record
- update this ADR if the benchmark used for promotion decisions changes

## Read Next

- [[wiki/research/ball-tracker-program]]
- [[wiki/catalogs/benchmarks-and-gt]]
- [[wiki/audit/product-change-log]]
