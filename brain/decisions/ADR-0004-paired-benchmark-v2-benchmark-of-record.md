---
type: decision
title: Paired Benchmark V2 As Benchmark Of Record
slug: brain/decisions/adr-0004-paired-benchmark-v2-benchmark-of-record
tags:
- skillytics
- brain
- decision
- benchmark
- accepted
decision_id: ADR-0004
decision_type: benchmark
decision_status: accepted
updated: 2026-04-20
summary: Ball-tracker promotion decisions are judged on paired_benchmark_v2, not on isolated wins or intuition.
backup_wiki_path: wiki/audit/decisions/ADR-0004-paired-benchmark-v2-benchmark-of-record.md
source_paths:
- data_output/ball_track_v2_gt/paired_benchmark_v2/gt_pack_summary.json
- product_pipeline/BALL_TRACKER_HYBRID_MODERATE.md
---

# Paired Benchmark V2 As Benchmark Of Record

## What We Decided

`paired_benchmark_v2` is the benchmark of record for ball-tracker promotion decisions.

## Why This Won

- ball-tracker candidate evaluation overfits easily when the decision surface is too small or clip-favorite driven
- the paired GT pack gives a broader and more stable comparison surface
- it prevents promoting candidates that improve one weak family while regressing the broader pack

## What We Rejected Or Deferred

- promoting models on isolated clip wins
- replacing the benchmark surface without a written decision
- treating narrow family wins as sufficient for default promotion

## Consequences

- benchmark summaries outrank anecdotal impressions when choosing ball defaults
- preserved candidates remain evidence, not automatic upgrades
- future benchmark changes must explicitly supersede this decision

## Evidence And Anchors

- [Frozen ball baseline](ADR-0003-frozen-hybrid-moderate-ball-baseline.md)
- [Ball tracker backup explainer](../../../wiki/core/ball-tracker-and-game-analytics.md)
- [Benchmark artifact catalog backup](../../../wiki/catalogs/benchmarks-and-gt.md)

## Review Triggers

- reopen if the benchmark pack grows or changes shape materially
- update this page if a different benchmark becomes the promotion surface
