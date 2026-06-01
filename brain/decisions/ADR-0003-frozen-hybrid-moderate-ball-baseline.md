---
type: decision
title: Frozen Hybrid Moderate Ball Baseline
slug: brain/decisions/adr-0003-frozen-hybrid-moderate-ball-baseline
tags:
- skillytics
- brain
- decision
- model
- accepted
decision_id: ADR-0003
decision_type: model
decision_status: accepted
updated: 2026-04-20
summary: The ball-tracker program treats hybrid_moderate as the frozen baseline that candidates must beat before promotion.
backup_wiki_path: wiki/audit/decisions/ADR-0003-frozen-hybrid-moderate-ball-baseline.md
source_paths:
- product_pipeline/BALL_TRACKER_HYBRID_MODERATE.md
- product_pipeline/src/product_pipeline/ball_tracking.py
- data_output/ball_track_v2_gt/paired_benchmark_v2/gt_pack_summary.json
---

# Frozen Hybrid Moderate Ball Baseline

## What We Decided

`hybrid_moderate` stays the frozen ball-tracker baseline. Candidate detectors do not become default just because they look better on a few clips.

## Why This Won

- the workspace contains many local checkpoints and candidate traces, so a frozen baseline prevents accidental promotion
- a stable baseline makes benchmark comparisons reproducible across runs and team members
- integrated product runs can report exact checkpoint provenance against a known default

## What We Rejected Or Deferred

- ad hoc promotion based on anecdotal clip quality
- treating surviving local candidate artifacts as production-ready by default
- changing the default ball line without a written decision backed by benchmark evidence

## Consequences

- candidate checkpoints are compared against the frozen line, not promoted opportunistically
- integrated runs should record exact ball checkpoint provenance
- benchmark decisions must explicitly replace this default rather than quietly drifting away from it

## Evidence And Anchors

- [Ball baseline runbook](../../../product_pipeline/BALL_TRACKER_HYBRID_MODERATE.md)
- [Ball tracking implementation](../../../product_pipeline/src/product_pipeline/ball_tracking.py)
- [Benchmark of record decision](ADR-0004-paired-benchmark-v2-benchmark-of-record.md)

## Review Triggers

- reopen if a candidate beats the frozen line on the benchmark of record without broad regression
- update this page if the active frozen checkpoint or preset changes
