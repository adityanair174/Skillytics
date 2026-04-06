---
title: Benchmarks And GT
page_type: catalog
status: mixed
updated: 2026-04-06
summary: Inventory of the ball-tracker benchmark workspaces, GT packs, and benchmark decisions currently visible in this workspace.
source_paths:
  - product_pipeline/BALL_TRACKER_HYBRID_MODERATE.md
  - data_output/ball_track_v2_runs/README.md
  - data_output/ball_track_v2_gt/paired_benchmark_v2/README.md
  - data_output/ball_track_v2_gt/paired_benchmark_v2_phase2d_anchor_pair_tinyfar_v1/README.md
  - data_output/ball_track_v2_gt/validated_set_v1/README.md
artifact_paths:
  - data_output/ball_track_v2_gt/validated_set_v1/gt_pack_summary.json
  - data_output/ball_track_v2_gt/paired_benchmark_v2/gt_pack_summary.json
  - data_output/ball_track_v2_gt/paired_benchmark_v2_phase2d_anchor_pair_tinyfar_v1/gt_pack_summary.compare_vs_baseline.json
  - data_output/ball_track_v2_gt/paired_benchmark_v2_reuse_smoke/gt_pack_summary.compare_vs_baseline.json
  - data_output/ball_track_v2_runs/comparisons/cam0_vs_cam1_2026-01-19_105_150/summary.json
---

# Benchmarks And GT

## Current Benchmark Of Record

### `paired_benchmark_v2`

- status: `frozen`
- role: current GT benchmark of record for ball-tracker decisions
- size: 10 evaluated clips across 5 paired scenarios
- why it matters: this is the benchmark the repo now trusts for baseline and candidate decisions

Current summary:

- mean visible recall: `0.641`
- anchor pair remains the weakest family
- all 10 clips are evaluated in the current workspace

## Older GT Workspace

### `validated_set_v1`

- status: `historical`
- role: older 3-clip GT pack
- current state in this workspace: still pending labels, not the active decision surface

This matters because it shows the benchmark program matured. The repo did not stop at a tiny 3-clip validation set.

## Candidate Evaluation Workspace

### `paired_benchmark_v2_phase2d_anchor_pair_tinyfar_v1`

- status: `candidate`
- role: compare a targeted anchor-pair detector candidate against the frozen baseline using reused GT labels
- decision: not advanced

Why it was not advanced:

- anchor pair improved
- full-pack mean visible recall regressed from `0.641` to `0.587`
- multiple holdout clips regressed

## Reuse Smoke Workspace

### `paired_benchmark_v2_reuse_smoke`

- status: `local-only`
- role: sanity check that GT-label reuse produces a zero-delta comparison when pointed at the same run root
- result: all comparison deltas are exactly zero, which is useful validation of the GT-compare workflow itself

## Supporting Benchmark Output Trees

### `data_output/ball_track_v2_runs/`

This tree preserves the actual run outputs that feed the GT program and comparison summaries.

High-value subtrees:

- `cam1/`: canonical and hard cam1 clip sweeps
- `cam0/`: transfer validation sweeps
- `cross_domain/`: `tricks` holdout
- `comparisons/`: paired cam0-vs-cam1 summaries
- `paired_benchmark_v2/`: run outputs for the GT pack of record

## Why The Current Benchmark Won

`paired_benchmark_v2` won because it forces the program to care about:

- anchor regression
- same-family holdout
- daylight holdout
- night-domain behavior
- both cameras, not only cam1

That is far stronger than choosing a detector from one favorite clip.

## Read Next

- [[ball-tracker-program]]
- [[models-and-weights]]
- [[local-artifact-index]]
