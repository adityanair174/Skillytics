---
title: Benchmarks And GT
page_type: catalog
status: mixed
updated: 2026-10-30
summary: Inventory of ball and player-identity benchmark workspaces, GT packs, and benchmark decisions currently visible in this workspace.
source_paths:
  - product_pipeline/BALL_TRACKER_HYBRID_MODERATE.md
  - data_output/ball_track_v2_runs/README.md
  - data_output/ball_track_v2_gt/paired_benchmark_v2/README.md
  - data_output/ball_track_v2_gt/paired_benchmark_v2_phase2d_anchor_pair_tinyfar_v1/README.md
  - data_output/ball_track_v2_gt/validated_set_v1/README.md
  - docs/agent-playbooks/global-reid-v2-2026-07-12.md
artifact_paths:
  - data_output/ball_track_v2_gt/validated_set_v1/gt_pack_summary.json
  - data_output/ball_track_v2_gt/paired_benchmark_v2/gt_pack_summary.json
  - data_output/ball_track_v2_gt/paired_benchmark_v2_phase2d_anchor_pair_tinyfar_v1/gt_pack_summary.compare_vs_baseline.json
  - data_output/ball_track_v2_gt/paired_benchmark_v2_reuse_smoke/gt_pack_summary.compare_vs_baseline.json
  - data_output/ball_track_v2_runs/comparisons/cam0_vs_cam1_2026-01-19_105_150/summary.json
  - evidence/benchmarks/reid-osnet-default-promotion-2026-07-19.json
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

## Player Identity Evaluation

### Game4 global-identity GT

- status: `labeled regression set`
- role: mature identity association regression anchor
- selected ReID recipe result: global IDF1 `0.930`, 28 switches, and 1/165
  cross-camera conflicts

### QF2 90-second identity pack

- status: `candidate-blind high-confidence provisional identity GT`
- role: second-game identity diagnostic and ReID recipe tuning set
- scored surface: 1,049 high-confidence identity boxes at 70 synchronized timestamps;
  827 medium-confidence or unknown boxes are ignore regions at overlap `0.8`
- selected ReID recipe result: global IDF1 `0.959`, 22 switches, and 3/361
  cross-camera conflicts
- restriction: identity-only evidence; it is not frozen detector GT and cannot support a
  detector precision/recall claim

### QF1 10-second identity templates

- status: `unlabeled`
- both GT files contain only `todo` frames and zero labeled boxes
- visually reviewed smoke results must not be described as an IDF1 holdout

### QF1 whole-match identity pack

- status: `built, unlabeled` (2026-10-30)
- role: whole-match identity: how each real player's 24 minutes spread across global ids and stats rows
- workspace: `data_output/player_tracking_gt/qf1_identity_v1` (local, gitignored); one frame every 20 s per
  camera, 2,094 person crops grouped by the AWS run's global id
- tools and workflow: `docs/agent-playbooks/player-tracking-benchmark-v1.md` (Whole-Match Identity Labels)

The durable cross-game comparison and checksums live in
`evidence/benchmarks/reid-osnet-default-promotion-2026-07-19.json`.

## Read Next

- [[ball-tracker-program]]
- [[models-and-weights]]
- [[local-artifact-index]]
