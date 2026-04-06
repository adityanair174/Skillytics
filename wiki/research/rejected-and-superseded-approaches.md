---
title: Rejected And Superseded Approaches
page_type: research
status: mixed
updated: 2026-04-06
summary: Old or non-promoted approaches that still exist in the repo but should not be mistaken for current product defaults.
source_paths:
  - product_pipeline/PRODUCT_DECISIONS.md
  - pipelines/stitching/README.md
  - multi-cam-tracker/Association/README.md
  - product_pipeline/BALL_TRACKER_HYBRID_MODERATE.md
  - pipelines/tracking/SCALE_MISMATCH_RECOMMENDATIONS.md
artifact_paths:
  - data_output/ball_track_v2_gt/paired_benchmark_v2_phase2d_anchor_pair_tinyfar_v1/gt_pack_summary.compare_vs_baseline.json
---

# Rejected And Superseded Approaches

## What This Page Answers

This page answers which approaches are still visible in the repo but should not be treated as the current answer.

## Current Truth

The repo keeps history instead of hiding it. That is useful, but it means agents need an explicit map of what was left behind or demoted.

## Stitching As The Canonical Product

Status: rejected for the current product.

Why it was not kept as canonical:

- higher geometric complexity
- extra fragility before analytics even begin
- harder operational story than independent camera tracking plus shared field-space fusion

What replaced it:

- the two-camera batch pipeline in `product_pipeline/`

## Legacy Offline Association Pipeline

Status: superseded.

Older association work survives under `multi-cam-tracker/Association/`. The product replacement is the association logic inside `product_pipeline`, especially `associate_global.py` and the end-to-end `run_game` path.

## Older Tracking And Detection Utility Folders

Status: superseded.

Folders like `pipelines/tracking/` and `pipelines/detection-tracking/` still carry useful implementation history, but they are no longer the default execution surface.

## Blind Ball-Preset Tuning

Status: superseded by benchmark- and GT-driven evaluation.

The repo still contains sweep tools and many comparison artifacts, but the current process is no longer “tune presets until a clip looks better.” The current standard is:

- freeze baseline
- label GT
- compare candidate against benchmark
- advance only if benchmark-wide behavior holds

## Overextended Manual Calibration

Status: superseded.

The noisy 16-point calibration file and the newer seeded-guidance workflow together document the lesson: more clicks can be worse if correspondence quality collapses.

## Phase2d Anchor Candidate As A Promoted Detector

Status: rejected as a promotion candidate.

The `phase2d_anchor_pair_tinyfar_v1` candidate improved the anchor pair, but the compare-vs-baseline summary shows it regressed the broader paired GT benchmark. That means it remains a useful experiment, not an active weight line.

## Read Next

- [[experiment-history]]
- [[ball-tracker-program]]
- [[repo-map]]
