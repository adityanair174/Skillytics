---
title: Ball Tracker Program
page_type: research
status: mixed
updated: 2026-04-06
summary: Full narrative of the ball-tracker baseline, benchmark, GT workflow, and candidate-evaluation program.
source_paths:
  - product_pipeline/BALL_TRACKER_HYBRID_MODERATE.md
  - product_pipeline/README.md
  - data/finetune/cam1_open_ground_v1/README.md
  - data/finetune/cam1_open_ground_v1/PHASE2A_RUNBOOK.md
  - data/finetune/cam1_open_ground_v1/ANCHOR_HARDNEG_PASS.md
  - notebooks/RFDETR_BALL_FINETUNE_RUNBOOK.md
artifact_paths:
  - data/finetune/cam1_open_ground_v1/trained_artifacts/for_colab/cam1_open_ground_v1_phase1_hardneg20_best_ema.pth
  - data/finetune/cam1_open_ground_v1/trained_artifacts/phase2d_anchor_pair_tinyfar_v1_run1/checkpoint_best_total.pth
  - data_output/ball_track_v2_gt/paired_benchmark_v2/gt_pack_summary.json
  - data_output/ball_track_v2_gt/paired_benchmark_v2_phase2d_anchor_pair_tinyfar_v1/gt_pack_summary.compare_vs_baseline.json
  - data_output/ball_track_v2_runs/comparisons/cam0_vs_cam1_2026-01-19_105_150/summary.json
aliases:
  - Ball Program
---

# Ball Tracker Program

## What This Page Answers

This page answers how the ball-tracker program is organized, which baseline is trusted, how GT evaluation works, and why the current candidate story matters.

## Current Truth

The active ball-tracker baseline is the frozen `hybrid_moderate` preset. The active benchmark of record is `paired_benchmark_v2`. The active frozen detector weight lineage is the `cam1_open_ground_v1 phase1_hardneg20` line. Candidate improvements are judged against GT-pack summaries, not intuition.

## Why This Approach Won

The ball program became more reliable once it stopped behaving like a loose notebook experiment and became a controlled loop:

1. freeze a baseline
2. benchmark it
3. label GT
4. mine misses
5. train a narrow candidate
6. compare candidate vs baseline on the same GT pack

## Baseline

Frozen tracker preset:

- `hybrid_moderate`

Main comparison preset:

- `continuity`

Why `hybrid_moderate` stayed default:

- cleaner behavior on general evaluation
- full-frame fallback for unfamiliar or out-of-ROI clips
- better rejoin behavior than the simpler continuity baseline

## Benchmark Of Record

The benchmark of record is `paired_benchmark_v2`, a 10-clip GT pack built from 5 paired clip families:

- January 19 anchor pair
- January 19 Game 2 holdout
- Pro Kick QF-1 holdout
- Pro Kick Game1 holdout
- Night Game domain shift

The current baseline summary shows:

- mean visible recall: `0.641`
- worst clip: `anchor_jan19_cam0` at `0.272`
- next weakest clips: `anchor_jan19_cam1` at `0.448` and `night_cam1` at `0.536`

This is important because the benchmark is not uniformly easy. The anchor pair remains the sharpest weakness signal.

## Transfer Evidence

The paired `cam0_vs_cam1_2026-01-19_105_150` comparison is notable because it shows the cam1-oriented stack transfers to cam0 better than expected on that anchor clip family. That comparison is useful context, but it is not the same thing as a full GT benchmark decision.

## Dataset And Weight Lineage

The main detector-improvement workspace is:

- `data/finetune/cam1_open_ground_v1`

Important stages visible in the workspace:

- phase1 labeled subsets
- phase2a daytime right-only expansion
- phase2c right-only hardcases
- phase2d anchor-pair tiny-far hard-example pass

Current frozen weight:

- `cam1_open_ground_v1_phase1_hardneg20_best_ema.pth`

The repo also contains:

- `best_regular`
- a raw `phase1_hardneg20_run1/` archive preserved under `~/Desktop/Footy-videos-Adi/ball_training/cam1_open_ground_v1/raw_runs/`

The promoted `for_colab` checkpoints were verified against the raw phase1 run during the balanced cleanup pass:

- EMA SHA256 match confirmed
- regular SHA256 match confirmed
- the raw run was externalized only after that equivalence check passed

What the repo does not contain:

- a promoted phase2d candidate checkpoint in the canonical `for_colab` frozen-weight line

Additional local workspace note:

- a phase2d candidate checkpoint now lives at `data/finetune/cam1_open_ground_v1/trained_artifacts/phase2d_anchor_pair_tinyfar_v1_run1/checkpoint_best_total.pth`
- the full downloaded run archive exists at `/Users/adityanair/Downloads/cam1_open_ground_v1_phase2d_anchor_pair_tinyfar_v1_runs.zip`

That distinction matters. The candidate artifact is now stored in the normal raw training-artifact tree, but it was still not advanced into the frozen default line.

## Candidate Story: `phase2d_anchor_pair_tinyfar_v1`

This candidate targeted the January 19 anchor pair weak spot: tiny far-side visible ball states, especially after occlusion.

What improved:

- `anchor_jan19_cam0`: visible recall delta `+0.099`
- `anchor_jan19_cam1`: visible recall delta `+0.069`

What regressed:

- full-pack visible recall mean: `0.641` -> `0.587`
- several holdout clips regressed, including `night_cam1` and `prokick_game1_cam1`

Decision:

- `advance_candidate: false`

This is one of the most important program lessons in the whole repo: a detector that helps the anchor pair is not automatically good enough for promotion.

## Current Operating Rule

The current rule is straightforward:

- trust the frozen baseline
- use the paired GT benchmark as the decision surface
- do not promote a candidate unless the wider benchmark stays healthy

## Important Files

- [../../product_pipeline/BALL_TRACKER_HYBRID_MODERATE.md](../../product_pipeline/BALL_TRACKER_HYBRID_MODERATE.md)
- [../../data/finetune/cam1_open_ground_v1/README.md](../../data/finetune/cam1_open_ground_v1/README.md)
- [../../data/finetune/cam1_open_ground_v1/PHASE2A_RUNBOOK.md](../../data/finetune/cam1_open_ground_v1/PHASE2A_RUNBOOK.md)
- [../../data/finetune/cam1_open_ground_v1/ANCHOR_HARDNEG_PASS.md](../../data/finetune/cam1_open_ground_v1/ANCHOR_HARDNEG_PASS.md)
- [../../notebooks/RFDETR_BALL_FINETUNE_RUNBOOK.md](../../notebooks/RFDETR_BALL_FINETUNE_RUNBOOK.md)

## Key Constraints

- the detector program is still centered on cam1 open-ground data
- candidate progress must be benchmark-wide, not just anchor-local
- benchmark outputs and GT packs are local-only artifacts, but they are critical decision evidence in this workspace

## Read Next

- [[models-and-weights]]
- [[benchmarks-and-gt]]
- [[datasets-and-training-artifacts]]
