---
name: skillytics-product-pipeline
description: Use this skill for Skillytics repo onboarding, canonical two-camera football analytics pipeline work, the frozen hybrid_moderate ball-tracker workflow, GT pack evaluation and miss-mining, calibration inputs, worker/API batch flow, output contract questions, or when someone asks where to start in this repo after time away.
---

# Skillytics Product Pipeline

This is the visible, shareable version of the Skillytics Codex skill.

The installable bundle lives at:
- `skills/skillytics-product-pipeline`

## Start here

From the repo root, read these in order:

1. `README.md`
2. `product_pipeline/README.md`
3. `product_pipeline/PRODUCT_DECISIONS.md`
4. `product_pipeline/BALL_TRACKER_HYBRID_MODERATE.md` when the task touches the ball tracker

Treat `product_pipeline/` as the canonical workspace.

Treat folders like `multi-cam-tracker/`, `notebooks/`, `pipelines/`, `metric_conversion/`, and loose root-level experiment files as legacy or local-only unless the user explicitly asks to work there.

## Current defaults

- Canonical product path: two-camera batch pipeline, no stitching
- Main product flow: per-camera RF-DETR + ByteTrack, then cross-camera association in shared field space
- Current ball-tracker evaluation baseline: `hybrid_moderate`
- Main ball comparison/debug preset: `continuity`
- GT evaluation comes before more blind tuning
- Real-time streaming and stitching are out of scope unless explicitly reopened

When repo questions are ambiguous, follow `product_pipeline/PRODUCT_DECISIONS.md` first.

## Working modes

### Canonical two-camera product pipeline

Use this when the task is about the actual product system, calibration, worker/API flow, or match processing.

Primary entrypoint:
- `python -m product_pipeline.run_game`

Expect:
- two input videos: `left` and `right`
- calibration inputs and field spec
- output bundle: JSON, CSV, overlay MP4, and field-position artifacts
- worker/API path is batch-oriented, not real-time

Read before changing this path:
- `product_pipeline/README.md`
- `product_pipeline/PRODUCT_DECISIONS.md`

### Single-camera ball tracker workflow

Use this when the task is specifically about ball tracking, tracker presets, recall, or clip-level ball experiments.

Default run path:
- `product_pipeline/scripts/run_ball_track_v2_hybrid_moderate.sh`

Use the generic runner only when you need:
- overlay debugging
- explicit config overrides
- non-default configs

Generic runner:
- `product_pipeline/scripts/run_ball_track_v2.sh`

Use the sweep runner only for targeted preset comparisons:
- `product_pipeline/scripts/run_ball_track_v2_sweep.sh`
- prefer `continuity,hybrid_moderate` in normal work

Do not treat broad preset sweeps as the normal workflow unless the task is explicitly exploratory.

### GT evaluation and miss mining

This is the next-step workflow after freezing the baseline.

Use this order:

1. Bootstrap the GT pack:
   - `python -m product_pipeline.research.bootstrap_ball_track_v2_gt_pack`
2. Label seeded frames as:
   - `visible`
   - `occluded`
   - `out_of_frame`
3. Evaluate a single clip:
   - `python -m product_pipeline.research.evaluate_ball_track_v2_gt`
4. Evaluate the full pack:
   - `python -m product_pipeline.research.evaluate_ball_track_v2_gt_pack`
5. Inspect the longest visible-miss windows before changing detector or tracker logic

Important:
- do not jump back into detector retraining before looking at GT-visible misses
- use `product_pipeline/BALL_TRACKER_HYBRID_MODERATE.md` as the workflow source for current commands and output locations

## Repo hygiene and guardrails

- Keep new product work centered in `product_pipeline/`
- Do not revive stitching or real-time scope unless explicitly requested
- Treat `data/`, `data_output/`, local videos, and archives as non-canonical artifacts unless the task is specifically about evaluation or outputs
- Prefer scripts/configs over notebook-only workflows for repeatable work
- Route uncertainty to the canonical docs instead of guessing from older folders

## What to read for detail

Read only what is relevant:

- Product architecture and commands:
  - `product_pipeline/README.md`
- Locked scope and non-goals:
  - `product_pipeline/PRODUCT_DECISIONS.md`
- Ball-tracker baseline and GT workflow:
  - `product_pipeline/BALL_TRACKER_HYBRID_MODERATE.md`
- Root repo orientation:
  - `README.md`

## Good prompts this skill should support

- “Where do I start in this repo after 6 months away?”
- “How do I run the canonical two-camera pipeline?”
- “How do I run the frozen ball baseline?”
- “How do I do GT evaluation and miss mining?”
- “What is the current default path versus the older experimental paths?”
