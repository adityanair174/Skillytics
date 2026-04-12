---
title: Models And Weights
page_type: catalog
status: mixed
updated: 2026-04-12
summary: Inventory of the active model families and local checkpoints currently visible in the Skillytics workspace.
source_paths:
  - product_pipeline/README.md
  - product_pipeline/configs/pipeline.default.yaml
  - product_pipeline/src/product_pipeline/detect_track.py
  - product_pipeline/src/product_pipeline/ball_track_manager_v2.py
  - product_pipeline/BALL_TRACKER_HYBRID_MODERATE.md
  - data/finetune/cam1_open_ground_v1/ANCHOR_HARDNEG_PASS.md
artifact_paths:
  - models/rf-detr-large-2026.pth
  - data/finetune/cam1_open_ground_v1/trained_artifacts/for_colab/cam1_open_ground_v1_phase1_hardneg20_best_ema.pth
  - data/finetune/cam1_open_ground_v1/trained_artifacts/for_colab/cam1_open_ground_v1_phase1_hardneg20_best_regular.pth
  - data/finetune/cam1_open_ground_v1/trained_artifacts/phase2d_anchor_pair_tinyfar_v1_run1/checkpoint_best_total.pth
---

# Models And Weights

## Product Detector Family

### `rfdetr-large`

- status: `canonical`
- role: default detector family for the main two-camera product run
- workflow: `run_game`
- evidence:
  - `product_pipeline/configs/pipeline.default.yaml`
  - `product_pipeline/src/product_pipeline/detect_track.py`

Important note:

The canonical code selects the RF-DETR family by model name. When a matching local checkpoint exists under `models/`, the product path can use it as a local pretrain fallback; otherwise it still resolves through the RF-DETR library defaults.

## Root Workspace Weight

### `models/rf-detr-large-2026.pth`

- status: `local-only`
- role: local RF-DETR large checkpoint artifact present in this workspace
- workflow: optional local fallback for `rfdetr-large` model initialization
- interpretation: local offline-friendly checkpoint now stored under `models/` instead of repo root

This file matters because an agent will notice it immediately, but it should not be mistaken for a tracked product config just because it exists.

## Frozen Ball Weight

### `cam1_open_ground_v1_phase1_hardneg20_best_ema.pth`

- status: `frozen`
- path:
  `data/finetune/cam1_open_ground_v1/trained_artifacts/for_colab/cam1_open_ground_v1_phase1_hardneg20_best_ema.pth`
- role: active frozen ball-detector checkpoint for the ball-tracker program
- workflow:
  - `run_ball_track_v2_hybrid_moderate.sh`
  - paired benchmark runs
  - GT-pack evaluation

This is the most important explicit weight in the current workspace.

Important note:

Integrated `run_game` manifests produced after 2026-04-06 now record this checkpoint path explicitly in `ball_tracking.weights_path`, alongside the chosen `ball_tracking.model_name` and `ball_tracking.config_path`. Older manifests may still require inference from docs and scripts.

## Companion Ball Weight

### `cam1_open_ground_v1_phase1_hardneg20_best_regular.pth`

- status: `historical`
- role: companion checkpoint from the same frozen training line
- workflow: retained as a sibling artifact, but the repo’s runbooks point to the EMA checkpoint as the active default

## Training-Run Checkpoints

### `phase1_hardneg20_run1/checkpoint_best_ema.pth`

- status: `historical`
- role: source run checkpoint behind the exported frozen EMA weight

### `phase1_hardneg20_run1/checkpoint_best_regular.pth`

- status: `historical`
- role: source run regular checkpoint

### `phase1_hardneg20_run1/checkpoint_best_total.pth`

- status: `historical`
- role: source run aggregate-best checkpoint artifact

The same run directory also contains `results.json`, which records strong single-class ball metrics on that training lineage.

Verification note from the balanced cleanup pass on `2026-04-12`:

- SHA256 for `cam1_open_ground_v1_phase1_hardneg20_best_ema.pth` matches `checkpoint_best_ema.pth`
- SHA256 for `cam1_open_ground_v1_phase1_hardneg20_best_regular.pth` matches `checkpoint_best_regular.pth`
- the raw `phase1_hardneg20_run1/` directory was therefore externalized to `~/Desktop/Footy-videos-Adi/ball_training/cam1_open_ground_v1/raw_runs/phase1_hardneg20_run1/`, while the promoted `for_colab/` pair stayed in the repo workspace

## Local Candidate Weight

### `phase2d_anchor_pair_tinyfar_v1`

- status: `candidate`
- storage: `tracked workspace artifact`
- checkpoint path:
  `data/finetune/cam1_open_ground_v1/trained_artifacts/phase2d_anchor_pair_tinyfar_v1_run1/checkpoint_best_total.pth`
- role: local checkpoint artifact from the targeted anchor-pair tiny-far candidate pass
- workflow:
  - compared against the frozen baseline on `paired_benchmark_v2_phase2d_anchor_pair_tinyfar_v1`
  - used as candidate evidence, not as the default detector

Why it matters:

This artifact proves the phase2d candidate was not only a benchmark report but also a real checkpoint lineage that now lives in the normal `trained_artifacts` tree. An agent should know it exists, but should also know it did not clear promotion.

Decision context:

- improved the weakest anchor-pair clips
- regressed full-pack mean visible recall
- remained a candidate instead of replacing `cam1_open_ground_v1_phase1_hardneg20_best_ema.pth`

## What Is Not Present

The workspace does not currently contain a promoted phase2d checkpoint inside the `for_colab` frozen-weight line. The phase2d candidate now exists in the raw `trained_artifacts` tree, which aligns with the benchmark decision: the `phase2d_anchor_pair_tinyfar_v1` candidate was evaluated, preserved, and not advanced.

## Read Next

- [[ball-tracker-program]]
- [[datasets-and-training-artifacts]]
- [[benchmarks-and-gt]]
