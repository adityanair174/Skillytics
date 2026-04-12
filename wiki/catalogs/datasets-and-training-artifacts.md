---
title: Datasets And Training Artifacts
page_type: catalog
status: mixed
updated: 2026-04-06
summary: Inventory of the main local dataset trees, review sets, merged datasets, and runbooks behind the ball-detector program.
source_paths:
  - data/finetune/cam1_open_ground_v1/README.md
  - data/finetune/cam1_open_ground_v1/PHASE2A_RUNBOOK.md
  - data/finetune/cam1_open_ground_v1/ANCHOR_HARDNEG_PASS.md
  - notebooks/RFDETR_BALL_FINETUNE_RUNBOOK.md
  - pipelines/datasets/package_ball_finetune_for_colab.py
  - pipelines/datasets/merge_labeled_ball_datasets.py
  - pipelines/datasets/merge_mined_ball_datasets.py
  - pipelines/datasets/manual_review/review_ball_frames.py
artifact_paths:
  - datasets/nairstats
  - data/finetune/cam1_open_ground_v1
  - data/finetune/ball_multisource_curation_v2_dedup2
  - data/finetune/rfdetr_ball_rf973_sanitized_v1
  - data/finetune/rfdetr_ball_roboflow_v1
---

# Datasets And Training Artifacts

## `datasets/nairstats`

- status: `local-only`
- role: local dataset snapshot with train images, labels, and Roboflow metadata
- relevance: useful context for data lineage, but it is not the current documented ball-detector finetune program

## Main Detector Program Workspace: `data/finetune/cam1_open_ground_v1`

- status: `experimental`
- role: the main local workspace for the current ball-detector improvement program
- scope:
  - cam1 only
  - open-ground ProKick-style family
  - night separated into its own phase
  - cam0 excluded from the base dataset lineage

Heavy subtrees from this workspace were externalized during the balanced cleanup pass. The repo now keeps the smaller runbooks, configs, and promoted weights nearby, while the large review and merge artifacts live under `~/Desktop/Footy-videos-Adi/ball_training/cam1_open_ground_v1/`.

### Important Subtrees

#### `review_sets/`

Seeded frame sets prepared for classification-style manual triage.

Current default location after externalization:

- `~/Desktop/Footy-videos-Adi/ball_training/cam1_open_ground_v1/review_sets/`

Notable visible phases:

- `phase1_every5s`
- `phase2a_10s_rightonly_v2`
- `phase2b_night_10s`
- `phase2c_rightonly_hardcases_5s_v3`
- `phase2d_anchor_pair_tinyfar_v1`

#### `reviewed/`

Reviewed frame exports and positive/negative triage outputs used before boxing or merge steps.

Current default location after externalization:

- `~/Desktop/Footy-videos-Adi/ball_training/cam1_open_ground_v1/reviewed/`

#### `merged_dataset/`

The most important lineage tree. It preserves how data sets were merged, negative subsets were reduced, and RF-DETR-ready packages were built.

Current default location after externalization:

- `~/Desktop/Footy-videos-Adi/ball_training/cam1_open_ground_v1/merged_dataset/`

Key visible lineages:

- `phase1_labeled_subset_v1_hardneg20`
- `cam1_open_ground_v1_phase1plus2a_rightonly_hardneg160`
- `cam1_open_ground_v1_phase1plus2c_rightonly_hardneg160`
- `cam1_open_ground_v1_phase1plus_phase2d_anchor_pair_tinyfar_v1_hardneg25`
- RF-DETR packages derived from those lineages

#### `trained_artifacts/`

Frozen exported checkpoints plus source-run checkpoints.

The promoted `for_colab/` checkpoints remain in-repo. The raw `phase1_hardneg20_run1/` directory now lives under `~/Desktop/Footy-videos-Adi/ball_training/cam1_open_ground_v1/raw_runs/`.

## Other Local Dataset Trees

### `data/finetune/ball_multisource_curation_v2_dedup2`

- status: `historical`
- role: curated multisource ball dataset with manifest and seed annotations
- relevance: useful for understanding broader ball data curation, but not the primary live detector line in the current workspace

### `data/finetune/rfdetr_ball_rf973_sanitized_v1`

- status: `historical`
- role: sanitized RF-DETR-ready dataset package

### `data/finetune/rfdetr_ball_roboflow_v1`

- status: `historical`
- role: earlier RF-DETR-ready Roboflow dataset package

## Runbooks That Explain The Process

- `data/finetune/cam1_open_ground_v1/README.md`
- `data/finetune/cam1_open_ground_v1/PHASE2A_RUNBOOK.md`
- `data/finetune/cam1_open_ground_v1/ANCHOR_HARDNEG_PASS.md`
- `notebooks/RFDETR_BALL_FINETUNE_RUNBOOK.md`

These runbooks matter because the code alone does not fully explain the intended human-in-the-loop dataset workflow.

The helper scripts now auto-resolve `SKILLYTICS_BALL_TRAINING_ROOT` and fall back to `~/Desktop/Footy-videos-Adi/ball_training/cam1_open_ground_v1/` when the large in-repo subtrees are absent.

## Utility Scripts That Matter

- `pipelines/datasets/manual_review/review_ball_frames.py`
- `pipelines/datasets/manual_review/export_reviewed_ball_frames.py`
- `pipelines/datasets/merge_labeled_ball_datasets.py`
- `pipelines/datasets/merge_mined_ball_datasets.py`
- `pipelines/datasets/package_ball_finetune_for_colab.py`

## Read Next

- [[models-and-weights]]
- [[benchmarks-and-gt]]
- [[ball-tracker-program]]
