---
title: Local Artifact Index
page_type: catalog
status: local-only
updated: 2026-04-12
summary: Quick map of the highest-value local artifact trees in this workspace and what each one is used for.
source_paths:
  - README.md
  - data/finetune/cam1_open_ground_v1/README.md
  - data_output/ball_track_v2_runs/README.md
artifact_paths:
  - product_pipeline/calibration
---

# Local Artifact Index

These trees are valuable context in this workspace, but they are local artifacts rather than stable repo interfaces.

The current cleanup pass intentionally moved the heaviest non-runtime bulk out of the repo workspace and into `~/Desktop/Footy-videos-Adi`. That keeps the canonical product path lean without throwing away provenance.

## `data/`

What it holds:

- lightweight local clips and remaining finetune metadata
- smaller detector dataset curation material that still needs to sit near the repo

Why it matters:

The repo still keeps small high-signal artifacts here, but the biggest raw-video, calibration, and ball-training subtrees now live in the external Desktop archive.

## `~/Desktop/Footy-videos-Adi`

What it holds:

- externalized raw videos and trimmed benchmark inputs
- calibration captures and markings source videos
- heavy ball-training subtrees
- archived legacy code that is no longer part of the live runtime path

Why it matters:

This is now the bulk local archive for non-runtime assets that were crowding the repo workspace.

## 2026-04-12 Externalization Inventory

| Old path | Size | New location |
| --- | ---: | --- |
| `data/test_videos/` | `1.5G` | `~/Desktop/Footy-videos-Adi/test_videos/` |
| `data/Phone Videos (Tricks)/` | `529M` | `~/Desktop/Footy-videos-Adi/tricks/phone/` |
| `data/Turf Videos (Tricks)/` | `419M` | `~/Desktop/Footy-videos-Adi/tricks/turf/` |
| `product_pipeline/Markings/` | `310M` | `~/Desktop/Footy-videos-Adi/calibration/markings_raw/` |
| `data/calibration_new/` | `526M` | `~/Desktop/Footy-videos-Adi/calibration/frame_exports/calibration_new/` |
| `data/calibration/debug/` | `427M` | `~/Desktop/Footy-videos-Adi/calibration/frame_exports/debug/` |
| `data/finetune/cam1_open_ground_v1/merged_dataset/` | `6.0G` | `~/Desktop/Footy-videos-Adi/ball_training/cam1_open_ground_v1/merged_dataset/` |
| `data/finetune/cam1_open_ground_v1/review_sets/` | `862M` | `~/Desktop/Footy-videos-Adi/ball_training/cam1_open_ground_v1/review_sets/` |
| `data/finetune/cam1_open_ground_v1/mined_clips/` | `545M` | `~/Desktop/Footy-videos-Adi/ball_training/cam1_open_ground_v1/mined_clips/` |
| `data/finetune/cam1_open_ground_v1/reviewed/` | `460M` | `~/Desktop/Footy-videos-Adi/ball_training/cam1_open_ground_v1/reviewed/` |
| `data/finetune/cam1_open_ground_v1/trained_artifacts/phase1_hardneg20_run1/` | `825M` | `~/Desktop/Footy-videos-Adi/ball_training/cam1_open_ground_v1/raw_runs/phase1_hardneg20_run1/` |
| `third_party/YOLOX/` | `1.0G` | `~/Desktop/Footy-videos-Adi/legacy_code/third_party/YOLOX/` |
| `third_party/ByteTrack/` | `252M` | `~/Desktop/Footy-videos-Adi/legacy_code/third_party/ByteTrack/` |
| `pipelines/activity/` | `364M` | `~/Desktop/Footy-videos-Adi/legacy_code/pipelines/activity/` |

## `data_output/`

What it holds:

- ball-tracker run outputs
- GT packs
- compare-vs-baseline summaries
- refined historical ball-track outputs

Why it matters:

This is the main evidence layer for the ball program. If you want to know what happened empirically, start here.

## `data/output/`

What it holds:

- older scratch outputs and one-off local exports

Why it matters:

Treat this as legacy local scratch. The current cleanup pass keeps it out of the live product contract and no new tooling should write here.

## `datasets/`

What it holds:

- local dataset snapshots such as `nairstats`

Why it matters:

Useful for understanding data provenance, but secondary to the more actively used `data/finetune/` tree.

## `output/`

What it holds:

- local product run outputs

Current high-value example:

- `output/smoke_30s_fused/`

Why it matters:

This is the local large-artifact companion to the tracked `evidence/pipeline-runs/` manifest seed set. Use it for overlays, CSVs, and local inspection, but do not treat it as the repo-versioned source of truth.

## `product_pipeline/output/`

What it holds:

- calibration QA images
- projection-audit exports
- local debug overlays tied to calibration tooling

Why it matters:

This remains the local QA/debug surface for calibration and projection tools. The canonical end-to-end run launcher does not write here.

## `product_pipeline/calibration/`

What it holds:

- field specs
- cone layouts
- seed and active calibration files
- guidance JSON and reference images

Why it matters:

This directory is both config and research evidence. It now documents the transition from old manual clicking to seeded guidance.

## Last-Seen Framing

These trees are documented because they exist in this workspace as of `2026-04-12`. They are useful for agent orientation, but they are also the most likely areas to drift locally over time.

## Read Next

- [[current-state]]
- [[benchmarks-and-gt]]
- [[datasets-and-training-artifacts]]
