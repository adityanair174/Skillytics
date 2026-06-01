---
title: Pipeline Visual Map
page_type: workflow
status: canonical
updated: 2026-04-13
summary: Visual render of the current two-camera Skillytics product pipeline from raw videos through fused player, ball, and artifact outputs.
source_paths:
  - product_pipeline/README.md
  - product_pipeline/src/product_pipeline/run_game.py
  - product_pipeline/src/product_pipeline/detect_track.py
  - product_pipeline/src/product_pipeline/associate_global.py
  - product_pipeline/src/product_pipeline/ball_tracking.py
  - product_pipeline/src/product_pipeline/field_map_export.py
artifact_paths:
  - models/rf-detr-large-2026.pth
  - data/finetune/cam1_open_ground_v1/trained_artifacts/for_colab/cam1_open_ground_v1_phase1_hardneg20_best_ema.pth
aliases:
  - Pipeline Diagram
  - Visual Pipeline
  - Mini Map Diagram
---

# Pipeline Visual Map

## What This Page Answers

This page answers what the current Skillytics runtime looks like as a single visual system instead of a long prose explanation.

## Current Visual

```mermaid
flowchart TB

    LV["Left Camera Video"]
    RV["Right Camera Video"]

    subgraph LEFT["Left Camera Path"]
        direction TB
        LDET["RF-DETR Large<br/>PERSON only<br/>136 MB local weight<br/>models/rf-detr-large-2026.pth"]
        LPROJ["Undistort px<br/>k1 = -0.148<br/>+ homography<br/>→ field (x, y) meters"]
        LV --> LDET --> LPROJ
    end

    subgraph RIGHT["Right Camera Path"]
        direction TB
        RDET["RF-DETR Large<br/>PERSON only<br/>136 MB local weight<br/>models/rf-detr-large-2026.pth"]
        RPROJ["Undistort px<br/>k1 = -0.146<br/>+ homography<br/>→ field (x, y) meters"]
        RV --> RDET --> RPROJ
    end

    ASSOC["Global Player Association<br/>cross-camera ID matching"]
    FUSION["Dual-Camera Fusion<br/>per-player, per-frame<br/><br/>Latest smoke signal<br/>60% fused_agree<br/>20% left_only<br/>10% right_only<br/>0% unsupported"]
    DIST["Distance and Speed Metrics<br/>per player"]

    LPROJ --> ASSOC
    RPROJ --> ASSOC
    ASSOC --> FUSION
    FUSION --> DIST

    subgraph BALL["Integrated Ball Path"]
        direction TB
        BDET["RF-DETR Base<br/>BALL only<br/>fine-tuned<br/>~352 MB weight"]
        BFUSE["Ball Fusion<br/>left + right cameras"]
        BDET --> BFUSE
    end

    LDET -. shared run window .-> BDET
    RDET -. shared run window .-> BDET

    MINIMAP["Mini-Map<br/>• player dots from fused positions<br/>• player trails<br/>• white ball path<br/>• team colours<br/>• G:ID labels"]
    MANIFEST["run_manifest.json and exports<br/>• fusion_stats<br/>• player_metrics.csv<br/>• game_analytics.json<br/>• ball_timeline.json"]

    FUSION --> MINIMAP
    DIST --> MINIMAP
    BFUSE --> MINIMAP

    DIST --> MANIFEST
    BFUSE --> MANIFEST
    MINIMAP --> MANIFEST

    classDef input fill:#f7f3e8,stroke:#8d6e63,color:#2f241f,stroke-width:1.5px;
    classDef detect fill:#e7f0ff,stroke:#2b6cb0,color:#13294b,stroke-width:1.5px;
    classDef geometry fill:#e8fff4,stroke:#1f7a5a,color:#123b2f,stroke-width:1.5px;
    classDef fusion fill:#fff0d9,stroke:#c97a00,color:#5a3900,stroke-width:1.5px;
    classDef output fill:#f3e8ff,stroke:#7c3aed,color:#2e1065,stroke-width:1.5px;

    class LV,RV input;
    class LDET,RDET,BDET detect;
    class LPROJ,RPROJ,ASSOC geometry;
    class FUSION,BFUSE,DIST fusion;
    class MINIMAP,MANIFEST output;
```

## Reading Guide

- Left and right videos are processed independently first.
- Player detections are projected into metric field coordinates only after undistortion plus homography.
- Cross-camera association happens in field space, not directly in image space.
- Dual-camera fusion produces the positions that feed the mini-map and the downstream distance metrics.
- Ball tracking is additive. It plugs into the same integrated run, but it does not replace the player pipeline.
- `run_manifest.json` remains the highest-value machine-readable summary of the run.

## Why This Diagram Matters

This is the cleanest current picture of the product:

- two-camera player pipeline is the core
- undistorted 8-point calibration plus fused field-map rendering is the live direction
- ball tracking is integrated but secondary
- the mini-map and manifest are the main human-facing outputs of the run

## Read Next

- [[canonical-two-camera-pipeline]]
- [[outputs-and-data-contract]]
- [[ball-tracker-and-game-analytics]]
