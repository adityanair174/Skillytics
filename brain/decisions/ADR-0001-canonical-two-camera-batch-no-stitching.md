---
type: decision
title: Canonical Two-Camera Batch With No Stitching
slug: brain/decisions/adr-0001-canonical-two-camera-batch-no-stitching
tags:
- skillytics
- brain
- decision
- product
- accepted
decision_id: ADR-0001
decision_type: product
decision_status: accepted
updated: 2026-04-20
summary: The canonical product path stays raw left/right cameras to metric field space, and stitched video is not the runtime truth surface.
backup_wiki_path: wiki/audit/decisions/ADR-0001-canonical-two-camera-batch-no-stitching.md
source_paths:
- product_pipeline/src/product_pipeline/run_game.py
- product_pipeline/src/product_pipeline/metric_projection.py
- product_pipeline/src/product_pipeline/field_map_export.py
---

# Canonical Two-Camera Batch With No Stitching

## What We Decided

Skillytics treats the two-camera batch pipeline in `product_pipeline/` as the canonical product path. The runtime truth surface is metric field space, not a stitched panorama.

## Why This Won

- direct per-camera projection into field meters is easier to reason about, validate, and debug than a stitched intermediate
- downstream fusion, minimap rendering, and analytics already operate in shared metric space
- stitched views add seam and warp risk without clearly improving geometry for the fixed-camera setup

## What We Rejected Or Kept Non-Canonical

- stitched video as the main runtime geometry surface
- reviving older stitching-heavy folders as if they were equal product branches
- replacing raw-camera calibration with stitched-space truth

## Consequences

- new product work should land in `product_pipeline/`
- minimap, support logic, and analytics should improve the current metric-space path rather than reopen stitched-runtime architecture
- stitched imagery is helper-only unless a future decision explicitly reopens it

## Evidence And Anchors

- [Canonical pipeline backup](../../../wiki/core/canonical-two-camera-pipeline.md)
- [Architecture backup](../../../wiki/core/architecture-and-finalized-approach.md)
- [Current run engine](../../../product_pipeline/src/product_pipeline/run_game.py)
- [Projection path](../../../product_pipeline/src/product_pipeline/metric_projection.py)

## Review Triggers

- reopen only if a future product intentionally adopts stitched video as the delivery and truth surface
- update this page if the canonical product inputs or the field-space ownership model changes materially
