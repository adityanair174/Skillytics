---
title: ADR-0001 Canonical Two-Camera Batch With No Stitching
page_type: decision
status: canonical
updated: 2026-04-06
summary: Skillytics treats the two-camera batch field-space pipeline as the canonical product path and excludes stitching from the default delivery path.
decision_id: ADR-0001
decision_date: 2026-04-06
decision_type: product
decision_status: accepted
supersedes:
superseded_by:
related_pages:
  - wiki/core/product-overview.md
  - wiki/core/architecture-and-finalized-approach.md
  - wiki/core/canonical-two-camera-pipeline.md
source_paths:
  - product_pipeline/PRODUCT_DECISIONS.md
  - product_pipeline/README.md
  - product_pipeline/src/product_pipeline/run_game.py
artifact_paths:
---

# ADR-0001 Canonical Two-Camera Batch With No Stitching

## Context

The repo still contains older stitching systems and legacy cross-camera tooling. Without an explicit decision record, those surviving folders look like parallel product options.

## Decision

Skillytics treats the two-camera batch pipeline in `product_pipeline/` as the canonical product path. The product takes left and right match videos, calibrates them into shared field coordinates, tracks players in metric space, and exports artifact bundles. Stitching is explicitly out of scope for default delivery.

## Consequences

- new product work should land in `product_pipeline/`
- older stitching code remains historical context, not an active product branch
- agents should read the current product pages before reviving legacy folders

## Review Triggers

- revisit only if the product intentionally reopens stitched video as the delivery surface
- update this ADR if canonical product inputs or scope boundaries materially change

## Read Next

- [[wiki/core/product-overview]]
- [[wiki/core/architecture-and-finalized-approach]]
- [[wiki/research/rejected-and-superseded-approaches]]
