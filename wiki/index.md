---
title: Skillytics Wiki
page_type: index
status: canonical
updated: 2026-04-05
source_paths:
  - README.md
  - product_pipeline/README.md
  - product_pipeline/PRODUCT_DECISIONS.md
source_urls:
  - https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f
---

# Skillytics Wiki

This wiki is the synthesized knowledge layer for the Skillytics repo. The raw source of truth is the codebase and its existing docs; the pages in `wiki/` compile that material into a canonical-first map that is easier for humans and future agents to navigate.

## Vault Model

- Raw sources: repo files outside `wiki/`, including code, tests, scripts, configs, and existing READMEs.
- Wiki pages: the markdown notes in `wiki/`, written to explain the system rather than mirror every file.
- Schema: [[wiki-maintainer-schema]], which defines how the wiki should be updated and kept consistent over time.

## Current Worldview

- `product_pipeline/` is the canonical product workspace.
- The main product is a two-camera batch football analytics pipeline with no stitching.
- The canonical detection/tracking stack is RF-DETR + ByteTrack per camera.
- Global player identity is resolved in shared field coordinates after per-camera tracking.
- Distance is computed in meters on the field plane, with calibration gating and trajectory cleanup before accumulation.
- The single-camera ball tracker is a separate evaluation lane, not the main product entrypoint.

## Reading Order

1. Start with [[product-overview]] for the system story.
2. Read [[repo-map]] to understand which parts of the repo are canonical, adjacent, or historical.
3. Use [[canonical-two-camera-pipeline]], [[calibration]], [[outputs-and-data-contract]], and [[api-and-worker-flow]] for execution details.
4. Use [[ball-tracker-baseline-and-gt]] when the work is specifically about ball tracking or GT evaluation.
5. Read [[legacy-and-adjacent-r-and-d]] before reviving older folders or experiments.
6. Read [[wiki-maintainer-schema]] before updating the wiki.

## Page Index

### Core System

- [[product-overview]]: product intent, canonical defaults, and the main system boundaries.
- [[repo-map]]: top-level directory map with canonical vs legacy labels.
- [[canonical-two-camera-pipeline]]: the end-to-end `run_game` batch flow.
- [[calibration]]: manual field-plane calibration workflow and constraints.
- [[outputs-and-data-contract]]: the artifact bundle, manifest semantics, and data interfaces.

### Operations

- [[api-and-worker-flow]]: thin backend, S3/SQS job flow, and worker lifecycle.
- [[ball-tracker-baseline-and-gt]]: frozen `hybrid_moderate` baseline, benchmark flow, and GT workflow.

### Context

- [[legacy-and-adjacent-r-and-d]]: older pipelines, notebooks, datasets, and adjacent systems.

### Maintenance

- [[wiki-maintainer-schema]]: page types, frontmatter, update workflow, and lint checklist.
- [[log]]: append-only record of major wiki updates.

## Source Anchors

- [../README.md](../README.md)
- [../product_pipeline/README.md](../product_pipeline/README.md)
- [../product_pipeline/PRODUCT_DECISIONS.md](../product_pipeline/PRODUCT_DECISIONS.md)

