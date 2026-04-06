---
title: Skillytics Wiki
page_type: moc
status: canonical
updated: 2026-04-06
summary: Root map of the Skillytics internal wiki, organized for fast human and agent onboarding.
source_paths:
  - README.md
  - SKILLYTICS_PRODUCT_PIPELINE.skill.md
  - product_pipeline/README.md
  - product_pipeline/PRODUCT_DECISIONS.md
artifact_paths:
  - product_pipeline/calibration/calibration_points.yaml
  - output/smoke_test_10pt/run_manifest.json
source_urls:
  - https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f
  - https://github.com/agenticnotetaking/arscontexta
  - https://github.com/kevinrgu/autoagent
aliases:
  - Home
---

# Skillytics Wiki

This wiki is the knowledge layer above the repo. The repo itself remains the raw source of truth, but the pages here are written so a human or agent can understand the product, the experiments, the current defaults, and the local artifact landscape without rediscovering everything from scratch.

## First Read

1. [[agent-start-here]]
2. [[current-state]]
3. [[core/index|Core System]]
4. [[research/index|Research Memory]]
5. [[catalogs/index|Artifact Catalogs]]

## What This Vault Optimizes For

- fast answer to what Skillytics is building now
- clear separation between canonical product truth and historical experiments
- explicit inventories for local-only weights, datasets, GT packs, and run outputs
- enough context that a fresh agent can orient itself from the wiki before reading code

## Status Legend

- `canonical`: current product truth
- `frozen`: active baseline kept stable on purpose
- `candidate`: evaluated but not promoted
- `experimental`: active exploration lane
- `legacy`: old path kept for history
- `adjacent`: separate but still relevant line of work
- `local-only`: workspace artifact, not a stable repo interface

## Root Pages

- [[agent-start-here]]: shortest path for a new agent or engineer
- [[current-state]]: the current project state and active workspace signals
- [[glossary]]: fast definitions for recurring Skillytics terms

## Section Hubs

- [[core/index|Core System]]: the current product, architecture, pipeline, calibration, and contracts
- [[research/index|Research Memory]]: how the repo evolved and what experiments already taught us
- [[catalogs/index|Artifact Catalogs]]: weights, datasets, benchmarks, and local artifact trees
- [[maintenance/index|Maintenance]]: schema, update workflow, and wiki log

## Suggested Reading Paths

### If you need product context

Read [[agent-start-here]], then [[product-overview]], then [[architecture-and-finalized-approach]].

### If you need to run or debug the main system

Read [[canonical-two-camera-pipeline]], [[calibration]], [[outputs-and-data-contract]], and [[api-and-worker-flow]].

### If you need ball-tracker context

Read [[ball-tracker-and-game-analytics]], then [[ball-tracker-program]], then [[benchmarks-and-gt]] and [[models-and-weights]].

### If you need to understand local files and artifacts

Start at [[catalogs/index|Artifact Catalogs]], then open [[repo-map]], [[models-and-weights]], and [[local-artifact-index]].

### If you need to update this wiki

Read [[maintenance/wiki-maintainer-schema]] and [[maintenance/wiki-update-playbook]] before editing.

## Source Anchors

- [../README.md](../README.md)
- [../SKILLYTICS_PRODUCT_PIPELINE.skill.md](../SKILLYTICS_PRODUCT_PIPELINE.skill.md)
- [../product_pipeline/README.md](../product_pipeline/README.md)
- [../product_pipeline/PRODUCT_DECISIONS.md](../product_pipeline/PRODUCT_DECISIONS.md)
