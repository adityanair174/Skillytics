---
title: ADR-0005 Seeded Guidance Calibration Workflow
page_type: decision
status: canonical
updated: 2026-04-06
summary: Skillytics uses seeded guidance and validation for cone-based calibration instead of broad unguided clicking.
decision_id: ADR-0005
decision_date: 2026-04-06
decision_type: process
decision_status: accepted
supersedes:
superseded_by:
related_pages:
  - wiki/core/calibration.md
  - wiki/research/calibration-evolution.md
  - wiki/current-state.md
source_paths:
  - product_pipeline/calibration/README.md
  - product_pipeline/src/product_pipeline/calibration_guidance.py
  - product_pipeline/web/calibration_tool/index.html
  - product_pipeline/tests/test_calibration_guidance.py
artifact_paths:
  - product_pipeline/calibration/calibration_guidance.json
  - product_pipeline/calibration/calibration_points.yaml
---

# ADR-0005 Seeded Guidance Calibration Workflow

## Context

Unguided cone clicking created ambiguity, especially in far-field views and edge cases where cone identity was difficult to trust.

## Decision

Calibration uses a trusted seed solve, projected guidance, and validation rather than asking users to click every visible cone. The operating rule is fewer, higher-confidence points instead of larger noisy point sets.

## Consequences

- calibration quality is treated as workflow and quality-control work, not just click capture
- recommended cones and validation results matter more than total cone count
- calibration changes that affect the solve philosophy should update both the calibration pages and this ADR

## Review Triggers

- revisit if Skillytics replaces cone-based guidance with a different calibration program
- update this ADR if the validator thresholds or recommended workflow change materially

## Read Next

- [[wiki/core/calibration]]
- [[wiki/research/calibration-evolution]]
- [[wiki/audit/product-change-log]]
