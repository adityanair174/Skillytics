---
type: decision
title: Seeded Guidance Calibration Workflow
slug: brain/decisions/adr-0005-seeded-guidance-calibration-workflow
tags:
- skillytics
- brain
- decision
- process
- accepted
decision_id: ADR-0005
decision_type: process
decision_status: accepted
updated: 2026-04-20
summary: Calibration uses seeded guidance and validation instead of broad unguided clicking.
backup_wiki_path: wiki/audit/decisions/ADR-0005-seeded-guidance-calibration-workflow.md
source_paths:
- product_pipeline/src/product_pipeline/calibration_guidance.py
- product_pipeline/calibration/calibration_guidance.json
- product_pipeline/web/calibration_tool/index.html
---

# Seeded Guidance Calibration Workflow

## What We Decided

Cone-based calibration uses a trusted seed solve, projected guidance, and validation. The operating rule is fewer, higher-confidence points instead of more noisy points.

## Why This Won

- unguided clicking created identity ambiguity, especially in far-field and edge cases
- low RMSE alone was not enough when support coverage and point trust were weak
- guidance plus validation makes calibration a controlled workflow instead of raw click capture

## What We Rejected Or Deferred

- broad unguided clicking as the primary solve workflow
- "more points is always better" as a calibration heuristic
- promoting ambiguous lower-band points into production just because they were technically visible

## Consequences

- recommended cones and validation results matter more than total cone count
- calibration acceptance should consider support quality, not only reprojection RMSE
- future calibration changes should explain how they affect support coverage and operator trust

## Evidence And Anchors

- [Calibration backup explainer](../../../wiki/core/calibration.md)
- [Calibration evolution backup](../../../wiki/research/calibration-evolution.md)
- [Calibration guidance implementation](../../../product_pipeline/src/product_pipeline/calibration_guidance.py)
- [Calibration guidance artifact](../../../product_pipeline/calibration/calibration_guidance.json)

## Review Triggers

- reopen if Skillytics replaces cone-based guidance with a different calibration program
- update this page if validator thresholds or the operator workflow change materially
