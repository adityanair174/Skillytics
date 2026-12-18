---
title: Decision Register
page_type: log
status: canonical
updated: 2026-12-18
summary: Master register of major Skillytics decisions and their current status.
source_paths:
  - wiki/audit/decisions/ADR-0001-canonical-two-camera-batch-no-stitching.md
  - wiki/audit/decisions/ADR-0002-thin-s3-api-sqs-worker-backend.md
  - wiki/audit/decisions/ADR-0003-frozen-hybrid-moderate-ball-baseline.md
  - wiki/audit/decisions/ADR-0004-paired-benchmark-v2-benchmark-of-record.md
  - wiki/audit/decisions/ADR-0005-seeded-guidance-calibration-workflow.md
  - wiki/audit/decisions/ADR-0006-review-gated-auto-audit-drafts.md
  - wiki/audit/decisions/ADR-0007-validated-opt-in-reid-recipe.md
  - wiki/audit/decisions/ADR-0008-per-game-pose-check-and-corrected-pose-inheritance.md
  - wiki/audit/decisions/ADR-0009-practice-sessions-and-off-pitch-support.md
  - wiki/audit/decisions/ADR-0010-ball-static-spots-and-pitch-filter-default.md
---

# Decision Register

## What This Page Answers

This page answers which decisions currently govern Skillytics and where their durable records live.

## Accepted Current Decisions

| ID | Title | Type | Status | Record |
| --- | --- | --- | --- | --- |
| ADR-0001 | Canonical two-camera batch with no stitching | `product` | `accepted` | [[wiki/audit/decisions/ADR-0001-canonical-two-camera-batch-no-stitching]] |
| ADR-0002 | Thin S3 -> API -> SQS -> worker backend | `infra` | `accepted` | [[wiki/audit/decisions/ADR-0002-thin-s3-api-sqs-worker-backend]] |
| ADR-0003 | Frozen `hybrid_moderate` ball-tracker baseline | `model` | `accepted` | [[wiki/audit/decisions/ADR-0003-frozen-hybrid-moderate-ball-baseline]] |
| ADR-0004 | `paired_benchmark_v2` as benchmark of record | `benchmark` | `accepted` | [[wiki/audit/decisions/ADR-0004-paired-benchmark-v2-benchmark-of-record]] |
| ADR-0005 | Seeded-guidance calibration workflow | `process` | `accepted` | [[wiki/audit/decisions/ADR-0005-seeded-guidance-calibration-workflow]] |
| ADR-0006 | Review-gated auto audit drafts | `process` | `accepted` | [[wiki/audit/decisions/ADR-0006-review-gated-auto-audit-drafts]] |
| ADR-0007 | Validated opt-in ReID recipe | `model` | `accepted` | [[wiki/audit/decisions/ADR-0007-validated-opt-in-reid-recipe]] |
| ADR-0008 | Per-game pose check and corrected-pose inheritance | `calibration` | `accepted` | [[wiki/audit/decisions/ADR-0008-per-game-pose-check-and-corrected-pose-inheritance]] |
| ADR-0009 | Practice sessions and off-pitch projection support | `product` | `accepted` | [[wiki/audit/decisions/ADR-0009-practice-sessions-and-off-pitch-support]] |
| ADR-0010 | Ball tracker default with learned static spots and a pitch filter | `model` | `accepted` | [[wiki/audit/decisions/ADR-0010-ball-static-spots-and-pitch-filter-default]] |
| ADR-0011 | Touches from the touch classifier; team possession directional | `model` | `accepted` | [[wiki/audit/decisions/ADR-0011-touch-classifier-and-directional-possession]] |
| ADR-0012 | Ball tracker V3 on the pilot grounds, by the owner's decision against its gates | `model` | `accepted` | [[wiki/audit/decisions/ADR-0012-ball-tracker-v3-on-the-pilot-grounds]] |

## Superseded Or Rejected Decisions

No formal ADRs are marked `superseded` or `rejected` yet. Historical non-canonical approaches are still documented in [[wiki/research/rejected-and-superseded-approaches]].

## How To Use This Register

- read the ADR page before changing a locked default
- update this register when a decision is accepted, superseded, rejected, or drafted
- do not treat changelog entries as a substitute for ADRs when the change materially resets project truth

## Read Next

- [[wiki/audit/product-change-log]]
- [[wiki/audit/infra-change-log]]
- [[wiki/research/rejected-and-superseded-approaches]]
