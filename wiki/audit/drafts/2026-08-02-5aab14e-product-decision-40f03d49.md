---
title: Auto Audit Draft For Product + Decision Change
page_type: overview
status: local-only
updated: 2026-08-02
summary: Auto-generated audit draft for product, decision changes, pending review before promotion into the official record.
source_paths:
  - scripts/generate_wiki_audit_draft.py
  - product_pipeline/src/product_pipeline/wiki_audit_autodraft.py
  - wiki/maintenance/change-classification.md
artifact_paths:
---

# Auto Audit Draft For Product + Decision Change

## Current Truth

This note was auto-generated from `5aab14e`. It is a draft helper, not an authoritative record. Promote only the reviewed parts into the official changelogs, ADRs, and knowledge pages.

## Classification

- change_kind: `product, decision`
- major_change: `true`
- requires_adr: `true`
- target_logs:
- [[wiki/audit/product-change-log]]

## Changed Paths

- [product_pipeline/PRODUCT_DECISIONS.md](../../product_pipeline/PRODUCT_DECISIONS.md)
- [product_pipeline/README.md](../../product_pipeline/README.md)
- [product_pipeline/calibration/CALIBRATION_AUDIT_WORKFLOW.md](../../product_pipeline/calibration/CALIBRATION_AUDIT_WORKFLOW.md)
- [product_pipeline/calibration/CALIBRATION_BASELINE_DECISION.md](../../product_pipeline/calibration/CALIBRATION_BASELINE_DECISION.md)
- [product_pipeline/calibration/CALIBRATION_CURRENT_STATUS.md](../../product_pipeline/calibration/CALIBRATION_CURRENT_STATUS.md)
- [product_pipeline/calibration/README.md](../../product_pipeline/calibration/README.md)
- [product_pipeline/calibration/calibration_b_fisheye_10pt_notes.md](../../product_pipeline/calibration/calibration_b_fisheye_10pt_notes.md)
- [product_pipeline/configs/profiles/README.md](../../product_pipeline/configs/profiles/README.md)

## Suggested Knowledge Pages

- [[wiki/core/architecture-and-finalized-approach]]
- [[wiki/current-state]]
- [[wiki/audit/decision-register]]
- [[wiki/core/calibration]]
- [[wiki/research/calibration-evolution]]
- [[wiki/audit/index]]

## Suggested Audit Actions

- review the changed paths and refine the actual summary before copying anything into the official record
- append a reviewed entry to the correct changelog(s)
- write or update an ADR under [[wiki/audit/decisions]]
- update [[wiki/current-state]] if the active truth changed
- run `python3 scripts/verify_wiki_audit.py --base-ref HEAD`

## Suggested Changelog Seed

- summary seed: replace this with a reviewed one-sentence explanation of what materially changed
- affected areas seed: start from the suggested knowledge pages above
- evidence seed: use the changed paths list above and add the strongest code, docs, or artifact anchors

## Review Checklist

- confirm the change is actually major
- confirm whether it is product, infra, or both
- confirm whether a new ADR is required
- remove any incorrect suggested pages before promoting the update

## Read Next

- [[wiki/audit/index]]
- [[wiki/maintenance/change-classification]]
- [[wiki/maintenance/definition-of-done]]
