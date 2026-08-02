---
title: Auto Audit Draft For Product + Infra Change
page_type: overview
status: local-only
updated: 2026-08-02
summary: Auto-generated audit draft for product, infra changes, pending review before promotion into the official record.
source_paths:
  - scripts/generate_wiki_audit_draft.py
  - product_pipeline/src/product_pipeline/wiki_audit_autodraft.py
  - wiki/maintenance/change-classification.md
artifact_paths:
---

# Auto Audit Draft For Product + Infra Change

## Current Truth

This note was auto-generated from `a8fb83e`. It is a draft helper, not an authoritative record. Promote only the reviewed parts into the official changelogs, ADRs, and knowledge pages.

## Classification

- change_kind: `product, infra`
- major_change: `true`
- requires_adr: `false`
- target_logs:
- [[wiki/audit/product-change-log]]
- [[wiki/audit/infra-change-log]]

## Changed Paths

- [product_pipeline/README.md](../../product_pipeline/README.md)
- [product_pipeline/calibration/README.md](../../product_pipeline/calibration/README.md)
- [product_pipeline/configs/profiles/README.md](../../product_pipeline/configs/profiles/README.md)
- [product_pipeline/docs/openapi.examples.yaml](../../product_pipeline/docs/openapi.examples.yaml)
- [product_pipeline/src/product_pipeline/api_service.py](../../product_pipeline/src/product_pipeline/api_service.py)
- [product_pipeline/src/product_pipeline/artifact_access.py](../../product_pipeline/src/product_pipeline/artifact_access.py)
- [product_pipeline/src/product_pipeline/calibration_evidence.py](../../product_pipeline/src/product_pipeline/calibration_evidence.py)
- [product_pipeline/src/product_pipeline/launch_local.py](../../product_pipeline/src/product_pipeline/launch_local.py)
- [product_pipeline/src/product_pipeline/report_export.py](../../product_pipeline/src/product_pipeline/report_export.py)
- [product_pipeline/src/product_pipeline/run_game.py](../../product_pipeline/src/product_pipeline/run_game.py)
- [product_pipeline/tests/test_api_service.py](../../product_pipeline/tests/test_api_service.py)
- [product_pipeline/tests/test_calibration_evidence.py](../../product_pipeline/tests/test_calibration_evidence.py)
- [product_pipeline/tests/test_launch_local.py](../../product_pipeline/tests/test_launch_local.py)
- [product_pipeline/tests/test_report_export.py](../../product_pipeline/tests/test_report_export.py)
- [product_pipeline/web/frontend_reference/README.md](../../product_pipeline/web/frontend_reference/README.md)
- [scripts/rerun_team_identification.py](../../scripts/rerun_team_identification.py)
- [wiki/core/outputs-and-data-contract.md](../../wiki/core/outputs-and-data-contract.md)

## Suggested Knowledge Pages

- [[wiki/core/calibration]]
- [[wiki/research/calibration-evolution]]
- [[wiki/current-state]]
- [[wiki/core/api-and-worker-flow]]
- [[wiki/core/outputs-and-data-contract]]
- [[wiki/core/canonical-two-camera-pipeline]]
- [[wiki/audit/index]]

## Suggested Audit Actions

- review the changed paths and refine the actual summary before copying anything into the official record
- append a reviewed entry to the correct changelog(s)
- ADR likely not required unless this change resets a locked default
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
