---
title: Auto Audit Draft For Product Change
page_type: overview
status: local-only
updated: 2026-07-06
summary: Auto-generated audit draft for product changes, pending review before promotion into the official record.
source_paths:
  - scripts/generate_wiki_audit_draft.py
  - product_pipeline/src/product_pipeline/wiki_audit_autodraft.py
  - wiki/maintenance/change-classification.md
artifact_paths:
---

# Auto Audit Draft For Product Change

## Current Truth

This note was auto-generated from `ORIG_HEAD`. It is a draft helper, not an authoritative record. Promote only the reviewed parts into the official changelogs, ADRs, and knowledge pages.

## Classification

- change_kind: `product`
- major_change: `true`
- requires_adr: `false`
- target_logs:
- [[wiki/audit/product-change-log]]

## Changed Paths

- [brain/concepts/benchmark-history.md](../../brain/concepts/benchmark-history.md)
- [brain/concepts/calibration-history.md](../../brain/concepts/calibration-history.md)
- [brain/concepts/model-history.md](../../brain/concepts/model-history.md)
- [brain/concepts/wiki/core-team-identification.md](../../brain/concepts/wiki/core-team-identification.md)
- [brain/concepts/wiki/current-state.md](../../brain/concepts/wiki/current-state.md)
- [brain/index.md](../../brain/index.md)
- [brain/log.md](../../brain/log.md)
- [brain/sources/pipeline-runs/game4_10s_reid_validation.md](../../brain/sources/pipeline-runs/game4_10s_reid_validation.md)
- [brain/sources/pipeline-runs/game4_prokick_90s_bridged_phase2i.md](../../brain/sources/pipeline-runs/game4_prokick_90s_bridged_phase2i.md)
- [brain/sources/pipeline-runs/game4_prokick_90s_production.md](../../brain/sources/pipeline-runs/game4_prokick_90s_production.md)
- [brain/sources/pipeline-runs/game4_prokick_90s_production_v2.md](../../brain/sources/pipeline-runs/game4_prokick_90s_production_v2.md)
- [brain/sources/pipeline-runs/game4_prokick_90s_production_v3.md](../../brain/sources/pipeline-runs/game4_prokick_90s_production_v3.md)
- [brain/sources/pipeline-runs/game4_prokick_90s_reid.md](../../brain/sources/pipeline-runs/game4_prokick_90s_reid.md)
- [product_pipeline/configs/pipeline.default.yaml](../../product_pipeline/configs/pipeline.default.yaml)
- [product_pipeline/src/product_pipeline/associate_global_reid.py](../../product_pipeline/src/product_pipeline/associate_global_reid.py)
- [product_pipeline/src/product_pipeline/field_map_export.py](../../product_pipeline/src/product_pipeline/field_map_export.py)
- [product_pipeline/src/product_pipeline/goalkeeper_schedule.py](../../product_pipeline/src/product_pipeline/goalkeeper_schedule.py)
- [product_pipeline/src/product_pipeline/report_export.py](../../product_pipeline/src/product_pipeline/report_export.py)
- [product_pipeline/src/product_pipeline/run_game.py](../../product_pipeline/src/product_pipeline/run_game.py)
- [product_pipeline/src/product_pipeline/team_detection.py](../../product_pipeline/src/product_pipeline/team_detection.py)
- [product_pipeline/tests/test_associate_global_reid.py](../../product_pipeline/tests/test_associate_global_reid.py)
- [product_pipeline/tests/test_brain_writer.py](../../product_pipeline/tests/test_brain_writer.py)
- [product_pipeline/tests/test_field_map_export.py](../../product_pipeline/tests/test_field_map_export.py)
- [product_pipeline/tests/test_goalkeeper_schedule.py](../../product_pipeline/tests/test_goalkeeper_schedule.py)
- [product_pipeline/tests/test_run_game_team_labels.py](../../product_pipeline/tests/test_run_game_team_labels.py)
- [product_pipeline/tests/test_team_detection.py](../../product_pipeline/tests/test_team_detection.py)
- [scripts/migrate_team_seeds.py](../../scripts/migrate_team_seeds.py)
- [scripts/rerun_team_identification.py](../../scripts/rerun_team_identification.py)
- [wiki/audit/drafts/2026-07-05-25cda058-product-ee517c4e.md](../../wiki/audit/drafts/2026-07-05-25cda058-product-ee517c4e.md)
- [wiki/audit/drafts/2026-07-05-c11da397-product-9dcb8394.md](../../wiki/audit/drafts/2026-07-05-c11da397-product-9dcb8394.md)
- [wiki/audit/drafts/2026-07-05-c8daaab4-product-b5480624.md](../../wiki/audit/drafts/2026-07-05-c8daaab4-product-b5480624.md)
- [wiki/audit/drafts/2026-07-06-cd829d4-product-e0d1ee05.md](../../wiki/audit/drafts/2026-07-06-cd829d4-product-e0d1ee05.md)
- [wiki/audit/product-change-log.md](../../wiki/audit/product-change-log.md)
- [wiki/core/team-identification.md](../../wiki/core/team-identification.md)
- [wiki/current-state.md](../../wiki/current-state.md)

## Suggested Knowledge Pages

- [[wiki/core/canonical-two-camera-pipeline]]
- [[wiki/core/outputs-and-data-contract]]
- [[wiki/current-state]]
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
