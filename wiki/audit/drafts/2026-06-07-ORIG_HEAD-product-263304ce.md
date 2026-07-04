---
title: Auto Audit Draft For Product Change
page_type: overview
status: local-only
updated: 2026-06-07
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
- [brain/index.md](../../brain/index.md)
- [brain/log.md](../../brain/log.md)
- [brain/sources/pipeline-runs/game4_30s_ball_b_v2.md](../../brain/sources/pipeline-runs/game4_30s_ball_b_v2.md)
- [brain/sources/pipeline-runs/game4_b_validation.md](../../brain/sources/pipeline-runs/game4_b_validation.md)
- [brain/sources/pipeline-runs/smoke_30s.md](../../brain/sources/pipeline-runs/smoke_30s.md)
- [brain/sources/pipeline-runs/smoke_30s_fused.md](../../brain/sources/pipeline-runs/smoke_30s_fused.md)
- [brain/sources/pipeline-runs/smoke_30s_left_only.md](../../brain/sources/pipeline-runs/smoke_30s_left_only.md)
- [brain/sources/pipeline-runs/smoke_30s_left_only_v2.md](../../brain/sources/pipeline-runs/smoke_30s_left_only_v2.md)
- [brain/sources/pipeline-runs/smoke_30s_support_aware.md](../../brain/sources/pipeline-runs/smoke_30s_support_aware.md)
- [brain/sources/pipeline-runs/smoke_30s_undistorted.md](../../brain/sources/pipeline-runs/smoke_30s_undistorted.md)
- [product_pipeline/calibration/CHECKERBOARD_CALIBRATION_PROTOCOL.md](../../product_pipeline/calibration/CHECKERBOARD_CALIBRATION_PROTOCOL.md)
- [product_pipeline/calibration/DENSE_GRID_DIAGNOSIS.md](../../product_pipeline/calibration/DENSE_GRID_DIAGNOSIS.md)
- [product_pipeline/calibration/grid_clicks_left.json](../../product_pipeline/calibration/grid_clicks_left.json)
- [product_pipeline/calibration/grid_clicks_right.json](../../product_pipeline/calibration/grid_clicks_right.json)
- [product_pipeline/calibration/pgrid_clicks_left.json](../../product_pipeline/calibration/pgrid_clicks_left.json)
- [product_pipeline/calibration/pgrid_cones_left.json](../../product_pipeline/calibration/pgrid_cones_left.json)
- [product_pipeline/calibration/pgrid_cones_left_review.png](../../product_pipeline/calibration/pgrid_cones_left_review.png)
- [product_pipeline/calibration/pgrid_cones_right.json](../../product_pipeline/calibration/pgrid_cones_right.json)
- [product_pipeline/calibration/pgrid_cones_right_review.png](../../product_pipeline/calibration/pgrid_cones_right_review.png)
- [product_pipeline/calibration/pgrid_preview_left.png](../../product_pipeline/calibration/pgrid_preview_left.png)
- [product_pipeline/calibration/pgrid_preview_right.png](../../product_pipeline/calibration/pgrid_preview_right.png)
- [product_pipeline/src/product_pipeline/field_map_export.py](../../product_pipeline/src/product_pipeline/field_map_export.py)
- [product_pipeline/src/product_pipeline/run_game.py](../../product_pipeline/src/product_pipeline/run_game.py)
- [product_pipeline/tests/test_e2e_smoke.py](../../product_pipeline/tests/test_e2e_smoke.py)
- [product_pipeline/tests/test_field_map_smoothing.py](../../product_pipeline/tests/test_field_map_smoothing.py)
- [scripts/click_grid.py](../../scripts/click_grid.py)
- [scripts/click_pgrid_anchors.py](../../scripts/click_pgrid_anchors.py)
- [scripts/detect_cones.py](../../scripts/detect_cones.py)
- [scripts/diagnose_minimap_smoothness.py](../../scripts/diagnose_minimap_smoothness.py)
- [scripts/process_checkerboard_calibration.py](../../scripts/process_checkerboard_calibration.py)
- [wiki/audit/drafts/2026-06-07-164c53ab-product-d5e941b6.md](../../wiki/audit/drafts/2026-06-07-164c53ab-product-d5e941b6.md)
- [wiki/audit/drafts/2026-06-07-76b6bf84-product-010f0058.md](../../wiki/audit/drafts/2026-06-07-76b6bf84-product-010f0058.md)

## Suggested Knowledge Pages

- [[wiki/core/calibration]]
- [[wiki/research/calibration-evolution]]
- [[wiki/current-state]]
- [[wiki/core/canonical-two-camera-pipeline]]
- [[wiki/core/outputs-and-data-contract]]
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
