---
title: Auto Audit Draft For Product + Decision Change
page_type: overview
status: local-only
updated: 2026-06-01
summary: Auto-generated audit draft for product, decision changes, pending review before promotion into the official record.
source_paths:
  - scripts/generate_wiki_audit_draft.py
  - product_pipeline/src/product_pipeline/wiki_audit_autodraft.py
  - wiki/maintenance/change-classification.md
artifact_paths:
---

# Auto Audit Draft For Product + Decision Change

## Current Truth

This note was auto-generated from `17a656e`. It is a draft helper, not an authoritative record. Promote only the reviewed parts into the official changelogs, ADRs, and knowledge pages.

## Classification

- change_kind: `product, decision`
- major_change: `true`
- requires_adr: `true`
- target_logs:
- [[wiki/audit/product-change-log]]

## Changed Paths

- [product_pipeline/PRODUCT_DECISIONS.md](../../product_pipeline/PRODUCT_DECISIONS.md)
- [product_pipeline/README.md](../../product_pipeline/README.md)
- [product_pipeline/configs/ball_track_v2.hybrid_moderate.json](../../product_pipeline/configs/ball_track_v2.hybrid_moderate.json)
- [product_pipeline/configs/launch.default.yaml](../../product_pipeline/configs/launch.default.yaml)
- [product_pipeline/configs/local/launch.local.example.yaml](../../product_pipeline/configs/local/launch.local.example.yaml)
- [product_pipeline/configs/pipeline.default.yaml](../../product_pipeline/configs/pipeline.default.yaml)
- [product_pipeline/scripts/diagnose_manual_review_pack.py](../../product_pipeline/scripts/diagnose_manual_review_pack.py)
- [product_pipeline/scripts/diagnose_runtime_support_coverage.py](../../product_pipeline/scripts/diagnose_runtime_support_coverage.py)
- [product_pipeline/scripts/fisheye_click_frame_visibility_diagnostic.py](../../product_pipeline/scripts/fisheye_click_frame_visibility_diagnostic.py)
- [product_pipeline/scripts/generate_fisheye_click_frames.py](../../product_pipeline/scripts/generate_fisheye_click_frames.py)
- [product_pipeline/scripts/manual_click_cones.py](../../product_pipeline/scripts/manual_click_cones.py)
- [product_pipeline/scripts/manual_click_qa.py](../../product_pipeline/scripts/manual_click_qa.py)
- [product_pipeline/scripts/manual_click_sequence.py](../../product_pipeline/scripts/manual_click_sequence.py)
- [product_pipeline/scripts/manual_click_sequence_qa.py](../../product_pipeline/scripts/manual_click_sequence_qa.py)
- [product_pipeline/scripts/manual_click_targeted_reclick_qa.py](../../product_pipeline/scripts/manual_click_targeted_reclick_qa.py)
- [product_pipeline/scripts/preview_point_sequence_world_map.py](../../product_pipeline/scripts/preview_point_sequence_world_map.py)
- [product_pipeline/scripts/stitch_cameras.py](../../product_pipeline/scripts/stitch_cameras.py)
- [product_pipeline/src/product_pipeline/ball_tracking.py](../../product_pipeline/src/product_pipeline/ball_tracking.py)
- [product_pipeline/src/product_pipeline/brain_writer.py](../../product_pipeline/src/product_pipeline/brain_writer.py)
- [product_pipeline/src/product_pipeline/field_map_export.py](../../product_pipeline/src/product_pipeline/field_map_export.py)
- [product_pipeline/src/product_pipeline/game_analytics.py](../../product_pipeline/src/product_pipeline/game_analytics.py)
- [product_pipeline/src/product_pipeline/launch_local.py](../../product_pipeline/src/product_pipeline/launch_local.py)
- [product_pipeline/src/product_pipeline/metric_projection.py](../../product_pipeline/src/product_pipeline/metric_projection.py)
- [product_pipeline/src/product_pipeline/overlay_export.py](../../product_pipeline/src/product_pipeline/overlay_export.py)
- [product_pipeline/src/product_pipeline/pipeline_constants.py](../../product_pipeline/src/product_pipeline/pipeline_constants.py)
- [product_pipeline/src/product_pipeline/projection_audit.py](../../product_pipeline/src/product_pipeline/projection_audit.py)
- [product_pipeline/src/product_pipeline/report_export.py](../../product_pipeline/src/product_pipeline/report_export.py)
- [product_pipeline/src/product_pipeline/run_game.py](../../product_pipeline/src/product_pipeline/run_game.py)
- [product_pipeline/src/product_pipeline/seed_thumbnails.py](../../product_pipeline/src/product_pipeline/seed_thumbnails.py)
- [product_pipeline/src/product_pipeline/team_detection.py](../../product_pipeline/src/product_pipeline/team_detection.py)
- [product_pipeline/tests/test_ball_tracking.py](../../product_pipeline/tests/test_ball_tracking.py)
- [product_pipeline/tests/test_brain_writer.py](../../product_pipeline/tests/test_brain_writer.py)
- [product_pipeline/tests/test_calibration_gate.py](../../product_pipeline/tests/test_calibration_gate.py)
- [product_pipeline/tests/test_e2e_smoke.py](../../product_pipeline/tests/test_e2e_smoke.py)
- [product_pipeline/tests/test_field_map_export.py](../../product_pipeline/tests/test_field_map_export.py)
- [product_pipeline/tests/test_field_positions_export.py](../../product_pipeline/tests/test_field_positions_export.py)
- [product_pipeline/tests/test_game_analytics.py](../../product_pipeline/tests/test_game_analytics.py)
- [product_pipeline/tests/test_launch_local.py](../../product_pipeline/tests/test_launch_local.py)
- [product_pipeline/tests/test_metric_projection.py](../../product_pipeline/tests/test_metric_projection.py)
- [product_pipeline/tests/test_projection_audit.py](../../product_pipeline/tests/test_projection_audit.py)
- [product_pipeline/tests/test_team_detection.py](../../product_pipeline/tests/test_team_detection.py)
- [scripts/install_wiki_audit_hooks.sh](../../scripts/install_wiki_audit_hooks.sh)
- [scripts/rerender_field_map.py](../../scripts/rerender_field_map.py)
- [scripts/sync_repo_memory.py](../../scripts/sync_repo_memory.py)
- [scripts/sync_repo_memory.sh](../../scripts/sync_repo_memory.sh)

## Suggested Knowledge Pages

- [[wiki/core/architecture-and-finalized-approach]]
- [[wiki/current-state]]
- [[wiki/audit/decision-register]]
- [[wiki/core/ball-tracker-and-game-analytics]]
- [[wiki/research/ball-tracker-program]]
- [[wiki/catalogs/models-and-weights]]
- [[wiki/core/canonical-two-camera-pipeline]]
- [[wiki/core/outputs-and-data-contract]]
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
