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

This note was auto-generated from `ORIG_HEAD`. It is a draft helper, not an authoritative record. Promote only the reviewed parts into the official changelogs, ADRs, and knowledge pages.

## Classification

- change_kind: `product, decision`
- major_change: `true`
- requires_adr: `true`
- target_logs:
- [[wiki/audit/product-change-log]]

## Changed Paths

- [.gitignore](../../.gitignore)
- [README.md](../../README.md)
- [brain/RESOLVER.md](../../brain/RESOLVER.md)
- [brain/concepts/benchmark-history.md](../../brain/concepts/benchmark-history.md)
- [brain/concepts/calibration-history.md](../../brain/concepts/calibration-history.md)
- [brain/concepts/model-history.md](../../brain/concepts/model-history.md)
- [brain/concepts/wiki/core-architecture-and-finalized-approach.md](../../brain/concepts/wiki/core-architecture-and-finalized-approach.md)
- [brain/concepts/wiki/core-calibration.md](../../brain/concepts/wiki/core-calibration.md)
- [brain/concepts/wiki/core-canonical-two-camera-pipeline.md](../../brain/concepts/wiki/core-canonical-two-camera-pipeline.md)
- [brain/concepts/wiki/core-outputs-and-data-contract.md](../../brain/concepts/wiki/core-outputs-and-data-contract.md)
- [brain/concepts/wiki/core-team-identification.md](../../brain/concepts/wiki/core-team-identification.md)
- [brain/concepts/wiki/current-state.md](../../brain/concepts/wiki/current-state.md)
- [brain/decisions/ADR-0001-canonical-two-camera-batch-no-stitching.md](../../brain/decisions/ADR-0001-canonical-two-camera-batch-no-stitching.md)
- [brain/decisions/ADR-0002-thin-s3-api-sqs-worker-backend.md](../../brain/decisions/ADR-0002-thin-s3-api-sqs-worker-backend.md)
- [brain/decisions/ADR-0003-frozen-hybrid-moderate-ball-baseline.md](../../brain/decisions/ADR-0003-frozen-hybrid-moderate-ball-baseline.md)
- [brain/decisions/ADR-0004-paired-benchmark-v2-benchmark-of-record.md](../../brain/decisions/ADR-0004-paired-benchmark-v2-benchmark-of-record.md)
- [brain/decisions/ADR-0005-seeded-guidance-calibration-workflow.md](../../brain/decisions/ADR-0005-seeded-guidance-calibration-workflow.md)
- [brain/decisions/ADR-0006-review-gated-auto-audit-drafts.md](../../brain/decisions/ADR-0006-review-gated-auto-audit-drafts.md)
- [brain/decisions/DEC-2026-04-17-seeded-team-identification-v1.md](../../brain/decisions/DEC-2026-04-17-seeded-team-identification-v1.md)
- [brain/decisions/DEC-2026-04-20-brain-first-decision-memory.md](../../brain/decisions/DEC-2026-04-20-brain-first-decision-memory.md)
- [brain/decisions/index.md](../../brain/decisions/index.md)
- [brain/index.md](../../brain/index.md)
- [brain/log.md](../../brain/log.md)
- [brain/schema.md](../../brain/schema.md)
- [brain/sources/pipeline-runs/10pt.md](../../brain/sources/pipeline-runs/10pt.md)
- [brain/sources/pipeline-runs/8pt.md](../../brain/sources/pipeline-runs/8pt.md)
- [brain/sources/pipeline-runs/candidate_fisheye_runtime_support_baseline_8pt_20260601_011613.md](../../brain/sources/pipeline-runs/candidate_fisheye_runtime_support_baseline_8pt_20260601_011613.md)
- [brain/sources/pipeline-runs/candidate_fisheye_runtime_support_baseline_8pt_20260601_011730.md](../../brain/sources/pipeline-runs/candidate_fisheye_runtime_support_baseline_8pt_20260601_011730.md)
- [brain/sources/pipeline-runs/candidate_fisheye_runtime_support_shared9_20260601_011613.md](../../brain/sources/pipeline-runs/candidate_fisheye_runtime_support_shared9_20260601_011613.md)
- [brain/sources/pipeline-runs/candidate_fisheye_runtime_support_shared9_20260601_011730.md](../../brain/sources/pipeline-runs/candidate_fisheye_runtime_support_shared9_20260601_011730.md)
- [brain/sources/pipeline-runs/game4_prokick_90s.md](../../brain/sources/pipeline-runs/game4_prokick_90s.md)
- [docs/agent-playbooks/cv-experiment-runbook.md](../../docs/agent-playbooks/cv-experiment-runbook.md)
- [docs/agent-playbooks/minimap-projection-debug.md](../../docs/agent-playbooks/minimap-projection-debug.md)
- [docs/agent-playbooks/profile-soul-migration-notes.md](../../docs/agent-playbooks/profile-soul-migration-notes.md)
- [docs/agent-playbooks/repo-mapping.md](../../docs/agent-playbooks/repo-mapping.md)
- [product_pipeline/PRODUCT_DECISIONS.md](../../product_pipeline/PRODUCT_DECISIONS.md)
- [product_pipeline/README.md](../../product_pipeline/README.md)
- [product_pipeline/calibration/README.md](../../product_pipeline/calibration/README.md)
- [product_pipeline/calibration/calibration_fisheye_candidate_visible_points_only.yaml](../../product_pipeline/calibration/calibration_fisheye_candidate_visible_points_only.yaml)
- [product_pipeline/calibration/generated_lower_anchor_guides/calibration_candidate_8pt_plus_detected_C12.solution.json](../../product_pipeline/calibration/generated_lower_anchor_guides/calibration_candidate_8pt_plus_detected_C12.solution.json)
- [product_pipeline/calibration/generated_lower_anchor_guides/calibration_candidate_8pt_plus_detected_C12.yaml](../../product_pipeline/calibration/generated_lower_anchor_guides/calibration_candidate_8pt_plus_detected_C12.yaml)
- [product_pipeline/calibration/generated_lower_anchor_guides/calibration_candidate_8pt_plus_detected_C12_C16.solution.json](../../product_pipeline/calibration/generated_lower_anchor_guides/calibration_candidate_8pt_plus_detected_C12_C16.solution.json)
- [product_pipeline/calibration/generated_lower_anchor_guides/calibration_candidate_8pt_plus_detected_C12_C16.yaml](../../product_pipeline/calibration/generated_lower_anchor_guides/calibration_candidate_8pt_plus_detected_C12_C16.yaml)
- [product_pipeline/calibration/generated_lower_anchor_guides/calibration_candidate_8pt_plus_detected_C16.solution.json](../../product_pipeline/calibration/generated_lower_anchor_guides/calibration_candidate_8pt_plus_detected_C16.solution.json)
- [product_pipeline/calibration/generated_lower_anchor_guides/calibration_candidate_8pt_plus_detected_C16.yaml](../../product_pipeline/calibration/generated_lower_anchor_guides/calibration_candidate_8pt_plus_detected_C16.yaml)
- [product_pipeline/calibration/generated_lower_anchor_guides/detected_lower_anchor_candidates.json](../../product_pipeline/calibration/generated_lower_anchor_guides/detected_lower_anchor_candidates.json)
- [product_pipeline/calibration/generated_lower_anchor_guides/detected_lower_candidate_runtime_support_compare.json](../../product_pipeline/calibration/generated_lower_anchor_guides/detected_lower_candidate_runtime_support_compare.json)
- [product_pipeline/calibration/generated_lower_anchor_guides/paired_C12_C16_truth_payload.yaml](../../product_pipeline/calibration/generated_lower_anchor_guides/paired_C12_C16_truth_payload.yaml)
- [product_pipeline/calibration/generated_lower_anchor_guides/paired_C12_C16_truth_payload_fisheye_space.yaml](../../product_pipeline/calibration/generated_lower_anchor_guides/paired_C12_C16_truth_payload_fisheye_space.yaml)
- [product_pipeline/calibration/generated_lower_anchor_guides/predicted_lower_anchor_clicks.json](../../product_pipeline/calibration/generated_lower_anchor_guides/predicted_lower_anchor_clicks.json)
- [product_pipeline/calibration/lower_band_truth_pack_filled.yaml](../../product_pipeline/calibration/lower_band_truth_pack_filled.yaml)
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
- [website/index.html](../../website/index.html)
- [website/package-lock.json](../../website/package-lock.json)
- [website/package.json](../../website/package.json)
- [website/public/assets/data/showcase-data.js](../../website/public/assets/data/showcase-data.js)
- [website/public/assets/media/field_map_baseline_vs_undistorted.png](../../website/public/assets/media/field_map_baseline_vs_undistorted.png)
- [website/public/assets/media/field_map_overlay_0150.jpg](../../website/public/assets/media/field_map_overlay_0150.jpg)
- [website/public/assets/media/field_map_overlay_0300.jpg](../../website/public/assets/media/field_map_overlay_0300.jpg)
- [website/public/assets/media/field_map_overlay_0750.jpg](../../website/public/assets/media/field_map_overlay_0750.jpg)
- [website/public/assets/media/global_overlay_0150.jpg](../../website/public/assets/media/global_overlay_0150.jpg)
- [website/public/assets/media/global_overlay_0300.jpg](../../website/public/assets/media/global_overlay_0300.jpg)
- [website/public/assets/media/global_overlay_0750.jpg](../../website/public/assets/media/global_overlay_0750.jpg)
- [website/public/assets/media/global_overlay_baseline_vs_undistorted.png](../../website/public/assets/media/global_overlay_baseline_vs_undistorted.png)
- [website/public/assets/media/new_overlay_frame_300.png](../../website/public/assets/media/new_overlay_frame_300.png)
- [website/public/assets/media/old_overlay_frame_300.png](../../website/public/assets/media/old_overlay_frame_300.png)
- [website/vite.config.js](../../website/vite.config.js)
- [wiki/agent-start-here.md](../../wiki/agent-start-here.md)
- [wiki/audit/drafts/2026-04-13-391d610-product-0dd98a58.md](../../wiki/audit/drafts/2026-04-13-391d610-product-0dd98a58.md)
- [wiki/audit/drafts/2026-05-15-140c137-product-0d774285.md](../../wiki/audit/drafts/2026-05-15-140c137-product-0d774285.md)
- [wiki/audit/drafts/2026-05-15-17a5534-product-9759c087.md](../../wiki/audit/drafts/2026-05-15-17a5534-product-9759c087.md)
- [wiki/audit/drafts/2026-05-15-87b93b1-product-db3501f3.md](../../wiki/audit/drafts/2026-05-15-87b93b1-product-db3501f3.md)
- [wiki/audit/drafts/2026-05-15-c8e0348-product-713fed46.md](../../wiki/audit/drafts/2026-05-15-c8e0348-product-713fed46.md)
- [wiki/audit/drafts/2026-05-16-034c459-product-cca34e23.md](../../wiki/audit/drafts/2026-05-16-034c459-product-cca34e23.md)
- [wiki/audit/drafts/2026-05-31-0e3f0fc-product-0a66685b.md](../../wiki/audit/drafts/2026-05-31-0e3f0fc-product-0a66685b.md)
- [wiki/audit/drafts/2026-05-31-2c6dace-product-97af7023.md](../../wiki/audit/drafts/2026-05-31-2c6dace-product-97af7023.md)
- [wiki/audit/drafts/2026-05-31-85635e2-product-63aaf453.md](../../wiki/audit/drafts/2026-05-31-85635e2-product-63aaf453.md)
- [wiki/audit/drafts/2026-05-31-d103a77-product-320d04f4.md](../../wiki/audit/drafts/2026-05-31-d103a77-product-320d04f4.md)
- [wiki/audit/drafts/2026-06-01-17a656e-product-decision-f1b707a9.md](../../wiki/audit/drafts/2026-06-01-17a656e-product-decision-f1b707a9.md)
- [wiki/audit/drafts/2026-06-01-df8cbf8-product-98749732.md](../../wiki/audit/drafts/2026-06-01-df8cbf8-product-98749732.md)
- [wiki/core/architecture-and-finalized-approach.md](../../wiki/core/architecture-and-finalized-approach.md)
- [wiki/core/ball-tracker-and-game-analytics.md](../../wiki/core/ball-tracker-and-game-analytics.md)
- [wiki/core/calibration.md](../../wiki/core/calibration.md)
- [wiki/core/canonical-two-camera-pipeline.md](../../wiki/core/canonical-two-camera-pipeline.md)
- [wiki/core/index.md](../../wiki/core/index.md)
- [wiki/core/outputs-and-data-contract.md](../../wiki/core/outputs-and-data-contract.md)
- [wiki/core/pipeline-visual-map.md](../../wiki/core/pipeline-visual-map.md)
- [wiki/core/team-identification.md](../../wiki/core/team-identification.md)
- [wiki/current-state.md](../../wiki/current-state.md)

## Suggested Knowledge Pages

- [[wiki/core/architecture-and-finalized-approach]]
- [[wiki/current-state]]
- [[wiki/audit/decision-register]]
- [[wiki/core/calibration]]
- [[wiki/research/calibration-evolution]]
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
