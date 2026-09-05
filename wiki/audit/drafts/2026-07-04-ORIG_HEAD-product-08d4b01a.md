---
title: Auto Audit Draft For Product Change
page_type: overview
status: local-only
updated: 2026-07-04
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

- [.gitignore](../../.gitignore)
- [AGENTS.md](../../AGENTS.md)
- [brain/assets/fixed-mount-architecture.svg](../../brain/assets/fixed-mount-architecture.svg)
- [brain/concepts/benchmark-history.md](../../brain/concepts/benchmark-history.md)
- [brain/concepts/calibration-history.md](../../brain/concepts/calibration-history.md)
- [brain/concepts/model-history.md](../../brain/concepts/model-history.md)
- [brain/decisions/DEC-2026-06-13-checkerboard-intrinsics-and-touchline-capture-gap.md](../../brain/decisions/DEC-2026-06-13-checkerboard-intrinsics-and-touchline-capture-gap.md)
- [brain/decisions/DEC-2026-06-14-minimap-review-output-and-promotion-gates.md](../../brain/decisions/DEC-2026-06-14-minimap-review-output-and-promotion-gates.md)
- [brain/decisions/DEC-2026-06-20-fixed-mount-architecture.md](../../brain/decisions/DEC-2026-06-20-fixed-mount-architecture.md)
- [brain/decisions/DEC-2026-06-26-ball-resolution-tiling-audit.md](../../brain/decisions/DEC-2026-06-26-ball-resolution-tiling-audit.md)
- [brain/decisions/index.md](../../brain/decisions/index.md)
- [brain/index.md](../../brain/index.md)
- [brain/journal/2026-06-26-ball-resolution-tiling-audit.md](../../brain/journal/2026-06-26-ball-resolution-tiling-audit.md)
- [brain/journal/2026-06-27-ball-highres-capture-validation.md](../../brain/journal/2026-06-27-ball-highres-capture-validation.md)
- [brain/journal/2026-06-27-ball-phase2efg-training-and-tiling-math.md](../../brain/journal/2026-06-27-ball-phase2efg-training-and-tiling-math.md)
- [brain/journal/README.md](../../brain/journal/README.md)
- [brain/log.md](../../brain/log.md)
- [brain/sources/pipeline-runs/game4_calibration_validation.md](../../brain/sources/pipeline-runs/game4_calibration_validation.md)
- [brain/sources/pipeline-runs/qf1_20s_test.md](../../brain/sources/pipeline-runs/qf1_20s_test.md)
- [brain/sources/pipeline-runs/qf1_calibrated_test.md](../../brain/sources/pipeline-runs/qf1_calibrated_test.md)
- [docs/agent-playbooks/ball-tracking-continuity-debug.md](../../docs/agent-playbooks/ball-tracking-continuity-debug.md)
- [docs/agent-playbooks/player-tracking-benchmark-v1.md](../../docs/agent-playbooks/player-tracking-benchmark-v1.md)
- [docs/cleanup/cleanup_inventory_2026-06-14.md](../../docs/cleanup/cleanup_inventory_2026-06-14.md)
- [product_pipeline/BALL_TRACKER_FALSE_POSITIVE_HARD_NEGATIVES.md](../../product_pipeline/BALL_TRACKER_FALSE_POSITIVE_HARD_NEGATIVES.md)
- [product_pipeline/BALL_TRACKER_PHASE2I_PROMOTION_2026_07_04.md](../../product_pipeline/BALL_TRACKER_PHASE2I_PROMOTION_2026_07_04.md)
- [product_pipeline/BALL_TRACKER_STRICT_VS_EXITGATE_AB_2026_06_28.md](../../product_pipeline/BALL_TRACKER_STRICT_VS_EXITGATE_AB_2026_06_28.md)
- [product_pipeline/HIGHRES_BALL_TRACKER_VALIDATION.md](../../product_pipeline/HIGHRES_BALL_TRACKER_VALIDATION.md)
- [product_pipeline/README.md](../../product_pipeline/README.md)
- [product_pipeline/calibration/FIELD_PROFILE_game4_pose_2026-06-14.md](../../product_pipeline/calibration/FIELD_PROFILE_game4_pose_2026-06-14.md)
- [product_pipeline/calibration/calibration_game4_bridged.yaml](../../product_pipeline/calibration/calibration_game4_bridged.yaml)
- [product_pipeline/calibration/calibration_game4_cam0.json](../../product_pipeline/calibration/calibration_game4_cam0.json)
- [product_pipeline/calibration/calibration_game4_cam1.json](../../product_pipeline/calibration/calibration_game4_cam1.json)
- [product_pipeline/calibration/calibration_newpose_cam0.json](../../product_pipeline/calibration/calibration_newpose_cam0.json)
- [product_pipeline/calibration/calibration_newpose_cam1.json](../../product_pipeline/calibration/calibration_newpose_cam1.json)
- [product_pipeline/calibration/calibration_newpose_candidate.json](../../product_pipeline/calibration/calibration_newpose_candidate.json)
- [product_pipeline/calibration/calibration_oldpose_rebuilt_fisheye_checkerboard.yaml](../../product_pipeline/calibration/calibration_oldpose_rebuilt_fisheye_checkerboard.yaml)
- [product_pipeline/calibration/calibration_qf1_cam0.json](../../product_pipeline/calibration/calibration_qf1_cam0.json)
- [product_pipeline/calibration/calibration_qf1_cam1.json](../../product_pipeline/calibration/calibration_qf1_cam1.json)
- [product_pipeline/calibration/calibration_qf1_fisheye.yaml](../../product_pipeline/calibration/calibration_qf1_fisheye.yaml)
- [product_pipeline/calibration/camera_intrinsics_checkerboard_left.json](../../product_pipeline/calibration/camera_intrinsics_checkerboard_left.json)
- [product_pipeline/calibration/camera_intrinsics_checkerboard_right.json](../../product_pipeline/calibration/camera_intrinsics_checkerboard_right.json)
- [product_pipeline/calibration/camera_intrinsics_fisheye_checkerboard_runtime.json](../../product_pipeline/calibration/camera_intrinsics_fisheye_checkerboard_runtime.json)
- [product_pipeline/calibration/field_profile_game4_pose_2026-06-14.json](../../product_pipeline/calibration/field_profile_game4_pose_2026-06-14.json)
- [product_pipeline/calibration/game4_field_click_tool.html](../../product_pipeline/calibration/game4_field_click_tool.html)
- [product_pipeline/calibration/game4_frame236_clicks.json](../../product_pipeline/calibration/game4_frame236_clicks.json)
- [product_pipeline/calibration/newpose_cam0_clicked_points.csv](../../product_pipeline/calibration/newpose_cam0_clicked_points.csv)
- [product_pipeline/calibration/newpose_cam0_world_points.csv](../../product_pipeline/calibration/newpose_cam0_world_points.csv)
- [product_pipeline/calibration/newpose_cam1_clicked_points.csv](../../product_pipeline/calibration/newpose_cam1_clicked_points.csv)
- [product_pipeline/calibration/newpose_cam1_world_points.csv](../../product_pipeline/calibration/newpose_cam1_world_points.csv)
- [product_pipeline/calibration/qf1_clicks.json](../../product_pipeline/calibration/qf1_clicks.json)
- [product_pipeline/configs/ball_track_v2.hybrid_moderate.finer_tiling_4k.json](../../product_pipeline/configs/ball_track_v2.hybrid_moderate.finer_tiling_4k.json)
- [product_pipeline/configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.continuity_confirm_gate.json](../../product_pipeline/configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.continuity_confirm_gate.json)
- [product_pipeline/configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.json](../../product_pipeline/configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.json)
- [product_pipeline/configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate_only.json](../../product_pipeline/configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate_only.json)
- [product_pipeline/configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.json](../../product_pipeline/configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.json)
- [product_pipeline/configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.phase2g_gated.json](../../product_pipeline/configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.phase2g_gated.json)
- [product_pipeline/configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.strict_no_ball.json](../../product_pipeline/configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.strict_no_ball.json)
- [product_pipeline/configs/pipeline.default.yaml](../../product_pipeline/configs/pipeline.default.yaml)
- [product_pipeline/pyproject.toml](../../product_pipeline/pyproject.toml)
- [product_pipeline/samples/player_tracking_gt_pack_manifest_template.json](../../product_pipeline/samples/player_tracking_gt_pack_manifest_template.json)
- [product_pipeline/samples/player_tracking_gt_template.json](../../product_pipeline/samples/player_tracking_gt_template.json)
- [product_pipeline/samples/static_object_classifications.paired_benchmark_v2.json](../../product_pipeline/samples/static_object_classifications.paired_benchmark_v2.json)
- [product_pipeline/scripts/bootstrap_ball_track_v2_highres_gt_pack.sh](../../product_pipeline/scripts/bootstrap_ball_track_v2_highres_gt_pack.sh)
- [product_pipeline/scripts/colab_paired_benchmark_v2_phase2g.py](../../product_pipeline/scripts/colab_paired_benchmark_v2_phase2g.py)
- [product_pipeline/scripts/evaluate_ball_track_v2_paired_benchmark_candidate.sh](../../product_pipeline/scripts/evaluate_ball_track_v2_paired_benchmark_candidate.sh)
- [product_pipeline/scripts/package_ball_tracker_colab_upload.sh](../../product_pipeline/scripts/package_ball_tracker_colab_upload.sh)
- [product_pipeline/scripts/prepare_ball_track_v2_highres_benchmark_v1.sh](../../product_pipeline/scripts/prepare_ball_track_v2_highres_benchmark_v1.sh)
- [product_pipeline/scripts/render_ball_gate_demo_videos.sh](../../product_pipeline/scripts/render_ball_gate_demo_videos.sh)
- [product_pipeline/scripts/run_ball_track_v2_highres_benchmark_v1.sh](../../product_pipeline/scripts/run_ball_track_v2_highres_benchmark_v1.sh)
- [product_pipeline/scripts/run_ball_track_v2_paired_benchmark_v2.sh](../../product_pipeline/scripts/run_ball_track_v2_paired_benchmark_v2.sh)
- [product_pipeline/scripts/run_continuity_confirm_gate_review_videos.sh](../../product_pipeline/scripts/run_continuity_confirm_gate_review_videos.sh)
- [product_pipeline/scripts/run_continuity_confirm_gate_smoke.sh](../../product_pipeline/scripts/run_continuity_confirm_gate_smoke.sh)
- [product_pipeline/scripts/run_highres_smoke_phase2g.sh](../../product_pipeline/scripts/run_highres_smoke_phase2g.sh)
- [product_pipeline/scripts/run_highres_smoke_phase2g_gated.sh](../../product_pipeline/scripts/run_highres_smoke_phase2g_gated.sh)
- [product_pipeline/scripts/run_highres_smoke_resolution_ab.sh](../../product_pipeline/scripts/run_highres_smoke_resolution_ab.sh)
- [product_pipeline/scripts/run_paired_benchmark_v2_candidate_tiling.sh](../../product_pipeline/scripts/run_paired_benchmark_v2_candidate_tiling.sh)
- [product_pipeline/scripts/run_paired_benchmark_v2_smoke.sh](../../product_pipeline/scripts/run_paired_benchmark_v2_smoke.sh)
- [product_pipeline/src/product_pipeline/assets/field_click_tool.template.html](../../product_pipeline/src/product_pipeline/assets/field_click_tool.template.html)
- [product_pipeline/src/product_pipeline/associate_global.py](../../product_pipeline/src/product_pipeline/associate_global.py)
- [product_pipeline/src/product_pipeline/research/associate_player_tracking_gt_pack_global_ids.py](../../product_pipeline/src/product_pipeline/research/associate_player_tracking_gt_pack_global_ids.py)
- [product_pipeline/src/product_pipeline/ball_static_object_filter.py](../../product_pipeline/src/product_pipeline/ball_static_object_filter.py)
- [product_pipeline/src/product_pipeline/ball_track_manager_v2.py](../../product_pipeline/src/product_pipeline/ball_track_manager_v2.py)
- [product_pipeline/src/product_pipeline/ball_tracking.py](../../product_pipeline/src/product_pipeline/ball_tracking.py)
- [product_pipeline/src/product_pipeline/research/bootstrap_ball_track_v2_gt_pack.py](../../product_pipeline/src/product_pipeline/research/bootstrap_ball_track_v2_gt_pack.py)
- [product_pipeline/src/product_pipeline/research/bootstrap_player_tracking_gt_pack.py](../../product_pipeline/src/product_pipeline/research/bootstrap_player_tracking_gt_pack.py)
- [product_pipeline/src/product_pipeline/research/build_ball_track_v2_hard_negative_contact_sheet.py](../../product_pipeline/src/product_pipeline/research/build_ball_track_v2_hard_negative_contact_sheet.py)
- [product_pipeline/src/product_pipeline/research/cache_player_detection_candidates.py](../../product_pipeline/src/product_pipeline/research/cache_player_detection_candidates.py)
- [product_pipeline/src/product_pipeline/calibration_from_clicks.py](../../product_pipeline/src/product_pipeline/calibration_from_clicks.py)
- [product_pipeline/src/product_pipeline/research/compare_ball_track_v2_gt_pack_summaries.py](../../product_pipeline/src/product_pipeline/research/compare_ball_track_v2_gt_pack_summaries.py)
- [product_pipeline/src/product_pipeline/research/compare_player_tracking_gt_pack_summaries.py](../../product_pipeline/src/product_pipeline/research/compare_player_tracking_gt_pack_summaries.py)
- [product_pipeline/src/product_pipeline/detect_track.py](../../product_pipeline/src/product_pipeline/detect_track.py)
- [product_pipeline/src/product_pipeline/research/evaluate_ball_track_v2_gt_pack.py](../../product_pipeline/src/product_pipeline/research/evaluate_ball_track_v2_gt_pack.py)
- [product_pipeline/src/product_pipeline/research/evaluate_player_tracking_global_identity_gt_pack.py](../../product_pipeline/src/product_pipeline/research/evaluate_player_tracking_global_identity_gt_pack.py)
- [product_pipeline/src/product_pipeline/research/evaluate_player_tracking_global_identity_oracle.py](../../product_pipeline/src/product_pipeline/research/evaluate_player_tracking_global_identity_oracle.py)
- [product_pipeline/src/product_pipeline/evaluate_player_tracking_gt.py](../../product_pipeline/src/product_pipeline/evaluate_player_tracking_gt.py)
- [product_pipeline/src/product_pipeline/evaluate_player_tracking_gt_pack.py](../../product_pipeline/src/product_pipeline/evaluate_player_tracking_gt_pack.py)
- [product_pipeline/src/product_pipeline/research/export_ball_hard_mining_frames.py](../../product_pipeline/src/product_pipeline/research/export_ball_hard_mining_frames.py)
- [product_pipeline/src/product_pipeline/research/export_ball_track_v2_gt_fp_review_pack.py](../../product_pipeline/src/product_pipeline/research/export_ball_track_v2_gt_fp_review_pack.py)
- [product_pipeline/src/product_pipeline/research/export_ball_track_v2_reviewed_hard_negatives.py](../../product_pipeline/src/product_pipeline/research/export_ball_track_v2_reviewed_hard_negatives.py)
- [product_pipeline/src/product_pipeline/research/export_ball_training_coco.py](../../product_pipeline/src/product_pipeline/research/export_ball_training_coco.py)
- [product_pipeline/src/product_pipeline/research/export_player_tracking_failure_review.py](../../product_pipeline/src/product_pipeline/research/export_player_tracking_failure_review.py)
- [product_pipeline/src/product_pipeline/research/export_player_tracking_global_identity_review.py](../../product_pipeline/src/product_pipeline/research/export_player_tracking_global_identity_review.py)
- [product_pipeline/src/product_pipeline/research/export_player_tracking_gt_frames.py](../../product_pipeline/src/product_pipeline/research/export_player_tracking_gt_frames.py)
- [product_pipeline/src/product_pipeline/research/export_player_tracking_mot_challenge.py](../../product_pipeline/src/product_pipeline/research/export_player_tracking_mot_challenge.py)
- [product_pipeline/src/product_pipeline/field_map_export.py](../../product_pipeline/src/product_pipeline/field_map_export.py)
- [product_pipeline/src/product_pipeline/research/filter_player_tracks_by_score.py](../../product_pipeline/src/product_pipeline/research/filter_player_tracks_by_score.py)
- [product_pipeline/src/product_pipeline/research/gate_ball_track_v2_candidate.py](../../product_pipeline/src/product_pipeline/research/gate_ball_track_v2_candidate.py)
- [product_pipeline/src/product_pipeline/merge_player_tracklets_reid.py](../../product_pipeline/src/product_pipeline/merge_player_tracklets_reid.py)
- [product_pipeline/src/product_pipeline/metric_projection.py](../../product_pipeline/src/product_pipeline/metric_projection.py)
- [product_pipeline/src/product_pipeline/research/mine_ball_flicker_positive_pack.py](../../product_pipeline/src/product_pipeline/research/mine_ball_flicker_positive_pack.py)
- [product_pipeline/src/product_pipeline/research/mine_ball_track_v2_hard_negatives.py](../../product_pipeline/src/product_pipeline/research/mine_ball_track_v2_hard_negatives.py)
- [product_pipeline/src/product_pipeline/onboard_game.py](../../product_pipeline/src/product_pipeline/onboard_game.py)
- [product_pipeline/src/product_pipeline/overlay_export.py](../../product_pipeline/src/product_pipeline/overlay_export.py)
- [product_pipeline/src/product_pipeline/research/render_ball_track_v2_fp_gate_demo.py](../../product_pipeline/src/product_pipeline/research/render_ball_track_v2_fp_gate_demo.py)
- [product_pipeline/src/product_pipeline/research/render_ball_track_v2_review.py](../../product_pipeline/src/product_pipeline/research/render_ball_track_v2_review.py)
- [product_pipeline/src/product_pipeline/report_export.py](../../product_pipeline/src/product_pipeline/report_export.py)
- [product_pipeline/src/product_pipeline/research/retrack_player_candidates.py](../../product_pipeline/src/product_pipeline/research/retrack_player_candidates.py)
- [product_pipeline/src/product_pipeline/research/reuse_player_tracking_gt_pack_labels.py](../../product_pipeline/src/product_pipeline/research/reuse_player_tracking_gt_pack_labels.py)
- [product_pipeline/src/product_pipeline/research/run_ball_track_v2.py](../../product_pipeline/src/product_pipeline/research/run_ball_track_v2.py)
- [product_pipeline/src/product_pipeline/run_game.py](../../product_pipeline/src/product_pipeline/run_game.py)
- [product_pipeline/src/product_pipeline/research/scale_ball_track_v2_gt_pack_labels.py](../../product_pipeline/src/product_pipeline/research/scale_ball_track_v2_gt_pack_labels.py)
- [product_pipeline/src/product_pipeline/research/serve_ball_hard_mining_labeler.py](../../product_pipeline/src/product_pipeline/research/serve_ball_hard_mining_labeler.py)
- [product_pipeline/src/product_pipeline/research/serve_ball_track_v2_fp_review.py](../../product_pipeline/src/product_pipeline/research/serve_ball_track_v2_fp_review.py)
- [product_pipeline/src/product_pipeline/research/serve_ball_track_v2_gt_labeler.py](../../product_pipeline/src/product_pipeline/research/serve_ball_track_v2_gt_labeler.py)
- [product_pipeline/src/product_pipeline/research/serve_player_tracking_gt_labeler.py](../../product_pipeline/src/product_pipeline/research/serve_player_tracking_gt_labeler.py)
- [product_pipeline/src/product_pipeline/split_player_impure_tracklets.py](../../product_pipeline/src/product_pipeline/split_player_impure_tracklets.py)
- [product_pipeline/src/product_pipeline/stitch_player_tracklets.py](../../product_pipeline/src/product_pipeline/stitch_player_tracklets.py)
- [product_pipeline/src/product_pipeline/research/sweep_ball_track_v2.py](../../product_pipeline/src/product_pipeline/research/sweep_ball_track_v2.py)
- [product_pipeline/src/product_pipeline/research/sweep_player_tracker_candidates.py](../../product_pipeline/src/product_pipeline/research/sweep_player_tracker_candidates.py)
- [product_pipeline/src/product_pipeline/research/sweep_player_tracklet_stitching.py](../../product_pipeline/src/product_pipeline/research/sweep_player_tracklet_stitching.py)
- [product_pipeline/src/product_pipeline/vendor/NOTE.md](../../product_pipeline/src/product_pipeline/vendor/NOTE.md)
- [product_pipeline/src/product_pipeline/vendor/__init__.py](../../product_pipeline/src/product_pipeline/vendor/__init__.py)
- [product_pipeline/src/product_pipeline/vendor/osnet.py](../../product_pipeline/src/product_pipeline/vendor/osnet.py)
- [product_pipeline/tests/test_associate_player_tracking_gt_pack_global_ids.py](../../product_pipeline/tests/test_associate_player_tracking_gt_pack_global_ids.py)
- [product_pipeline/tests/test_ball_static_object_filter.py](../../product_pipeline/tests/test_ball_static_object_filter.py)
- [product_pipeline/tests/test_ball_track_manager_v2.py](../../product_pipeline/tests/test_ball_track_manager_v2.py)
- [product_pipeline/tests/test_ball_tracking.py](../../product_pipeline/tests/test_ball_tracking.py)
- [product_pipeline/tests/test_bootstrap_ball_track_v2_gt_pack.py](../../product_pipeline/tests/test_bootstrap_ball_track_v2_gt_pack.py)
- [product_pipeline/tests/test_bootstrap_player_tracking_gt_pack.py](../../product_pipeline/tests/test_bootstrap_player_tracking_gt_pack.py)
- [product_pipeline/tests/test_brain_writer.py](../../product_pipeline/tests/test_brain_writer.py)
- [product_pipeline/tests/test_build_ball_track_v2_hard_negative_contact_sheet.py](../../product_pipeline/tests/test_build_ball_track_v2_hard_negative_contact_sheet.py)
- [product_pipeline/tests/test_cache_player_detection_candidates.py](../../product_pipeline/tests/test_cache_player_detection_candidates.py)
- [product_pipeline/tests/test_compare_ball_track_v2_gt_pack_summaries.py](../../product_pipeline/tests/test_compare_ball_track_v2_gt_pack_summaries.py)
- [product_pipeline/tests/test_compare_player_tracking_gt_pack_summaries.py](../../product_pipeline/tests/test_compare_player_tracking_gt_pack_summaries.py)
- [product_pipeline/tests/test_evaluate_ball_track_v2_gt_pack.py](../../product_pipeline/tests/test_evaluate_ball_track_v2_gt_pack.py)
- [product_pipeline/tests/test_evaluate_player_tracking_global_identity_gt_pack.py](../../product_pipeline/tests/test_evaluate_player_tracking_global_identity_gt_pack.py)
- [product_pipeline/tests/test_evaluate_player_tracking_global_identity_oracle.py](../../product_pipeline/tests/test_evaluate_player_tracking_global_identity_oracle.py)
- [product_pipeline/tests/test_evaluate_player_tracking_gt.py](../../product_pipeline/tests/test_evaluate_player_tracking_gt.py)
- [product_pipeline/tests/test_evaluate_player_tracking_gt_pack.py](../../product_pipeline/tests/test_evaluate_player_tracking_gt_pack.py)
- [product_pipeline/tests/test_export_ball_hard_mining_frames.py](../../product_pipeline/tests/test_export_ball_hard_mining_frames.py)
- [product_pipeline/tests/test_export_ball_training_coco.py](../../product_pipeline/tests/test_export_ball_training_coco.py)
- [product_pipeline/tests/test_export_player_tracking_failure_review.py](../../product_pipeline/tests/test_export_player_tracking_failure_review.py)
- [product_pipeline/tests/test_export_player_tracking_global_identity_review.py](../../product_pipeline/tests/test_export_player_tracking_global_identity_review.py)
- [product_pipeline/tests/test_export_player_tracking_gt_frames.py](../../product_pipeline/tests/test_export_player_tracking_gt_frames.py)
- [product_pipeline/tests/test_export_player_tracking_mot_challenge.py](../../product_pipeline/tests/test_export_player_tracking_mot_challenge.py)
- [product_pipeline/tests/test_field_map_export.py](../../product_pipeline/tests/test_field_map_export.py)
- [product_pipeline/tests/test_filter_player_tracks_by_score.py](../../product_pipeline/tests/test_filter_player_tracks_by_score.py)
- [product_pipeline/tests/test_gate_ball_track_v2_candidate.py](../../product_pipeline/tests/test_gate_ball_track_v2_candidate.py)
- [product_pipeline/tests/test_merge_player_tracklets_reid.py](../../product_pipeline/tests/test_merge_player_tracklets_reid.py)
- [product_pipeline/tests/test_mine_ball_track_v2_hard_negatives.py](../../product_pipeline/tests/test_mine_ball_track_v2_hard_negatives.py)
- [product_pipeline/tests/test_onboard_calibration.py](../../product_pipeline/tests/test_onboard_calibration.py)
- [product_pipeline/tests/test_retrack_player_candidates.py](../../product_pipeline/tests/test_retrack_player_candidates.py)
- [product_pipeline/tests/test_reuse_player_tracking_gt_pack_labels.py](../../product_pipeline/tests/test_reuse_player_tracking_gt_pack_labels.py)
- [product_pipeline/tests/test_run_ball_track_v2.py](../../product_pipeline/tests/test_run_ball_track_v2.py)
- [product_pipeline/tests/test_scale_ball_track_v2_gt_pack_labels.py](../../product_pipeline/tests/test_scale_ball_track_v2_gt_pack_labels.py)
- [product_pipeline/tests/test_serve_ball_hard_mining_labeler.py](../../product_pipeline/tests/test_serve_ball_hard_mining_labeler.py)
- [product_pipeline/tests/test_serve_ball_track_v2_gt_labeler.py](../../product_pipeline/tests/test_serve_ball_track_v2_gt_labeler.py)
- [product_pipeline/tests/test_serve_player_tracking_gt_labeler.py](../../product_pipeline/tests/test_serve_player_tracking_gt_labeler.py)
- [product_pipeline/tests/test_split_player_impure_tracklets.py](../../product_pipeline/tests/test_split_player_impure_tracklets.py)
- [product_pipeline/tests/test_stitch_player_tracklets.py](../../product_pipeline/tests/test_stitch_player_tracklets.py)
- [product_pipeline/tests/test_sweep_ball_track_v2.py](../../product_pipeline/tests/test_sweep_ball_track_v2.py)
- [scripts/audit_l7_oldpose_spacing.py](../../scripts/audit_l7_oldpose_spacing.py)
- [scripts/build_qf1_calibration.py](../../scripts/build_qf1_calibration.py)
- [scripts/evaluate_game4_candidate_promotion.py](../../scripts/evaluate_game4_candidate_promotion.py)
- [scripts/experiments/2026-06-game4-calibration/README.md](../../scripts/experiments/2026-06-game4-calibration/README.md)
- [scripts/experiments/2026-06-game4-calibration/_find_goal_cam1.py](../../scripts/experiments/2026-06-game4-calibration/_find_goal_cam1.py)
- [scripts/experiments/2026-06-game4-calibration/_goal_find2.py](../../scripts/experiments/2026-06-game4-calibration/_goal_find2.py)
- [scripts/experiments/2026-06-game4-calibration/_goal_locate.py](../../scripts/experiments/2026-06-game4-calibration/_goal_locate.py)
- [scripts/experiments/2026-06-game4-calibration/_zoom.py](../../scripts/experiments/2026-06-game4-calibration/_zoom.py)
- [scripts/experiments/2026-06-game4-calibration/_zoom2.py](../../scripts/experiments/2026-06-game4-calibration/_zoom2.py)
- [scripts/experiments/2026-06-game4-calibration/_zoom3.py](../../scripts/experiments/2026-06-game4-calibration/_zoom3.py)
- [scripts/experiments/2026-06-game4-calibration/_zoom4.py](../../scripts/experiments/2026-06-game4-calibration/_zoom4.py)
- [scripts/experiments/2026-06-game4-calibration/_zoom5.py](../../scripts/experiments/2026-06-game4-calibration/_zoom5.py)
- [scripts/experiments/2026-06-game4-calibration/_zoomgoal.py](../../scripts/experiments/2026-06-game4-calibration/_zoomgoal.py)
- [scripts/experiments/2026-06-game4-calibration/_zoomgoal2.py](../../scripts/experiments/2026-06-game4-calibration/_zoomgoal2.py)
- [scripts/experiments/2026-06-game4-calibration/_zoomgoal3.py](../../scripts/experiments/2026-06-game4-calibration/_zoomgoal3.py)
- [scripts/overlay_game4_clicks.py](../../scripts/overlay_game4_clicks.py)
- [scripts/prepare_edge_anchor_repair_pack.py](../../scripts/prepare_edge_anchor_repair_pack.py)
- [scripts/rebuild_oldpose_calibration.py](../../scripts/rebuild_oldpose_calibration.py)
- [scripts/rebuild_oldpose_depth_corrected.py](../../scripts/rebuild_oldpose_depth_corrected.py)
- [scripts/render_cam0_combo_video.py](../../scripts/render_cam0_combo_video.py)
- [scripts/render_cam0_minimap_video.py](../../scripts/render_cam0_minimap_video.py)
- [scripts/render_cam1_and_fused.py](../../scripts/render_cam1_and_fused.py)
- [scripts/render_combo_with_ball.py](../../scripts/render_combo_with_ball.py)
- [scripts/render_per_camera_overlays.py](../../scripts/render_per_camera_overlays.py)
- [scripts/solve_game4_calibration.py](../../scripts/solve_game4_calibration.py)
- [scripts/solve_qf1_calibration.py](../../scripts/solve_qf1_calibration.py)
- [scripts/test_game4_against_newpose.py](../../scripts/test_game4_against_newpose.py)
- [scripts/validate_cam0_minimap.py](../../scripts/validate_cam0_minimap.py)
- [wiki/audit/drafts/2026-06-07-164c53ab-product-d5e941b6.md](../../wiki/audit/drafts/2026-06-07-164c53ab-product-d5e941b6.md)
- [wiki/audit/drafts/2026-06-07-76b6bf84-product-010f0058.md](../../wiki/audit/drafts/2026-06-07-76b6bf84-product-010f0058.md)
- [wiki/audit/drafts/2026-06-07-ORIG_HEAD-product-263304ce.md](../../wiki/audit/drafts/2026-06-07-ORIG_HEAD-product-263304ce.md)
- [wiki/audit/drafts/2026-06-14-57d49e1b-product-9a8d49d4.md](../../wiki/audit/drafts/2026-06-14-57d49e1b-product-9a8d49d4.md)
- [wiki/audit/drafts/2026-06-14-73d3f28e-product-25cf6b02.md](../../wiki/audit/drafts/2026-06-14-73d3f28e-product-25cf6b02.md)
- [wiki/audit/drafts/2026-06-14-c6696739-product-973b5fd2.md](../../wiki/audit/drafts/2026-06-14-c6696739-product-973b5fd2.md)
- [wiki/audit/drafts/2026-06-14-d903372e-product-63ce2b5f.md](../../wiki/audit/drafts/2026-06-14-d903372e-product-63ce2b5f.md)
- [wiki/audit/drafts/2026-06-14-e94b1b43-product-1fecf72e.md](../../wiki/audit/drafts/2026-06-14-e94b1b43-product-1fecf72e.md)
- [wiki/audit/drafts/2026-06-22-12ffafab-product-e3e51577.md](../../wiki/audit/drafts/2026-06-22-12ffafab-product-e3e51577.md)
- [wiki/audit/drafts/2026-06-22-396b6842-product-36894f1d.md](../../wiki/audit/drafts/2026-06-22-396b6842-product-36894f1d.md)
- [wiki/audit/drafts/2026-06-22-94b6f680-product-d65c0a51.md](../../wiki/audit/drafts/2026-06-22-94b6f680-product-d65c0a51.md)
- [wiki/audit/drafts/2026-06-25-2bd50bce-product-c50377d2.md](../../wiki/audit/drafts/2026-06-25-2bd50bce-product-c50377d2.md)
- [wiki/audit/drafts/2026-06-25-3374384e-product-30e5810a.md](../../wiki/audit/drafts/2026-06-25-3374384e-product-30e5810a.md)
- [wiki/audit/drafts/2026-06-25-4f460d52-product-3d829661.md](../../wiki/audit/drafts/2026-06-25-4f460d52-product-3d829661.md)
- [wiki/audit/drafts/2026-06-25-87a3ad46-product-05a4b2d9.md](../../wiki/audit/drafts/2026-06-25-87a3ad46-product-05a4b2d9.md)
- [wiki/audit/drafts/2026-06-28-49416bb0-product-85077e77.md](../../wiki/audit/drafts/2026-06-28-49416bb0-product-85077e77.md)
- [wiki/audit/drafts/2026-06-28-9b4492bf-product-31199abc.md](../../wiki/audit/drafts/2026-06-28-9b4492bf-product-31199abc.md)
- [wiki/audit/drafts/2026-06-28-d84d4c9f-product-7836776d.md](../../wiki/audit/drafts/2026-06-28-d84d4c9f-product-7836776d.md)
- [wiki/audit/drafts/2026-06-29-3595f745-product-a18668c6.md](../../wiki/audit/drafts/2026-06-29-3595f745-product-a18668c6.md)
- [wiki/audit/drafts/2026-07-01-5a8a2472-product-a0260b6d.md](../../wiki/audit/drafts/2026-07-01-5a8a2472-product-a0260b6d.md)
- [wiki/audit/drafts/2026-07-01-85b999ea-product-6dda9476.md](../../wiki/audit/drafts/2026-07-01-85b999ea-product-6dda9476.md)
- [wiki/audit/drafts/2026-07-01-9567716b-product-a0260b6d.md](../../wiki/audit/drafts/2026-07-01-9567716b-product-a0260b6d.md)
- [wiki/audit/drafts/2026-07-01-f25b8b38-product-5502d112.md](../../wiki/audit/drafts/2026-07-01-f25b8b38-product-5502d112.md)
- [wiki/audit/drafts/2026-07-02-236ceb72-product-9bcd8c8e.md](../../wiki/audit/drafts/2026-07-02-236ceb72-product-9bcd8c8e.md)
- [wiki/audit/drafts/2026-07-02-5bfa4728-product-214454d7.md](../../wiki/audit/drafts/2026-07-02-5bfa4728-product-214454d7.md)
- [wiki/audit/drafts/2026-07-02-e1cc051b-product-1b95b29a.md](../../wiki/audit/drafts/2026-07-02-e1cc051b-product-1b95b29a.md)
- [wiki/audit/drafts/2026-07-03-25ce27ff-product-b495a409.md](../../wiki/audit/drafts/2026-07-03-25ce27ff-product-b495a409.md)
- [wiki/audit/drafts/2026-07-03-c3b1a1e9-product-e98affbc.md](../../wiki/audit/drafts/2026-07-03-c3b1a1e9-product-e98affbc.md)
- [wiki/audit/drafts/2026-07-04-02779925-product-9bcd8c8e.md](../../wiki/audit/drafts/2026-07-04-02779925-product-9bcd8c8e.md)
- [wiki/audit/drafts/2026-07-04-03278d00-product-23ac184f.md](../../wiki/audit/drafts/2026-07-04-03278d00-product-23ac184f.md)
- [wiki/audit/drafts/2026-07-04-7d9b3b5f-product-01c67bf8.md](../../wiki/audit/drafts/2026-07-04-7d9b3b5f-product-01c67bf8.md)
- [wiki/audit/product-change-log.md](../../wiki/audit/product-change-log.md)

## Suggested Knowledge Pages

- [[wiki/core/calibration]]
- [[wiki/research/calibration-evolution]]
- [[wiki/current-state]]
- [[wiki/core/ball-tracker-and-game-analytics]]
- [[wiki/research/ball-tracker-program]]
- [[wiki/catalogs/models-and-weights]]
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
