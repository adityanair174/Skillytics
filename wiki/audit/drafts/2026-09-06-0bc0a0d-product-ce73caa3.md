---
title: Auto Audit Draft For Product Change
page_type: overview
status: local-only
updated: 2026-09-06
summary: Auto-generated audit draft for product changes, pending review before promotion into the official record.
source_paths:
  - scripts/generate_wiki_audit_draft.py
  - product_pipeline/src/product_pipeline/wiki_audit_autodraft.py
  - wiki/maintenance/change-classification.md
artifact_paths:
---

# Auto Audit Draft For Product Change

## Current Truth

This note was auto-generated from `0bc0a0d`. It is a draft helper, not an authoritative record. Promote only the reviewed parts into the official changelogs, ADRs, and knowledge pages.

## Classification

- change_kind: `product`
- major_change: `true`
- requires_adr: `false`
- target_logs:
- [[wiki/audit/product-change-log]]

## Changed Paths

- [PROJECT_MAP.md](../../PROJECT_MAP.md)
- [SKILLYTICS_PRODUCT_PIPELINE.skill.md](../../SKILLYTICS_PRODUCT_PIPELINE.skill.md)
- [docs/agent-playbooks/ball-minimap-stability-2026-07-18.md](../../docs/agent-playbooks/ball-minimap-stability-2026-07-18.md)
- [docs/agent-playbooks/ball-tracking-continuity-debug.md](../../docs/agent-playbooks/ball-tracking-continuity-debug.md)
- [docs/agent-playbooks/player-tracking-benchmark-v1.md](../../docs/agent-playbooks/player-tracking-benchmark-v1.md)
- [product_pipeline/BALL_TRACKER_FALSE_POSITIVE_HARD_NEGATIVES.md](../../product_pipeline/BALL_TRACKER_FALSE_POSITIVE_HARD_NEGATIVES.md)
- [product_pipeline/BALL_TRACKER_HYBRID_MODERATE.md](../../product_pipeline/BALL_TRACKER_HYBRID_MODERATE.md)
- [product_pipeline/BALL_TRACKER_PHASE2I_PROMOTION_2026_07_04.md](../../product_pipeline/BALL_TRACKER_PHASE2I_PROMOTION_2026_07_04.md)
- [product_pipeline/HIGHRES_BALL_TRACKER_VALIDATION.md](../../product_pipeline/HIGHRES_BALL_TRACKER_VALIDATION.md)
- [product_pipeline/README.md](../../product_pipeline/README.md)
- [product_pipeline/pyproject.toml](../../product_pipeline/pyproject.toml)
- [product_pipeline/scripts/bootstrap_ball_track_v2_highres_gt_pack.sh](../../product_pipeline/scripts/bootstrap_ball_track_v2_highres_gt_pack.sh)
- [product_pipeline/scripts/colab_paired_benchmark_v2_phase2g.py](../../product_pipeline/scripts/colab_paired_benchmark_v2_phase2g.py)
- [product_pipeline/scripts/evaluate_ball_track_v2_paired_benchmark_candidate.sh](../../product_pipeline/scripts/evaluate_ball_track_v2_paired_benchmark_candidate.sh)
- [product_pipeline/scripts/prepare_anchor_ball_hard_mining_pass.sh](../../product_pipeline/scripts/prepare_anchor_ball_hard_mining_pass.sh)
- [product_pipeline/scripts/render_ball_gate_demo_videos.sh](../../product_pipeline/scripts/render_ball_gate_demo_videos.sh)
- [product_pipeline/scripts/run_ball_track_v2.sh](../../product_pipeline/scripts/run_ball_track_v2.sh)
- [product_pipeline/scripts/run_ball_track_v2_highres_benchmark_v1.sh](../../product_pipeline/scripts/run_ball_track_v2_highres_benchmark_v1.sh)
- [product_pipeline/scripts/run_ball_track_v2_hybrid_moderate.sh](../../product_pipeline/scripts/run_ball_track_v2_hybrid_moderate.sh)
- [product_pipeline/scripts/run_ball_track_v2_paired_benchmark_v2.sh](../../product_pipeline/scripts/run_ball_track_v2_paired_benchmark_v2.sh)
- [product_pipeline/scripts/run_ball_track_v2_sweep.sh](../../product_pipeline/scripts/run_ball_track_v2_sweep.sh)
- [product_pipeline/scripts/run_highres_smoke_phase2g.sh](../../product_pipeline/scripts/run_highres_smoke_phase2g.sh)
- [product_pipeline/scripts/run_highres_smoke_phase2g_gated.sh](../../product_pipeline/scripts/run_highres_smoke_phase2g_gated.sh)
- [product_pipeline/scripts/run_highres_smoke_resolution_ab.sh](../../product_pipeline/scripts/run_highres_smoke_resolution_ab.sh)
- [product_pipeline/scripts/run_paired_benchmark_v2_candidate_tiling.sh](../../product_pipeline/scripts/run_paired_benchmark_v2_candidate_tiling.sh)
- [product_pipeline/scripts/run_paired_benchmark_v2_smoke.sh](../../product_pipeline/scripts/run_paired_benchmark_v2_smoke.sh)
- `product_pipeline/src/product_pipeline/associate_player_tracking_gt_pack_global_ids.py`
- `product_pipeline/src/product_pipeline/attach_ball_display_to_run.py`
- `product_pipeline/src/product_pipeline/benchmark_ball_track_v2.py`
- `product_pipeline/src/product_pipeline/bootstrap_anchor_ball_hard_mining_pack.py`
- `product_pipeline/src/product_pipeline/bootstrap_ball_track_v2_gt_pack.py`
- `product_pipeline/src/product_pipeline/bootstrap_player_tracking_gt_pack.py`
- `product_pipeline/src/product_pipeline/build_ball_track_v2_hard_negative_contact_sheet.py`
- `product_pipeline/src/product_pipeline/cache_player_detection_candidates.py`
- `product_pipeline/src/product_pipeline/calibration_comparison.py`
- `product_pipeline/src/product_pipeline/compare_ball_track_v2_gt_pack_summaries.py`
- `product_pipeline/src/product_pipeline/compare_player_tracking_gt_pack_summaries.py`
- `product_pipeline/src/product_pipeline/evaluate_ball_track_v2_gt.py`
- `product_pipeline/src/product_pipeline/evaluate_ball_track_v2_gt_pack.py`
- `product_pipeline/src/product_pipeline/evaluate_player_tracking_global_identity_gt_pack.py`
- `product_pipeline/src/product_pipeline/evaluate_player_tracking_global_identity_oracle.py`
- `product_pipeline/src/product_pipeline/export_ball_hard_mining_frames.py`
- `product_pipeline/src/product_pipeline/export_ball_track_v2_gt_fp_review_pack.py`
- `product_pipeline/src/product_pipeline/export_ball_track_v2_gt_frames.py`
- `product_pipeline/src/product_pipeline/export_ball_track_v2_gt_miss_review_pack.py`
- `product_pipeline/src/product_pipeline/export_ball_track_v2_reviewed_hard_negatives.py`
- `product_pipeline/src/product_pipeline/export_ball_training_coco.py`
- `product_pipeline/src/product_pipeline/export_player_tracking_failure_review.py`
- `product_pipeline/src/product_pipeline/export_player_tracking_global_identity_review.py`
- `product_pipeline/src/product_pipeline/export_player_tracking_gt_frames.py`
- `product_pipeline/src/product_pipeline/export_player_tracking_mot_challenge.py`
- `product_pipeline/src/product_pipeline/filter_player_tracks_by_score.py`
- `product_pipeline/src/product_pipeline/gate_ball_track_v2_candidate.py`
- `product_pipeline/src/product_pipeline/mine_ball_flicker_positive_pack.py`
- `product_pipeline/src/product_pipeline/mine_ball_track_v2_hard_negatives.py`
- `product_pipeline/src/product_pipeline/render_ball_track_v2_fp_gate_demo.py`
- `product_pipeline/src/product_pipeline/render_ball_track_v2_review.py`
- [product_pipeline/src/product_pipeline/research/__init__.py](../../product_pipeline/src/product_pipeline/research/__init__.py)
- [product_pipeline/src/product_pipeline/research/associate_player_tracking_gt_pack_global_ids.py](../../product_pipeline/src/product_pipeline/research/associate_player_tracking_gt_pack_global_ids.py)
- [product_pipeline/src/product_pipeline/research/attach_ball_display_to_run.py](../../product_pipeline/src/product_pipeline/research/attach_ball_display_to_run.py)
- [product_pipeline/src/product_pipeline/research/benchmark_ball_track_v2.py](../../product_pipeline/src/product_pipeline/research/benchmark_ball_track_v2.py)
- [product_pipeline/src/product_pipeline/research/bootstrap_anchor_ball_hard_mining_pack.py](../../product_pipeline/src/product_pipeline/research/bootstrap_anchor_ball_hard_mining_pack.py)
- [product_pipeline/src/product_pipeline/research/bootstrap_ball_track_v2_gt_pack.py](../../product_pipeline/src/product_pipeline/research/bootstrap_ball_track_v2_gt_pack.py)
- [product_pipeline/src/product_pipeline/research/bootstrap_player_tracking_gt_pack.py](../../product_pipeline/src/product_pipeline/research/bootstrap_player_tracking_gt_pack.py)
- [product_pipeline/src/product_pipeline/research/build_ball_track_v2_hard_negative_contact_sheet.py](../../product_pipeline/src/product_pipeline/research/build_ball_track_v2_hard_negative_contact_sheet.py)
- [product_pipeline/src/product_pipeline/research/cache_player_detection_candidates.py](../../product_pipeline/src/product_pipeline/research/cache_player_detection_candidates.py)
- [product_pipeline/src/product_pipeline/research/calibration_comparison.py](../../product_pipeline/src/product_pipeline/research/calibration_comparison.py)
- [product_pipeline/src/product_pipeline/research/compare_ball_track_v2_gt_pack_summaries.py](../../product_pipeline/src/product_pipeline/research/compare_ball_track_v2_gt_pack_summaries.py)
- [product_pipeline/src/product_pipeline/research/compare_player_tracking_gt_pack_summaries.py](../../product_pipeline/src/product_pipeline/research/compare_player_tracking_gt_pack_summaries.py)
- [product_pipeline/src/product_pipeline/research/evaluate_ball_track_v2_gt.py](../../product_pipeline/src/product_pipeline/research/evaluate_ball_track_v2_gt.py)
- [product_pipeline/src/product_pipeline/research/evaluate_ball_track_v2_gt_pack.py](../../product_pipeline/src/product_pipeline/research/evaluate_ball_track_v2_gt_pack.py)
- [product_pipeline/src/product_pipeline/research/evaluate_player_tracking_global_identity_gt_pack.py](../../product_pipeline/src/product_pipeline/research/evaluate_player_tracking_global_identity_gt_pack.py)
- [product_pipeline/src/product_pipeline/research/evaluate_player_tracking_global_identity_oracle.py](../../product_pipeline/src/product_pipeline/research/evaluate_player_tracking_global_identity_oracle.py)
- [product_pipeline/src/product_pipeline/research/export_ball_hard_mining_frames.py](../../product_pipeline/src/product_pipeline/research/export_ball_hard_mining_frames.py)
- [product_pipeline/src/product_pipeline/research/export_ball_track_v2_gt_fp_review_pack.py](../../product_pipeline/src/product_pipeline/research/export_ball_track_v2_gt_fp_review_pack.py)
- [product_pipeline/src/product_pipeline/research/export_ball_track_v2_gt_frames.py](../../product_pipeline/src/product_pipeline/research/export_ball_track_v2_gt_frames.py)
- [product_pipeline/src/product_pipeline/research/export_ball_track_v2_gt_miss_review_pack.py](../../product_pipeline/src/product_pipeline/research/export_ball_track_v2_gt_miss_review_pack.py)
- [product_pipeline/src/product_pipeline/research/export_ball_track_v2_reviewed_hard_negatives.py](../../product_pipeline/src/product_pipeline/research/export_ball_track_v2_reviewed_hard_negatives.py)
- [product_pipeline/src/product_pipeline/research/export_ball_training_coco.py](../../product_pipeline/src/product_pipeline/research/export_ball_training_coco.py)
- [product_pipeline/src/product_pipeline/research/export_player_tracking_failure_review.py](../../product_pipeline/src/product_pipeline/research/export_player_tracking_failure_review.py)
- [product_pipeline/src/product_pipeline/research/export_player_tracking_global_identity_review.py](../../product_pipeline/src/product_pipeline/research/export_player_tracking_global_identity_review.py)
- [product_pipeline/src/product_pipeline/research/export_player_tracking_gt_frames.py](../../product_pipeline/src/product_pipeline/research/export_player_tracking_gt_frames.py)
- [product_pipeline/src/product_pipeline/research/export_player_tracking_mot_challenge.py](../../product_pipeline/src/product_pipeline/research/export_player_tracking_mot_challenge.py)
- [product_pipeline/src/product_pipeline/research/filter_player_tracks_by_score.py](../../product_pipeline/src/product_pipeline/research/filter_player_tracks_by_score.py)
- [product_pipeline/src/product_pipeline/research/gate_ball_track_v2_candidate.py](../../product_pipeline/src/product_pipeline/research/gate_ball_track_v2_candidate.py)
- [product_pipeline/src/product_pipeline/research/mine_ball_flicker_positive_pack.py](../../product_pipeline/src/product_pipeline/research/mine_ball_flicker_positive_pack.py)
- [product_pipeline/src/product_pipeline/research/mine_ball_track_v2_hard_negatives.py](../../product_pipeline/src/product_pipeline/research/mine_ball_track_v2_hard_negatives.py)
- [product_pipeline/src/product_pipeline/research/render_ball_track_v2_fp_gate_demo.py](../../product_pipeline/src/product_pipeline/research/render_ball_track_v2_fp_gate_demo.py)
- [product_pipeline/src/product_pipeline/research/render_ball_track_v2_review.py](../../product_pipeline/src/product_pipeline/research/render_ball_track_v2_review.py)
- [product_pipeline/src/product_pipeline/research/retrack_player_candidates.py](../../product_pipeline/src/product_pipeline/research/retrack_player_candidates.py)
- [product_pipeline/src/product_pipeline/research/reuse_ball_track_v2_gt_pack_labels.py](../../product_pipeline/src/product_pipeline/research/reuse_ball_track_v2_gt_pack_labels.py)
- [product_pipeline/src/product_pipeline/research/reuse_player_tracking_gt_pack_labels.py](../../product_pipeline/src/product_pipeline/research/reuse_player_tracking_gt_pack_labels.py)
- [product_pipeline/src/product_pipeline/research/run_ball_track_v2.py](../../product_pipeline/src/product_pipeline/research/run_ball_track_v2.py)
- [product_pipeline/src/product_pipeline/research/scale_ball_track_v2_gt_pack_labels.py](../../product_pipeline/src/product_pipeline/research/scale_ball_track_v2_gt_pack_labels.py)
- [product_pipeline/src/product_pipeline/research/serve_ball_hard_mining_labeler.py](../../product_pipeline/src/product_pipeline/research/serve_ball_hard_mining_labeler.py)
- [product_pipeline/src/product_pipeline/research/serve_ball_track_v2_fp_review.py](../../product_pipeline/src/product_pipeline/research/serve_ball_track_v2_fp_review.py)
- [product_pipeline/src/product_pipeline/research/serve_ball_track_v2_gt_labeler.py](../../product_pipeline/src/product_pipeline/research/serve_ball_track_v2_gt_labeler.py)
- [product_pipeline/src/product_pipeline/research/serve_player_tracking_gt_labeler.py](../../product_pipeline/src/product_pipeline/research/serve_player_tracking_gt_labeler.py)
- [product_pipeline/src/product_pipeline/research/sweep_ball_track_v2.py](../../product_pipeline/src/product_pipeline/research/sweep_ball_track_v2.py)
- [product_pipeline/src/product_pipeline/research/sweep_player_tracker_candidates.py](../../product_pipeline/src/product_pipeline/research/sweep_player_tracker_candidates.py)
- [product_pipeline/src/product_pipeline/research/sweep_player_tracklet_stitching.py](../../product_pipeline/src/product_pipeline/research/sweep_player_tracklet_stitching.py)
- `product_pipeline/src/product_pipeline/retrack_player_candidates.py`
- `product_pipeline/src/product_pipeline/reuse_ball_track_v2_gt_pack_labels.py`
- `product_pipeline/src/product_pipeline/reuse_player_tracking_gt_pack_labels.py`
- `product_pipeline/src/product_pipeline/run_ball_track_v2.py`
- `product_pipeline/src/product_pipeline/scale_ball_track_v2_gt_pack_labels.py`
- `product_pipeline/src/product_pipeline/serve_ball_hard_mining_labeler.py`
- `product_pipeline/src/product_pipeline/serve_ball_track_v2_fp_review.py`
- `product_pipeline/src/product_pipeline/serve_ball_track_v2_gt_labeler.py`
- `product_pipeline/src/product_pipeline/serve_player_tracking_gt_labeler.py`
- `product_pipeline/src/product_pipeline/sweep_ball_track_v2.py`
- `product_pipeline/src/product_pipeline/sweep_player_tracker_candidates.py`
- `product_pipeline/src/product_pipeline/sweep_player_tracklet_stitching.py`
- [product_pipeline/src/product_pipeline/wiki_audit_verify.py](../../product_pipeline/src/product_pipeline/wiki_audit_verify.py)
- [product_pipeline/tests/test_associate_player_tracking_gt_pack_global_ids.py](../../product_pipeline/tests/test_associate_player_tracking_gt_pack_global_ids.py)
- [product_pipeline/tests/test_attach_ball_display_to_run.py](../../product_pipeline/tests/test_attach_ball_display_to_run.py)
- [product_pipeline/tests/test_benchmark_ball_track_v2.py](../../product_pipeline/tests/test_benchmark_ball_track_v2.py)
- [product_pipeline/tests/test_bootstrap_anchor_ball_hard_mining_pack.py](../../product_pipeline/tests/test_bootstrap_anchor_ball_hard_mining_pack.py)
- [product_pipeline/tests/test_bootstrap_ball_track_v2_gt_pack.py](../../product_pipeline/tests/test_bootstrap_ball_track_v2_gt_pack.py)
- [product_pipeline/tests/test_bootstrap_player_tracking_gt_pack.py](../../product_pipeline/tests/test_bootstrap_player_tracking_gt_pack.py)
- [product_pipeline/tests/test_build_ball_track_v2_hard_negative_contact_sheet.py](../../product_pipeline/tests/test_build_ball_track_v2_hard_negative_contact_sheet.py)
- [product_pipeline/tests/test_cache_player_detection_candidates.py](../../product_pipeline/tests/test_cache_player_detection_candidates.py)
- [product_pipeline/tests/test_calibration_comparison.py](../../product_pipeline/tests/test_calibration_comparison.py)
- [product_pipeline/tests/test_compare_ball_track_v2_gt_pack_summaries.py](../../product_pipeline/tests/test_compare_ball_track_v2_gt_pack_summaries.py)
- [product_pipeline/tests/test_compare_player_tracking_gt_pack_summaries.py](../../product_pipeline/tests/test_compare_player_tracking_gt_pack_summaries.py)
- [product_pipeline/tests/test_evaluate_ball_track_v2_gt.py](../../product_pipeline/tests/test_evaluate_ball_track_v2_gt.py)
- [product_pipeline/tests/test_evaluate_ball_track_v2_gt_pack.py](../../product_pipeline/tests/test_evaluate_ball_track_v2_gt_pack.py)
- [product_pipeline/tests/test_evaluate_player_tracking_global_identity_gt_pack.py](../../product_pipeline/tests/test_evaluate_player_tracking_global_identity_gt_pack.py)
- [product_pipeline/tests/test_evaluate_player_tracking_global_identity_oracle.py](../../product_pipeline/tests/test_evaluate_player_tracking_global_identity_oracle.py)
- [product_pipeline/tests/test_export_ball_hard_mining_frames.py](../../product_pipeline/tests/test_export_ball_hard_mining_frames.py)
- [product_pipeline/tests/test_export_ball_track_v2_gt_frames.py](../../product_pipeline/tests/test_export_ball_track_v2_gt_frames.py)
- [product_pipeline/tests/test_export_ball_track_v2_gt_miss_review_pack.py](../../product_pipeline/tests/test_export_ball_track_v2_gt_miss_review_pack.py)
- [product_pipeline/tests/test_export_ball_training_coco.py](../../product_pipeline/tests/test_export_ball_training_coco.py)
- [product_pipeline/tests/test_export_player_tracking_failure_review.py](../../product_pipeline/tests/test_export_player_tracking_failure_review.py)
- [product_pipeline/tests/test_export_player_tracking_global_identity_review.py](../../product_pipeline/tests/test_export_player_tracking_global_identity_review.py)
- [product_pipeline/tests/test_export_player_tracking_gt_frames.py](../../product_pipeline/tests/test_export_player_tracking_gt_frames.py)
- [product_pipeline/tests/test_export_player_tracking_mot_challenge.py](../../product_pipeline/tests/test_export_player_tracking_mot_challenge.py)
- [product_pipeline/tests/test_filter_player_tracks_by_score.py](../../product_pipeline/tests/test_filter_player_tracks_by_score.py)
- [product_pipeline/tests/test_gate_ball_track_v2_candidate.py](../../product_pipeline/tests/test_gate_ball_track_v2_candidate.py)
- [product_pipeline/tests/test_mine_ball_track_v2_hard_negatives.py](../../product_pipeline/tests/test_mine_ball_track_v2_hard_negatives.py)
- [product_pipeline/tests/test_retrack_player_candidates.py](../../product_pipeline/tests/test_retrack_player_candidates.py)
- [product_pipeline/tests/test_reuse_ball_track_v2_gt_pack_labels.py](../../product_pipeline/tests/test_reuse_ball_track_v2_gt_pack_labels.py)
- [product_pipeline/tests/test_reuse_player_tracking_gt_pack_labels.py](../../product_pipeline/tests/test_reuse_player_tracking_gt_pack_labels.py)
- [product_pipeline/tests/test_run_ball_track_v2.py](../../product_pipeline/tests/test_run_ball_track_v2.py)
- [product_pipeline/tests/test_scale_ball_track_v2_gt_pack_labels.py](../../product_pipeline/tests/test_scale_ball_track_v2_gt_pack_labels.py)
- [product_pipeline/tests/test_serve_ball_hard_mining_labeler.py](../../product_pipeline/tests/test_serve_ball_hard_mining_labeler.py)
- [product_pipeline/tests/test_serve_ball_track_v2_gt_labeler.py](../../product_pipeline/tests/test_serve_ball_track_v2_gt_labeler.py)
- [product_pipeline/tests/test_serve_player_tracking_gt_labeler.py](../../product_pipeline/tests/test_serve_player_tracking_gt_labeler.py)
- [product_pipeline/tests/test_sweep_ball_track_v2.py](../../product_pipeline/tests/test_sweep_ball_track_v2.py)
- [scripts/compare_calibration_projection.py](../../scripts/compare_calibration_projection.py)
- [skills/skillytics-product-pipeline/SKILL.md](../../skills/skillytics-product-pipeline/SKILL.md)
- [wiki/audit/drafts/2026-06-22-12ffafab-product-e3e51577.md](../../wiki/audit/drafts/2026-06-22-12ffafab-product-e3e51577.md)
- [wiki/audit/drafts/2026-06-25-2bd50bce-product-c50377d2.md](../../wiki/audit/drafts/2026-06-25-2bd50bce-product-c50377d2.md)
- [wiki/audit/drafts/2026-06-25-3374384e-product-30e5810a.md](../../wiki/audit/drafts/2026-06-25-3374384e-product-30e5810a.md)
- [wiki/audit/drafts/2026-06-25-4f460d52-product-3d829661.md](../../wiki/audit/drafts/2026-06-25-4f460d52-product-3d829661.md)
- [wiki/audit/drafts/2026-06-28-49416bb0-product-85077e77.md](../../wiki/audit/drafts/2026-06-28-49416bb0-product-85077e77.md)
- [wiki/audit/drafts/2026-06-28-d84d4c9f-product-7836776d.md](../../wiki/audit/drafts/2026-06-28-d84d4c9f-product-7836776d.md)
- [wiki/audit/drafts/2026-07-01-5a8a2472-product-a0260b6d.md](../../wiki/audit/drafts/2026-07-01-5a8a2472-product-a0260b6d.md)
- [wiki/audit/drafts/2026-07-01-9567716b-product-a0260b6d.md](../../wiki/audit/drafts/2026-07-01-9567716b-product-a0260b6d.md)
- [wiki/audit/drafts/2026-07-01-f25b8b38-product-5502d112.md](../../wiki/audit/drafts/2026-07-01-f25b8b38-product-5502d112.md)
- [wiki/audit/drafts/2026-07-02-5bfa4728-product-214454d7.md](../../wiki/audit/drafts/2026-07-02-5bfa4728-product-214454d7.md)
- [wiki/audit/drafts/2026-07-02-e1cc051b-product-1b95b29a.md](../../wiki/audit/drafts/2026-07-02-e1cc051b-product-1b95b29a.md)
- [wiki/audit/drafts/2026-07-03-25ce27ff-product-b495a409.md](../../wiki/audit/drafts/2026-07-03-25ce27ff-product-b495a409.md)
- [wiki/audit/drafts/2026-07-03-c3b1a1e9-product-e98affbc.md](../../wiki/audit/drafts/2026-07-03-c3b1a1e9-product-e98affbc.md)
- [wiki/audit/drafts/2026-07-04-03278d00-product-23ac184f.md](../../wiki/audit/drafts/2026-07-04-03278d00-product-23ac184f.md)
- [wiki/audit/drafts/2026-07-04-7d9b3b5f-product-01c67bf8.md](../../wiki/audit/drafts/2026-07-04-7d9b3b5f-product-01c67bf8.md)
- [wiki/audit/drafts/2026-07-04-ORIG_HEAD-product-08d4b01a.md](../../wiki/audit/drafts/2026-07-04-ORIG_HEAD-product-08d4b01a.md)
- [wiki/audit/drafts/2026-07-13-07c52e1-product-91637531.md](../../wiki/audit/drafts/2026-07-13-07c52e1-product-91637531.md)
- [wiki/audit/drafts/2026-07-19-2aaa83c-product-05613426.md](../../wiki/audit/drafts/2026-07-19-2aaa83c-product-05613426.md)
- [wiki/audit/drafts/2026-07-19-568445c-product-0accce03.md](../../wiki/audit/drafts/2026-07-19-568445c-product-0accce03.md)
- [wiki/audit/product-change-log.md](../../wiki/audit/product-change-log.md)
- [wiki/core/ball-tracker-and-game-analytics.md](../../wiki/core/ball-tracker-and-game-analytics.md)

## Suggested Knowledge Pages

- [[wiki/research/ball-tracker-program]]
- [[wiki/catalogs/models-and-weights]]
- [[wiki/catalogs/benchmarks-and-gt]]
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
