---
type: decision
title: Minimap Review Output And Promotion Gates
slug: brain/decisions/dec-2026-06-14-minimap-review-output-and-promotion-gates
tags:
- skillytics
- brain
- decision
- product
- calibration
- minimap
- accepted
decision_id: DEC-2026-06-14-MINIMAP-REVIEW-OUTPUT
decision_type: product
decision_status: accepted
updated: 2026-06-14
summary: Every pipeline run must produce a review combo video with left raw detections, right raw detections, and the minimap below; calibration promotion remains gated by fresh projection, fresh global association, active-player filtering, edge-anchor checks, and raw ball pixel evidence.
source_paths:
- product_pipeline/src/product_pipeline/overlay_export.py
- product_pipeline/src/product_pipeline/run_game.py
- product_pipeline/src/product_pipeline/metric_projection.py
- product_pipeline/src/product_pipeline/ball_tracking.py
- scripts/evaluate_game4_candidate_promotion.py
- scripts/prepare_edge_anchor_repair_pack.py
---

# Minimap Review Output And Promotion Gates

## Context

The user repeatedly asked for the minimap to be judged against the actual camera evidence, not as a standalone dot video. The required artifact is: top row `left raw view + detections` and `right raw view + detections`, with the minimap rendered underneath. This is the visual truth surface for calibration, global-ID, and ball review.

The game4 candidate calibration improved central mapping and fixed the specific L7 probe (`W=2.32m`, inside expected `W=0..5`), but failed promotion because edge extrapolation and fusion tail errors remained.

## What We Decided

1. Every normal pipeline run must produce `review_combo_overlay.mp4`: left detections and right detections above, minimap below.
2. The standard minimap visual style is the Claude-style dark pitch (`field_map.pitch_style: claude_dark`), not the older green striped renderer.
3. Minimap rendering must use active-player filtering: person detections that project off-field, are repeatedly off-field, or are too short-lived are marked as `off_field_person` and withheld from the minimap fusion/render path.
4. After any calibration change, the pipeline must reproject detections and rerun fresh global association. Stale `global_track_map.csv` is not valid across calibration candidates.
5. Ball promotion requires raw camera evidence. The fused ball timeline must preserve the winning camera's raw pixel center/bbox/frame metadata, and the output bundle must also write per-camera ball tracks (`ball_tracks_left.json`, `ball_tracks_right.json`) so ball positions can be reprojected or re-fused without rerunning the detector.
6. Calibration promotion is blocked until edge-anchor repair passes numeric gates; a pretty minimap is not enough.

## Promotion Gates

- Left/right projected detection clamp rate should be `<= 2.0%`.
- Fresh fusion p90 agreement should be `<= 1.8m`.
- Known-good probes, such as L7 in game4 frame 1222, must remain in the expected field band after any repair.
- The review combo video must be inspected, not only the standalone minimap.
- Ball-ready promotion requires raw ball pixel evidence (`ball_timeline.json` plus per-camera ball tracks) or a fresh ball detector run under the candidate calibration.

## Current Game4 Evidence

- Candidate verdict: `do_not_promote`.
- Active-player filter removed `1,450` tracked person detections from minimap input.
- Remaining failures: left clamp `9.2171%`, right clamp `2.4015%`, fresh fusion p90 `1.8826m`.
- Edge-anchor repair pack: `output/game4_edge_anchor_repair/edge_anchor_repair_targets.md`.
- Promotion eval report: `output/game4_candidate_promotion_eval/promotion_eval_report.md`.

## Consequences

- Future pipeline outputs should include `review_combo_overlay.mp4` in the manifest.
- Standalone dot/minimap videos are insufficient for user acceptance unless paired with raw detection views.
- Human-in-loop calibration remains an accepted MVP path: click the missing edge anchors, rerun solve/eval, then promote only if the gates pass.
