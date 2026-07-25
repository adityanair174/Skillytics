---
type: decision
title: Trust-Aware Ball Minimap Display Default
slug: brain/decisions/dec-2026-07-18-ball-minimap-display-default
tags:
- skillytics
- brain
- decision
- product
- ball
- minimap
- accepted
decision_id: DEC-2026-07-18-BALL-MINIMAP-DISPLAY
decision_type: product
decision_status: accepted
updated: 2026-07-18
summary: Promote the trust-aware, zero-lag ball display timeline as the default product minimap path while preserving the sanitized raw timeline for analytics and audit.
source_paths:
- product_pipeline/configs/pipeline.default.yaml
- product_pipeline/src/product_pipeline/ball_tracking.py
- product_pipeline/src/product_pipeline/field_map_export.py
- product_pipeline/src/product_pipeline/run_game.py
- product_pipeline/scripts/compare_ball_minimap_stability.py
- docs/agent-playbooks/ball-minimap-stability-2026-07-18.md
---

# Trust-Aware Ball Minimap Display Default

## Context

The legacy product minimap rendered the raw fused ball timeline directly. It
could reconnect rejected predictions, large edge clamps, camera disagreements,
and long missing intervals into visible white arcs or one-frame jumps. The
detector weights were not the primary cause of those display disturbances.

## What We Decided

1. `pipeline.default.yaml` uses zero-frame ball interpolation, agreement-aware
   fusion, a 35 m/s ball gate, and a 0.75 m projection-clamp limit.
2. Every canonical run with ball input builds `ball_timeline_display.json` and
   uses that trust-aware timeline for the product minimap automatically.
3. The product trail is 15 frames, expires by video-frame age, and breaks on
   gaps, uncertainty, implausible speed, or a high-speed camera switch.
4. Centered robust smoothing remains display-only. Analytics continue to use
   the unsmoothed sanitized `ball_timeline.json`.
5. Uncertain surviving measurements may render as hollow markers but never
   contribute to a solid trail.

No opt-in CLI flag or launch profile is required. A local ball checkpoint or a
reusable per-camera ball-track bundle is still required to produce a ball
timeline at all.

## Evidence

- QF1 smoothing-only p95 acceleration reduction: `63.19%`.
- Game4 smoothing-only p95 acceleration reduction: `77.77%`.
- Presentation p95 acceleration reduction: `69.94%` on QF1 and `90.96%` on
  Game4.
- p95 smoothing displacement: `0.084 m` on QF1 and `0.100 m` on Game4.
- Trail-integrity violations: `0` on both clips.
- Final A/B artifacts were rendered from clean implementation commit
  `47fcd9956b75997edd972dc8cc8d2684fad9ed65`.
- Ball-derived analytics side-effect audit: Game4 changed from 24 to 23 touches,
  11 to 10 pass attempts, and 14.93 s to 14.30 s assigned possession; QF1
  retained exactly 1 touch, 0 passes, and 0.13 s assigned possession. This is
  not a suspicious event-count swing, but neither clip supplies statistics GT.
- Possession percentages are normalized by detected-ball frames. They can rise
  when rejected frames shrink that denominator even if absolute possession time
  falls, so promotion monitoring should compare both seconds and percentages.

## Boundaries

- This promotes a fusion, trust, and presentation contract; it does not change
  or certify detector weights.
- The frozen `hybrid_moderate` detector decision remains in force.
- Absolute ball-position accuracy still requires labeled ground truth.
- Airborne-ball metric position cannot be recovered by a 2D ground-plane
  homography and remains future 3D work.

## Review Triggers

- Reopen if multi-clip labeled evaluation shows material trusted-position
  accuracy loss or visible-recall loss.
- On every newly calibrated ground, inspect the projection-clamp rejection rate
  and touchline review frames. A spatially clustered increase is a calibration
  audit trigger, not a reason to silently loosen the 0.75 m product gate.
- Reopen when a 3D/airborne-ball model is ready for controlled comparison.
- Do not restore raw interpolation or weaken trust gates solely to make the dot
  appear more often.
