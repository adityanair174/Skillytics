# Ball Tracking Continuity Debug Notes

Purpose: keep the current ball-tracking diagnosis explicit so future iterations do not overfit to the wrong failure mode.

## Accepted Product Resolution — 2026-07-18

The downstream continuity problem is now fixed, promoted as the product
default, and validated on QF1 plus the 90-second Game4 evaluation clip. See
[`ball-minimap-stability-2026-07-18.md`](ball-minimap-stability-2026-07-18.md)
for the diagnosis, implementation contract, exact commands, quantitative A/B,
and review videos.

Key correction to the earlier notes below: the renderer gap reset was necessary
but not sufficient. Interpolation was also resurrecting sanitizer rejections,
out-of-field projections were being pinned to the boundary without clamp
metadata, adjacent-frame jumps bypassed the renderer speed reset, and the raw
analytics timeline had no separate trust-aware display path. The accepted
implementation addresses all four and leaves the detector weights unchanged.

The remainder of this document is retained as historical context for the
earlier bounded continuity-gate experiment.

## Earlier Diagnosis

The calibrated `qf1` run showed that cross-camera consistency is useful but not the primary fix for the observed minimap spikes.

Evidence from `output/qf1_calibrated_test`:

- left camera ball detections: 166 frames
- right camera ball detections: 14 frames
- simultaneous left+right ball detections: 6 / 299 frames
- largest fused jump: about 21 m across a 38-frame no-ball gap

That means the cameras are mostly complementary for the ball in this clip. A cross-camera chooser only fires when both cameras detect the ball at the same aligned frame, so it cannot fix most single-camera ghost/reacquire artifacts.

The visible minimap spike was mainly a display-continuity problem:

- the ball timeline went dark for a long gap
- the next reacquire was far away but physically plausible over the elapsed time
- `field_map_export.py` kept the old ball trail and drew a white line from the stale point to the reacquire point

## Implemented Direction

Current branch changes address two separate layers:

1. Pixel tracker continuity:
   - optional continuity gate remains opt-in
   - normal track confirmation still uses `min_confirm_hits`
   - broad reacquire/full-frame candidates get probation
   - candidates that jump too far from the predicted center are rejected after the track is confirmed

2. Field-map/minimap continuity:
   - fused timeline sanitizer rejects low-confidence prediction points clamped to the field edge when `field_spec` is available
   - `run_game.py` passes `field_spec` into `fuse_ball_timelines`
   - field-map rendering resets the ball trail after long no-ball gaps or implausible display-speed jumps

## Fast Validation Performed

Focused unit tests:

```bash
PYTHONPATH=product_pipeline/src .vision/bin/python -m pytest \
  product_pipeline/tests/test_ball_tracking.py \
  product_pipeline/tests/test_ball_track_manager_v2.py \
  product_pipeline/tests/test_run_ball_track_v2.py \
  product_pipeline/tests/test_field_map_export.py -q
```

Result: 48 passed.

Artifact-level qf1 check:

- re-fused saved calibrated `qf1` left/right ball tracks with current code
- low-confidence edge predictions rejected: 4 frames
- rendered field map from the re-fused timeline
- ball trail resets: 3

## Validation Still Needed

Do not promote the continuity-gate tracker config from unit tests alone.

Before promotion, run the paired benchmark on GPU or with a bounded local smoke path and compare:

- visible recall
- out-of-frame false-positive frames
- occluded false-positive frames
- non-visible false-positive rate
- manager stats: `continuity_jump_rejects`, `candidate_probation_commits`, `full_frame_sweeps`
- rendered minimap review on `qf1` and `game4`

Local RF-DETR full 45-second anchor smoke was interrupted because it was too slow on the current machine. It was processing the trimmed 45-second `anchor_jan19_cam0` clip, not a full match, but repeated full-frame tiled RF-DETR inference made it impractical for tight iteration.

## Local Bounded Smoke Path

Use bounded no-video runs for local iteration:

```bash
PYTHONPATH=product_pipeline/src .vision/bin/python -m product_pipeline.research.run_ball_track_v2 \
  --input-video /Users/adityanair/Desktop/Footy-videos-Adi/test_videos/paired_benchmark_v2/anchor_jan19_cam0.mp4 \
  --weights data/finetune/cam1_open_ground_v1/trained_artifacts/phase2g_diverse_v1/runs/phase2g-output/checkpoint_best_total.pth \
  --output-dir /tmp/skillytics_bounded_ball_smoke_30f \
  --run-tag continuity_gate_30f \
  --config-json product_pipeline/configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.continuity_confirm_gate.json \
  --no-annotated-video \
  --start-frame 0 \
  --max-frames 30
```

Fast validation result on `anchor_jan19_cam0`, frames 0-29:

- baseline 4x8: 30 / 30 ball frames, 30 detections, 0 predictions, 0 resets
- continuity-gate 4x8: 30 / 30 ball frames, 30 detections, 0 predictions, 0 resets
- continuity-gate internal jump rejects: 7

Interpretation: the retuned continuity gate can reject suspect association candidates without suppressing normal local tracking on this clean opening slice. This is only a bounded smoke, not a promotion benchmark.
