# Ball Minimap Stability — 2026-07-18

Status: promoted as the default product minimap ball path after acceptance on
the QF1 10-second diagnostic clip and the Game4 90-second evaluation clip. The
canonical launcher and direct `run_game` require no stabilization flag.
Implemented on `codex/ball-minimap-stability`, based on
`feature/global-reid-v2` at `2676b21`.

The final QF1 and Game4 artifacts were rendered from implementation commit
`47fcd9956b75997edd972dc8cc8d2684fad9ed65`. Both manifests record
`git_dirty=false` and zero status entries; the rendered videos contain exactly
299 and 2,700 frames respectively.

## Outcome

The long white ball arcs, touchline streaks, and one-frame minimap jumps were
not primarily a weak ball detector. They were downstream trust and rendering
failures:

1. The sanitizer rejected impossible measurements, then interpolation filled
   some of those same frames and made them detected again.
2. Ball projections outside the calibrated ground plane were clamped to the
   pitch boundary with no retained clamp distance, making an out-of-field
   projection look like an exact touchline position.
3. When both cameras disagreed, the higher detector score won without the
   disagreement being exposed to the display layer.
4. The minimap drew the raw fused timeline with a 30-frame trail. Its speed
   reset skipped adjacent-frame jumps (`gap > 1`), and it reused the player's
   12.5 m/s display threshold instead of a ball-specific limit.
5. No display-only robust smoothing existed. Analytics and presentation had to
   consume the same coordinates.

The detector weights and per-camera tracker are unchanged. This change fixes
the projection, fusion, sanitization, and minimap presentation gaps on top of
their existing outputs.

## Root-Cause Evidence

- Legacy interpolation resurrected 5 of 8 filled QF1 frames and 168 of 258
  filled Game4 frames that the sanitizer had explicitly marked
  `rejected_velocity` or `rejected_edge_prediction`.
- In QF1 frame 28, the old display pinned an unclamped x coordinate of
  40.35 m to the 37.25 m touchline (3.10 m clamp). Frame 44 was 1.94 m beyond
  the same boundary. These became a false edge trail.
- On Game4, 306 fused rows recorded camera disagreement above 1.5 m. The final
  display retains 177 surviving disagreement measurements as hollow uncertain
  points and excludes all of them from the solid trail.
- The old Game4 video visibly drew full-field ball arcs at frames 1166–1174
  and 2108–2111. The accepted candidate breaks both trails.

## Implemented Contract

### Measurement and fusion timeline

- Preserve `ball_xy_m_unclamped`, `projection_clamp_distance_m`, and
  `projection_clamped` on new ball tracks.
- Backfill the same metadata from `projection_input_px` on reused bundles.
- Use the actual video FPS for ball velocity sanitization.
- Preserve rejected measurement metadata for audit instead of replacing the
  row with a three-field stub.
- Never interpolate through an explicitly rejected row and only use real
  `source=detection` endpoints.
- Product default interpolation is zero frames.
- Confidence-weight two cameras only when both are real detections and agree
  within 1.5 m. Record agreement distance and the fusion decision on every
  surviving measurement.
- Reject projections clamped by more than 0.75 m from the analytics timeline.

### Product display timeline

- Keep analytics on the sanitized measurement timeline.
- Export a separate `ball_timeline_display.json` for the product minimap.
- Drop tracker predictions and legacy interpolations from the product dot.
- Hide clamp distances over 0.75 m.
- Show surviving edge-clamped or camera-disagreeing positions as hollow orange
  uncertainty markers, never as solid trail points.
- Split the trail across every gap, uncertainty, implausible ball speed, and
  high-speed camera switch.
- Apply a centered 3-point median followed by two centered `[1, 2, 1] / 4`
  passes inside each trusted segment. The filter is offline/zero-lag and
  preserves constant-velocity motion.
- Use a 15-frame ball trail and a ball-specific 35 m/s render gate.
- Age trail points by video frame, so the white trail expires during long or
  terminal no-ball gaps even when no future detection arrives to reset it.
- Do not persist an uncertain point as the renderer's last-known ghost.

## Quantitative A/B

The validator calculates motion only inside contiguous trusted segments and
does not bridge missing or uncertain rows. It reports two distinct comparisons.

End-to-end presentation stability includes the deliberate trust filtering as
well as smoothing:

| Clip | Legacy p95 acceleration | Trusted display p95 acceleration | Presentation reduction | Legacy p95 speed | Trusted display p95 speed | Trail violations |
|---|---:|---:|---:|---:|---:|---:|
| QF1, 299 frames | 247.21 m/s² | 74.30 m/s² | 69.94% | 16.86 m/s | 10.06 m/s | 0 |
| Game4, 2,700 frames | 733.57 m/s² | 66.35 m/s² | 90.96% | 32.82 m/s | 11.67 m/s | 0 |

The smoothing-only comparison uses the exact same trusted samples and segment
boundaries before and after filtering:

| Clip | Trusted raw p95 acceleration | Smoothed p95 acceleration | Smoothing-only reduction | p95 displacement | Max displacement |
|---|---:|---:|---:|---:|---:|
| QF1 | 201.87 m/s² | 74.30 m/s² | 63.19% | 0.084 m | 0.157 m |
| Game4 | 298.48 m/s² | 66.35 m/s² | 77.77% | 0.100 m | 0.487 m |

Acceptance gates for both clips:

- same-sample p95 acceleration reduction at least 50%: pass
- p95 smoothing displacement at most 0.5 m: pass
- zero trail-integrity violations: pass

The manifest `counts`, `identity`, and `production_readiness` objects are
identical versus the corresponding ReID baselines, as are the saved detection
and global-track timelines. Player metric files do change because possession,
touch, and pass fields consume the corrected ball timeline.

These results validate display stability and honest uncertainty handling, not
absolute detector accuracy. No labeled ball-position ground truth was used,
and the existing detector weights are unchanged.

## Visibility and Honesty Tradeoff

The display is intentionally more conservative:

| Clip | Raw sanitized detected | Display detected | Trusted trail points | Uncertain points |
|---|---:|---:|---:|---:|
| QF1 | 101 / 299 | 89 / 299 | 87 | 2 |
| Game4 | 1,886 / 2,700 | 1,695 / 2,700 | 1,430 | 265 |

QF1 rejected 60 and Game4 rejected 210 measurements whose ground-plane
projection was more than 0.75 m outside the field. This lowers apparent recall,
but avoids claiming an exact ball position where the 2D ground-plane model has
no support. A missing or hollow dot is preferable to a fabricated full-field
trail.

The frame-aged renderer expired 63 QF1 and 705 Game4 trail points. Game4 ends
with a 52-frame no-ball interval and correctly reports zero trail points
remaining, which directly verifies that a stale trail cannot survive a terminal
gap.

## Reproduction

Run from the isolated worktree:

```bash
export PYTHONPATH="$PWD/product_pipeline/src"

/Users/adityanair/Dev/skillytics/.vision/bin/python -m pytest \
  -p no:cacheprovider -q \
  --ignore=product_pipeline/tests/test_wiki_audit_verify.py
```

Result with the existing local sample/model assets temporarily linked into the
isolated worktree after default promotion hardening: `320 passed in 5.76s`. The
focused ball, renderer, launcher, rerender, report, brain-writer, and
team-rerun suite also passed: `73 passed`. The wiki contract
test remains
environment-dependent in a worktree because its catalog references untracked
datasets and checkpoints, so it was the only test file excluded from the final
run.

QF1 candidate:

```bash
/Users/adityanair/Dev/skillytics/.vision/bin/python -u -m product_pipeline.run_game \
  --left-video /Users/adityanair/Dev/skillytics/data/test_clips/qf1_cam0_10s.mp4 \
  --right-video /Users/adityanair/Dev/skillytics/data/test_clips/qf1_cam1_10s.mp4 \
  --calibration-points product_pipeline/calibration/calibration_qf1_fisheye.yaml \
  --field-spec product_pipeline/calibration/field_37_25x27_75.yaml \
  --camera-intrinsics product_pipeline/calibration/camera_intrinsics_fisheye_checkerboard_runtime.json \
  --undistort-mode fisheye --fisheye-balance 0.0 --right-offset 0 \
  --config product_pipeline/configs/pipeline.default.yaml \
  --reuse-detections-from /Users/adityanair/Dev/skillytics/output/qf1_calibrated_test \
  --identity-mode reid --identity-split-feature osnet \
  --identity-split-change-threshold 0.30 \
  --team-seeds /Users/adityanair/Dev/skillytics/data_output/player_tracking_gt/global_reid_v2/qf1_10s_holdout/qf1_team_seeds.json \
  --output-dir /Users/adityanair/Dev/skillytics/output/qf1_10s_ball_minimap_stability_v1
```

Game4 candidate:

```bash
/Users/adityanair/Dev/skillytics/.vision/bin/python -u -m product_pipeline.run_game \
  --left-video /Users/adityanair/Dev/skillytics/data/test_clips/game4_cam0_53s_to_223s.mp4 \
  --right-video /Users/adityanair/Dev/skillytics/data/test_clips/game4_cam1_53s_to_223s.mp4 \
  --calibration-points product_pipeline/calibration/calibration_game4_bridged.yaml \
  --field-spec product_pipeline/calibration/field_37_25x27_75.yaml \
  --camera-intrinsics product_pipeline/calibration/camera_intrinsics_fisheye_checkerboard_runtime.json \
  --undistort-mode fisheye --fisheye-balance 0.0 --right-offset 0 \
  --config product_pipeline/configs/pipeline.default.yaml \
  --reuse-detections-from /Users/adityanair/Dev/skillytics/output/game4_prokick_90s_bridged_phase2i \
  --identity-mode reid --identity-split-feature osnet \
  --identity-split-change-threshold 0.30 --skip-team-detection \
  --output-dir /Users/adityanair/Dev/skillytics/output/game4_90s_ball_minimap_stability_v1
```

Metric reports:

```bash
/Users/adityanair/Dev/skillytics/.vision/bin/python \
  product_pipeline/scripts/compare_ball_minimap_stability.py \
  --baseline /Users/adityanair/Dev/skillytics/output/qf1_10s_reid_osnet_th030_dedup_seeded_v2/ball_timeline.json \
  --candidate /Users/adityanair/Dev/skillytics/output/qf1_10s_ball_minimap_stability_v1/ball_timeline_display.json \
  --fps 30 \
  --output /Users/adityanair/Dev/skillytics/output/qf1_10s_ball_minimap_stability_v1/ball_minimap_stability_metrics.json

/Users/adityanair/Dev/skillytics/.vision/bin/python \
  product_pipeline/scripts/compare_ball_minimap_stability.py \
  --baseline /Users/adityanair/Dev/skillytics/output/game4_prokick_90s_reid_osnet_split_v5_th030_dedup/ball_timeline.json \
  --candidate /Users/adityanair/Dev/skillytics/output/game4_90s_ball_minimap_stability_v1/ball_timeline_display.json \
  --fps 30 \
  --output /Users/adityanair/Dev/skillytics/output/game4_90s_ball_minimap_stability_v1/ball_minimap_stability_metrics.json
```

Attach a newly generated, display-ready ball timeline to an already validated
product run without rerunning detection, ReID, projection, metrics, or analytics:

```bash
PYTHONPATH=product_pipeline/src \
/Users/adityanair/Dev/skillytics/.vision/bin/python \
  -m product_pipeline.research.attach_ball_display_to_run \
  --run-dir /abs/path/output/validated_reid_run \
  --ball-display-timeline /abs/path/output/ball_staging/ball_timeline_display.json \
  --output-dir /abs/path/output/ball_staging/reid_attachment \
  --suffix phase2i_ball
```

The command reconstructs the saved run's recorded player bridge and zero-lag
render smoothing, then writes suffixed minimap, review-combo, and provenance
manifest artifacts. It refuses to overwrite an existing attachment or the
validated run's canonical videos.

To classify jerseys and render Team A / Team B colors at the same time, add a
match-local seed file:

```bash
PYTHONPATH=product_pipeline/src \
/Users/adityanair/Dev/skillytics/.vision/bin/python \
  -m product_pipeline.research.attach_ball_display_to_run \
  --run-dir /abs/path/output/validated_reid_run \
  --ball-display-timeline /abs/path/output/ball_staging/ball_timeline_display.json \
  --team-seeds /abs/path/team_seeds.json \
  --output-dir /abs/path/output/ball_staging/reid_team_attachment \
  --suffix phase2i_ball_team
```

This opt-in mode reads the saved ReID detections, global track map, player
metrics, polished/full field timelines, and original camera videos. It runs the
existing seeded jersey classifier in memory, applies the goalkeeper schedule,
and labels only the copies passed to the renderers. It requires a successful
classification containing both outfield teams, no unassigned sustained core
player, and at least `0.90` holdout accuracy when holdouts are supplied. It
writes an additive suffixed `team_identification` JSON. Detection, ReID,
projection, metrics, and analytics remain untouched. The before/after SHA-256
guard covers the seed file and every saved team-classification input as well as
the original ball-attachment inputs. Optional `source_identity_mode` and
`source_global_track_map_sha256` seed fields are checked before classification.
Omitting `--team-seeds` preserves the original ball-only attachment behavior.

## Review Artifacts

QF1:

- `/Users/adityanair/Dev/skillytics/output/qf1_10s_ball_minimap_stability_v1/review_combo_overlay.mp4`
- `/Users/adityanair/Dev/skillytics/output/qf1_10s_ball_minimap_stability_v1/review_combo_ball_stability_ab.mp4`
- `/Users/adityanair/Dev/skillytics/output/qf1_10s_ball_minimap_stability_v1/field_map_ball_stability_ab.mp4`
- `/Users/adityanair/Dev/skillytics/output/qf1_10s_ball_minimap_stability_v1/ball_stability_ab_contact_sheet.png`
- `/Users/adityanair/Dev/skillytics/output/qf1_10s_ball_minimap_stability_v1/field_map_ball_stability_ab_contact_sheet.png`
- `/Users/adityanair/Dev/skillytics/output/qf1_10s_ball_minimap_stability_v1/ball_minimap_stability_metrics.json`

Game4:

- `/Users/adityanair/Dev/skillytics/output/game4_90s_ball_minimap_stability_v1/review_combo_overlay.mp4`
- `/Users/adityanair/Dev/skillytics/output/game4_90s_ball_minimap_stability_v1/review_combo_ball_stability_ab.mp4`
- `/Users/adityanair/Dev/skillytics/output/game4_90s_ball_minimap_stability_v1/field_map_ball_stability_ab.mp4`
- `/Users/adityanair/Dev/skillytics/output/game4_90s_ball_minimap_stability_v1/ball_stability_ab_contact_sheet.png`
- `/Users/adityanair/Dev/skillytics/output/game4_90s_ball_minimap_stability_v1/field_map_ball_stability_ab_contact_sheet.png`
- `/Users/adityanair/Dev/skillytics/output/game4_90s_ball_minimap_stability_v1/ball_minimap_stability_metrics.json`

In every A/B artifact, baseline is left and candidate is right.

## QF2 Dedicated Ball Follow-up — 2026-07-19

The original accepted QF2 ReID review showed generic-detector `sports ball`
boxes in the two camera panes but had no dedicated ball tracker, ball timeline,
or minimap ball trail. Generic detections are now labeled `BALL CANDIDATE` in
camera overlays to make that distinction explicit.

QF2 was rerun with the Phase2i RF-DETR Base ball checkpoint and the promoted
4x8 exit-gate tracker configuration. The raw per-camera artifacts were then
passed through the product static-object and short-excursion filters before
fusion. This removed all 1,851 detections from a fixed right-camera object near
pixel `(270, 618)`; 1,091 of those detections sat across a coarse-grid boundary
and required the conservative 4 px seed expansion. The final filtered run was
rendered from clean commit `c8e86a02ca507ea5dd2d4ee603a3bacff7fbd10e`.

The accepted 2,700-frame display contains 1,649 visible ball measurements,
1,641 trusted trail measurements, and eight hollow uncertainty-only points.
There are zero trail-integrity violations. On the same trusted samples,
display smoothing reduces p95 acceleration by 65.03% while moving the ball by
only 0.040 m at p95. Visual review found no long fabricated arcs, no surviving
off-field static dot, and no trail attached to an uncertainty marker.

The new ball display was attached additively to the accepted QF2 ReID run. The
attachment did not recompute identity or analytics and verified that the source
identity artifacts were unchanged. Its camera panes retain the saved generic
`BALL CANDIDATE` boxes for review; only the minimap dot and trail are driven by
the dedicated Phase2i display timeline. Review artifacts:

- `/Users/adityanair/Dev/skillytics/output/qf2_reid_holdout_v1/qf2_90s_phase2i_ball_filtered_v2/reid_attachment/review_combo_overlay_qf2_phase2i_ball_v2.mp4`
- `/Users/adityanair/Dev/skillytics/output/qf2_reid_holdout_v1/qf2_90s_phase2i_ball_filtered_v2/reid_attachment/field_map_overlay_qf2_phase2i_ball_v2.mp4`
- `/Users/adityanair/Dev/skillytics/output/qf2_reid_holdout_v1/qf2_90s_phase2i_ball_filtered_v2/reid_attachment/ball_attachment_manifest_qf2_phase2i_ball_v2.json`
- `evidence/benchmarks/qf2-phase2i-ball-minimap-2026-07-19.json`

QF2 has no labeled ball ground truth. This result validates product wiring,
continuity, display trust, and visual stability, but it does not establish ball
detector precision/recall or absolute metric localization accuracy.

## Remaining Limitation and Next Experiment

The ball is projected through a 2D ground-plane homography. An airborne ball
does not lie on that plane, so no display filter can recover its true metric
position. The next detector/tracker campaign should be driven by manually
reviewed QF1 + Game4 ground truth and report visible recall, non-visible false
positives, and projection-valid recall separately. Do not weaken the display
trust gates merely to make the dot appear more often.
