---
title: Product Change Log
page_type: log
status: canonical
updated: 2026-10-13
summary: Append-only log of major product, pipeline, calibration, model, benchmark, and experiment-memory changes.
source_paths:
  - product_pipeline/PRODUCT_DECISIONS.md
  - product_pipeline/README.md
  - product_pipeline/src/product_pipeline/run_game.py
  - product_pipeline/src/product_pipeline/calibration_guidance.py
  - product_pipeline/src/product_pipeline/associate_global_reid.py
  - product_pipeline/tests/test_e2e_smoke.py
artifact_paths:
  - product_pipeline/calibration/calibration_guidance.json
  - product_pipeline/calibration/calibration_points.yaml
  - evidence/benchmarks/reid-osnet-default-promotion-2026-07-19.json

---

# Product Change Log

## What This Page Answers

This page answers what major product-facing truths changed, when they changed, and where the evidence lives.

## [2026-10-13] gpu-parallel-cameras | The gpu profile tracks both cameras at once

- change_type: `pipeline`
- summary: Under `--compute-profile gpu` the two cameras' player detection, identity (ReID) split and ball tracking now run at the same time on two threads (`parallel_cameras.py`); `--sequential-cameras` runs them one after the other. The cameras share each model, which serves one call at a time (each detector and featurizer holds a lock), so GPU memory stays that of one camera (10.1 GB peak both ways). The tracking library numbers tracks from one process-wide counter, so player track ids are renumbered to what one camera after the other gives, and the traced detectors are warmed up before the first frame so that no camera's frames run on a trace's unoptimised first calls. On the 30-s two-camera Pro Kick slice, one container per machine running both modes with hard CPU caps: T4 4 vCPU 313 -> 268 s (14%), T4 8 vCPU 299 -> 273 s, L4 4 vCPU 307 -> 256 s (16%), L4 8 vCPU 284 -> 247 s. Output files were identical byte for byte, apart from the post-game report's run metadata, in 17 of 18 comparisons; in the other, one L4 machine gave 4 of 1,800 ball frames a slightly different confidence with every position identical. Player detection does not speed up (the GPU is its limit), ball tracking gains most, and more CPUs do not help. Ball benchmark after the warm-up: 396 / 64 / 106 (before: 397 / 64 / 106). Correction to the gpu-compute-profile entry below: its "4 CPUs per GPU" were a 4-CPU reservation, and Modal containers could use up to 20; the slice script now caps them like the AWS machines (a hard-capped T4 took 313 s one camera after the other, against 321 s then). The standard (Mac) path is unchanged.
- affected_areas: [[wiki/core/canonical-two-camera-pipeline]]
- decision_refs: none
- evidence: [record](../../product_pipeline/GPU_COMPUTE_PROFILE_2026_10_13.md), [parallel cameras](../../product_pipeline/src/product_pipeline/parallel_cameras.py), [player detector](../../product_pipeline/src/product_pipeline/detect_track.py), [ball tracking](../../product_pipeline/src/product_pipeline/ball_tracking.py), [identity](../../product_pipeline/src/product_pipeline/associate_global_reid.py), [profile tests](../../product_pipeline/tests/test_compute_profile.py), [Modal slice script](../../product_pipeline/scripts/modal_gpu/slice_runtime.py)

## [2026-10-13] gpu-compute-profile | A GPU compute profile for NVIDIA machines; the Mac path unchanged

- change_type: `pipeline`
- summary: `run_game --compute-profile {standard,gpu}` (also a launch setting and a worker job setting; default `standard`, the validated Mac path, unchanged). The code already ran on CUDA, but the standard profile drives the models one image at a time from Python, and on a cloud GPU machine's few CPU cores that overhead set the speed (a T4 at 0% use, players at 0.55 frames/s against the MacBook's 8.7). The `gpu` profile runs the player detector 8 frames per call and the ball tracker's broad search 32 tiles per call, both as half-precision TorchScript traces of that fixed batch size (short batches padded, image conversion on the GPU), and the OSNet ReID model on the GPU; it changes how the models run, never what the pipeline decides, and refuses to start without CUDA. On a 30-s two-camera Pro Kick practice slice (4 CPUs per GPU): MacBook 1,000 s, T4 321 s, L4 299 s, about 10-11x real time on one GPU. Parity on that slice: 6 confirmed players on all three, distances within 1 m, ball shown in 722 / 718 / 717 of 900 frames. Paired ball benchmark (production config): MacBook 403 found / 71 IoU>=0.25 / 107 false sightings, L4 unchanged standard profile 393 / 63 / 104, L4 gpu profile 397 / 64 / 106; the gpu profile matches the unchanged code on the same machine, and the drop from the Mac comes with the NVIDIA machine, so the ball benchmark of record must be re-run on the production GPU before it becomes the runner. Full precision was 30% slower, no more accurate, and did not fit a T4. Adds `Dockerfile.gpu` (PyTorch 2.8 + CUDA 12.8, cv2 pinned to 4.10) and the Modal scripts used for the measurements.
- affected_areas: [[wiki/core/canonical-two-camera-pipeline]]
- decision_refs: [[wiki/audit/decisions/ADR-0004-paired-benchmark-v2-benchmark-of-record]]
- evidence: [record](../../product_pipeline/GPU_COMPUTE_PROFILE_2026_10_13.md), [compute profile](../../product_pipeline/src/product_pipeline/compute_profile.py), [profile tests](../../product_pipeline/tests/test_compute_profile.py), [GPU image](../../product_pipeline/Dockerfile.gpu), [Modal scripts](../../product_pipeline/scripts/modal_gpu/README.md)

## [2026-10-12] practice-visuals-and-launcher | Practice players on the charts and heatmaps; practice sessions from the launcher

- change_type: `pipeline`
- summary: Two gaps from the PR #13 review. (1) The analytics visuals trusted only Team A/B rows, so every confirmed practice player (`team_id` None) was left off the distance, speed, work-rate and speed-zone charts and got no individual heatmap, while the post-game report could mark the movement heatmap available with a null reference. Confirmed practice core players now count as trusted (spectators and fragments stay hidden and are counted by their practice reason), and every trusted player gets an individual heatmap, not the top six by distance, because the report links each player's heatmap by id. On the 2026-10-10 practice all 9 confirmed players now get one (before: none). (2) The canonical launcher had no session type: `session_type` (`match` default, `practice`) is now a launch setting, passed to `run_game --session-type`; a practice needs no `team_seeds` (and rejects them) and skips the seeded-team output contract. Match behaviour is unchanged apart from heatmaps for every team player.
- affected_areas: [[wiki/core/canonical-two-camera-pipeline]]
- decision_refs: [[wiki/audit/decisions/ADR-0009-practice-sessions-and-off-pitch-support]]
- evidence: [analytics visuals](../../product_pipeline/src/product_pipeline/analytics_visuals.py), [launcher](../../product_pipeline/src/product_pipeline/launch_local.py), [visuals tests](../../product_pipeline/tests/test_analytics_visuals.py), [launcher tests](../../product_pipeline/tests/test_launch_local.py)

## [2026-10-12] ball-static-spots-pitch-filter-default | Ball tracker default: learned static spots and a pitch filter

- change_type: `model`
- summary: The production ball-tracker config is now `ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.static_spots.field_of_play.json` (phase2i weights unchanged; ADR-0010, approved by adityanair174 on 2026-10-12). It builds on the static-spot memory below with a 30-second rule (`static_spot_min_frames` 900, `min_hits` 8; the 3-second rule cut `anchor_jan19_cam0` visible hits 74 -> 54 because the real ball rested ~3 s), `static_spot_retroactive_drop` (positions reported on a learned spot during its lifetime are dropped after the run; without it, releasing a lock early shortened the object's span below the product static filter's half-clip rule and its earlier frames survived: `night_cam0` false sightings 5 -> 21, 7 with it), `static_spot_require_competitor` off, and a new field-of-play filter (`field_of_play.py`): broad searches skip tiles wholly more than 3 m off the pitch and drop candidates there, using a per-camera mask that `run_game` builds from the game's calibration; the local search stays unfiltered so a ball in the air is still followed. On the 2026-10-10 Pro Kick practice (4.9 min) the ball marker sat on junk in 0 of 32 evenly spaced moments (old 9; next-door game 0, the 30-s rule alone 4), on the white ball in 17 (old 8), both cameras agree on the ball in 83% of shared frames (old 36%), touches 62 -> 86, ball tracking 5,863 -> 9,808 s. Paired benchmark (night clips without the pitch filter: no calibration for that pose): IoU>=0.25 hits 59 -> 71 of 133, false sightings 115 -> 107 of 512, loose found 401 -> 403 of 474. A ball resting untouched for 30 s or more is not shown while it rests. `research.build_field_of_play_mask` writes masks for research runs (`run_ball_track_v2 --field-of-play-mask`, `ab_ball_track_v2_paired_benchmark --candidate-field-of-play-masks`).
- affected_areas: [[wiki/core/canonical-two-camera-pipeline]]
- decision_refs: [[wiki/audit/decisions/ADR-0010-ball-static-spots-and-pitch-filter-default]], [[wiki/audit/decisions/ADR-0003-frozen-hybrid-moderate-ball-baseline]], [[wiki/audit/decisions/ADR-0004-paired-benchmark-v2-benchmark-of-record]]
- evidence: [promotion record](../../product_pipeline/BALL_TRACKER_STATIC_SPOTS_PITCH_FILTER_2026_10_12.md), [promoted config](../../product_pipeline/configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.static_spots.field_of_play.json), [field-of-play mask](../../product_pipeline/src/product_pipeline/field_of_play.py), [ball track manager](../../product_pipeline/src/product_pipeline/ball_track_manager_v2.py), [product ball tracking](../../product_pipeline/src/product_pipeline/ball_tracking.py), [tracker tests](../../product_pipeline/tests/test_ball_track_manager_v2.py), [mask tests](../../product_pipeline/tests/test_field_of_play.py)

## [2026-10-11] ball-static-spot-memory | Opt-in static-spot memory so a confident static object cannot hold the ball tracker

- change_type: `model`
- summary: Added an opt-in static-spot memory to `BallTrackManagerV2` (`static_spot_memory_enabled`, default off; experiment config `ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.static_spots.json`). Diagnosis on the 2026-10-10 Pro Kick practice: while a track is held the manager searches only a local ROI and runs the broad search only after misses, and the `static_invalid` gate exempts detections scoring over 0.36, so a confident static object is never lost. At 29:17 the left camera was locked on a spare ball (0.77-0.89) and the right on yellow disc D20 (0.92) while the real ball was visible; a direct full-frame detector pass found the real ball at 0.91 (right) and 0.34-0.38 (left), with the discs scoring 0.50-0.92. With the memory on, a full-frame survey runs every `static_spot_survey_interval` frames while tracking, candidates that stay within 6 px for 90 frames become static spots, and static spots are dropped from every candidate list while a not-yet-static candidate has been seen within 45 frames, so a ball resting alone is still kept. Unit tests reproduce the lock-in with the memory off and the release with it on. The frozen baseline (ADR-0003) is unchanged; promotion requires the paired ball benchmark.
- affected_areas: [[wiki/core/canonical-two-camera-pipeline]]
- decision_refs: [[wiki/audit/decisions/ADR-0003-frozen-hybrid-moderate-ball-baseline]]
- evidence: [ball track manager](../../product_pipeline/src/product_pipeline/ball_track_manager_v2.py), [experiment config](../../product_pipeline/configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.static_spots.json), [tracker tests](../../product_pipeline/tests/test_ball_track_manager_v2.py), [paired-benchmark A/B driver](../../product_pipeline/src/product_pipeline/research/ab_ball_track_v2_paired_benchmark.py)

## [2026-10-11] minimap-ball-visibility | Bigger minimap ball marker; operator clean-up for marker-contaminated ball tracks

- change_type: `pipeline`
- summary: The field-map renderer now draws the ball at 8 px with a 10 px black outline and a 12 px orange ring (was a 5 px dot and a 7 px ring), after the players and larger than a player dot, so it is no longer hidden under whoever has it; uncertain projections stay a single hollow orange ring (now 12 px). Separately, `scripts/mask_session_ball_static_objects.py` is an operator clean-up, outside the frozen ball pipeline (ADR-0003), for sessions played with calibration markers on the pitch: on the 2026-10-10 Pro Kick practice 44% of the right camera's filtered ball detections sat on marker spots (yellow disc D20 alone for ~35 s) and a spare ball lay still for ~98 s, all surviving the product static filter because it only removes objects present for at least half the clip. Colour was rejected as a cue because the match ball's red/yellow panels show near the cameras. A product fix to the static filter is a separate change that must pass the paired ball benchmark.
- affected_areas: [[wiki/core/canonical-two-camera-pipeline]]
- decision_refs: none
- evidence: [field map renderer](../../product_pipeline/src/product_pipeline/field_map_export.py), [renderer tests](../../product_pipeline/tests/test_field_map_export.py), [operator clean-up](../../scripts/mask_session_ball_static_objects.py)

## [2026-10-11] practice-session-gates | Practice readiness without continuity gates; publish gate graded on confirmed players

- change_type: `pipeline`
- summary: For `--session-type practice` only: `compute_production_readiness(continuity_gates=False)` leaves the presence (>=99%) and longest-gap (<=1 s) gates unenforced and judges the confirmed practice players, because in a practice people step off and come back and ReID now reconnects them across the gap (on the 2026-10-10 practice one correctly merged identity had a 107 s absence); distance already splits trajectories at gaps, and the teleport and calibration gates still apply. The 80% exact-projection publish gate is graded on `projection_support_confirmed_players` (the confirmed players' positions) instead of every detection within 3 m of the pitch: on that practice, on-pitch people were 87-90% exact while sideline spectators (1-6% exact) pulled the overall figure to ~72%. The report records `publish_gate_basis`. Practice touches ignore analytics warnings that only describe team labels or pass candidates (every warning `game_analytics` raises today); on that practice the ball was found in 82% of frames and 64 touches were detected, but `low_confidence` was set solely by `team_labels_missing_on_touches` and `implausible_pass_candidates_rejected`. Match semantics are unchanged. Approved by adityanair174 on 2026-10-11.
- affected_areas: [[wiki/core/calibration]]
- decision_refs: [[wiki/audit/decisions/ADR-0009-practice-sessions-and-off-pitch-support]]
- evidence: [production readiness](../../product_pipeline/src/product_pipeline/field_map_export.py), [post-game report](../../product_pipeline/src/product_pipeline/post_game_report.py), [run_game](../../product_pipeline/src/product_pipeline/run_game.py), [ADR-0009](decisions/ADR-0009-practice-sessions-and-off-pitch-support.md), [readiness tests](../../product_pipeline/tests/test_field_map_export.py), [report tests](../../product_pipeline/tests/test_post_game_report.py)

## [2026-10-10] per-game-pose-check | Ground registry and per-game camera pose check, with an approved inheritance rule

- change_type: `calibration`
- summary: Added `product_pipeline.calibration_drift_gate` and the ground registry entry `calibration/grounds/prokick.yaml`. Before a game is trusted, each camera is matched against the ground's empty-pitch reference frame in windows across the whole game; the motion model is a pure camera rotation (3 parameters), because a free homography extrapolated badly when matches clustered on the fence and buildings (it rejected the right camera on grid coverage despite 800+ inliers). Each window is `unchanged` (covered-area shift p90 <= 0.25 m), `corrected`, or `not_verified` (fewer than 150 inliers, inlier ratio under 0.5, median fit over 1.0 px, or matches covering under 10% of the image). Validation against independent truth: cones left on the pitch during the 2026-10-10 practice crept 1-2.3 px over 25 minutes, and the rotation fit predicted every cone's shift to 0.32 px (cam0) / 0.35 px (cam1) mean error. On the last five minutes of that practice both cameras verified in every window and had turned 0.10-0.20 degrees since the marker clip (covered-area shift p90 0.29-0.46 m, within-game spread 0.03 m). Inheritance policy `corrected_pose_inheritance/1.0.0`, approved by adityanair174 on 2026-10-10: a corrected pose keeps the reference's held-out validation only when every window passes the rotation fit, the pose is steady within the game (spread p90 <= 0.25 m) and the correction is under 2 m (p90); the inheritance is recorded under `held_out_validation.pose_inheritance`, and anything else is written with held-out validation unavailable. Limits: daylight reference only; one pose per game (no mid-game switching); not yet wired into the launcher.
- affected_areas: [[wiki/core/calibration]], [[wiki/research/calibration-evolution]]
- decision_refs: none
- evidence: [drift gate](../../product_pipeline/src/product_pipeline/calibration_drift_gate.py), [Pro Kick ground entry](../../product_pipeline/calibration/grounds/prokick.yaml), [ground registry and drift gate](../../product_pipeline/calibration/GROUND_REGISTRY_AND_DRIFT_GATE.md), [product decisions](../../product_pipeline/PRODUCT_DECISIONS.md), [tests](../../product_pipeline/tests/test_calibration_drift_gate.py)

## [2026-10-10] practice-sessions-and-off-pitch-support | Practice sessions without sides; off-pitch detections no longer grade projection support

- change_type: `pipeline`
- summary: `run_game --session-type practice` decides players by presence on the pitch and movement (`practice_session.practice_core_players`: >=45 frames, >=15% polished minimap presence, >=10 m/min and a sustained top speed >=1.5 m/s, so people sitting by the goal are excluded even when jitter or a brief ID swap fakes distance: a sitting group reached 1.08 m/s, every player 2.3-4.0 m/s) instead of Team A / Team B seeds. The post-game report (schema and gate policy 0.5.0) reads `settings.session_type`: a practice confirms players without teams, publishes touches without team labels, and marks possession and passing withheld as `not_applicable_practice_session`; match semantics are unchanged. Separately, `summarize_projection_support` now excludes detections projecting more than 3 m outside the pitch and reports them as `off_pitch_excluded_count`: in daylight the Pro Kick cameras see people on the neighbouring ground ~30 m beyond the far touchline, which had dragged the exact-support share to ~40% while on-pitch players sat at ~84%, below the 80% publish gate. Both approved by adityanair174 on 2026-10-10.
- affected_areas: [[wiki/core/calibration]]
- decision_refs: none
- evidence: [practice session](../../product_pipeline/src/product_pipeline/practice_session.py), [post-game report](../../product_pipeline/src/product_pipeline/post_game_report.py), [projection support](../../product_pipeline/src/product_pipeline/metric_projection.py), [product decisions](../../product_pipeline/PRODUCT_DECISIONS.md), [report tests](../../product_pipeline/tests/test_post_game_report.py), [practice tests](../../product_pipeline/tests/test_practice_session.py)

## [2026-10-10] prokick-marking3-calibration | Pro Kick ground calibrated from a taped cone grid, validated on held-out touchline cones

- change_type: `calibration`
- summary: Added `calibration_prokick_marking3.yaml` for the Pro Kick ground at the camera pose of 2026-10-10 (Marking-3 cone clip; the Raspberry Pi clock stamped the files 2026-06-27). 45 cones: length taped every 5 m from the left goal line plus the right goal line; interior rows were laid by eye, so both cameras are solved jointly in fisheye-undistorted pixel space with the four interior row widths as shared unknowns (estimated 4.12 / 9.00 / 13.89 / 23.60 m), and the far-edge (W=0) and painted near-touchline (W=27.75) cones fix the width scale. Held-out cones `F5, F15, F25, F35, N5, N37.25` were excluded from the solve in both cameras: cam0 n=5 mean `0.221m` / max `0.484m`, cam1 n=5 mean `0.217m` / max `0.317m`; exhaustive k=4 over the nine far-edge cones (126 folds) has 0 folds over `1.0m` (worst fold mean 0.315 m cam0 / 0.544 m cam1); decision `pass` (adityanair174, 2026-10-10). Re-estimating the right-goal-line cones with L free gives 37.17 m against the nominal 37.25 m. The bridged YAML declares `support_image_points` from the measured cones, because the synthetic bridge points alone shrank the projection-support hull (practice preview, on-pitch detections graded exact: 52% -> 84%). In that preview the 12 players matched by both cameras sat 0.09-0.29 m apart per player. Limitations: one 16 s clip at one pose, so this is interpolation within the pose, not drift across days; interior cones validate length only, reported separately as single-axis deviations and never in `mean_m`; one near-touchline held-out cone per camera; a ~2-3 m strip along the near touchline around halfway is outside both views. Also adds the empty-pitch reference frames of this pose for later pose recovery. No runtime default, profile or threshold references the new file yet.
- affected_areas: [[wiki/core/calibration]], [[wiki/research/calibration-evolution]]
- decision_refs: none
- evidence: [Pro Kick calibration](../../product_pipeline/calibration/calibration_prokick_marking3.yaml), [labelled cone observations](../../product_pipeline/calibration/prokick_marking3_observations.json), [solver](../../scripts/solve_prokick_marking3_calibration.py), [cam0 held-out overlay](../../product_pipeline/calibration/evidence/prokick_marking3/cam0_marking3_heldout.jpg), [cam1 held-out overlay](../../product_pipeline/calibration/evidence/prokick_marking3/cam1_marking3_heldout.jpg), [top-down view](../../product_pipeline/calibration/evidence/prokick_marking3/topdown_marking3.jpg), [solve report](../../product_pipeline/calibration/evidence/prokick_marking3/solve_report.json)

## [2026-09-23] game4-pose-recovered-calibration | Game-4 pose recovered from the January marking reference passes held-out validation

- change_type: `calibration`
- summary: Added `calibration_game4_pose_recovered.yaml`, the Game-4 (2026-01-19 20:44) camera pose recovered by feature registration (SIFT mutual-ratio + RANSAC) against the 2026-01-11 cone/marking reference calibration (itself k=4 hold-out: 0/300 folds over `1.0m`) and composed with that reference homography. Held-out validation uses the Game-4 frame-236 manual clicks, which were never given to the matcher or the reference solve: cam0 mean `0.299m` / max `0.429m` (n=4), cam1 mean `0.422m` / max `0.835m` (n=5); decision `pass` (adityanair174, 2026-09-23). Limitations: cam0 holds only the 4-point structural minimum (far goal line plus one frame-edge corner) and no held-out point covers the near depth band, so this validates interpolation across a recovered pose, not near-band accuracy; the in-sample residuals are serialization checks only. No runtime default, profile or threshold references the new file yet.
- affected_areas: [[wiki/core/calibration]], [[wiki/research/calibration-evolution]]
- decision_refs: none
- evidence: [Game-4 recovered calibration](../../product_pipeline/calibration/calibration_game4_pose_recovered.yaml), [reference calibration](../../product_pipeline/calibration/calibration_oldpose_rebuilt_fisheye_checkerboard.yaml), [frame-236 held-out clicks](../../product_pipeline/calibration/game4_frame236_clicks.json), [cam0 recovered field grid](../../product_pipeline/calibration/evidence/game4_pose_recovered/cam0_field_grid_recovered.jpg), [cam1 recovered field grid](../../product_pipeline/calibration/evidence/game4_pose_recovered/cam1_field_grid_recovered.jpg), [pose-recovery report](../../product_pipeline/calibration/CALIBRATION_POSE_RECOVERY_EXPERIMENT.md)

## [2026-09-22] calibration-pose-recovery-research | Bounded QF-era remount evidence without changing production defaults

- change_type: `calibration`
- summary: Added an isolated research prototype for recovering a remounted camera pose from a trusted cone/marking frame, plus leave-one-out identity benchmarking for the QF-era camera-swap hypothesis. H2 improves QF1 leave-one-out mean error for cam0 from `0.530m` to `0.280m` and cam1 from `0.701m` to `0.635m`, but remains a date-bounded historical candidate: no shipped calibration, runtime threshold, or global camera mapping changed. Same-mount controls pass under both hypotheses; Game4 cross-camera directions are evaluated against target clicks rather than treated as identity controls.
- affected_areas: [[wiki/research/calibration-evolution]]
- decision_refs: none
- evidence: [pose-recovery report](../../product_pipeline/calibration/CALIBRATION_POSE_RECOVERY_EXPERIMENT.md), [QF-era mapping](../../product_pipeline/calibration/qf_era_session_mapping.json), [identity benchmark](../../product_pipeline/src/product_pipeline/research/calibration_identity_benchmark.py), [same-day benchmark](../../product_pipeline/src/product_pipeline/research/calibration_same_day_benchmark.py)

## [2026-07-26] ball-idle-throttle-revert | Idle global-search throttle reverted to legacy cadence; per-camera recall replaces fused as the ball acceptance metric

- change_type: `product`
- summary: Reverts the promoted ball preset's idle global-search throttle to the legacy every-frame cadence (`idle_global_sweep_interval` `5` -> `1`, `idle_global_sweep_burst_frames` `5` -> `0`). **This supersedes the throttle claim in the `full-pipeline-readiness-hardening` entry below**, which recorded that bounding idle RF-DETR tile sweeps to one in five frames was validated by "a matched 30-frame real-video control confirmed 100% coverage and zero net resets". That control could not have detected the regression: the throttle only engages while the tracker is *idle* (no ball), so on a clip where the left camera holds the ball the gate almost never fires. Measured on the same clip, the left camera skips 4 idle sweeps and is byte-identical across every arm (76 confirmed frames in all six), while the right camera skips 36 and loses 7 of 37 confirmed ball frames (-19%). A controlled six-arm same-clip A/B, single code revision with only the two keys varying, attributes the loss to the interval's skipped ROI tile sweeps: every throttled arm is a strict subset of legacy, losses are quantized to whole episodes rather than spread over frames, and the exit gate is excluded because `full_frame_reacquire_successes` is `0` in every arm. Shorter intervals are not safer (`i=2` and `i=3` score 29, worse than `i=5`'s 30) because acquisition needs a two-frame sweep-then-confirm chain, making the outcome grid-alignment luck; the only recall-neutral setting (`burst=13`) is fitted to this one clip's longest productive gap and buys just 1.11x, so no retuning was adopted. Three of the seven lost frames were visually confirmed as on-ball detections at a player's feet, the case that feeds possession and ball-proximity metrics, so the throttle was losing signal rather than filtering noise. The `7.6x` speedup originally credited to the throttle is also corrected: throttled runtime agrees across branches (183.2s vs 182.2s) while legacy differs ~5x, so the throttle accounts for ~100s of the 1204s reduction (~8%); the remaining ~92% came from unrelated changes in the same commit range. Establishes a contract consequence beyond the config: **fused ball coverage must not be used as the sole acceptance metric for ball changes**, because it is provably insensitive to a single-camera regression of this size — the reverted and throttled arms both report `fused_ball_frames_detected` `38` on the production lineage while the right camera moves `36` -> `29` post-filter, and all six arms of the `main`-based A/B report `66` regardless. Per-camera post-filter counts gate ball changes from here. The throttle implementation is deliberately left in place in `ball_track_manager_v2.py` and is inert at `interval=1` / `burst=0`: `frames_since_confirmed_ball` is initialised to `0` and only ever incremented or reset to `0`, so the burst comparison is never true and the modulo is always satisfied, making `_should_run_idle_global_sweep` a constant `True` and the skip branch unreachable (`idle_global_sweep_skips` stays `0`, and the `idle_cadence_wait` debug scope is never emitted). No other ball preset in `product_pipeline/configs/` carries these keys, so the whole tree is now uniformly at legacy cadence. Evidence limits are recorded and not overstated: one 3-second clip, one ground, no ball ground truth, frame-level correctness checked visually only for the 7 disputed frames.
- affected_areas: [[wiki/current-state]], [[wiki/core/canonical-two-camera-pipeline]], [[wiki/core/outputs-and-data-contract]]
- decision_refs: none
- evidence: [idle throttle A/B and revert validation](../../product_pipeline/BALL_TRACKER_IDLE_THROTTLE_AB_2026_07_26.md), [promoted ball preset](../../product_pipeline/configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.json), [ball tracker](../../product_pipeline/src/product_pipeline/ball_track_manager_v2.py), [ball tracker tests](../../product_pipeline/tests/test_ball_track_manager_v2.py), [pipeline health gate](../../scripts/validate_pipeline_health.sh)

## [2026-07-26] calibration-acceptance-semantics | Mean-error acceptance policy 2.0.0 and one canonical trust verdict

- change_type: `product`
- summary: Corrects a threshold misattribution. The previous constant was named `HELD_OUT_MAX_ACCEPTED_ERROR_M` and applied `1.0m` to **maximum** error while documenting it as matching the repository's `--fail-mean-error-m 1.0` rule, which gates the **mean**. A `1.0m` maximum-error bound is a materially different and far stricter rule that was never approved. Acceptance now uses exactly one approved statistic, `mean_m`, via `HELD_OUT_MAX_ACCEPTED_MEAN_ERROR_M = 1.0` under `calibration_accuracy_policy/2.0.0`. `median_m`, `p90_m`, `max_m` and `rmse_m` are recorded but never gated, and every verdict states this explicitly via `unapproved_statistic_thresholds`. The evidence payload no longer participates in choosing its passing threshold: `accepted_max_error_m` is neither required nor honoured, and is recorded as `payload_declared_bound_ignored`. Physical plausibility remains a separate sanity bound on maximum error, derived from the real field diagonal (QF-1: `46.4502m` from 37.25 x 27.75) rather than the generic fallback. Each camera must independently supply at least four held-out observations, the structural minimum that determines a planar homography. Field geometry provenance (`length_m`, `width_m`, `diagonal_m`, `diagonal_derivation`) is recorded in solve results and run manifests. Fresh runs and team-identification reruns now build the calibration trust block from one canonical solve through `build_calibration_trust_block`, so a rerun can no longer refresh the verdict while leaving the evidence block or field geometry stale.
- affected_areas: [[wiki/core/calibration]], [[wiki/core/outputs-and-data-contract]], [[wiki/current-state]]
- decision_refs: none
- evidence: [calibration_evidence.py](../../product_pipeline/src/product_pipeline/calibration_evidence.py), [calibrate_field.py](../../product_pipeline/src/product_pipeline/calibrate_field.py), [run_game.py](../../product_pipeline/src/product_pipeline/run_game.py), [rerun_team_identification.py](../../scripts/rerun_team_identification.py), [test_calibration_evidence.py](../../product_pipeline/tests/test_calibration_evidence.py), [calibration README](../../product_pipeline/calibration/README.md)

## [2026-07-26] calibration-accuracy-policy | Versioned accuracy policy, real visual evidence, and rerun trust consistency

- change_type: `product`
- summary: Hardens the calibration trust contract after review. Separates two ceilings that were conflated: physical plausibility (bounded by the real field diagonal, passed through from the field spec rather than a generic 50 m fallback) and a project-controlled production accuracy policy (`HELD_OUT_MAX_ACCEPTED_ERROR_M` = `1.0m`, versioned `calibration_accuracy_policy/1.0.0`, matching the existing `calibration_audit.py --fail-mean-error-m` rule). A payload may declare a stricter bound than policy but never a looser one, so a 40 m error can no longer self-approve by declaring a 45 m bound. Visual evidence must be a real, non-empty image or video file: a directory, JSON blob, or Markdown note no longer satisfies the gate. Residual summaries must satisfy the full distribution invariants `median <= p90 <= max` and `mean <= rmse <= max`. Schema version parsing is strict, rejecting `2.9` and booleans instead of truncating them. Team-identification reruns now resolve calibration and field-spec paths against the repository root rather than the process CWD, persist the complete re-derived verdict into `distance_quality`, and regenerate `post_game_report.json` so no stale publishable report survives a rerun.
- affected_areas: [[wiki/core/calibration]], [[wiki/core/outputs-and-data-contract]], [[wiki/current-state]]
- decision_refs: none
- evidence: [calibration_evidence.py](../../product_pipeline/src/product_pipeline/calibration_evidence.py), [calibrate_field.py](../../product_pipeline/src/product_pipeline/calibrate_field.py), [rerun_team_identification.py](../../scripts/rerun_team_identification.py), [test_calibration_evidence.py](../../product_pipeline/tests/test_calibration_evidence.py), [test_rerun_team_identification.py](../../product_pipeline/tests/test_rerun_team_identification.py), [calibration README](../../product_pipeline/calibration/README.md)

## [2026-07-26] calibration-quality-contract | Separate calibration evidence from calibration accuracy, report contract 0.4.0

- change_type: `product`
- summary: QF-1's calibration YAML stored eight `image_points` generated by projecting `field_points_m` through the fitted homography, so `run_game` re-solved those pairs and reported ~`0.00013m` against a `0.5m` gate. That number was serialization consistency and could not fail; the genuine manual-click residuals were left/right point RMSE `0.305m` / `0.397m` with maxima `0.380m` / `0.662m`, never surfaced. Introduces a calibration evidence contract separating three claims: `bridge_consistency` (synthetic, never accuracy), `in_sample` (optimistically biased, a floor on error), and `held_out` (the only class that can support a readiness claim). Held-out validation fails closed and must earn acceptance through independent provenance, an explicit pass decision, on-disk visual evidence, both cameras with observations, a declared error bound, and physical plausibility. Residual populations must be finite and non-negative, with internally consistent persisted summaries. Undeclared provenance is `unverified_provenance`, never treated as measured or measurable. Unvalidated calibration withholds `production_readiness` and every metre-denominated report metric, including touches, possession and passing, under `calibration_accuracy_unvalidated` rather than `calibration_gate_failed`. Post-game report schema and gate policy move to `0.4.0`; evidence schema moves to `2` with `1` still readable but never validatable. Team-identification reruns re-judge the evidence from source rather than copying a stale verdict. Benchmark rollups label pre-contract rows `unverified-semantics` instead of restating them as accuracy evidence.
- affected_areas: [[wiki/core/calibration]], [[wiki/core/outputs-and-data-contract]], [[wiki/core/canonical-two-camera-pipeline]], [[wiki/current-state]]
- decision_refs: none
- evidence: [calibration_evidence.py](../../product_pipeline/src/product_pipeline/calibration_evidence.py), [calibrate_field.py](../../product_pipeline/src/product_pipeline/calibrate_field.py), [post_game_report.py](../../product_pipeline/src/product_pipeline/post_game_report.py), [field_map_export.py](../../product_pipeline/src/product_pipeline/field_map_export.py), [calibration_rebuild.py](../../product_pipeline/src/product_pipeline/calibration_rebuild.py), [solve_qf1_calibration.py](../../scripts/solve_qf1_calibration.py), [rerun_team_identification.py](../../scripts/rerun_team_identification.py), [test_calibration_evidence.py](../../product_pipeline/tests/test_calibration_evidence.py), [calibration README](../../product_pipeline/calibration/README.md)

## [2026-07-26] full-pipeline-readiness-hardening | Close runtime, provisioning, calibration-trust, and UI race gaps

- change_type: `product`
- summary: Hardened the integrated two-camera product path after an end-to-end readiness audit. The promoted ball preset now bounds prolonged idle RF-DETR tile sweeps to one in five frames while retaining a five-frame acquisition/reacquisition burst; a matched 30-frame real-video control confirmed 100% coverage and zero net resets after the initial throttle-only candidate exposed and fixed a four-frame recall regression. A candidate first seen after that burst is searched again immediately so its probation hit can confirm. ReID mode now resolves a pinned OSNet-IBN/MSMT17 local alias, verifies its SHA-256, and fails before creating output or loading expensive models when the checkpoint is missing or corrupt, while explicit research repo/file overrides bypass the product alias. QF1 point-and-line calibration now preserves all 75 genuine manual clicks as support-only points, increasing trusted render coverage from 61.6% to 97.4% on a like-for-like three-second replay without changing the homography correspondences; invalid non-empty support sets now fail fast. The website glass-card tilt now cancels a pending animation frame on pointer exit. A fresh synchronized one-second run exercised left/right person detection and tracking, fresh per-camera ball tracking, calibration, global association, team assignment, fusion, metrics, post-game gates, 17 analytics images, CSV/JSON outputs, and four valid 30-frame videos; the 436-test repository gate, launcher dry-run, website test/build, and OSNet instantiation all pass. The one-second report correctly withholds production claims below the 45-frame identity threshold, while the three-second validation passes the production-readiness continuity gate.
- affected_areas: [[wiki/current-state]], [[wiki/core/canonical-two-camera-pipeline]], [[wiki/core/outputs-and-data-contract]], [[wiki/core/calibration]]
- decision_refs: none
- evidence: [ball tracker](../../product_pipeline/src/product_pipeline/ball_track_manager_v2.py), [promoted ball preset](../../product_pipeline/configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.json), [ReID checkpoint preflight](../../product_pipeline/src/product_pipeline/merge_player_tracklets_reid.py), [run_game](../../product_pipeline/src/product_pipeline/run_game.py), [projection support](../../product_pipeline/src/product_pipeline/metric_projection.py), [QF1 calibration solver](../../scripts/solve_qf1_calibration.py), [analytics visuals](../../product_pipeline/src/product_pipeline/analytics_visuals.py), [post-game report](../../product_pipeline/src/product_pipeline/post_game_report.py), [pipeline health gate](../../scripts/validate_pipeline_health.sh), [ball tests](../../product_pipeline/tests/test_ball_track_manager_v2.py), [pipeline smoke tests](../../product_pipeline/tests/test_e2e_smoke.py), [website regression test](../../website/tests/glass.test.js)

## [2026-07-25] pilot-release-candidate | Consolidated validated work and established a hermetic repository gate

- change_type: `process`
- summary: Consolidated the validated QF2 ReID/ball work and the newer player-metrics/website history on `feature/pilot-release-candidate`. Standardized the supported Python surface (`product_pipeline/src` plus `product_pipeline/tests`) with a pinned Ruff gate, tracked the tiny MP4 integration fixtures, generalized local launch-profile ignores, and made the wiki verifier tolerate only explicitly externalized artifact families. `./scripts/validate_pipeline_health.sh` now runs lint, format, all product-pipeline tests, canonical launcher dry-run resolution, and whitespace validation. The complete suite passes with 423 tests. The branch also preserves the newer-pose lower-band calibration audit: its 0.34m median / 0.78m p90 result passes the numeric gate but remains in-sample, so it cannot be promoted without a held-out current-pose truth pack. This closes repository reproducibility and worktree-hygiene gaps; it does not promote the pipeline to pilot-ready while current match evidence still fails continuity and projection-clamp gates.
- affected_areas: [[wiki/current-state]], [[wiki/core/canonical-two-camera-pipeline]]
- decision_refs: none
- evidence: [pipeline health gate](../../scripts/validate_pipeline_health.sh), [Ruff contract](../../ruff.toml), [development requirements](../../requirements-dev.txt), [wiki verifier](../../product_pipeline/src/product_pipeline/wiki_audit_verify.py), [wiki verifier tests](../../product_pipeline/tests/test_wiki_audit_verify.py), [tiny fixture tests](../../product_pipeline/tests/test_e2e_smoke.py), [newer-pose lower-band audit](../../product_pipeline/calibration/run_newpose_lower_band_audit.py)

## [2026-07-20] post-game-report-trust-contract | Trustworthy player metrics and the post-game report contract 0.3.0

- change_type: `product`
- summary: Turned the post-game report from a manual CLI artifact into a per-run product contract with a full metric lifecycle: compute -> validate coverage -> apply metric-specific gate -> attach evidence/reason -> render or withhold. Player metrics gained trust-aware computation (1s chord-window sustained top speed, robust accel/decel effort counts from trusted windows only, work rate m/min, two-stage position smoothing). The report applies per-player, per-metric coverage gates as a share of the analyzed period (heatmap 40%, distance/speed-zones 70%, work rate/efforts 60%, sustained speed 40% plus >=5s fully-observed windows), replacing fixed 30-second thresholds so short fragments can never rank in a long match; leaderboard charts apply the same gates. Cap policy: a value that hits a report cap is withheld everywhere and recorded as an event, never displayed; acceleration magnitudes are never user-facing (test-enforced). The 0.3.0 contract separates metric status (`available`/`directional`/`withheld`) from report visibility (`report_scope.visibility`: operator_preview -> player_private -> shareable), adds plain-language `user_message` on withheld metrics alongside operator `reason_codes`, and gives effort counts their observation basis (observed time, per-10-min rate). `run_game` writes `post_game_report.json` every run, registers it in the manifest, and the e2e smoke asserts the contract; the report V2 web app renders the per-player states and accepts legacy 0.1-0.2 JSONs. Test hygiene: `tests/conftest.py` pins the package under test to the checkout (64 files previously depended on import order) and pretrain-weight resolution tests are hermetic. Validated on game4 (90s, metricsfix run) and the tiny-video e2e; full suite 303 passing. Range also carries the keeper-slot team continuity, zero-lag minimap smoothing, geometry-link identity recovery, and territory/player portrait exporters merged via the player-metrics line.
- affected_areas: [[wiki/current-state]], [[wiki/core/outputs-and-data-contract]], [[wiki/core/canonical-two-camera-pipeline]]
- decision_refs: none
- evidence: [post_game_report.py](../../product_pipeline/src/product_pipeline/post_game_report.py), [distance_metrics.py](../../product_pipeline/src/product_pipeline/distance_metrics.py), [analytics_visuals.py](../../product_pipeline/src/product_pipeline/analytics_visuals.py), [run_game.py](../../product_pipeline/src/product_pipeline/run_game.py), [test_post_game_report.py](../../product_pipeline/tests/test_post_game_report.py), [test_e2e_smoke.py](../../product_pipeline/tests/test_e2e_smoke.py), [conftest.py](../../product_pipeline/tests/conftest.py), [post-game-analytics-v2.md](../../docs/product/post-game-analytics-v2.md), [post_game_report_v2 web app](../../product_pipeline/web/post_game_report_v2/README.md), [game4_90s_metrics_trust_fix_v1](../../brain/sources/pipeline-runs/game4_90s_metrics_trust_fix_v1.md)

## [2026-07-19] validated-opt-in-reid-recipe | Promote OSNet 0.20 and guarded handoff inside ReID mode

- change_type: `model`
- summary: Promoted the evidence-backed recipe used when `--identity-mode reid` is explicitly selected: OSNet de-crossing at threshold 0.20 plus guarded handoff overlap refinement. Geometry remains the overall identity default. On the exact bridged Game4 anchor, the recipe reaches 0.930 global IDF1, 28 switches, and 1/165 cross-camera conflicts versus 0.896/26/2 at OSNet 0.30. On candidate-blind high-confidence provisional QF2 identity GT, it reaches 0.959/22/3 of 361 versus 0.922/31/10. The handoff-on result beats handoff-off on both games. The extra raw identities are dominated by sub-15-frame leftovers filtered out of active minimap players and core-player portraits. QF1 remains unscored because its GT files are empty todo templates. Detector and ball weights are unchanged; a third labeled game is still required before ReID can replace geometry globally.
- affected_areas: [[wiki/current-state]], [[wiki/core/canonical-two-camera-pipeline]], [[wiki/core/outputs-and-data-contract]], [[wiki/catalogs/benchmarks-and-gt]]
- decision_refs: [[wiki/audit/decisions/ADR-0007-validated-opt-in-reid-recipe]]
- evidence: [promotion metrics](../../evidence/benchmarks/reid-osnet-default-promotion-2026-07-19.json), [global ReID v2 A/B](../../docs/agent-playbooks/global-reid-v2-2026-07-12.md), [associate_global_reid.py](../../product_pipeline/src/product_pipeline/associate_global_reid.py), [pipeline.default.yaml](../../product_pipeline/configs/pipeline.default.yaml), [test_associate_global_reid.py](../../product_pipeline/tests/test_associate_global_reid.py)

## [2026-07-19] qf2-reid-and-trail-hardening | Close sustained-swap and stale-trail gaps

- change_type: `product`
- summary: Extended the opt-in ReID cluster-consistency invariant beyond a median-only check: a proposed union is now also rejected when at least 5% of a co-observed member pair exceeds its distance ceiling in a run of 15 consecutive aligned frames. This catches the audited QF2 same-team tail swap whose 2.492 m median narrowly passed the 2.5 m gate, while preserving isolated projection outliers and the separately validated relaxed keeper threshold. Added precise tail-only/member-pair diagnostics, threshold validation, and a local-window twin diagnostic that ignores incidental proximity without missing a sustained partial-lifetime twin. An explicit `--identity-handoff-overlap-trim` experiment can remove only a proven duplicate overlap prefix and preserves any divergent tail under a fresh local ID; it remains disabled by default pending candidate-blind identity GT. The field-map renderer now expires player trail points by aligned frame age, eliminating long fabricated lines across intermittent identity gaps. Direct frozen-QF2 replay identifies exactly two OSNet handoffs (8 duplicate rows removed, 13 divergent rows reassigned) and one torso handoff (6 duplicate rows), with no ambiguous candidate. Validation includes 76 focused tests, 338 broad worktree passes, 12/12 external-asset tests from the primary workspace, compilation, YAML parsing, diff checks, and independent review. Geometry remains the production identity default; detector and ball-model weights are unchanged.
- affected_areas: [[wiki/current-state]], [[wiki/core/canonical-two-camera-pipeline]], [[wiki/core/outputs-and-data-contract]]
- decision_refs: none
- evidence: [product pipeline README](../../product_pipeline/README.md), [associate_global_reid.py](../../product_pipeline/src/product_pipeline/associate_global_reid.py), [merge_player_tracklets_reid.py](../../product_pipeline/src/product_pipeline/merge_player_tracklets_reid.py), [field_map_export.py](../../product_pipeline/src/product_pipeline/field_map_export.py), [run_game.py](../../product_pipeline/src/product_pipeline/run_game.py), [test_associate_global_reid.py](../../product_pipeline/tests/test_associate_global_reid.py), [test_merge_player_tracklets_reid.py](../../product_pipeline/tests/test_merge_player_tracklets_reid.py), [test_field_map_export.py](../../product_pipeline/tests/test_field_map_export.py)

## [2026-07-19] player-tracking-reid-cluster-consistency | Block transitive cross-camera false merges

- change_type: `product`
- summary: Hardened both the opt-in product ReID path and the offline ReID merge CLI against transitive cluster contamination. Before every greedy union, all newly combined simultaneous cross-camera record pairs must satisfy the normal 2.5 m median field-distance gate over at least three frames; only candidates already validated by the goal-zone dwell, appearance, and geometry linker may use the relaxed 9 m keeper ceiling. Candidate edges are deduplicated and rejection diagnostics are written to the run manifest/merge summary. On the frozen QF2 20-second smoke cache, the unsafe OSNet association contained three identities with greater-than-9 m cross-camera contradictions; the guard rejected exactly three unions, preserved the valid keeper links, and produced 18 identities with one unlinked-twin warning and zero temporal teleports. Geometry association remains the production default, and independent QF2 identity GT is still required before promoting ReID.
- affected_areas: [[wiki/current-state]], [[wiki/core/canonical-two-camera-pipeline]]
- decision_refs: none
- evidence: [product pipeline README](../../product_pipeline/README.md), [associate_global_reid.py](../../product_pipeline/src/product_pipeline/associate_global_reid.py), [merge_player_tracklets_reid.py](../../product_pipeline/src/product_pipeline/merge_player_tracklets_reid.py), [test_associate_global_reid.py](../../product_pipeline/tests/test_associate_global_reid.py), [test_merge_player_tracklets_reid.py](../../product_pipeline/tests/test_merge_player_tracklets_reid.py)

## [2026-07-13] player-tracking-duplicate-fragments | Conservative duplicate-track suppression

- change_type: `product`
- summary: Added conservative duplicate person-track suppression inside the opt-in ReID path. It removes only short tracks that coexist with a much longer track for most of their lifetime and repeatedly describe a contained box at the same field position; sustained crossing tracks are preserved. On independent QF1, it removed one duplicate track per camera (37 detections), reduced runtime identities from 16 to 15, and changed the rendered continuity gate from fail to pass with 1.0 mean/worst presence, zero gaps, and zero teleports. The reviewed surface contains 12 players and three explicit non-players. On labeled game4, the change is non-regressive: global IDF1 0.896, 26 switches, 2/165 conflicts, and oracle IDF1 0.964 remain unchanged. ReID remains opt-in pending independent QF1 identity labels.
- affected_areas: [[wiki/current-state]], [[wiki/core/canonical-two-camera-pipeline]], [[wiki/catalogs/benchmarks-and-gt]]
- decision_refs: none
- evidence: [global ReID v2 A/B](../../docs/agent-playbooks/global-reid-v2-2026-07-12.md), [associate_global_reid.py](../../product_pipeline/src/product_pipeline/associate_global_reid.py), [test_associate_global_reid.py](../../product_pipeline/tests/test_associate_global_reid.py)

## [2026-07-12] player-tracking-osnet-decross | Opt-in OSNet de-crossing for global ReID

- change_type: `product`
- summary: Added OSNet as an opt-in appearance feature for player track de-crossing and exposed it through `run_game --identity-split-feature osnet`; the frozen torso splitter remains the default. Follow-up constrained association recovers reciprocal-near-best cross-camera fragments, tolerates only one-frame tracker-handoff overlap, and reuses OSNet samples between split and merge. On the same game4 detections and GT, the selected 0.30-threshold experiment improved global IDF1 from 0.771 to 0.896, switches from 72 to 26, conflicts from 20/165 to 2/165, and the oracle ceiling from 0.907 to 0.964. Association time is 357 s versus 292 s baseline (the first double-embedding implementation took 550 s). A 0.28 stress run reached 0.903 IDF1 but regressed switches/conflicts and was rejected. Detection precision/recall were unchanged; the candidate is not promoted until the prepared QF1 holdout pack is labeled.
- affected_areas: [[wiki/current-state]], [[wiki/core/canonical-two-camera-pipeline]], [[wiki/catalogs/benchmarks-and-gt]]
- decision_refs: none
- evidence: [global ReID v2 A/B](../../docs/agent-playbooks/global-reid-v2-2026-07-12.md), [split_player_impure_tracklets.py](../../product_pipeline/src/product_pipeline/split_player_impure_tracklets.py), [run_game.py](../../product_pipeline/src/product_pipeline/run_game.py), [test_split_player_impure_tracklets.py](../../product_pipeline/tests/test_split_player_impure_tracklets.py), [test_associate_global_reid.py](../../product_pipeline/tests/test_associate_global_reid.py)

## [2026-07-05] team-aware-product-render | Seeded team IDs, ReID association, and production minimap contract

- change_type: `product`
- summary: Added the team-aware production render path on top of the canonical two-camera run. Seeded team identification now builds team prototypes from reviewed global IDs, separates analytics labels from weak render labels, reports holdout accuracy, auto-flags likely goalkeepers/non-players, and warns when a seed or holdout player spends too much time in goal zones. Added opt-in `--identity-mode reid` global association using de-cross splitting plus OSNet appearance merge to reduce fragmented identities before team coloring and product rendering. The minimap export now has a polished product render style, gap bridging, debug overlay, render-coverage stats, and production-readiness gates. Geometry association remains the default unless ReID mode is requested.
- affected_areas: [[wiki/current-state]], [[wiki/core/canonical-two-camera-pipeline]], [[wiki/core/outputs-and-data-contract]], [[wiki/catalogs/benchmarks-and-gt]]
- decision_refs: none
- evidence: [team_detection.py](../../product_pipeline/src/product_pipeline/team_detection.py), [associate_global_reid.py](../../product_pipeline/src/product_pipeline/associate_global_reid.py), [field_map_export.py](../../product_pipeline/src/product_pipeline/field_map_export.py), [run_game.py](../../product_pipeline/src/product_pipeline/run_game.py), [test_team_detection.py](../../product_pipeline/tests/test_team_detection.py), [test_associate_global_reid.py](../../product_pipeline/tests/test_associate_global_reid.py), [test_field_map_export.py](../../product_pipeline/tests/test_field_map_export.py), [game4_prokick_90s_production_v2](../../brain/sources/pipeline-runs/game4_prokick_90s_production_v2.md)

## [2026-06-25] player-track-score-filter | Per-track mean-score non-player FP filter

- change_type: `product`
- summary: Added `product_pipeline.research.filter_player_tracks_by_score` (CLI `product-player-tracking-filter-tracks-by-score`), which drops whole person tracks whose mean detection score is below a threshold to remove non-player false positives (refs/staff/spectators are detected with consistently lower confidence than players). On game4 (threshold 0.50): precision cam0 0.776 -> 0.829, cam1 0.829 -> 0.848 with recall preserved (0.964/0.991). A real, no-recall-loss gain but modest — only ~36 of 140 cam0 FPs sit in low-mean tracks; the remaining higher-confidence non-player FPs need appearance/team filtering. Experimental tool; does NOT pass the 0.90 precision gate, so the runtime default is unchanged.
- affected_areas: [[wiki/current-state]], [[wiki/catalogs/benchmarks-and-gt]]
- decision_refs: none
- evidence: [filter_player_tracks_by_score.py](../../product_pipeline/src/product_pipeline/research/filter_player_tracks_by_score.py), [test_filter_player_tracks_by_score.py](../../product_pipeline/tests/test_filter_player_tracks_by_score.py)

## [2026-06-25] ball-track-retrain-tools | Ball labeling helper + COCO training-set converter

- change_type: `product`
- summary: Completed the ball-detector retrain prep pipeline. `product_pipeline.research.serve_ball_hard_mining_labeler` (CLI `product-ball-track-v2-hard-mining-labeler`) is a local web tool to draw one ball box per core_miss frame (or mark no-ball), saving `ball_labels.json` incrementally with a `.bak` backup. `product_pipeline.research.export_ball_training_coco` (CLI `product-ball-track-v2-training-coco-export`) turns the labeled boxes into an RF-DETR/COCO train+valid dataset ready for a Colab fine-tune from the current checkpoint. Together with the hard-mining frame export, this gives the full label->train->re-benchmark path for the 196-frame ball hard-example pack. No runtime defaults changed; the frozen `hybrid_moderate` baseline (ADR-0003) stands until a candidate beats it on the benchmark of record.
- affected_areas: [[wiki/current-state]], [[wiki/research/ball-tracker-program]], [[wiki/catalogs/benchmarks-and-gt]]
- decision_refs: [[wiki/audit/decisions/ADR-0003-frozen-hybrid-moderate-ball-baseline]]
- evidence: [serve_ball_hard_mining_labeler.py](../../product_pipeline/src/product_pipeline/research/serve_ball_hard_mining_labeler.py), [export_ball_training_coco.py](../../product_pipeline/src/product_pipeline/research/export_ball_training_coco.py)

## [2026-06-25] ball-track-hard-mining | Hard-example frame export for ball-detector retrain

- change_type: `product`
- summary: Added `product_pipeline.research.export_ball_hard_mining_frames` (CLI `product-ball-track-v2-hard-mining-export`), which extracts the frames where the ball is GT-visible but the frozen detector produced nothing (`core_miss`) plus false-positive frames (`hard_negative`) from the benchmark footage into a labeling-ready pack. Motivated by measured findings on the benchmark of record: ball-recall config tuning is exhausted (lowering detection thresholds gives 0 recall gain because the misses are true non-detections; higher-res tiling + wider ROI adds only ~0.05, anchor_jan19_cam0 0.272 -> 0.321 with FP 0.109 -> 0.065). Real recall gains require a detector retrain on hard examples; this pack yields 196 core-miss frames across the 10 benchmark clips for ball-bbox labeling. The frozen `hybrid_moderate` baseline (ADR-0003) is unchanged.
- affected_areas: [[wiki/current-state]], [[wiki/catalogs/benchmarks-and-gt]], [[wiki/research/ball-tracker-program]]
- decision_refs: [[wiki/audit/decisions/ADR-0003-frozen-hybrid-moderate-ball-baseline]]
- evidence: [export_ball_hard_mining_frames.py](../../product_pipeline/src/product_pipeline/research/export_ball_hard_mining_frames.py), [test_export_ball_hard_mining_frames.py](../../product_pipeline/tests/test_export_ball_hard_mining_frames.py)

## [2026-06-25] player-tracking-osnet-reid | OSNet person-ReID embedding for track merge

- change_type: `product`
- summary: Added `--feature osnet` to the ReID track merge: OSNet-IBN trained on MSMT17-combineall, with the architecture vendored (`product_pipeline/vendor/osnet.py`, MIT) and weights fetched at runtime via `huggingface_hub` (no `.vision` install, no env mutation). On game4 the person-ReID embedding lifts actual global IDF1 to 0.795 (switches 72, conflicts 0.127), the best of the embedding ladder on de-crossed tracks (torso 0.668 -> generic CNN 0.746 -> OSNet 0.795; geometry-only 0.520, no-split baseline 0.561, oracle ceiling 0.907). Benchmark/diagnostic tooling only; no runtime defaults changed. Remaining 0.795 -> 0.907 is merge-algorithm headroom, and a validated 95% additionally needs more labeled games, detection precision (~0.80), and far-band calibration.
- affected_areas: [[wiki/current-state]], [[wiki/catalogs/benchmarks-and-gt]]
- decision_refs: none
- evidence: [merge_player_tracklets_reid.py](../../product_pipeline/src/product_pipeline/merge_player_tracklets_reid.py), [vendor/osnet.py](../../product_pipeline/src/product_pipeline/vendor/osnet.py), [player-tracking-benchmark-v1.md](../../docs/agent-playbooks/player-tracking-benchmark-v1.md)

## [2026-06-22] player-tracking-reid-merge | Appearance-aware track merge for global identity

- change_type: `product`
- summary: Added `product_pipeline.merge_player_tracklets_reid` (CLI `product-player-tracking-reid-merge`), which merges de-crossed local tracks into global identities by per-track ReID embedding (pluggable torso/cnn, OSNet-ready) plus field proximity, under a hard constraint that two tracks overlapping in time within the same camera never merge. On game4 it lifts actual global IDF1 from 0.520 (geometry-only on de-crossed tracks) to 0.668 (best config field 5m, appearance-weight 0.3); widening the field gate cuts switches/conflicts because tight gating fails in the far band where calibration is off, but IDF1 plateaus ~0.65-0.67 — the torso-color feature caps cross-camera linking ~0.24 below the 0.907 oracle ceiling, so a person-ReID embedding (OSNet) is the next lever. Benchmark/diagnostic tooling only; no runtime defaults changed.
- affected_areas: [[wiki/current-state]], [[wiki/catalogs/benchmarks-and-gt]]
- decision_refs: none
- evidence: [merge_player_tracklets_reid.py](../../product_pipeline/src/product_pipeline/merge_player_tracklets_reid.py), [test_merge_player_tracklets_reid.py](../../product_pipeline/tests/test_merge_player_tracklets_reid.py), [player-tracking-benchmark-v1.md](../../docs/agent-playbooks/player-tracking-benchmark-v1.md)

## [2026-06-22] player-tracking-decross-feature | Pluggable de-crossing feature and association-bottleneck finding

- change_type: `product`
- summary: Made the de-crossing splitter's appearance feature pluggable (`--feature torso|cnn`, `--cnn-backbone`) with disk-cacheable precomputed features, so a person-ReID embedding can drop in. Two game4 benchmark findings: a generic ImageNet CNN embedding (`mobilenet_v3_small`) does not beat the torso-color histogram for de-crossing at matched track counts (generic embeddings encode "person", not identity); and de-crossing lifts the oracle identity ceiling (0.818 -> 0.907) but the existing geometry-only associator re-merges the pure fragments to only 0.520 actual global IDF1 (below the 0.561 no-split baseline), so the cross-camera/temporal association/merge step is the real bottleneck and needs appearance/ReID-aware merging, not geometry. No runtime defaults changed.
- affected_areas: [[wiki/current-state]], [[wiki/catalogs/benchmarks-and-gt]]
- decision_refs: none
- evidence: [split_player_impure_tracklets.py](../../product_pipeline/src/product_pipeline/split_player_impure_tracklets.py), [player-tracking-benchmark-v1.md](../../docs/agent-playbooks/player-tracking-benchmark-v1.md), [test_split_player_impure_tracklets.py](../../product_pipeline/tests/test_split_player_impure_tracklets.py)

## [2026-06-22] player-tracking-identity | GT benchmark toolkit, global-identity ceiling, and appearance de-crossing

- change_type: `product`
- summary: Added the `player_tracking_v1` benchmark toolkit (GT bootstrap/labeling, per-camera and pack evaluation, failure and global-identity review exports, tracker and tracklet-stitching sweeps, MOTChallenge export, raw candidate caching) plus two cross-camera identity tools. `evaluate_player_tracking_global_identity_oracle` measures the identity ceiling by assigning each local track to its dominant GT id, decomposing the gap into association headroom vs tracker floor; it showed cross-camera ReID alone caps at 0.818 IDF1 on game4 (below the 0.90 gate) because 18/49 local tracks are impure. `split_player_impure_tracklets` de-crosses impure tracks at torso-appearance change-points (GT-free, with the feature as a drop-in slot for a learned ReID embedding) and lifts the game4 oracle ceiling to 0.907 at the default threshold (0.94-0.96 if split more aggressively). This is benchmark/diagnostic tooling only — the canonical runtime detector/tracker and global-ID defaults are unchanged. 35 player-tracking tests pass.
- affected_areas: [[wiki/current-state]], [[wiki/catalogs/benchmarks-and-gt]]
- decision_refs: none
- evidence: [evaluate_player_tracking_global_identity_oracle.py](../../product_pipeline/src/product_pipeline/research/evaluate_player_tracking_global_identity_oracle.py), [split_player_impure_tracklets.py](../../product_pipeline/src/product_pipeline/split_player_impure_tracklets.py), [player-tracking-benchmark-v1.md](../../docs/agent-playbooks/player-tracking-benchmark-v1.md), [test_evaluate_player_tracking_global_identity_oracle.py](../../product_pipeline/tests/test_evaluate_player_tracking_global_identity_oracle.py), [test_split_player_impure_tracklets.py](../../product_pipeline/tests/test_split_player_impure_tracklets.py)

## [2026-06-14] onboard-calibration | New-game manual-calibration onboarding CLI

- change_type: `product`
- summary: Added `product_pipeline.onboard_game` (prepare/build/run) to onboard a new game by clicking field landmarks. It solves a per-camera point+line DLT homography in fisheye-undistorted space using the checkerboard intrinsics, emits a run_game-native fisheye calibration YAML, and runs the canonical pipeline to the standard fused output (cam0 left, cam1 right, minimap below). Validated on Pro-Kick QF-1 (cam0 0.28 m / cam1 0.36 m reprojection); the minimap is spatially correct vs the old 8pt baseline. The live default launch calibration is unchanged (still 8pt) — onboarding produces per-game calibrations on demand; promoting one to the default remains a separate decision.
- affected_areas: [[wiki/current-state]], [[wiki/catalogs/repo-map]]
- decision_refs: none
- evidence: [onboard_game.py](../../product_pipeline/src/product_pipeline/onboard_game.py), [calibration_from_clicks.py](../../product_pipeline/src/product_pipeline/calibration_from_clicks.py), [field click tool template](../../product_pipeline/src/product_pipeline/assets/field_click_tool.template.html), [test_onboard_calibration.py](../../product_pipeline/tests/test_onboard_calibration.py)

## [2026-04-12] canonical-launch | Added one-command local launcher and cleaned the runtime surface

- change_type: `product`
- summary: Added a canonical repo-root local launcher, introduced a local launch-profile workflow, clarified the split between product outputs, QA outputs, and research artifacts, and refreshed current-truth docs around the undistorted 8-point fused runtime path.
- affected_areas: [[wiki/current-state]], [[wiki/agent-start-here]], [[wiki/catalogs/repo-map]], [[wiki/catalogs/local-artifact-index]], [[wiki/core/outputs-and-data-contract]]
- decision_refs: none
- evidence: [run_skillytics.sh](../../scripts/run_skillytics.sh), [launch_local.py](../../product_pipeline/src/product_pipeline/launch_local.py), [launch.default.yaml](../../product_pipeline/configs/launch.default.yaml), [product_pipeline README](../../product_pipeline/README.md)

## [2026-04-12] repo-hardening | Unified tracked evidence, fused field-map cleanup, and gBrain launcher

- change_type: `product`
- summary: Cleaned the fused field-map runtime path, added a tracked `evidence/pipeline-runs/` manifest seed surface, clarified that `wiki/` remains canonical while `brain/` stays generated memory, and replaced the brittle temporary gBrain MCP wiring with a repo-local launcher.
- affected_areas: [[wiki/current-state]], [[wiki/catalogs/repo-map]], [[wiki/catalogs/local-artifact-index]], [[wiki/core/outputs-and-data-contract]]
- decision_refs: none
- evidence: [field_map_export.py](../../product_pipeline/src/product_pipeline/field_map_export.py), [run_game.py](../../product_pipeline/src/product_pipeline/run_game.py), [brain_writer.py](../../product_pipeline/src/product_pipeline/brain_writer.py), [run_gbrain_mcp.sh](../../scripts/run_gbrain_mcp.sh)

## [2026-04-12] brain-v1 | Added repo-local experiment brain workflow

- change_type: `product`
- summary: Added Skillytics Brain v1 as a generated experiment-memory layer driven by `run_manifest.json` plus a normalized mirror of selected wiki pages, while keeping `run_game.py` unchanged.
- affected_areas: [[wiki/current-state]], [[wiki/core/outputs-and-data-contract]]
- decision_refs: none
- evidence: [brain_writer.py](../../product_pipeline/src/product_pipeline/brain_writer.py), [test_brain_writer.py](../../product_pipeline/tests/test_brain_writer.py), [product_pipeline README](../../product_pipeline/README.md)

## [2026-04-06] baseline | Canonical two-camera batch decision backfilled

- change_type: `product`
- summary: Recorded the existing locked decision that Skillytics ships a two-camera batch pipeline in shared field space and does not use stitching as the canonical path.
- affected_areas: [[wiki/core/product-overview]], [[wiki/core/architecture-and-finalized-approach]], [[wiki/core/canonical-two-camera-pipeline]]
- decision_refs: [[wiki/audit/decisions/ADR-0001-canonical-two-camera-batch-no-stitching]]
- evidence: [product_pipeline/PRODUCT_DECISIONS.md](../../product_pipeline/PRODUCT_DECISIONS.md), [product_pipeline/README.md](../../product_pipeline/README.md)

## [2026-04-06] ball-governance | Ball baseline and benchmark of record backfilled

- change_type: `benchmark`
- summary: Recorded the frozen `hybrid_moderate` detector baseline and `paired_benchmark_v2` as the decision surface for ball-tracker promotion.
- affected_areas: [[wiki/core/ball-tracker-and-game-analytics]], [[wiki/research/ball-tracker-program]], [[wiki/catalogs/models-and-weights]], [[wiki/catalogs/benchmarks-and-gt]]
- decision_refs: [[wiki/audit/decisions/ADR-0003-frozen-hybrid-moderate-ball-baseline]], [[wiki/audit/decisions/ADR-0004-paired-benchmark-v2-benchmark-of-record]]
- evidence: [product_pipeline/BALL_TRACKER_HYBRID_MODERATE.md](../../product_pipeline/BALL_TRACKER_HYBRID_MODERATE.md), [paired_benchmark_v2 gt summary](../../data_output/ball_track_v2_gt/paired_benchmark_v2/gt_pack_summary.json)

## [2026-04-06] calibration | Seeded-guidance workflow backfilled

- change_type: `calibration`
- summary: Recorded seeded guidance and validation as the calibration workflow of record, with a preference for high-confidence minimally sufficient points.
- affected_areas: [[wiki/core/calibration]], [[wiki/research/calibration-evolution]], [[wiki/current-state]]
- decision_refs: [[wiki/audit/decisions/ADR-0005-seeded-guidance-calibration-workflow]]
- evidence: [calibration_guidance.py](../../product_pipeline/src/product_pipeline/calibration_guidance.py), [calibration_guidance.json](../../product_pipeline/calibration/calibration_guidance.json), [calibration_points.yaml](../../product_pipeline/calibration/calibration_points.yaml)

## [2026-04-06] manifest | Ball provenance added to integrated manifests

- change_type: `product`
- summary: Added explicit ball weight, model name, and config-path provenance to integrated `run_manifest.json` output whenever ball tracking is enabled.
- affected_areas: [[wiki/core/outputs-and-data-contract]], [[wiki/current-state]], [[wiki/catalogs/models-and-weights]]
- decision_refs: none
- evidence: [run_game.py](../../product_pipeline/src/product_pipeline/run_game.py), [test_e2e_smoke.py](../../product_pipeline/tests/test_e2e_smoke.py)

## [2026-04-06] candidate-weight | Phase2d candidate checkpoint normalized into the artifact tree

- change_type: `model`
- summary: Installed the `phase2d_anchor_pair_tinyfar_v1` candidate checkpoint into the normal `trained_artifacts` tree and rewired the candidate benchmark outputs to the tracked path.
- affected_areas: [[wiki/catalogs/models-and-weights]], [[wiki/research/ball-tracker-program]], [[wiki/catalogs/benchmarks-and-gt]]
- decision_refs: none
- evidence: [phase2d candidate checkpoint](../../data/finetune/cam1_open_ground_v1/trained_artifacts/phase2d_anchor_pair_tinyfar_v1_run1/checkpoint_best_total.pth), [candidate benchmark detections](../../data_output/ball_track_v2_runs/paired_benchmark_v2_phase2d_anchor_pair_tinyfar_v1/anchor_jan19_cam0/detections_coco_hybrid_moderate.json)

## [2026-04-06] audit-auto-draft | Added review-gated auto-draft workflow for major changes

- change_type: `process`
- summary: Added a safe auto-maintenance layer that generates draft audit notes for major changes and keeps the authoritative wiki and audit pages review-gated.
- affected_areas: [[wiki/audit/index]], [[wiki/audit/drafts/index]], [[wiki/maintenance/change-classification]], [[wiki/maintenance/definition-of-done]]
- decision_refs: [[wiki/audit/decisions/ADR-0006-review-gated-auto-audit-drafts]]
- evidence: [wiki_audit_autodraft.py](../../product_pipeline/src/product_pipeline/wiki_audit_autodraft.py), [generate_wiki_audit_draft.py](../../scripts/generate_wiki_audit_draft.py), [install_wiki_audit_hooks.sh](../../scripts/install_wiki_audit_hooks.sh)

## Read Next

- [[wiki/audit/decision-register]]
- [[wiki/audit/infra-change-log]]
- [[wiki/current-state]]

## [2026-06-07] calibration-b-optin | Fisheye calibration B merged as opt-in runtime profile

- change_type: `product`
- summary: Introduces calibration B (fisheye 10pt manual candidate) as an additive opt-in runtime profile. Fixes the support-hull coordinate-space contract (anchors were being double-undistorted). Adds per-camera anchor solver, A/B comparison harness, and runtime-launchability guards. Default calibration (A / pinhole 8pt) is unchanged. B reduces clamping from 5.2% to 0% and unsupported rate from 39% to 16% on the tested window. Validated end-to-end on real game4 footage with the detector stack.
- affected_areas: [[wiki/core/calibration]], [[wiki/current-state]], [[wiki/core/canonical-two-camera-pipeline]]
- decision_refs: none
- evidence: [calibration_b_fisheye_10pt.yaml](../../product_pipeline/calibration/calibration_b_fisheye_10pt.yaml), [calibration_b_fisheye_10pt_notes.md](../../product_pipeline/calibration/calibration_b_fisheye_10pt_notes.md), [calibration-b.yaml profile](../../product_pipeline/configs/profiles/calibration-b.yaml), [metric_projection.py](../../product_pipeline/src/product_pipeline/metric_projection.py), [calibration_comparison.py](../../product_pipeline/src/product_pipeline/research/calibration_comparison.py), [test_calibration_b_profile_runtime.py](../../product_pipeline/tests/test_calibration_b_profile_runtime.py)

## [2026-06-07] minimap-smoothness | Smooth minimap + render lower-band players; lower-band calibration diagnosis

- change_type: `product`
- summary: Fixed visible minimap jumpiness and players appearing/disappearing. Added velocity-limited EMA smoothing to rendered field-map positions (caps fusion source-switch snaps; jumps 25->0 per 30s window) and changed the main minimap to render degraded lower-band players instead of dropping them (flicker ~21->4). Metrics keep their own raw smoothing, so analytics are unaffected. Also diagnosed that the near-touchline (W>=20) calibration weakness is residual peripheral fisheye distortion (not anchor count) and added a checkerboard recalibration protocol + tooling as the durable fix.
- affected_areas: [[wiki/core/calibration]], [[wiki/core/outputs-and-data-contract]], [[wiki/current-state]]
- decision_refs: none
- evidence: [field_map_export.py](../../product_pipeline/src/product_pipeline/field_map_export.py), [run_game.py](../../product_pipeline/src/product_pipeline/run_game.py), [test_field_map_smoothing.py](../../product_pipeline/tests/test_field_map_smoothing.py), [DENSE_GRID_DIAGNOSIS.md](../../product_pipeline/calibration/DENSE_GRID_DIAGNOSIS.md), [CHECKERBOARD_CALIBRATION_PROTOCOL.md](../../product_pipeline/calibration/CHECKERBOARD_CALIBRATION_PROTOCOL.md)

## [2026-06-07] ball-fisheye-projection | Ball projection made calibration-profile aware and source-footage overlay renderer added

- change_type: `product`
- summary: Covers commits `f9026f13` and `876b79c6`. The integrated ball path now routes detected ball pixels through the same per-camera image-point transform used for player projection, so calibration-B fisheye intrinsics work without assuming a pinhole `K` matrix. The frozen `hybrid_moderate` detector/tracker is unchanged, and default pinhole calibration behavior is intended to remain equivalent. The branch also adds a per-camera overlay renderer for left/right source footage so player boxes and the fused ball can be validated against the raw camera views. Validation recorded in the commit history includes focused ball fisheye projection tests, pinhole-equivalence coverage, no-transform coverage, 28 focused tests passing, and a 30s game4 calibration-B players+ball run with 756/900 fused-ball frames. Risks / follow-ups: continue judging ball-detector changes through GT-pack benchmarks, treat calibration B as opt-in until separately promoted, and use source-footage overlays to inspect geometry drift or camera-specific ball failures.
- affected_areas: [[wiki/core/ball-tracker-and-game-analytics]], [[wiki/core/canonical-two-camera-pipeline]], [[wiki/core/calibration]]
- decision_refs: none
- evidence: [ball_tracking.py](../../product_pipeline/src/product_pipeline/ball_tracking.py), [run_game.py](../../product_pipeline/src/product_pipeline/run_game.py), [test_ball_fisheye_projection.py](../../product_pipeline/tests/test_ball_fisheye_projection.py), [test_e2e_smoke.py](../../product_pipeline/tests/test_e2e_smoke.py), [render_per_camera_overlays.py](../../scripts/render_per_camera_overlays.py), [calibration-b.yaml profile](../../product_pipeline/configs/profiles/calibration-b.yaml)
