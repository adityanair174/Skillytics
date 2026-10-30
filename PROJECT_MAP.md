# PROJECT_MAP

## 1) Main folders and what they contain

Top-level (repo root):
- `product_pipeline/` — canonical product workspace (active code path).
- `scripts/` — root-level launcher/utilities (canonical launcher, calibration analysis helpers, brain sync).
- `output/` — canonical local output for end-to-end product runs (`output/<run_slug>/...`).
- `data_output/` — research/benchmark evidence surface (especially ball-tracker eval and GT packs), not canonical e2e run destination.
- `data/` — local data assets (test clips, calibration artifacts, finetune workspaces, historical outputs).
- `models/` — local model assets (e.g., `rf-detr-large-2026.pth`, mediapipe task file).
- `pipelines/` — legacy/auxiliary pipelines (stitching, dataset prep, older tracking); explicitly not canonical product implementation path.
- `multi-cam-tracker/` — legacy offline association workflow and artifacts.
- `brain/` — canonical decision-memory/run-memory layer used by brain/gBrain refresh.
- `wiki/` — explainer/audit/reference docs.
- `datasets/` — additional dataset material (e.g., `datasets/nairstats`).
- `src/` — small utility module area (`frame_sampler.py`, `video_io.py`).
- `website/`, `frontend/`, `website_v1_backup/` — frontend/web artifacts.

Canonical folder internals (`product_pipeline/`):
- `src/product_pipeline/` — core Python modules for full CV pipeline, calibration tools, tracking, analytics, API/worker.
- `configs/` — default pipeline and launch configs (`pipeline.default.yaml`, `launch.default.yaml`, local override templates).
- `calibration/` — calibration YAMLs, templates, camera intrinsics, guidance/audit payloads, calibration docs.
- `scripts/` — pipeline-specific shell runners (run_game, ball v2, benchmark prep/eval, API flows, frontend demo).
- `tests/` — unit/integration tests across calibration, tracking, field-map export, analytics, launch logic.
- `web/` — calibration browser tools/reference frontend bundles.
- `samples/` — tiny sample videos/calibration/test templates.
- `output/` — product_pipeline-local QA/debug output surface (separate from root canonical output).

## 2) Important scripts and what each one does

Canonical launch + orchestration:
- `scripts/run_skillytics.sh`
  - Human-facing canonical local launcher; sets `PYTHONPATH` and executes `python -m product_pipeline.launch_local`.
- `product_pipeline/src/product_pipeline/launch_local.py`
  - Merges `launch.default.yaml` + local override, validates inputs, builds output dir slug, invokes `run_game`, optionally refreshes `brain`/gBrain.
- `product_pipeline/scripts/run_game.sh`
  - Thin wrapper to run `python -m product_pipeline.run_game`.

Core pipeline runtime:
- `product_pipeline/src/product_pipeline/run_game.py`
  - Canonical two-camera batch pipeline entrypoint. Handles detection/tracking, calibration solve usage, projection, global association, minimap/field-map generation, metrics, output bundle export, optional ball/team paths.
- `product_pipeline/src/product_pipeline/detect_track.py`
  - Per-camera RF-DETR + ByteTrack processing (or `mock` mode), emits tracked detections incl. foot-point proxy (`bottom_center_px`).
- `product_pipeline/src/product_pipeline/associate_global.py`
  - Cross-camera global identity association.
- `product_pipeline/src/product_pipeline/metric_projection.py`
  - Image->field projection utilities, support references, undistort handling, coordinate-space logic.
- `product_pipeline/src/product_pipeline/field_map_export.py`
  - Field-map timeline construction/fusion stats/rendering and overlay export.
- `product_pipeline/src/product_pipeline/distance_metrics.py`
  - Distance/speed/quality metrics with calibration quality gates.
- `product_pipeline/src/product_pipeline/report_export.py`
  - Output bundle assembly (`csv/json/mp4/manifest`).

Calibration/minimap trust tools:
- `product_pipeline/calibration/README.md`
  - Canonical calibration workflows and audit/promotion gates.
- `product_pipeline/src/product_pipeline/calibration_debug.py`
  - Reprojection + projection probe artifacts for QA.
- `product_pipeline/src/product_pipeline/projection_audit.py`
  - Marker-based projection truth audit (including lower-band checks).
- `product_pipeline/src/product_pipeline/calibration_forensics.py`
  - Forensic comparison between baseline/suspect calibration point sets.
- `product_pipeline/src/product_pipeline/calibration_guidance.py`
  - Seed-guided click assistance + candidate validation.
- `product_pipeline/src/product_pipeline/calibration_builder.py`
  - Convert click payloads into canonical calibration YAML.

Ball tracker v2 (single-camera experimental additive path):
- `product_pipeline/src/product_pipeline/run_ball_track_v2.py`
  - Single run for ball v2.
- `product_pipeline/src/product_pipeline/ball_track_manager_v2.py`
  - Ball state machine (visible/occlusion/reacquire logic).
- `product_pipeline/src/product_pipeline/ball_tracking.py`
  - Single-camera run + dual-camera timeline fusion/sanitization/interpolation.
- `product_pipeline/scripts/run_ball_track_v2_hybrid_moderate.sh`
  - Frozen baseline launcher using `configs/ball_track_v2.hybrid_moderate.json`.
- `product_pipeline/scripts/run_ball_track_v2_sweep.sh`
  - Multi-preset comparison sweep.
- `product_pipeline/scripts/run_ball_track_v2_paired_benchmark_v2.sh`
  - Paired benchmark runner over standardized clip set.
- `product_pipeline/src/product_pipeline/benchmark_ball_track_v2.py`
  - Benchmark saved run outputs.
- `product_pipeline/src/product_pipeline/evaluate_ball_track_v2_gt.py`
  - Evaluate against lightweight GT JSON.
- `product_pipeline/src/product_pipeline/evaluate_ball_track_v2_gt_pack.py`
  - Evaluate full GT pack.
- `product_pipeline/src/product_pipeline/bootstrap_ball_track_v2_gt_pack.py`
  - Bootstrap GT labeling pack from benchmark outputs.

API/worker path:
- `product_pipeline/scripts/run_api.sh` -> `product_pipeline.api_server`
- `product_pipeline/scripts/run_worker.sh` -> `product_pipeline.job_worker`
- `product_pipeline/scripts/api_*.sh`
  - Helper flow for presign/upload/create-job/poll-status.

Brain/gBrain memory sync:
- `scripts/sync_repo_memory.sh` / `scripts/sync_repo_memory.py`
  - Trigger `product_pipeline.brain_writer` flows.
- `scripts/run_gbrain_mcp.sh`
  - gBrain MCP launcher/env bootstrap.

Legacy but relevant for context:
- `pipelines/stitching/*.py`
  - Historical fisheye stitching/calibration scripts (not canonical runtime path now).
- `multi-cam-tracker/Association/scripts/*.py`
  - Historical offline cross-camera association + overlay exports.

## 3) Current end-to-end CV pipeline (as implemented)

Based on `AGENT_CONTEXT.md`, `product_pipeline/README.md`, and `run_game.py` module wiring:

1. Input loading + config resolve
   - Left/right videos, calibration points YAML, field spec YAML, launch/runtime config.

2. Per-camera detect + track
   - RF-DETR (default `rfdetr-large`) with class filter (`person`, `sports ball`) and ByteTrack.
   - Track records include bbox, score, class, and player foot-point proxy (`bottom_center_px`).

3. Calibration solve usage + projection prep
   - Load calibration points + field spec.
   - Solve homographies for each camera.
   - Resolve projection mode (`raw_image_space` vs `undistorted_runtime_space` when intrinsics + undistorted calibration naming are present).

4. Project detections to metric field
   - Convert image-space points to field `(x_m, y_m)`.
   - Build projection support diagnostics and quality summaries.

5. Temporal alignment + global association
   - Align left/right using configured frame offset.
   - Associate local player tracks across cameras into global player IDs.

6. Field-map/minimap timeline + rendering
   - Build fused field-map timeline from projected tracks.
   - Export polished field-map overlay MP4 + timeline JSON.

7. Player metrics
   - Compute distance/speed and quality-gated metrics.

8. Optional ball tracking path
   - If ball weights provided: run per-camera ball tracking and fuse to ball timeline.

9. Optional team identification
   - Seeded team identification path when `--team-seeds` provided.
   - No implicit fallback to old unsupervised clustering when seeds are absent.

10. Analytics + bundle export
   - Generate analytics artifacts and run manifest.
   - Export canonical bundle to output directory.

11. Optional post-run memory refresh
   - Launcher can record run into `brain/` and refresh gBrain imports.

## 4) Known inputs and outputs

Canonical run required inputs (`run_game` / launch config):
- `left_video` (mp4)
- `right_video` (mp4)
- `calibration_points` (YAML; currently defaulting to `calibration_undistorted_8pt.yaml` in launch defaults)
- `field_spec` (YAML; default `field_37_25x27_75.yaml`)

Common optional inputs:
- `right_offset_frames`
- `ball_weights`, `ball_model_name`, `ball_config`
- `team_seeds` JSON
- `skip_team_detection`
- `session_type` (`match` default; `practice` for a session without sides, no seeds)

Canonical e2e output location:
- Root `output/<run_slug>/...`

Required output artifacts (per `product_pipeline/README.md`):
- `player_metrics.csv`
- `player_metrics.json`
- `global_track_map.csv`
- `global_tracks_timeline.json`
- `field_positions_timeline.json`
- `detections_left_tracks.json`
- `detections_right_tracks.json`
- `global_overlay.mp4`
- `run_manifest.json`
- plus field-map artifacts: `field_map_timeline.json`, `field_map_overlay.mp4`

Conditional outputs:
- `ball_timeline.json` (if ball path enabled)
- `ball_timeline_display.json` (promoted product minimap timeline)
- `game_analytics.json`
- `team_identification.json` (seeded team flow)

Research/benchmark surfaces:
- `data_output/ball_track_v2_runs/...`
- `data_output/ball_track_v2_gt/...`

## 5) How to run key scripts

Canonical local run:
- `cd /Users/adityanair/Dev/skillytics`
- `./scripts/run_skillytics.sh`

Local setup first-time:
- Copy `product_pipeline/configs/local/launch.local.example.yaml` -> `product_pipeline/configs/local/launch.local.yaml`
- Fill video paths and optional seeds/weights.

Direct low-level engine:
- `python -m product_pipeline.run_game --left-video ... --right-video ... --calibration-points ... --field-spec ... --output-dir ...`

Calibration QA:
- `python -m product_pipeline.calibration_debug ...`
- `python -m product_pipeline.projection_audit ...`
- `./product_pipeline/scripts/calibrate_from_points.sh ...`

Ball v2 baseline:
- `cd product_pipeline`
- `./scripts/run_ball_track_v2_hybrid_moderate.sh --input-video ... --weights ... --output-dir ...`

Ball v2 sweep:
- `./scripts/run_ball_track_v2_sweep.sh --input-video ... --weights ... --output-dir ...`

Paired benchmark run:
- `./scripts/run_ball_track_v2_paired_benchmark_v2.sh --weights ...`

GT pack lifecycle:
- bootstrap: `python -m product_pipeline.research.bootstrap_ball_track_v2_gt_pack ...`
- evaluate: `python -m product_pipeline.research.evaluate_ball_track_v2_gt_pack ...`

API mode:
- `./product_pipeline/scripts/run_api.sh`
- `./product_pipeline/scripts/run_worker.sh`
- then `api_presign_uploads.sh` -> `api_upload_and_build_create_payload.sh` -> `api_create_job.sh` -> `api_poll_status.sh`

## 6) Current gaps or risks

1. Coordinate-space fragility
- Mixed raw-image vs undistorted-runtime calibration spaces are a high-risk failure mode; projection audits must match runtime mode.

2. Calibration dependency
- End-to-end metric trust strongly depends on calibration quality and marker coverage (especially lower-band anchors).

3. Legacy surface area
- Repo still contains multiple historical pipelines (`pipelines/`, `multi-cam-tracker/`) that can cause operator confusion vs canonical path.

4. Data path externalization
- Many heavy assets now live under `~/Desktop/Footy-videos-Adi`; reproducibility depends on local path conventions/env overrides.

5. Team analytics dependency on seeds
- Team analytics are effectively gated by seed availability/quality; no-seed runs intentionally skip trusted team-identification outputs.

6. Ball tracker domain transfer risk
- Ball v2 baseline is documented as best current, but still has known domain/camera limits and relies on ongoing benchmark+GT loops.

7. Operational complexity
- Multiple wrappers, optional post-run memory refresh, and API/worker flows increase runbook complexity for new operators.

## 7) Recommended next 5 technical tasks

1. Add one canonical “pipeline health check” command
- A single dry-run validator that checks launch config, required files, calibration mode consistency, and expected output writeability before expensive runs.

2. Create a projection-trust regression suite
- Codify a small fixed set of projection audit/calibration debug fixtures and thresholds (including lower-band markers) so minimap drift regressions are caught in CI.

3. Tighten coordinate-space contracts in manifests
- Ensure every run manifest explicitly records calibration coordinate space, intrinsics usage, and projection mode, and add consistency checks across artifacts.

4. Consolidate operator docs into one canonical runbook page
- Keep existing docs, but add a strict “start here” runbook that separates canonical product path from legacy/experimental paths with explicit do/don’t commands.

5. Expand benchmark smoke coverage for ball + player path together
- Add one lightweight paired fixture run (short clips) that exercises two-camera player metrics + optional ball timeline + team-seed path in one reproducible smoke job.
