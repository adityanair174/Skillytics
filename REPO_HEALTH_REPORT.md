# REPO_HEALTH_REPORT

Date: 2026-05-15
Repo: /Users/adityanair/Dev/skillytics
Scope reviewed: AGENT_CONTEXT.md, PROJECT_MAP.md, root/product_pipeline/calibration/output/data_output READMEs, canonical launch/runtime scripts, calibration/stitching/tracking/minimap files, experiment/evidence folders.

## 2026-07-25 Release-Candidate Update

Repository engineering status: **clean release candidate, subject to final branch
push/review**.

- consolidated branch: `feature/pilot-release-candidate`
- supported Python scope: `product_pipeline/src` and `product_pipeline/tests`
- Ruff lint: pass
- Ruff format check: pass
- complete product-pipeline suite: **423 passed**
- website production build: pass
- canonical validation entrypoint: `./scripts/validate_pipeline_health.sh`
- tiny video fixtures: tracked, making the integration suite reproducible from a
  clean checkout
- machine-specific launch profiles and local worktree/website backup folders:
  ignored by explicit patterns

Pipeline product status: **not yet cleared for an unattended pilot delivery**.
Repository cleanliness and testability are complete, but current match evidence
still records material empirical blockers:

- the latest Game4 90-second manifest fails the player-presence and maximum-gap
  production gates (`mean_presence_ratio=0.8888`,
  `worst_presence_ratio=0.3014`, `longest_gap_frames=920`)
- its projection clamp rates are `19.33%` left and `10.91%` right, both above
  the `2%` per-camera target
- the newer-pose lower-band reconstruction is promising (`0.34m` median,
  `0.78m` p90), but those 11 points are in-sample; no held-out current-pose
  lower-band truth pack exists, so the candidate is not promotable yet
- ReID remains an evidence-backed opt-in mode; a third independently labeled
  game is still required before replacing geometry as the global default

Recommended next technical sequence:

1. run the release-candidate health gate on every checkout
2. capture a fresh representative pilot clip with the intended camera geometry
3. repair/revalidate calibration coverage and coordinate-space consistency until
   both clamp rates pass
4. rerun tracking/identity continuity and require all production-readiness gates
   before calling the pipeline pilot-ready

The historical May 15 audit follows below for traceability.

## 1) What is currently working

1. Canonical local launch path is defined and wired:
   - scripts/run_skillytics.sh
   - product_pipeline/src/product_pipeline/launch_local.py
   - product_pipeline/src/product_pipeline/run_game.py

2. Local launch performs useful preflight checks before heavy execution:
   - launch_local.py enforces required fields and path existence for left/right videos, calibration_points, field_spec, optional ball/team inputs.
   - `--dry-run` support exists to validate resolved command without running pipeline.

3. Canonical two-camera pipeline structure is implemented end-to-end in run_game.py:
   - detect/track per camera (detect_track.py)
   - projection (metric_projection.py)
   - cross-camera association (associate_global.py)
   - field map/minimap export (field_map_export.py)
   - distance metrics (distance_metrics.py)
   - bundle export (report_export.py)

4. Projection quality and trust metadata are present:
   - metric_projection.py writes projection_quality and projection_support_score.
   - field_map_export.py uses fusion decision and trust-state logic.
   - test_e2e_smoke.py asserts manifest trust/projection fields and field-map artifacts.

5. Ball tracking v2 experimental flow is operationally documented and scripted:
   - product_pipeline/scripts/run_ball_track_v2_hybrid_moderate.sh
   - product_pipeline/scripts/run_ball_track_v2_paired_benchmark_v2.sh
   - product_pipeline/src/product_pipeline/run_ball_track_v2.py
   - product_pipeline/src/product_pipeline/evaluate_ball_track_v2_gt_pack.py
   - data_output/ball_track_v2_gt/paired_benchmark_v2/manifest.json and reports exist.

6. Tests are substantial and currently passing for key launch+smoke path on this machine:
   - Executed: ./.vision/bin/python -m pytest -q product_pipeline/tests/test_launch_local.py product_pipeline/tests/test_e2e_smoke.py
   - Result: 10 passed in 9.51s

## 2) What is unclear

1. Calibration baseline source-of-truth is inconsistent across docs:
   - product_pipeline/README.md points runtime default to calibration/calibration_undistorted_8pt.yaml.
   - product_pipeline/calibration/README.md describes calibration/calibration_points.yaml (10-point) as current working baseline.
   - launch.default.yaml currently sets calibration_points: product_pipeline/calibration/calibration_undistorted_8pt.yaml.
   This ambiguity can cause operators to validate one calibration but run another.

2. Canonical vs legacy usage boundaries are documented, but still easy to misread in practice:
   - canonical: product_pipeline/
   - legacy: pipelines/, multi-cam-tracker/
   There is no hard guard preventing accidental use of legacy scripts.

3. “Best first validation command” for full repo health is not pinned in one place:
   - Several options exist (launcher dry-run, pytest smoke, run_game mock mode), but no single mandatory gate sequence is codified.

4. Team detection behavior is split across seeded and skip modes; expected analytics behavior without seeds is documented but could be missed by new operators.

## 3) What is risky

1. Coordinate-space mismatch risk (raw vs undistorted):
   - metric_projection.py and projection_audit workflow depend on space consistency.
   - Using undistorted calibration with raw audit mode (or vice versa) can produce believable but wrong minimap output.

2. Calibration coverage risk in lower band:
   - calibration/README.md repeatedly flags lower-band anchors (C10-C14, C16) as critical for minimap trust.
   - Narrow anchor hull can degrade player projection near lower/far regions.

3. Output surface fragmentation:
   - root output/ (canonical), product_pipeline/output/ (debug), data_output/ (research) are separate and correct by design, but easy to confuse operationally.

4. Externalized assets dependency:
   - Many workflows assume ~/Desktop/Footy-videos-Adi content exists.
   - Portability/reproducibility on clean machines is fragile without this archive.

5. Ball tracker domain transfer:
   - BALL_TRACKER_HYBRID_MODERATE.md still notes cam1-orientation and known limits; benchmark breadth is improved but not fully de-risked.

## 4) Missing documentation

1. Missing single “operator runbook” that enforces one health-check order:
   - e.g., environment check -> launch dry-run -> smoke test -> optional full run.

2. Missing explicit “calibration baseline decision” page that resolves 8pt vs 10pt baseline and promotion criteria for runtime default.

3. Missing concise “artifact map” for where to look first after a run:
   - run_manifest.json, projection support stats, field_map_timeline, overlays, team/ball artifacts by mode.

4. Missing explicit warning banner in legacy folders (pipelines/, multi-cam-tracker/) to deter accidental use for product validation.

## 5) Missing tests or verification scripts

1. No dedicated CLI health-check script at repo root (example: scripts/validate_pipeline_health.sh) that chains:
   - launch dry-run
   - minimal smoke pytest
   - key artifact assertions

2. No explicit regression gate asserting calibration coordinate-space consistency between:
   - selected calibration file name/metadata
   - projection mode used
   - projection audit mode

3. No single test that validates canonical launcher + sample fixture directly (launcher-level integration with local config override and no-brain mode).

4. No automated check preventing accidental writes to wrong output surface (output vs data_output vs product_pipeline/output).

## 6) Top 5 technical risks

1. Coordinate-space drift risk in minimap projection
   - Files: metric_projection.py, projection_audit.py, calibration/*.yaml
   - Impact: biased player positions and invalid distance/speed analytics.

2. Calibration baseline ambiguity (8pt undistorted vs 10pt baseline)
   - Files: product_pipeline/README.md, product_pipeline/calibration/README.md, configs/launch.default.yaml
   - Impact: inconsistent run-to-run comparability and operator confusion.

3. Cross-camera global association fragility under offset/calibration errors
   - Files: associate_global.py, run_game.py
   - Impact: ID swaps/splits, invalid team-level or player-level analytics continuity.

4. Operational reproducibility risk from external asset paths
   - Files/docs: README.md, product_pipeline/README.md, ball benchmark scripts
   - Impact: successful runs depend on local machine archive conventions.

5. Canonical-vs-legacy execution confusion
   - Paths: product_pipeline/ vs pipelines/ and multi-cam-tracker/
   - Impact: wrong scripts used for validation, conflicting outputs and false conclusions.

## 7) Best first technical task to execute

Implement a non-invasive, read-only “pipeline health gate” script that standardizes validation before any full run.

Why this first:
- It reduces the highest operational risks without touching production pipeline logic.
- It creates one repeatable entrypoint for new and returning operators.
- It catches config/path/calibration mode mismatches early and cheaply.

Minimum scope for this task:
- Add a script (new file only) that runs:
  1) canonical launcher dry-run,
  2) smoke pytest(s),
  3) sanity check for expected sample outputs/manifest fields.
- No edits to existing production scripts.

## 8) Exact command or script we should run first to validate the pipeline

Run this first (already validated in this repo on current machine):

./.vision/bin/python -m pytest -q product_pipeline/tests/test_launch_local.py product_pipeline/tests/test_e2e_smoke.py

Why this first:
- Fast, deterministic, and uses checked-in tiny fixtures in product_pipeline/samples.
- Validates launcher behavior + end-to-end pipeline artifact contract (including field_map/minimap outputs and manifest quality fields) without requiring external raw match footage.

Optional immediate follow-up (config/path preflight for local real run):

./scripts/run_skillytics.sh --dry-run
