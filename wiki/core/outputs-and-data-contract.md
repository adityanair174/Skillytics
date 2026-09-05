---
title: Outputs And Data Contract
page_type: workflow
status: canonical
updated: 2026-08-02
summary: Stable meaning of the main artifacts produced by the canonical product run and how manifests feed the repo-local experiment brain.
source_paths:
  - product_pipeline/README.md
  - product_pipeline/src/product_pipeline/report_export.py
  - product_pipeline/src/product_pipeline/io_models.py
  - product_pipeline/src/product_pipeline/run_game.py
  - product_pipeline/src/product_pipeline/game_analytics.py
  - product_pipeline/tests/test_e2e_smoke.py
  - product_pipeline/tests/test_game_analytics.py
  - product_pipeline/tests/test_job_worker_contract.py
artifact_paths:
  - product_pipeline/calibration/calibration_points.yaml
---

# Outputs And Data Contract

## What This Page Answers

This page answers which artifacts the canonical run produces, what they mean, and which parts of the manifest are the main quality and lifecycle interface.

## Current Truth

The canonical run is artifact-first. Its main contract is not a Python object in memory; it is the set of exported files plus `run_manifest.json`.

For local human usage, the canonical launcher is now `./scripts/run_skillytics.sh`. It still delegates to `product_pipeline.run_game`, but it standardizes where the output bundle lands and then refreshes the repo brain on success.

## Why This Approach Won

Artifact-first design works for both local debugging and cloud execution:

- local runs can be inspected directly
- worker jobs can upload the same bundle to S3
- downstream tools can reason from a manifest instead of scraping logs

## Main Artifact Bundle

Required outputs:

- `player_metrics.csv`
- `player_metrics.json`
- `global_track_map.csv`
- `global_tracks_timeline.json`
- `field_positions_timeline.json`
- `detections_left_tracks.json`
- `detections_right_tracks.json`
- `global_overlay.mp4`
- `run_manifest.json`

Current canonical runs also produce:

- `field_map_timeline.json`
- `field_map_overlay.mp4`

Optional additive outputs:

- `ball_timeline.json`
- `ball_timeline_display.json`
- `game_analytics.json`
- `team_identification.json`
- `post_game_report.json`
- `analytics_visuals/analytics_visuals_manifest.json`
- heatmaps, distance/speed/work-rate charts, possession/passing charts, and
  touch/pass CSVs under `analytics_visuals/`
- `field_map_overlay_debug.mp4`
- `review_combo_overlay.mp4`

The files may exist even when a short or weak evidence window cannot support a
customer-facing claim. `analytics_visuals/` is deliberately retained as raw
operator/debug evidence; its manifest declares `audience: operator_debug`,
`contains_raw_projection_values: true`, and `customer_publishable: false`.
It does **not** decide publication eligibility. `post_game_report.json` is the
single metric-gate authority, and consumers must never treat file presence as
proof of reliable statistics.

`run_manifest.json.artifact_access` enforces that separation. Policy
`artifact_access/1.0.0` is default-deny: legacy `outputs` remain the
backward-compatible operator catalog, while `customer_artifacts` contains only
an explicit allowlist authorized by `post_game_report.report_scope`. Current
runs keep report sharing disabled, so the customer catalog is empty. A future
shareable run may expose the curated `post_game_report.json`; raw timelines,
metrics, analytics PNGs/CSVs, and debug videos remain operator-only.

The job-status API releases that customer allowlist only after the job status
is exactly `SUCCEEDED`. Queued, running, and failed jobs return no customer
artifacts even if an older or partially uploaded manifest exists at the same
prefix. Customer `detail` is limited to safe message/count fields; the raw
worker upload catalog remains operator-only.

When ball tracking is available, `ball_timeline.json` remains the sanitized raw
analytics record while `ball_timeline_display.json` is the promoted trust-aware
product minimap input. Canonical runs and rerender helpers must not substitute
the raw timeline into the product renderer.

`field_map_overlay.mp4` interprets the configured player and ball trail lengths
as aligned video-frame ages, not counts of intermittent observations. The
manifest's field-map display summary records appended, expired, and remaining
player-trail points so stale-line behavior can be audited.

## Manifest Semantics

`run_manifest.json` is the highest-value summary file. It records:

- inputs and frame offset
- effective settings
- field dimensions
- alignment summary
- counts such as frames, global players, and teams
- calibration quality metrics
- timing breakdown
- hardware info
- output paths
- optional ball, team-identification, and game-analytics summaries
- projection-support/trusted-render summaries
- post-game report status and analytics-visual output paths
- versioned `artifact_access` policy, operator catalog, customer allowlist, and
  sharing reason codes

For opt-in ReID runs, the `identity` section also records cluster-consistency
candidate rejections, tail-only rejections, distinct violating member pairs,
worst rejected distance/fraction/run evidence, and the default-on guarded
overlap-handoff refinement. Divergent handoff tails are reported as reassigned
local fragments rather than silently deleted.

When ball tracking is enabled, the `ball_tracking` section now records provenance as well as counts:

- `weights_path`
- `model_name`
- `config_path`
- per-camera and fused detected-frame totals

When seeded team identification succeeds, the manifest `team_identification` section records:

- status and method
- seed path
- seed counts
- core-player and filtered-extra counts
- assigned Team A / Team B counts
- goalkeeper and non-player counts
- low-confidence assignment count
- mean and median inferred margin
- optional holdout accuracy
- warning flags

If the run skips team identification because no seeds were supplied, the manifest still records that status but no `team_identification.json` artifact is exported.

## Team And Player Surface

When seeded team identification succeeds, the canonical bundle now extends three important surfaces:

- `team_identification.json`: the full auditable team-ID result
- `player_metrics.csv/json`: add `team_id`, `team_assignment_source`, `team_assignment_margin`, and `is_core_player`
- `field_positions_timeline.json`: carries team metadata forward for downstream consumers

This matters because overlays can show a team color for more players than the analytics layer is willing to trust. The render surface follows `team_id`, while team possession/pass summaries only trust the filtered competitive assignments recorded in the manifest and `team_identification.json`.

## Brain Feed Semantics

`run_manifest.json` is also the source record for Skillytics Brain v1. The canonical local launcher now records successful runs into the brain automatically, and the manual `product-brain` workflow still reads tracked manifests from `evidence/pipeline-runs/` first, then falls back to local `output/` manifests when needed. When the local git hooks are installed, repo-local commits and merges also trigger a best-effort `sync-memory` refresh. That process turns manifests into:

- one run page per output directory under `brain/sources/pipeline-runs/`
- rollup pages for calibration, model, and benchmark history under `brain/concepts/`
- a searchable experiment-memory layer that stays outside the canonical runtime path

This does not change the run output contract. `wiki/` remains the canonical human-maintained record, the brain is downstream of manifests, and gBrain is only an optional retrieval layer on top. The system is auto-refreshed, not self-improving.

## Output Surface Split

- root `output/`: canonical local destination for end-to-end product run bundles
- `product_pipeline/output/`: local calibration and projection QA outputs
- `data_output/`: ball-program research and benchmark evidence
- `data/output/`: legacy scratch, not part of the live product contract
- `~/Desktop/Footy-videos-Adi`: externalized bulk archive for raw videos, calibration captures, heavy ball-training subtrees, and archived legacy code

## What To Read First When A Run Looks Wrong

1. `distance_quality`
2. `alignment`
3. `counts`
4. optional `ball_tracking` and `game_analytics_summary`
5. optional `team_identification`

This order matters because a run can “finish” while still being analytically weak.

## Important Files

- [../../product_pipeline/src/product_pipeline/report_export.py](../../product_pipeline/src/product_pipeline/report_export.py)
- [../../product_pipeline/src/product_pipeline/io_models.py](../../product_pipeline/src/product_pipeline/io_models.py)
- [../../product_pipeline/src/product_pipeline/run_game.py](../../product_pipeline/src/product_pipeline/run_game.py)
- [../../product_pipeline/src/product_pipeline/game_analytics.py](../../product_pipeline/src/product_pipeline/game_analytics.py)

## Key Constraints

- the player metrics schema is partly dynamic and only includes columns that actually exist in the computed rows
- optional ball/game outputs are presence-dependent; do not assume they exist in every run
- `team_identification.json` is also presence-dependent; it is only written when seeded team identification finishes with status `ok`
- the manifest is the main status surface for both humans and the worker/API flow
- `GET /v1/jobs/{job_id}` defaults to the customer artifact audience and fails
  closed before `SUCCEEDED` or when `artifact_access` is missing or denied;
  trusted operator deployments must request `artifact_audience=operator`
  explicitly to receive raw outputs and must enforce their own network/auth
  boundary because the prototype API does not authenticate this mode
- the manifest is also the stable import surface for `product-brain`; if its shape changes, the brain writer should be updated deliberately
- exact ball-weight provenance is only guaranteed for runs produced after the 2026-04-06 manifest update
- tests treat this artifact bundle as part of the living product contract

## Read Next

- [[api-and-worker-flow]]
- [[canonical-two-camera-pipeline]]
- [[team-identification]]
- [[local-artifact-index]]
