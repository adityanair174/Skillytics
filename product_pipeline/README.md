# Product Pipeline (Canonical)

This is the canonical Skillytics product workspace for two-camera football analytics.

Scope:
- Two input videos (`left.mp4`, `right.mp4`)
- RF-DETR + ByteTrack per camera
- Cross-camera global player identity
- Distance covered in meters using manual field calibration
- Output bundle: JSON + CSV + overlay MP4

Experimental additive path:
- single-camera tiled ball tracker with explicit occlusion/reacquire state machine
- entrypoint: `python -m product_pipeline.research.run_ball_track_v2`
- high-res ball tracker validation lane for the June 27 full-sensor capture:
  [HIGHRES_BALL_TRACKER_VALIDATION.md](/Users/adityanair/Dev/skillytics/product_pipeline/HIGHRES_BALL_TRACKER_VALIDATION.md)

Out of scope:
- Stitching pipeline
- Real-time Colab/ngrok path
- Full auth/multi-tenant cloud API hardening

## Quick Start

1. Create environment and install dependencies (Python 3.11 recommended; Python 3.14 is not supported by pinned NumPy wheel set):

```bash
python3.11 -m venv .vision
source .vision/bin/activate
python -m pip install -U pip
python -m pip install -r requirements.txt
```

2. Make the promoted Phase2i RF-DETR Base checkpoint available at the stable,
ignored local product alias:

```bash
models/ball-rfdetr-base-phase2i.pth
```

Copying the checkpoint or creating a symlink is fine. The canonical local
launcher fails before processing with an actionable error when this configured
alias is missing; model weights remain untracked and machine-local.

For an explicit `identity_mode: reid` run, also provision the pinned OSNet-IBN
checkpoint at:

```bash
models/osnet-ibn-x1-0-msmt17.pth
```

The required SHA-256 is
`2aca54945043301c82fe1a08bb22b045adb0c210673cb8319f0d4f44778f0566`.
The launcher verifies it before processing; geometry identity does not require
this asset.

3. Create your local launch profile:

```bash
cp /Users/adityanair/Dev/skillytics/product_pipeline/configs/local/launch.local.example.yaml \
  /Users/adityanair/Dev/skillytics/product_pipeline/configs/local/launch.local.yaml
```

4. Edit `launch.local.yaml` with your current left/right video paths and the
   match-local `team_seeds:` JSON. A normal product launch requires these seeds
   and verifies that both jersey teams reach the exported minimap and review
   video. For the initial identity-discovery pass only, leave seeds empty and
   set `skip_team_detection: true`. Then run the canonical local launcher:

```bash
cd /Users/adityanair/Dev/skillytics
./scripts/run_skillytics.sh
```

Optional flags:

```bash
./scripts/run_skillytics.sh --run-name smoke_local
./scripts/run_skillytics.sh --no-brain
./scripts/run_skillytics.sh --dry-run
./scripts/run_skillytics.sh --profile calibration-b
```

Profile overlays are opt-in and additive. For example, `--profile calibration-b` switches only the calibration/intrinsics/undistort settings to the promoted manual-candidate B assets under `product_pipeline/calibration/`; omitting `--profile` keeps the current runtime path unchanged.

The launcher writes successful product runs into root `output/` and, by default, refreshes `brain/` plus gBrain after the run succeeds.

Large non-runtime assets are intentionally split away from the repo workspace:

- root `output/` stays the canonical destination for end-to-end product runs
- `data_output/` stays the benchmark and evidence surface for the ball program
- raw benchmark videos, calibration captures, merged detector datasets, and archived legacy code now live under `~/Desktop/Footy-videos-Adi`

The helper scripts that still need those heavier assets now auto-resolve them from that Desktop archive. Use `FOOTY_VIDEOS_ADI_ROOT`, `SKILLYTICS_TEST_VIDEO_ROOT`, or `SKILLYTICS_BALL_TRAINING_ROOT` only when you want to override the default external root.

Known test-environment dependency: `tests/test_wiki_audit_verify.py::test_repo_wiki_audit_contract`
verifies that wiki catalog pages' `artifact_paths` exist on disk. Those paths
include untracked local artifacts (`models/*.pth`, `data/finetune/...`,
`data_output/...`) that exist only in the main checkout, so this test fails
inside isolated git worktrees by design — it is not a regression. It passes in
the main checkout where the artifacts live.

## Seeded Team Identification

The canonical team-identification path is now seeded and match-local.

Recommended workflow:

1. run an explicit identity-discovery pass with `skip_team_detection: true` to
   produce an output bundle with `global_player_id`s
2. generate a seed contact sheet:

```bash
python -m product_pipeline.seed_thumbnails \
  --run /abs/path/output/game_001 \
  --out /abs/path/output/game_001/team_seed_helper
```

3. use that contact sheet to author a small JSON with:
   - `team_a_global_ids`
   - `team_b_global_ids`
   - optional `goalkeeper_global_ids`
   - optional `non_player_global_ids`
   - optional `holdout_labels`
4. set `reuse_detections_from:` to the discovery output directory and rerun
   with the match-local seed JSON; the launcher reuses detections, recomputes
   deterministic identity/team surfaces, and verifies the resulting identity map
5. accept the product output only when `team_identification.status == ok`, both
   team counts are non-zero, all sustained core players have a trusted team,
   any supplied holdout labels score at least `0.90`, and both team roles occur
   in the field-map timeline

Seed IDs belong to the identity run that produced the contact sheet. If a
launcher profile is used for both passes, keep `identity_mode` unchanged
(`geometry` or `reid`); never apply ReID-derived seed IDs to a geometry run or
vice versa.

Minimal seed JSON:

```json
{
  "match_label": "game4_prokick_90s",
  "source_run": "/abs/path/output/game4_identity_discovery",
  "source_identity_mode": "reid",
  "source_global_track_map_sha256": "<sha256-of-discovery-global_track_map.csv>",
  "team_a_global_ids": [1, 7, 14],
  "team_b_global_ids": [3, 12, 19],
  "goalkeeper_global_ids": [22, 30],
  "non_player_global_ids": [40, 41]
}
```

Optional holdout block:

```json
{
  "holdout_labels": {
    "team_a": [33, 45],
    "team_b": [8, 21]
  }
}
```

Current behavior:

- `team_a` and `team_b` seeds are required for the seeded path to run
- goalkeeper and non-player IDs are excluded from team prototypes and team analytics
- low-margin inferred labels can still render visually while being excluded from possession/pass rollups
- the human-facing launcher requires a seed JSON unless
  `skip_team_detection: true` explicitly marks an identity-discovery/player-only
  pass
- the low-level `run_game` engine remains team-optional for calibration,
  diagnostics, AWS, and other programmatic callers
- seeded product launches require `source_run`, `source_identity_mode`, and
  `source_global_track_map_sha256`; the launcher rejects stale discovery maps
  before processing, then checks the regenerated map hash before acceptance
- the product gate verifies both rendered team roles and their canonical colors
  and labels in an explicitly product-style field-map legend
- goalkeeper roles are reapplied after display bridging, and seeded outputs fail
  if more than two keeper slots or identities are active at once

Detailed canonical docs now live here:

- [../wiki/core/team-identification.md](../wiki/core/team-identification.md)

## Low-Level Engine

`product_pipeline.run_game` remains the system of record. Use it directly when you need explicit ad hoc control over every flag:

```bash
python -m product_pipeline.run_game \
  --left-video /abs/path/left.mp4 \
  --right-video /abs/path/right.mp4 \
  --calibration-points /abs/path/calibration_points.yaml \
  --field-spec /abs/path/field_template.yaml \
  --right-offset-frames 0 \
  --gap-fill-max-frames 45 \
  --calibration-rmse-hard-fail-m 0.5 \
  --output-dir /abs/path/output/game_001
```

Optional additive flags:

- `--ball-weights`
- `--ball-model-name`
- `--ball-config`
- `--ball-proximity-m`
- `--team-seeds`
- `--skip-team-detection`
- `--identity-mode reid`
- `--identity-split-feature torso|cnn|osnet` (optional override; ReID default is `osnet`)
- `--identity-split-change-threshold VALUE` (optional override; OSNet default is `0.20`)
- `--no-identity-handoff-overlap-trim` (optional rollback; guarded refinement is enabled)
- `--period-breaks SECONDS[,SECONDS]|auto` (when the teams change ends, e.g. half-time; ReID only)
- `--identity-seeds TAGS.json` (player tags that name the ReID identities; ReID only)

The human-facing local launcher supplies the promoted Phase2i checkpoint alias
and the `hybrid_moderate` 4x8 exit-gate tracker recipe by default. The low-level
`run_game` entrypoint deliberately remains portable and player-only unless
`--ball-weights` is supplied (or reusable per-camera ball tracks are present).
When explicit ball weights are supplied without `--ball-config`, `run_game`
uses the same promoted 4x8 exit-gate recipe.

The promoted recipe runs the expensive 4x8 global ball search immediately and
then every five no-ball frames. Once acquired, local tracking still runs every
frame. This bounds cold-start/global-loss inference cost while limiting added
acquisition latency to four frames.

Camera overlays may also contain `BALL CANDIDATE` boxes from the generic COCO
player detector. Those are raw 2D audit evidence; only the separate BallTrackV2
timeline is fused, projected, and rendered on the minimap.

The opt-in ReID path also suppresses short duplicate-box fragments when they coexist with a
much longer track at the same image/field position. The thresholds deliberately preserve
sustained overlapping tracks during real player crossings. Suppressed track IDs, frame
counts, and evidence are recorded under `run_manifest.json -> identity.duplicate_suppression`.

After de-crossing, guarded handoff refinement removes duplicate overlap samples
from a dying outgoing ID when an incoming ID starts with repeated image/field agreement and
then continues. A divergent outgoing tail is preserved under a fresh local ID rather than
dropped. Mutual-unique matching and continuation checks limit ambiguity. It is enabled by
default inside explicit ReID mode after a labeled Game4 plus candidate-blind QF2 A/B; use
the negative CLI flag above for rollback. Per-camera evidence is recorded under
`run_manifest.json -> identity.handoff_overlap_trim`.

Before accepting each greedy ReID union, the pipeline also rechecks every simultaneously
observed cross-camera member pair in the proposed cluster. A union is rejected when either
the median field-space separation exceeds 2.5 m over at least three frames, or at least 5%
of shared samples exceed that ceiling in a run of 15 consecutive aligned frames. The latter
catches sustained track-tail identity swaps whose overall median still looks safe. Only link
candidates that pass the goal-zone dwell, appearance, and geometry checks may use the relaxed
9 m keeper ceiling. This prevents a valid cross-camera edge from transitively pulling a
different same-kit fragment into the identity. Goal-zone links have no time
limit by default (`goal_zone_link_max_gap_s: null`). A window in seconds is optional, and the
QF-1 whole-match identity labels (local `data_output/player_tracking_gt/qf1_identity_v1`, tools on
`feature/qf1-identity-labelling`) say keep
it off: 300 s took identity accuracy from 0.52 to 0.43 and 12-60 s to 0.44, because the same links
also join one player's fragments within a half. Consider it only for long sessions where people
stand in the goal areas, whose goal-zone links grow with the square of their length.

Where those links do harm is across half-time. When the teams change ends, the same goal area holds
the other team's keeper and defenders, and on QF-1 goal-zone links made 22 of the 27 unions that
first joined a first-half identity to a second-half one: the ids were re-dealt at the break.
`--period-breaks 725` (seconds from the match start; the live finish reads `period_breaks_s` from
the job input) drops every link across the break, then pairs each half's identities one-to-one by
mean OSNet appearance, most similar first, within `appearance_distance_max` and only for identities
with at least `period_relink_min_detections` (600) detections. On QF-1 with the break at 12:05:
identity accuracy 0.52 -> 0.68, ids per player 5.6 -> 4.8, red bibs 0.68 -> 0.84, black/white kit
0.37 -> 0.52. A cut two minutes off the real break still gave 0.60. Without breaks nothing changes
(QF-1 output identical).

`--period-breaks auto` finds the end change from the footage: whoever stands in a goal area (mostly
the keeper) looks like the same team for a whole half, and after the change each goal area looks like
the other did before. The swap score compares the goal areas' mean OSNet appearance over 4 minutes
before and after each moment; it sits near -0.2 within a half and turns positive only across an end
change. Above 0, the cut goes to the slowest minute within two minutes of the best moment, when
players stand around. On QF-1 it scored +0.08 at 11:20 and cut at 12:20, inside the real break
(about 11:10-13:00): accuracy 0.66, against 0.68 with the break given by hand. On the first 10
minutes of QF-1 alone it scored at most -0.22 and cut nothing (identical output). It needs 4 minutes
of play on each side of a break (`period_break_span_s`), finds at most one break, and is checked on
one match only, so it is opt-in. Diagnostics, including the score, are under
`run_manifest.json -> identity.period_relink`.

Look-alike kits are where identity breaks most: on the QF-1 labels the black/white numbered kit
scored 0.55 against 0.84 for the red bibs. The tracker's fragments are clean (1 of 187 labelled
black/white crops off) and OSNet tells those players apart about as well as the red bibs (a
fragment's nearest true player mean is right 93% of the time, 96% for red bibs); the damage is the
greedy merge chaining two look-alikes' clusters through one close pair of fragments, within a half.
Tighter link limits, a cluster-mean gate and a long-gap re-join each traded red-bib accuracy for
black/white and lost overall. What works is naming identities after a few tagged boxes per player,
`--identity-seeds` (schema `identity_seeds/1`: `{"players": [{"player": id, "tags": [{"camera":
"left"|"right", "frame_index": n, "bbox_xyxy": [...]}]}]}`; the live finish reads
`identity_seeds_s3_uri` from the job input). A tag names the person track it overlaps (IoU at least
`seed_tag_iou_min`); a player's appearance is the mean of their tagged tracks; a cluster mostly one
player's is named that player member by member, others only where a fragment is close to one
player (`seed_*` settings in `associate_global_reid.py`); a player is never on one camera twice at
once. When only part of the roster tags, a cluster holding no tag can be a player who did not tag,
with a look-alike who did: a tagless cluster on camera with a player at least half as often as
chance (`seed_together_min`) is someone else, so it is not named that player whole and its tracks
go to them only when closer to them than to the rest of the cluster (a fragment of a tagged player
is never on camera with them, so fragments still join). On QF-1, scored only on untagged crops, 5 tags per player spread over the match took accuracy
0.68 -> 0.85 (three draws 0.82-0.87; black/white 0.55 -> 0.81, red bibs 0.84 -> 0.89), 3 tags 0.78.
Tags from only the first minutes of a match do much worse (offline: 0.60-0.64), so they need to
span the match. The thresholds were chosen on QF-1. Without tags nothing changes. The names and
global ids are under `run_manifest.json -> identity.identity_seeds`.

Players make the tags themselves in the player app (`product_pipeline/player_tags.py`; app side in
`player-app/README.md`, "Player tags"). After "Yes, that's me" the app shows a moment from each of 5
stretches of the match (`select_tag_moments`, written into the app bundle by
`player-app/scripts/export_match_bundle.py`): the camera picture around the identity the player
claimed, a clear box on its longest track, everyone outlined. The player taps themselves (our
guess or whoever is really them) or says they're not in it and gets up to 2 back-ups from the same
stretch. Each tap is the pipeline's own box, so it resolves exactly. The app stores one
`player_tags/1` file per player per match (R2, behind the app's sign-in);
`python -m product_pipeline.player_tags seeds` turns a match's files into `identity_seeds/1` (a box
two players both tagged is dropped from both), and `player_tags refinish` sends the live match's
finish job again with them (`live_slices.seeded_finish_job`: same slices, no GPU, outputs under
`<job id>_tags_<stamp>`). Simulated on QF-1 from the labels
(`research/simulate_player_tag_taps.py`: each player claims their main identity of the first run and
answers every moment truthfully), all 18 players tapping gave 66 tags (9 players reached 5: where a
player's identity is someone else for a whole stretch, its moments there are not them) and took the
finish from 0.66 to 0.82 on crops not on a tapped track (black/white 0.49 -> 0.75, red bibs 0.82 ->
0.87, players with a stats row holding at least 75% of their sightings 8 -> 12); tallest-box moments
instead of longest-track gave 0.80, moments only at the label pack's frames 0.82. Half the roster tapping helps them and costs the others (two
draws: overall 0.68 -> 0.71 and 0.67 -> 0.68; tapping players 0.59 -> 0.70 and 0.71 -> 0.77, the rest
0.75 -> 0.72 and 0.64 -> 0.58; players with a clean stats row 8 -> 7 and 6), because an untagged look-alike's tracks near a tagged player's
appearance are named after them. Evidence: `evidence/benchmarks/player-tags-qf1-2026-10-31/`.
Candidate-union rejection count, tail-only rejection count, distinct tail-member-pair count,
and rejected-distance/run diagnostics are recorded under `run_manifest.json -> identity`.

`--team-seeds auto` seeds the two teams without a person: the core outfield players' kit features
(keepers left out) are split in two by a weighted 2-means; the split is refused (no team labels)
when the halves are closer than `auto_seed_min_separation` (0.1) or one has fewer than 3 players.
Each team's seeds are its most typical members (closest to its own mean, at most 6 and half the
team), then the seeded method runs as usual. An inferred player whose kit is further from its
team's prototype than `max(auto_kit_gate_min 0.04, 3 x the 90th percentile of the team's seed
distances)` gets no team, which keeps a referee in a near-team kit out. A ground sets
`"team_seeds": "auto"` in its profile settings to keep team identification on in the cloud.
An identity counts as a goalkeeper only when elected to a goal slot for at least half the frames it
was seen (`goalkeeper_min_elected_share`): over a whole match nearly every long-lived defender is
elected for some windows. Measured: QF-1 (labels) 93% of outfield sightings get a team, 97.9% of
them right (red bibs 96.6%, black/white 99.3%), the referee none, both keepers goalkeeper, 19
confirmed players; QF-2 (checked by eye) all 18 team-labelled identities in their kit's team,
referee none, 18 confirmed players. The referee's kit cleared the gate by a small margin on QF-1
(0.050 against 0.040). The report then withholds the metrics only for calibration accuracy.

If `--team-seeds` is not provided, low-level `run_game` skips team
identification entirely. It does not silently fall back to the older
unsupervised jersey-color clustering path. The human-facing launcher is
stricter: with `skip_team_detection: false`, missing seeds are a preflight
error, and a seeded run is only successful when both teams reach the exported
team artifact, field timeline, minimap, and review video.

## Skillytics Brain V1

The repo now includes a `brain/` layer that serves as the canonical decision-memory surface plus generated run memory. This does not change the canonical run path and does not add a runtime dependency to `run_game.py`.

The canonical launcher now calls the brain refresh automatically after a successful run. If the local git hooks are installed, repo-local commits and merges also trigger a best-effort memory refresh through `scripts/sync_repo_memory.py`.

For manual maintenance or backfills, use the commands directly:

```bash
PYTHONPATH=src /Users/adityanair/Dev/skillytics/.vision/bin/python -m product_pipeline.brain_writer bootstrap
PYTHONPATH=src /Users/adityanair/Dev/skillytics/.vision/bin/python -m product_pipeline.brain_writer record-run \
  --manifest /Users/adityanair/Dev/skillytics/output/smoke_30s/run_manifest.json
```

Full refresh of generated `brain/` pages plus gBrain:

```bash
PYTHONPATH=src /Users/adityanair/Dev/skillytics/.vision/bin/python -m product_pipeline.brain_writer sync-memory --embed-stale
```

If gBrain is installed locally, import the generated pages with:

```bash
PYTHONPATH=src /Users/adityanair/Dev/skillytics/.vision/bin/python -m product_pipeline.brain_writer import-gbrain
```

For embedding-backed search, add `OPENAI_API_KEY` once to one of these local env files:

- `~/.config/skillytics/gbrain.env` (recommended machine-level location)
- `/Users/adityanair/Dev/skillytics/.env.gbrain.local` (repo-local fallback, ignored by git)

The tracked example format lives at:

- [.env.gbrain.example](/Users/adityanair/Dev/skillytics/.env.gbrain.example)

After that, future runs of either command will pick the key up automatically:

```bash
PYTHONPATH=src /Users/adityanair/Dev/skillytics/.vision/bin/python -m product_pipeline.brain_writer import-gbrain --embed-stale
/Users/adityanair/Dev/skillytics/scripts/run_gbrain_mcp.sh embed --stale
```

Existing embeddings stay stored in `~/.gbrain`, so you do not need to re-enter the key each time. The key just needs to remain available whenever you want to generate or refresh embeddings for new or changed pages.

For Claude MCP usage in this repo, the launcher now lives at:

- [scripts/run_gbrain_mcp.sh](/Users/adityanair/Dev/skillytics/scripts/run_gbrain_mcp.sh)

The split of responsibility is:

- `brain/decisions/`: canonical human-authored decision memory
- `brain/sources/pipeline-runs/`: generated run memory from manifests
- `brain/concepts/`: generated rollups and indexes
- `wiki/`: backup/explainer documentation
- `evidence/`: tracked canonical manifest seed set for smoke and validation runs
- `gBrain`: the main retrieval/query layer on top of `brain/`

Important boundary:

- `brain/` and `gBrain` are **auto-refreshed**, not self-improving
- they do not make product decisions or promote experiments on their own
- if project truth changes, update `brain/decisions/` first, then refresh gBrain, then update wiki backups as needed

The current v1 brain keeps canonical decision pages in `brain/decisions/`, mirrors a fixed allowlist of wiki pages as backup/reference, and generates run pages plus rollups for calibration, model, and benchmark history.

## Calibration Notes

The launcher default remains
[calibration_undistorted_8pt.yaml](calibration/calibration_undistorted_8pt.yaml),
explicitly paired with [camera_intrinsics.json](calibration/camera_intrinsics.json)
and `undistort_mode: pinhole`. This is the current **operational wiring
baseline** for integrated smoke and fused field-map runs. It is not a claim of
held-out calibration accuracy.

Calibration launch overrides are atomic: a config layer that changes any of
`calibration_points`, `camera_intrinsics`, `undistort_mode`, or
`fisheye_balance` must set all four. This prevents a raw or fisheye calibration
from silently inheriting the default pinhole transform.

For QF-1, QF-2 and Game 2 (Pro Kick, 2025-07-05), use the complete fisheye tuple
through the tracked profile, with `left_video` = the `cam0` file:

```bash
./scripts/run_skillytics.sh --profile qf1-fisheye
```

That profile pairs
[calibration_qf_era_camera_model.yaml](calibration/calibration_qf_era_camera_model.yaml) with
[camera_intrinsics_qf_era.json](calibration/camera_intrinsics_qf_era.json),
`undistort_mode: fisheye`, and `fisheye_balance: 0.0`. Those recordings label the
cameras the other way round from the bodies, and the QF-era lens file gives each
label its body's lens. The calibration is a lens-fixed camera model fitted to the
QF-1 clicks
([record](calibration/QF_ERA_CAMERA_MODEL_2026_10_13.md)): the cameras sat about
0.8 m lower than at Marking-3, so that calibration cannot be reused by a turn. Its
click residuals are `in_sample_only`; `validated` remains false until independent
held-out truth is supplied and accepted.

For QF-1 alone, use the `qf1-heldout` profile instead:

```bash
./scripts/run_skillytics.sh --profile qf1-heldout
```

It differs from `qf1-fisheye` only in its calibration,
[calibration_qf_era_heldout.yaml](calibration/calibration_qf_era_heldout.yaml): the same
camera model with four full points per camera held out of the fit (mean 0.36 / 0.31 m),
signed off as `held_out_validated`
([record](calibration/QF_ERA_HELDOUT_VALIDATION_2026_10_31.md)). The drift gate keeps that
evidence for QF-1 only: QF-2's left camera creeps within the match and Game 2 was never
checked, so both stay on `qf1-fisheye`.

[calibration_points.yaml](calibration/calibration_points.yaml) is the historical
10-point comparison/reference set, and
[calibration_b_fisheye_10pt.yaml](calibration/calibration_b_fisheye_10pt.yaml)
is an opt-in candidate profile. Neither carries accepted held-out validation.
Do not use
[calibration_points_16pt.yaml](calibration/calibration_points_16pt.yaml) for
runtime; it is a known degraded solve.

None of the checked-in default A, `qf1-fisheye`, historical 10-point, or calibration-B
artifacts currently earns `held_out_validated`. Passing the solve-time RMSE
guard or looking plausible on a minimap does not change that status. See the
[Calibration Quality Evidence Contract](calibration/README.md#calibration-quality-evidence-contract).

When player projections look biased on the field map, run the calibration QA workflow before touching detector logic:

```bash
cd /Users/adityanair/Dev/skillytics/product_pipeline

PYTHONPATH=src ../.vision/bin/python -m product_pipeline.calibration_debug \
  --left-video /abs/path/cam0.mp4 \
  --right-video /abs/path/cam1.mp4 \
  --frame-index 300 \
  --calibration-points calibration/calibration_undistorted_8pt.yaml \
  --field-spec calibration/field_37_25x27_75.yaml \
  --out-dir /tmp/skillytics_calibration_debug \
  --detection-mode mock
```

Detailed workflow:
- [Calibration guide](calibration/README.md)
- [16-point audit artifact](calibration/calibration_points_16pt.audit.json)

## Player Tracking Benchmark V1

Player detector/tracker changes should be evaluated before promotion.
The lightweight V1 evaluator reads saved per-camera outputs from a product run and compares them against labeled player boxes/IDs:

```bash
PYTHONPATH=src /Users/adityanair/Dev/skillytics/.vision/bin/python -m product_pipeline.research.bootstrap_player_tracking_gt_pack \
  --run-dir /abs/path/output/game_001 \
  --out-dir /abs/path/data_output/player_tracking_gt/player_tracking_v1 \
  --candidate-id rfdetr_large_bytetrack_baseline
```

```bash
PYTHONPATH=src /Users/adityanair/Dev/skillytics/.vision/bin/python -m product_pipeline.evaluate_player_tracking_gt \
  --detections-json /abs/path/output/game_001/detections_left_tracks.json \
  --gt-json /abs/path/player_tracking_gt_cam0.json \
  --out-json /abs/path/output/game_001/player_tracking_gt_cam0_report.json
```

Evaluate a multi-clip pack before promoting detector/tracker changes:

```bash
PYTHONPATH=src /Users/adityanair/Dev/skillytics/.vision/bin/python -m product_pipeline.evaluate_player_tracking_gt_pack \
  --manifest-json /abs/path/data_output/player_tracking_gt/player_tracking_v1/manifest.json
```

Export false-positive, miss, and ID-switch review artifacts:

```bash
PYTHONPATH=product_pipeline/src /Users/adityanair/Dev/skillytics/.vision/bin/python -m product_pipeline.research.export_player_tracking_failure_review \
  --manifest-json /abs/path/data_output/player_tracking_gt/player_tracking_v1/manifest.json \
  --out-dir /abs/path/data_output/player_tracking_gt/player_tracking_v1/failure_review
```

Sweep ByteTrack settings over saved player candidate boxes:

```bash
PYTHONPATH=product_pipeline/src \
  /Users/adityanair/Dev/skillytics/.vision/bin/python \
  -m product_pipeline.research.sweep_player_tracker_candidates \
  --manifest-json /abs/path/data_output/player_tracking_gt/player_tracking_v1/manifest.json \
  --baseline-summary-json /abs/path/player_tracking_gt_pack_summary.json \
  --out-dir /abs/path/data_output/player_tracking_gt/player_tracking_v1/tracker_candidate_sweep
```

For a true detector-cache sweep, first export raw detector candidates once:

```bash
PYTHONPATH=product_pipeline/src \
  /Users/adityanair/Dev/skillytics/.vision/bin/python \
  -m product_pipeline.research.cache_player_detection_candidates \
  --video /abs/path/cam0.mp4 \
  --camera-id left \
  --out-json /abs/path/output/cam0_player_candidates.json
```

Sweep offline tracklet stitching over an evaluated pack:

```bash
PYTHONPATH=product_pipeline/src \
  /Users/adityanair/Dev/skillytics/.vision/bin/python \
  -m product_pipeline.research.sweep_player_tracklet_stitching \
  --manifest-json /abs/path/data_output/player_tracking_gt/player_tracking_v1/manifest.json \
  --baseline-summary-json /abs/path/player_tracking_gt_pack_summary.json \
  --out-dir /abs/path/data_output/player_tracking_gt/player_tracking_v1/tracklet_stitching_sweep
```

Optional appearance-aware stitching can gate candidate merges with torso-color features sampled from the source
videos:

```bash
PYTHONPATH=product_pipeline/src \
  /Users/adityanair/Dev/skillytics/.vision/bin/python \
  -m product_pipeline.research.sweep_player_tracklet_stitching \
  --manifest-json /abs/path/data_output/player_tracking_gt/player_tracking_v1/manifest.json \
  --baseline-summary-json /abs/path/player_tracking_gt_pack_summary.json \
  --out-dir /abs/path/data_output/player_tracking_gt/player_tracking_v1/appearance_tracklet_stitching_sweep \
  --max-appearance-distances 0.25,0.4,0.6,0.8 \
  --appearance-weights 0.5,1.0 \
  --appearance-samples-per-tracklet 6
```

Evaluate product global IDs and true cross-camera identity:

```bash
PYTHONPATH=product_pipeline/src \
  /Users/adityanair/Dev/skillytics/.vision/bin/python \
  -m product_pipeline.evaluate_player_tracking_gt_pack \
  --manifest-json /abs/path/data_output/player_tracking_gt/player_tracking_v1/manifest.json \
  --prediction-id-field global_player_id
```

```bash
PYTHONPATH=product_pipeline/src \
  /Users/adityanair/Dev/skillytics/.vision/bin/python \
  -m product_pipeline.research.evaluate_player_tracking_global_identity_gt_pack \
  --manifest-json /abs/path/data_output/player_tracking_gt/player_tracking_v1/manifest.json
```

Export cross-camera global-ID conflict review artifacts:

```bash
PYTHONPATH=product_pipeline/src \
  /Users/adityanair/Dev/skillytics/.vision/bin/python \
  -m product_pipeline.research.export_player_tracking_global_identity_review \
  --manifest-json /abs/path/data_output/player_tracking_gt/player_tracking_v1/manifest.json \
  --out-dir /abs/path/data_output/player_tracking_gt/player_tracking_v1/global_identity_review
```

Measure the cross-camera identity ceiling (decide whether ReID can clear the gate):

```bash
PYTHONPATH=product_pipeline/src \
  /Users/adityanair/Dev/skillytics/.vision/bin/python \
  -m product_pipeline.research.evaluate_player_tracking_global_identity_oracle \
  --manifest-json /abs/path/data_output/player_tracking_gt/player_tracking_v1/manifest.json \
  --out-json /abs/path/data_output/player_tracking_gt/player_tracking_v1/player_tracking_global_identity_oracle_summary.json
```

Assigns each local track to its dominant GT id (perfect association of the current local tracks) and splits the
identity gap into `association_headroom_idf1` (recoverable by a ReID/association layer) and `tracker_floor_idf1_gap`
(blocked by impure local tracks; needs better tracking first). Run it on a stitched candidate too: if the oracle
IDF1 drops, stitching is merging across players.

De-cross impure local tracks (one id spanning several players) at appearance change-points, lifting the ceiling:

```bash
PYTHONPATH=product_pipeline/src \
  /Users/adityanair/Dev/skillytics/.vision/bin/python \
  -m product_pipeline.split_player_impure_tracklets \
  --manifest-json /abs/path/data_output/player_tracking_gt/player_tracking_v1/manifest.json \
  --out-dir /abs/path/data_output/player_tracking_gt/player_tracking_v1/appearance_split \
  --change-threshold 0.35
```

Samples a torso-appearance feature along each track, cuts it at sustained appearance shifts, and writes a candidate
manifest. On game4 this lifted the oracle ceiling from `0.818` to `0.907` (above the `0.90` gate). The torso-color
feature is a placeholder for a learned ReID embedding (drop-in), which would catch same-team crossings it misses.

Recompute product-style global IDs for a candidate manifest:

```bash
PYTHONPATH=product_pipeline/src \
  /Users/adityanair/Dev/skillytics/.vision/bin/python \
  -m product_pipeline.research.associate_player_tracking_gt_pack_global_ids \
  --manifest-json /abs/path/data_output/player_tracking_gt/player_tracking_v1/candidate/manifest.json \
  --out-dir /abs/path/data_output/player_tracking_gt/player_tracking_v1/candidate_global_reassociated \
  --distance-threshold-m 1.8 \
  --min-matches 3
```

Reuse the same GT labels for a candidate run:

```bash
PYTHONPATH=src /Users/adityanair/Dev/skillytics/.vision/bin/python -m product_pipeline.research.reuse_player_tracking_gt_pack_labels \
  --source-manifest-json /abs/path/data_output/player_tracking_gt/player_tracking_v1/manifest.json \
  --candidate-run-dir /abs/path/output/game_001_candidate_threshold_030 \
  --out-dir /abs/path/data_output/player_tracking_gt/player_tracking_v1_candidate_threshold_030 \
  --candidate-id threshold_030_bytetrack_045
```

Export still frames for labeling:

```bash
PYTHONPATH=src /Users/adityanair/Dev/skillytics/.vision/bin/python -m product_pipeline.research.export_player_tracking_gt_frames \
  --manifest-json /abs/path/data_output/player_tracking_gt/player_tracking_v1/manifest.json
```

Serve the local labeling helper:

```bash
PYTHONPATH=product_pipeline/src /Users/adityanair/Dev/skillytics/.vision/bin/python -m product_pipeline.research.serve_player_tracking_gt_labeler \
  --manifest-json /abs/path/data_output/player_tracking_gt/player_tracking_v1/manifest.json
```

Compare a candidate pack against a baseline:

```bash
PYTHONPATH=src /Users/adityanair/Dev/skillytics/.vision/bin/python -m product_pipeline.research.compare_player_tracking_gt_pack_summaries \
  --baseline-summary-json /abs/path/baseline_summary.json \
  --candidate-summary-json /abs/path/candidate_summary.json
```

Export MOTChallenge-style files for formal tracking metrics:

```bash
PYTHONPATH=src /Users/adityanair/Dev/skillytics/.vision/bin/python -m product_pipeline.research.export_player_tracking_mot_challenge \
  --manifest-json /abs/path/data_output/player_tracking_gt/player_tracking_v1/manifest.json \
  --out-dir /abs/path/data_output/player_tracking_gt/player_tracking_v1/mot_challenge \
  --candidate-id rfdetr_large_bytetrack_baseline
```

GT template:
- [samples/player_tracking_gt_template.json](/Users/adityanair/Dev/skillytics/product_pipeline/samples/player_tracking_gt_template.json)
- [samples/player_tracking_gt_pack_manifest_template.json](/Users/adityanair/Dev/skillytics/product_pipeline/samples/player_tracking_gt_pack_manifest_template.json)

Runbook:
- [../docs/agent-playbooks/player-tracking-benchmark-v1.md](/Users/adityanair/Dev/skillytics/docs/agent-playbooks/player-tracking-benchmark-v1.md)

## Experimental Ball Tracker V2

This path is separate from the canonical two-camera player pipeline. It is intended for
single-camera ball detection/tracking experiments on raw `cam1` clips.

### Recommended Current Path

Use the frozen `hybrid_moderate` baseline for normal runs:

```bash
./scripts/run_ball_track_v2_hybrid_moderate.sh \
  --input-video /abs/path/cam_clip.mp4 \
  --weights /Users/adityanair/Dev/skillytics/data/finetune/cam1_open_ground_v1/trained_artifacts/for_colab/cam1_open_ground_v1_phase1_hardneg20_best_ema.pth \
  --output-dir /abs/path/output/ball_v2
```

Detailed runbook:
- [BALL_TRACKER_HYBRID_MODERATE.md](/Users/adityanair/Dev/skillytics/product_pipeline/BALL_TRACKER_HYBRID_MODERATE.md)

This dedicated launcher applies the frozen `hybrid_moderate` config and hides the base ROI
and active-search boxes by default for cleaner overlays.

Run it with:

```bash
python -m product_pipeline.research.run_ball_track_v2 \
  --input-video /abs/path/cam1_clip.mp4 \
  --weights /abs/path/checkpoint_best_ema.pth \
  --output-dir /abs/path/output/ball_v2
```

Shell wrapper:

```bash
./scripts/run_ball_track_v2.sh --input-video ... --weights ... --output-dir ...
```

The generic runner is still the right path for debug overlays and custom config overrides.

Sweep the preset configs on one clip:

```bash
./scripts/run_ball_track_v2_sweep.sh \
  --input-video /abs/path/cam1_clip.mp4 \
  --weights /abs/path/checkpoint_best_ema.pth \
  --output-dir /abs/path/output/ball_v2_sweep
```

Outputs:
- `annotated_balltrack_v2.mp4`
- `detections_coco_balltrack_v2.json`
- `detections_meta_balltrack_v2.json`
- `ball_track_v2_sweep_report.json` when using the sweep runner

The tracker keeps the current tiled RF-DETR search but replaces generic association with
an explicit ball state machine:
- `visible`
- `short_occlusion`
- `reacquire`
- `possession_candidate`

Benchmark a saved run with:

```bash
python -m product_pipeline.research.benchmark_ball_track_v2 \
  --meta-json /abs/path/detections_meta_balltrack_v2.json \
  --coco-json /abs/path/detections_coco_balltrack_v2.json
```

Compare against a baseline:

```bash
python -m product_pipeline.research.benchmark_ball_track_v2 \
  --baseline-meta-json /abs/path/baseline_meta.json \
  --baseline-coco-json /abs/path/baseline_coco.json \
  --meta-json /abs/path/candidate_meta.json \
  --coco-json /abs/path/candidate_coco.json
```

Evaluate against lightweight GT labels:

```bash
python -m product_pipeline.research.evaluate_ball_track_v2_gt \
  --meta-json /abs/path/detections_meta_balltrack_v2.json \
  --coco-json /abs/path/detections_coco_balltrack_v2.json \
  --gt-json /abs/path/ball_track_gt.json
```

GT JSON format:
- `frames` is a list of labeled frames
- `visibility` must be one of `visible`, `occluded`, `out_of_frame`
- `bbox_xyxy` is optional and only needed when you want IoU metrics on visible frames
- streak metrics are computed only across consecutively labeled frames

Template:
- [samples/ball_track_v2_gt_template.json](/Users/adityanair/Dev/skillytics/product_pipeline/samples/ball_track_v2_gt_template.json)

Run the paired trimmed GT benchmark inputs:

```bash
./scripts/run_ball_track_v2_paired_benchmark_v2.sh \
  --weights /Users/adityanair/Dev/skillytics/data/finetune/cam1_open_ground_v1/trained_artifacts/for_colab/cam1_open_ground_v1_phase1_hardneg20_best_ema.pth
```

This suite uses the current `hybrid_moderate` baseline on 10 paired benchmark clips:
- January 19 anchor `105-150s`: `cam0`, `cam1`
- January 19 Game 2 trim `0:35-1:20`: `cam0`, `cam1`
- Pro Kick QF-1 trim `1:15-2:00`: `cam0`, `cam1`
- Pro Kick Game1 trim `1:15-2:00`: `cam0`, `cam1`
- Night Game trim `9:00-9:45`: `cam0`, `cam1`

If the trimmed benchmark videos are missing, the runner prepares them automatically from
`~/Desktop/Footy-videos-Adi/Game Data` and stages the trimmed set under
`~/Desktop/Footy-videos-Adi/test_videos/paired_benchmark_v2`.

You can also prepare them directly:

```bash
./scripts/prepare_ball_track_v2_paired_benchmark_v2.sh
```

Bootstrap the recommended paired GT workspace after those runs exist:

```bash
python -m product_pipeline.research.bootstrap_ball_track_v2_gt_pack \
  --benchmark-set paired_benchmark_v2 \
  --out-dir /Users/adityanair/Dev/skillytics/data_output/ball_track_v2_gt/paired_benchmark_v2
```

Then evaluate the whole GT workspace:

```bash
python -m product_pipeline.research.evaluate_ball_track_v2_gt_pack \
  --manifest-json /Users/adityanair/Dev/skillytics/data_output/ball_track_v2_gt/paired_benchmark_v2/manifest.json
```

The GT workspace seeds sparse samples and per-camera focus windows around the current longest no-ball gaps so miss mining starts from the most informative windows first.

Export GT still frames for easier labeling:

```bash
python -m product_pipeline.research.export_ball_track_v2_gt_frames \
  --manifest-json /Users/adityanair/Dev/skillytics/data_output/ball_track_v2_gt/paired_benchmark_v2/manifest.json
```

The older January 30 hard clip and `tricks.mp4` remain useful diagnostics, but they are not part of the primary paired GT benchmark.

After the GT pass, the next detector/data step is the targeted January 19 anchor hard-example loop.
Runbook:
- [/Users/adityanair/Dev/skillytics/data/finetune/cam1_open_ground_v1/ANCHOR_HARDNEG_PASS.md](/Users/adityanair/Dev/skillytics/data/finetune/cam1_open_ground_v1/ANCHOR_HARDNEG_PASS.md)

Core commands:

```bash
./scripts/prepare_anchor_ball_hard_mining_pass.sh
```

```bash
./scripts/evaluate_ball_track_v2_paired_benchmark_candidate.sh \
  --weights /abs/path/candidate_best_ema.pth \
  --run-id phase2d_anchor_pair_tinyfar_v1
```

The sweep runner executes these presets by default:
- `baseline`
- `continuity`
- `hybrid_fallback`
- `hybrid_moderate`
- `wider_search`
- `aggressive_reacquire`

It also writes per-preset benchmark reports alongside the run outputs and ranks presets by
coverage, longest gap, resets, and longest track.

Current recommended tracker baseline:
- `hybrid_moderate` for general evaluation and unfamiliar/out-of-ROI clips
- `continuity` as the simpler comparison preset

Frozen config for the current best `hybrid_moderate` setup:
- [configs/ball_track_v2.hybrid_moderate.json](/Users/adityanair/Dev/skillytics/product_pipeline/configs/ball_track_v2.hybrid_moderate.json)

## Required Outputs

Each run writes:
- `player_metrics.csv`
- `player_metrics.json`
- `global_track_map.csv`
- `global_tracks_timeline.json`
- `field_positions_timeline.json`
- `detections_left_tracks.json`
- `detections_right_tracks.json`
- `global_overlay.mp4`
- `run_manifest.json`

Additional 2D map artifacts:
- `field_map_timeline.json`
- `field_map_overlay.mp4`
- `analytics_visuals/analytics_visuals_manifest.json`
- `analytics_visuals/all_players_heatmap.png`
- `analytics_visuals/distance_leaderboard.png`
- `analytics_visuals/max_speed_leaderboard.png`
- `analytics_visuals/speed_zone_split.png`

Optional additive outputs when the right inputs are provided:
- `ball_timeline.json`
- `ball_timeline_display.json`
- `ball_tracks_left.json` / `ball_tracks_right.json` (post-filter inputs used by fusion)
- `ball_tracks_left_raw.json` / `ball_tracks_right_raw.json` (pre-filter audit/reuse inputs)
- `game_analytics.json`
- `team_identification.json`
- `analytics_visuals/possession_summary.png`
- `analytics_visuals/pass_map.png`
- `analytics_visuals/passing_network.png`

`ball_timeline.json` is the sanitized measurement/analytics record.
`ball_timeline_display.json` is the zero-lag, trust-aware product timeline: it
keeps uncertain projections auditable while preventing predictions, large
projection clamps, camera disagreements, and gaps from forming a solid minimap
trail. This is the promoted default whenever ball tracking is available; both
the canonical launcher and direct `run_game` use it without an experiment flag.
The raw sanitized timeline remains the analytics input and debug artifact. See
[`docs/agent-playbooks/ball-minimap-stability-2026-07-18.md`](../docs/agent-playbooks/ball-minimap-stability-2026-07-18.md)
for the validation contract and QF1/Game4 A/B evidence.

Before fusion, product ball runs apply the general Phase2i long-window
static-object filter and bounded short-excursion filter independently to each
camera. Filtered rows remain in the canonical per-camera timelines with their
original score, pixels, box, projection, and an explicit rejection reason. The
separate raw artifacts preserve every pre-filter observation and are preferred
when a later run reuses ball tracks, so thresholds can be replayed without
rerunning the detector. Recording-specific confirmed-static-location lists are
not applied by the general product path. Exact per-camera configs, counts,
cluster evidence, and raw/filtered artifact paths are recorded under
`run_manifest.json -> ball_tracking.post_filter`.

Player trails likewise expire by aligned video-frame age rather than by the number of
intermittent observations. A 30-frame trail therefore cannot draw a solid line across a long
identity gap even when the implied average speed is plausible.

When seeded team identification succeeds, these extra fields now appear in `player_metrics.csv/json`:
- `team_id`
- `team_assignment_source`
- `team_assignment_margin`
- `is_core_player`

The product minimap also draws a compact legend for the team roles actually
present in the render. Team A, Team B, goalkeeper, and any neutral unassigned
role use the same fixed colors as their dots and trails. Teamless legacy and
debug maps remain legend-free.

`run_manifest.json` now also records a `team_identification` section so the difference between `ok`, `skipped_no_team_seeds`, and `skipped_by_flag` is explicit.

`run_manifest.json` includes a `distance_quality` section with:
- calibration gate status and RMSE values
- interpolation and segment split counters
- distance speed-clamp counter

## Calibration Inputs

Manual cone-marked correspondences are expected in YAML:
- Image points for each camera
- Matching field points in meters
- Field size in meters

See:
- `calibration/field_template.yaml`
- `calibration/field_37_25x27_75.yaml`
- `calibration/cone_layout.template.yaml`
- `samples/tiny_calibration_points.yaml`
- `calibration/README.md`

### Browser Calibration Tool

Static tool for cone-click calibration:
- `web/calibration_tool/index.html`
- `web/calibration_tool/app.js`

Use it by serving the folder:

```bash
./scripts/run_frontend_demo.sh --app calibration_tool --port 5174
```

Then open `http://localhost:5174`.

For a safer minimal-click calibration workflow, first generate seeded guidance from the trusted 5-point baseline:

```bash
cd /Users/adityanair/Dev/skillytics/product_pipeline

PYTHONPATH=src /Users/adityanair/Dev/skillytics/.vision/bin/python -m product_pipeline.calibration_guidance prepare \
  --left-image /Users/adityanair/Dev/skillytics/product_pipeline/calibration/cam0_marking_frame.png \
  --right-image /Users/adityanair/Dev/skillytics/product_pipeline/calibration/cam1_marking_frame.png \
  --out-json /tmp/calibration_guidance.json
```

Then load:
- `calibration/cone_layout.template.yaml`
- `calibration/existing_clicks.json`
- `/tmp/calibration_guidance.json`
- the left/right frame images

Use `Next Target` to reclick only recommended visible cones and avoid far-field cones that are outside the usable view.

## AWS Notes

Primary runtime target is AWS GPU instances. Default model is `rfdetr-large`.

### GPU machines: the compute profile

`run_game` runs unchanged on an NVIDIA GPU (the RF-DETR detectors pick CUDA themselves), but the
validated default (`--compute-profile standard`) drives the models one image at a time from
Python. A cloud GPU machine has few, slow CPU cores, and that launch overhead (not the GPU) then
sets the speed: on 2026-10-13 a T4 sat at 0% use and found players at 0.55 frames/s against a
MacBook's 8.7. On a GPU, pass `--compute-profile gpu`:

- player detector: 8 frames per call (tracking still runs frame by frame);
- ball tracker: broad-search tiles 32 per call, the local search one ROI per call;
- both detectors as half-precision TorchScript traces of that fixed batch size (short batches
  padded), image conversion on the GPU (full precision was 30% slower, no more accurate, and did not
  fit a T4's 16 GB);
- the ReID appearance model (OSNet) on the GPU;
- both cameras' player detection, identity split and ball tracking at the same time, sharing each
  model one call at a time, so GPU memory stays that of one camera. Player track ids are renumbered to what one
  camera after the other gives, so the outputs are the same byte for byte (`--sequential-cameras`
  runs the cameras one after the other, for comparisons).

It changes how the models run, never what the pipeline decides (same frames, tiles, thresholds and
tracking steps; `tests/test_compute_profile.py`). CUDA and Apple GPUs round differently, so a `gpu`
run is close to, not identical with, a Mac run. Without CUDA the profile refuses to start. The run
manifest records the effective profile and the GPU's peak memory (`runtime.compute_profile`,
`runtime.cuda_peak_memory_gb`). The launcher takes `compute_profile: gpu`; a worker job takes
`"settings": {"compute_profile": "gpu"}`. The default stays `standard` everywhere, so the Mac path
is unchanged.

GPU image, from the repo root: `docker build -f deploy/gpu/Dockerfile -t skillytics-gpu product_pipeline`
(PyTorch 2.8 + CUDA 12.8, defaults
to the gpu profile; cv2 pinned to 4.10 like the Mac). Weights are not baked in: mount them,
e.g. `-v ~/skillytics/models:/models`.

### Splitting a match across GPUs

One GPU is held back by per-frame tracking logic, not by its own speed, so a long match finishes
sooner on several GPUs, each tracking a stretch of it (`gpu/match_chunks.py`):

```bash
# one per chunk, each on its own GPU machine (same run_game inputs everywhere)
python -m product_pipeline.gpu.match_chunks chunk --chunk-index 0 --chunks 4 <run_game inputs> --output-dir chunks/chunk_0
# when all chunks are done, anywhere (CPU only)
python -m product_pipeline.gpu.match_chunks merge --chunks-dir chunks --output-dir bundle
# the whole-match stages (identity, statistics, renders) on the stitched bundle, without --ball-weights
python -m product_pipeline.run_game <run_game inputs> --reuse-detections-from bundle --output-dir game
```

A chunk tracks players and the ball on both cameras over its stretch plus a warm-up before it
(players 120 frames, longer than a lost track is kept; ball 960 frames, longer than the 30-s
static-spot rule), keeping each frame's index in the whole video. Chunk boundaries fall on whole
player batches, so the detections two chunks share in a warm-up are identical: `merge` links
player tracks across each boundary through them and numbers ids as one whole run does, joins the
ball frames, and drops positions on spots any chunk learned to be static across the whole match.
With ReID identity a chunk also stores an appearance feature for every tracked person box
(`gpu/identity_features.py`); the finish's identity stage samples them from the bundle instead of
reading the video. `match_chunks.json` in the bundle reports how many tracks each boundary linked.

Live slices (`match_chunks slice`) are chunks whose frames are given instead of planned, run on a
file holding only the recording's segments they need (`--left-first-frame`/`--right-first-frame`
say which frame each file starts at): production queues them while the match uploads
(`gpu/live_slices.py`, `deploy/gpu/README.md`, "Live"). `merge` takes them once they cover the
match end to end, the last marked `--final`.

### Review videos (`--videos`)

`run_game` draws four review videos: the camera overlay (`global_overlay.mp4`), the field map
(`field_map_overlay.mp4`), its debug version and the review combo. They are for checking a run by
eye; the player app plays the original footage and draws its own overlays from the timelines
(`player-app/scripts/export_replay.py`, `export_match_bundle.py`). On the 24-min QF-1 match they took
41 of the 50 minutes of the whole-match finish on a T4 machine. `--videos none` skips them and writes
every timeline, statistic and report unchanged; matches from the ground default to it (the worker
setting `"videos": "none"`, overridden by `"videos": "all"` in a ground's profile settings). The
default stays `all`, so local runs are unchanged.

### S3 + SQS Worker

Run the EC2 worker:

```bash
./scripts/run_worker.sh \
  --queue-url "https://sqs.us-east-1.amazonaws.com/123456789012/product-pipeline-jobs" \
  --region us-east-1
```

Job message schema:

```json
{
  "job_id": "game_001",
  "input": {
    "left_video_s3_uri": "s3://my-bucket/uploads/game_001/left.mp4",
    "right_video_s3_uri": "s3://my-bucket/uploads/game_001/right.mp4",
    "calibration_points_s3_uri": "s3://my-bucket/uploads/game_001/calibration_points.yaml",
    "field_spec_s3_uri": "s3://my-bucket/config/field_template.yaml",
    "right_offset_frames": 0
  },
  "output": {
    "s3_uri": "s3://my-bucket/jobs/game_001"
  },
  "settings": {
    "detection_mode": "model",
    "model_name": "rfdetr-large"
  }
}
```

Worker behavior:
- downloads all job inputs from S3
- runs the canonical `run_game` pipeline
- uploads outputs to `s3://.../outputs/`
- writes job status to `s3://.../job_status.json`

### Into the player app (`app_publish.py`)

A live match's finish puts the match in the player app by itself, without a deploy: once its
outputs are in S3, `app_publish.publish_finish` builds the app's bundle (`app_bundle.py`: positions,
metrics, frames and crops, tag moments, `replay.json`; the same builder the app's
`export_match_bundle.py` uses for the shipped Game 4 and Game 2) and writes it, with the app footage
the slices encoded, to the app's R2 bucket under `matches/<match>/runs/<run>/`, then the match's
`catalog/<match>.json` last. The app lists the match from there (`player-app/edge/store.ts`).

- Only for a ground whose registry entry records consent (`app: {publish: true, consent: ...}`;
  `ground_ingest.app_settings` refuses `publish` without `consent`). The ground profile carries it to
  the finish job (`job["app"]`); without it the finish skips publishing.
- Statuses come from the run's own `post_game_report.json`, unchanged: the cloud never applies the
  Mac export's preview assumption.
- The big timelines are read a frame at a time (`app_bundle.iter_array_items`), and frames are grabbed
  rather than decoded between the ones cut, two cameras at once.
- A failed publish never fails the finish: `job_status.json -> detail.app` records `published`,
  `skipped` (with why) or `failed` (with the error), and `product-app-publish publish --from-s3 ...`
  publishes again. The store's R2 credentials are an SSM SecureString (`/skillytics/app-store`), read
  by the finish machine's role.
- `<match>` is `app_publish.app_match_id(ground, match)`, the id the tag store files taps under; a
  re-run with player tags publishes a new run of the same match.

Setup, consent, retries and taking a match out: `docs/launch/skillytics-pro.md`, "Matches without a
deploy". QF-1 published locally: `evidence/benchmarks/app-publish-qf1-2026-10-31/`.

### FastAPI Backend

Run backend:

```bash
./scripts/run_api.sh \
  --host 0.0.0.0 \
  --port 8080 \
  --region us-east-1 \
  --queue-url "https://sqs.us-east-1.amazonaws.com/123456789012/product-pipeline-jobs" \
  --bucket "my-bucket"
```

For browser clients hosted on a different origin, pass CORS allow-list entries:

```bash
./scripts/run_api.sh \
  --host 0.0.0.0 \
  --port 8080 \
  --region us-east-1 \
  --queue-url "https://sqs.us-east-1.amazonaws.com/123456789012/product-pipeline-jobs" \
  --bucket "my-bucket" \
  --allow-origin "http://localhost:5173"
```

Endpoints:
- `GET /healthz`
- `POST /v1/jobs/presign-uploads` to get pre-signed S3 upload URLs
- `POST /v1/jobs` to enqueue processing job
- `GET /v1/jobs/{job_id}` to fetch status and artifacts

OpenAPI examples for frontend integration:
- `docs/openapi.examples.yaml`

Frontend reference app:
- `web/frontend_reference/index.html`
- Serve locally with `./scripts/run_frontend_demo.sh --port 5173`

### Post-Game Analytics V2 Prototype

The additive V2 report layer turns an existing run bundle into a local
operator-preview contract with explicit `publish`, `directional`, and
`suppressed` metric states. It is designed to feed the consumer experience after
roster identity, privacy, and per-player quality gates are implemented; the
prototype payload is deliberately marked as non-shareable.
It does not change detector, tracker, calibration, or game-analytics runtime
behavior. Weak possession, passing, or peak-speed evidence is withheld instead
of being rendered as an authoritative player claim.

The generated payload starts at the narrow prototype schema
`post_game_report/0.1.0`. The proposed promotion target and full acceptance
criteria are versioned separately in the V2 product specification.

Build a report from an existing run:

```bash
PYTHONPATH=product_pipeline/src /Users/adityanair/Dev/skillytics/.vision/bin/python \
  -m product_pipeline.post_game_report \
  --run-dir /Users/adityanair/Dev/skillytics/output/game4_prokick_90s_production_v3 \
  --out /tmp/skillytics_post_game_report_v2.json
```

Open the responsive local prototype:

```bash
./product_pipeline/scripts/run_frontend_demo.sh --app post_game_report_v2 --port 5175
```

The prototype starts with a bundled trust-gated sample. Use its report loader to
inspect another V2 JSON contract without copying or modifying the source run.
The implementation specification and metric acceptance gates live in
`../docs/product/post-game-analytics-v2.md`.

Example create-job request:

```json
{
  "job_id": "game_001",
  "input": {
    "left_video_s3_uri": "s3://my-bucket/uploads/game_001/left/left.mp4",
    "right_video_s3_uri": "s3://my-bucket/uploads/game_001/right/right.mp4",
    "calibration_points_s3_uri": "s3://my-bucket/uploads/game_001/calibration/calibration_points.yaml",
    "field_spec_s3_uri": "s3://my-bucket/uploads/game_001/field/field_spec.yaml",
    "right_offset_frames": 0
  },
  "settings": {
    "model_name": "rfdetr-large",
    "detection_mode": "model"
  }
}
```

### Curl Flow Scripts

Full end-to-end flow (presign, upload, enqueue, poll status):

```bash
API_BASE_URL="http://localhost:8080" \
LEFT_VIDEO_PATH="/abs/path/left.mp4" \
RIGHT_VIDEO_PATH="/abs/path/right.mp4" \
CALIBRATION_POINTS_PATH="/abs/path/calibration_points.yaml" \
FIELD_SPEC_PATH="/abs/path/field_spec.yaml" \
RIGHT_OFFSET_FRAMES=0 \
SETTINGS_JSON_PATH="/abs/path/settings.json" \
./scripts/api_full_flow.sh
```

Individual steps:
- `./scripts/api_presign_uploads.sh`
- `./scripts/api_upload_and_build_create_payload.sh`
- `./scripts/api_create_job.sh`
- `./scripts/api_poll_status.sh`

All scripts are env-driven and write JSON artifacts to `/tmp` by default.

## Locked Product Decisions

See `/Users/adityanair/Dev/skillytics/product_pipeline/PRODUCT_DECISIONS.md` for the locked pipeline rules and non-goals.

## Canonical Note

This folder is now the canonical product workspace:
`/Users/adityanair/Dev/skillytics/product_pipeline`
