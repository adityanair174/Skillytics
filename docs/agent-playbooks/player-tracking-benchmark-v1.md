# Player Tracking Benchmark V1

Use this workflow before changing player detector, tracker, threshold, or cross-camera identity defaults.

## Purpose

Build a benchmark-backed path toward reliable player analytics.
The current product path uses RF-DETR plus ByteTrack per camera, then resolves global identity in shared field
space.
Player tracking changes should be promoted only when they improve measured detection and identity quality on
representative clips without broad regressions.

## Scope

This first benchmark is single-camera and uses saved pipeline outputs:

- `detections_left_tracks.json`
- `detections_right_tracks.json`
- a lightweight player GT JSON file

It does not rerun detectors and does not change the canonical runtime defaults.

## GT Format

Start from:

```bash
product_pipeline/samples/player_tracking_gt_template.json
```

Each GT file contains labeled frame entries:

- `frame_index`
- `status`: `labeled` or `todo`
- `players`: player objects with `gt_id`, `visibility`, and `bbox_xyxy` when visible
- optional `ignore_regions_xyxy` for spectators, staff, crop edges, or ambiguous zones

Supported player visibility values:

- `visible`: expected to be detected and tracked
- `occluded`: known player, not expected to be detected
- `out_of_frame`: known player, not expected to be detected
- `todo`: placeholder player annotation, ignored

Use stable `gt_id` values across labeled frames. Example: `p01`, `p02`, `gk_a`.

Pack manifest template:

```bash
product_pipeline/samples/player_tracking_gt_pack_manifest_template.json
```

Bootstrap a GT workspace from an existing product run:

```bash
cd /Users/adityanair/Dev/skillytics/product_pipeline

PYTHONPATH=src /Users/adityanair/Dev/skillytics/.vision/bin/python \
  -m product_pipeline.research.bootstrap_player_tracking_gt_pack \
  --run-dir /abs/path/output/game_001 \
  --out-dir /abs/path/data_output/player_tracking_gt/player_tracking_v1 \
  --candidate-id rfdetr_large_bytetrack_baseline \
  --scenario regression_anchor
```

Before labeling a GT file, export still frames from the saved product detections:

```bash
cd /Users/adityanair/Dev/skillytics/product_pipeline

PYTHONPATH=src /Users/adityanair/Dev/skillytics/.vision/bin/python \
  -m product_pipeline.research.export_player_tracking_gt_frames \
  --detections-json /abs/path/output/game_001/detections_left_tracks.json \
  --gt-json /abs/path/player_tracking_gt_cam0.json \
  --out-dir /abs/path/data_output/player_tracking_gt/player_tracking_v1/frame_exports
```

For a whole pack:

```bash
PYTHONPATH=src /Users/adityanair/Dev/skillytics/.vision/bin/python \
  -m product_pipeline.research.export_player_tracking_gt_frames \
  --manifest-json /abs/path/data_output/player_tracking_gt/player_tracking_v1/manifest.json
```

For box labeling, use the local helper instead of editing JSON by hand:

```bash
cd /Users/adityanair/Dev/skillytics

PYTHONPATH=product_pipeline/src .vision/bin/python \
  -m product_pipeline.research.serve_player_tracking_gt_labeler \
  --manifest-json data_output/player_tracking_gt/player_tracking_v1/manifest.json
```

Open `http://127.0.0.1:8787`, add/adjust GT boxes, then save each labeled frame.
The helper writes the GT JSON files directly and creates a `.bak` backup on first edit.

## Run

Evaluate one camera from an existing product run:

```bash
cd /Users/adityanair/Dev/skillytics/product_pipeline

PYTHONPATH=src /Users/adityanair/Dev/skillytics/.vision/bin/python -m product_pipeline.evaluate_player_tracking_gt \
  --detections-json /abs/path/output/game_001/detections_left_tracks.json \
  --gt-json /abs/path/player_tracking_gt_cam0.json \
  --out-json /abs/path/output/game_001/player_tracking_gt_cam0_report.json
```

Useful options:

```bash
--iou-threshold 0.5
--score-min 0.4
--ignore-overlap-threshold 0.5
```

Evaluate a whole benchmark pack:

```bash
cd /Users/adityanair/Dev/skillytics/product_pipeline

PYTHONPATH=src /Users/adityanair/Dev/skillytics/.vision/bin/python \
  -m product_pipeline.evaluate_player_tracking_gt_pack \
  --manifest-json /abs/path/data_output/player_tracking_gt/player_tracking_v1/manifest.json \
  --out-json /abs/path/data_output/player_tracking_gt/player_tracking_v1/player_tracking_gt_pack_summary.json
```

Export false-positive, miss, and ID-switch review artifacts:

```bash
cd /Users/adityanair/Dev/skillytics

PYTHONPATH=product_pipeline/src .vision/bin/python \
  -m product_pipeline.research.export_player_tracking_failure_review \
  --manifest-json data_output/player_tracking_gt/player_tracking_v1/manifest.json \
  --out-dir data_output/player_tracking_gt/player_tracking_v1/failure_review
```

Sweep ByteTrack parameters over cached player candidate boxes:

```bash
cd /Users/adityanair/Dev/skillytics

PYTHONPATH=product_pipeline/src .vision/bin/python \
  -m product_pipeline.research.sweep_player_tracker_candidates \
  --manifest-json data_output/player_tracking_gt/player_tracking_v1/manifest.json \
  --baseline-summary-json data_output/player_tracking_gt/player_tracking_v1/player_tracking_gt_pack_summary.json \
  --out-dir data_output/player_tracking_gt/player_tracking_v1/tracker_candidate_sweep
```

This is a fast identity experiment path. It treats saved per-frame person boxes as candidate detections,
strips their existing local IDs, runs ByteTrack with new settings, evaluates each candidate manifest, and
writes `tracker_candidate_sweep_summary.json`.

For a true tracker-only sweep, cache raw detector candidates once before sweeping:

```bash
cd /Users/adityanair/Dev/skillytics

PYTHONPATH=product_pipeline/src .vision/bin/python \
  -m product_pipeline.research.cache_player_detection_candidates \
  --video /abs/path/cam0.mp4 \
  --camera-id left \
  --out-json /abs/path/output/cam0_player_candidates.json
```

Then point a candidate manifest at those cached JSON files. The sweep command also accepts current
`detections_*_tracks.json` files as a weaker fallback by treating saved boxes as candidate detections.

Sweep offline tracklet stitching after ByteTrack when identity fragmentation is the blocker:

```bash
cd /Users/adityanair/Dev/skillytics

PYTHONPATH=product_pipeline/src .vision/bin/python \
  -m product_pipeline.research.sweep_player_tracklet_stitching \
  --manifest-json data_output/player_tracking_gt/player_tracking_v1/manifest.json \
  --baseline-summary-json data_output/player_tracking_gt/player_tracking_v1/player_tracking_gt_pack_summary.json \
  --out-dir data_output/player_tracking_gt/player_tracking_v1/tracklet_stitching_sweep
```

This is also an experiment path, not a production default. Promote only if it improves identity metrics without
creating critical per-camera regressions.

Optional appearance-aware stitching gates candidate merges with per-tracklet torso-color features sampled from
the source video:

```bash
PYTHONPATH=product_pipeline/src .vision/bin/python \
  -m product_pipeline.research.sweep_player_tracklet_stitching \
  --manifest-json data_output/player_tracking_gt/player_tracking_v1/manifest.json \
  --baseline-summary-json data_output/player_tracking_gt/player_tracking_v1/player_tracking_gt_pack_summary.json \
  --out-dir data_output/player_tracking_gt/player_tracking_v1/appearance_tracklet_stitching_sweep \
  --max-appearance-distances 0.25,0.4,0.6,0.8 \
  --appearance-weights 0.5,1.0 \
  --appearance-samples-per-tracklet 6
```

Use this to test whether appearance can safely widen or filter stitch candidates. Do not promote it unless the
pack summary improves identity metrics and passes the normal regression review.

Evaluate product global IDs per camera:

```bash
PYTHONPATH=product_pipeline/src .vision/bin/python \
  -m product_pipeline.evaluate_player_tracking_gt_pack \
  --manifest-json data_output/player_tracking_gt/player_tracking_v1/manifest.json \
  --prediction-id-field global_player_id
```

Evaluate true cross-camera global identity when the pack uses stable GT IDs across cameras:

```bash
PYTHONPATH=product_pipeline/src .vision/bin/python \
  -m product_pipeline.research.evaluate_player_tracking_global_identity_gt_pack \
  --manifest-json data_output/player_tracking_gt/player_tracking_v1/manifest.json
```

Export cross-camera global-ID conflict review artifacts:

```bash
PYTHONPATH=product_pipeline/src .vision/bin/python \
  -m product_pipeline.research.export_player_tracking_global_identity_review \
  --manifest-json data_output/player_tracking_gt/player_tracking_v1/manifest.json \
  --out-dir data_output/player_tracking_gt/player_tracking_v1/global_identity_review
```

This writes `cross_camera_conflicts.csv`, `global_id_switches.csv`, `global_identity_review_summary.json`, and
paired review frames for the top conflicts.

Measure the cross-camera identity ceiling before investing in a heavy ReID build:

```bash
PYTHONPATH=product_pipeline/src .vision/bin/python \
  -m product_pipeline.research.evaluate_player_tracking_global_identity_oracle \
  --manifest-json data_output/player_tracking_gt/player_tracking_v1/manifest.json \
  --out-json data_output/player_tracking_gt/player_tracking_v1/player_tracking_global_identity_oracle_summary.json
```

This assigns each `(clip_id, local_track_id)` to its dominant GT id (a perfect cross-camera association of the
*current* local tracks) and re-scores identity, then decomposes the gap:

- `association_headroom_idf1`: global IDF1 recoverable by a better cross-camera association/ReID layer.
- `tracker_floor_idf1_gap`: residual gap the oracle cannot close, caused by impure local tracks (within-track ID
  swaps and fragmentation). This needs better tracking, not better association.
- `impure_local_tracks_head`: the dirtiest local tracks (one track id covering multiple players), ranked by
  `dominant_share`. Fix these first; cross-camera ReID inherits whatever floor these set.

Run it on a candidate (e.g. a stitched manifest) too: if stitching lowers `oracle_global_idf1`, it is merging
across players and is not safe to promote on raw switch-count alone.

When the oracle floor is set by impure local tracks (one id spanning several players), de-cross them at
appearance change-points before any cross-camera association:

```bash
PYTHONPATH=product_pipeline/src .vision/bin/python \
  -m product_pipeline.split_player_impure_tracklets \
  --manifest-json data_output/player_tracking_gt/player_tracking_v1/manifest.json \
  --out-dir data_output/player_tracking_gt/player_tracking_v1/appearance_split \
  --change-threshold 0.35
```

This samples an appearance feature along each local track (one sequential video pass), runs an online
change-point detector, and cuts the track wherever appearance shifts in a sustained way. Each segment becomes a
new local id and a candidate manifest is written. Re-run the oracle on that manifest to measure the lift. Over-
splitting a clean track is harmless to the ceiling (the oracle re-merges by dominant GT), so a lower
`--change-threshold` raises the ceiling but pushes more re-association work downstream.

The feature is pluggable via `--feature {torso,cnn}` (`--cnn-backbone` selects a torchvision embedding), so a
person-ReID embedding can be dropped in. On game4 a generic ImageNet CNN (`mobilenet_v3_small`) did **not** beat
the torso-color histogram at matched track counts — generic embeddings encode "person", not identity, so only a
person-ReID-specific embedding (metric-learned, e.g. OSNet) is expected to help, and mainly for same-team crossings.

Critical: de-crossing only helps if it is paired with an association/merge step that can re-join the fragments.
On game4, de-crossing (torso, default threshold) lifts the oracle ceiling to 0.907 but the existing geometry-only
`associate_player_tracking_gt_pack_global_ids` re-merges them to only 0.520 actual global IDF1 (worse than the
0.561 no-split baseline, because it cannot rejoin pure fragments). The ceiling-vs-actual gap (0.907 vs 0.520) is
the association step, which is now the bottleneck: it needs appearance/ReID-aware track merging, not geometry alone.

Merge the de-crossed fragments into global identities with appearance + geometry:

```bash
PYTHONPATH=product_pipeline/src .vision/bin/python \
  -m product_pipeline.merge_player_tracklets_reid \
  --manifest-json data_output/player_tracking_gt/player_tracking_v1/appearance_split/manifest.json \
  --out-dir data_output/player_tracking_gt/player_tracking_v1/reid_merged \
  --feature torso --field-distance-max-m 5.0 --appearance-weight 0.3
```

This computes a per-track ReID embedding (pluggable `--feature torso|cnn|osnet`), then greedily merges tracks by
appearance + field proximity under a hard constraint: two tracks overlapping in time in the *same camera* are
different players and never merge. Use `--feature osnet` for the person-ReID embedding (OSNet-IBN trained on
MSMT17-combineall), fetched from HuggingFace via `huggingface_hub` (no venv install; architecture vendored under
`product_pipeline/vendor/osnet.py`, MIT licensed):

```bash
PYTHONPATH=product_pipeline/src .vision/bin/python \
  -m product_pipeline.merge_player_tracklets_reid \
  --manifest-json .../appearance_split/manifest.json --out-dir .../reid_merged_osnet \
  --feature osnet --field-distance-max-m 5 --appearance-weight 0.5
```

game4 actual global IDF1 by embedding (de-crossed input, vs 0.520 geometry / 0.561 no-split baseline / 0.907
ceiling): torso **0.668**, generic CNN (mobilenet) **0.746**, OSNet **0.795**. A deep embedding helps merging (it
did not help de-crossing); a person-ReID embedding helps most. Widening `--field-distance-max-m` (2.5 -> 15) cuts
switches/conflicts because tight field gating fails in the far band where calibration is off. The remaining
0.795 -> 0.907 gap is merge-algorithm imperfection; 0.907 -> higher needs more aggressive de-crossing. None of this
is promoted: it is one-game (game4) benchmark tooling, and 95% requires more labeled games plus detection-precision
and far-band-calibration work on separate fronts.

Recompute product-style global IDs for a candidate manifest, such as a stitched-tracklet run:

```bash
PYTHONPATH=product_pipeline/src .vision/bin/python \
  -m product_pipeline.research.associate_player_tracking_gt_pack_global_ids \
  --manifest-json data_output/player_tracking_gt/player_tracking_v1/tracklet_stitching_sweep/best/manifest.json \
  --out-dir data_output/player_tracking_gt/player_tracking_v1/tracklet_stitching_sweep/best_global_reassociated \
  --distance-threshold-m 1.8 \
  --min-matches 3
```

Optional active-field filtering can be evaluated by passing `--field-spec` and `--drop-off-field`. Treat this as
an experiment until the GT pack proves both recall and identity are preserved.

Reuse the same GT labels for a candidate run:

```bash
cd /Users/adityanair/Dev/skillytics/product_pipeline

PYTHONPATH=src /Users/adityanair/Dev/skillytics/.vision/bin/python \
  -m product_pipeline.research.reuse_player_tracking_gt_pack_labels \
  --source-manifest-json /abs/path/data_output/player_tracking_gt/player_tracking_v1/manifest.json \
  --candidate-run-dir /abs/path/output/game_001_candidate_threshold_030 \
  --out-dir /abs/path/data_output/player_tracking_gt/player_tracking_v1_candidate_threshold_030 \
  --candidate-id threshold_030_bytetrack_045 \
  --require-detections
```

Compare a candidate pack against a frozen baseline:

```bash
cd /Users/adityanair/Dev/skillytics/product_pipeline

PYTHONPATH=src /Users/adityanair/Dev/skillytics/.vision/bin/python \
  -m product_pipeline.research.compare_player_tracking_gt_pack_summaries \
  --baseline-summary-json /abs/path/player_tracking_v1/baseline_summary.json \
  --candidate-summary-json /abs/path/player_tracking_v1/candidate_summary.json \
  --out-json /abs/path/player_tracking_v1/candidate_vs_baseline.json
```

Export MOTChallenge-style files for formal tracking metrics:

```bash
cd /Users/adityanair/Dev/skillytics/product_pipeline

PYTHONPATH=src /Users/adityanair/Dev/skillytics/.vision/bin/python \
  -m product_pipeline.research.export_player_tracking_mot_challenge \
  --manifest-json /abs/path/data_output/player_tracking_gt/player_tracking_v1/manifest.json \
  --out-dir /abs/path/data_output/player_tracking_gt/player_tracking_v1/mot_challenge \
  --candidate-id rfdetr_large_bytetrack_baseline
```

## Whole-Match Identity Labels

The packs above score identity inside 90-second clips. A whole match fails differently: one real player ends up
split across many global ids (each with its own stats row), or one id drifts across players. To measure that,
sample one frame every 20 s through the whole match, label every person box at those frames with a real player,
and score how each player's sightings spread across ids.

Build the pack from a finished run and the exact videos it read (frame indices must line up; for a ground-uplink
match rebuild them with `python -m product_pipeline.ground_ingest assemble <spool match dir> --out <dir>`):

```bash
PYTHONPATH=product_pipeline/src .vision/bin/python \
  -m product_pipeline.research.build_player_identity_label_pack \
  --run-dir /abs/path/output/<run> \
  --left-video /abs/path/cam0.mp4 --right-video /abs/path/cam1.mp4 \
  --out-dir data_output/player_tracking_gt/<pack_name> --every-seconds 20
```

The pack groups the crops by the run's global id, largest first, with the boxes that have no id last. It refuses to
rebuild over a `labels.json`, because rebuilt crop ids could orphan the labels.

Label in the browser:

```bash
PYTHONPATH=product_pipeline/src .vision/bin/python \
  -m product_pipeline.research.serve_player_identity_labeler \
  --pack-dir data_output/player_tracking_gt/<pack_name>
```

Open `http://127.0.0.1:8790`. Add real players as you meet them (team A/B by kit), pick one, and click or drag
across crops to paint them; `F` paints every unlabelled crop of the current id. Use the non-player labels for
referees, people who are not playing (spectators, staff, substitutes off the pitch), crops you cannot tell, and
boxes that hold two people. Shift-click shows the whole frame. A red outline marks the same player twice in one
frame of one camera. Every change saves to `labels.json` (previous version in `labels.json.bak`, snapshots in
`labels_history/`). Label who the person is, not what the id suggests: grouping by id makes it easy to rubber-stamp
a mixed row.

Score the pack's run, or any later run over the same videos (crops are matched to its boxes by IoU):

```bash
PYTHONPATH=product_pipeline/src .vision/bin/python \
  -m product_pipeline.research.evaluate_player_identity_labels \
  --pack-dir data_output/player_tracking_gt/<pack_name> [--run-dir /abs/path/output/<candidate_run>]
```

The report gives `identity_accuracy` (IDF1 on crops: the share of player sightings under the one id matched to
that player), each player's main-id share, ids used, and ids needed for 90% of their sightings, each id's mix of
players, and how many stats rows are one player (>= 90% of their player sightings). Crops are time samples, so
shares are shares of visible match time. Only detected players are sampled; detection recall is measured by the
clip packs.

QF-1 (2026-10-30, AWS live-path run, `--identity-mode reid`): `data_output/player_tracking_gt/qf1_identity_v1`,
148 frames, 2,094 crops in 50 id groups (the 20 largest hold 79% of crops; 153 crops have no id).

## Metrics

The evaluator reports:

- detection precision, recall, and F1
- true positives, false positives, and false negatives
- bbox IoU summary
- per-player recall
- ID switches
- track fragmentation
- approximate IDF1 from greedy GT/pred track assignment
- top miss windows for hard-example mining

The pack evaluator adds:

- grouped camera/scenario summaries
- worst-recall and worst-IDF1 rankings
- top miss windows across the pack
- a promotion gate with default targets:
  - mean recall `>= 0.95`
  - mean precision `>= 0.90`
  - mean approximate IDF1 `>= 0.90`
  - mean ID switches `<= 0.5`

The comparison report adds:

- mean metric deltas vs baseline
- per-clip deltas for recall, precision, F1, approximate IDF1, ID switches, fragments, false positives, and misses
- critical regression flags when a candidate loses beyond tolerance
- a conservative decision:
  - `candidate_promotable`
  - `candidate_improves_but_not_promotable`
  - `reject_candidate_regressions`
  - `keep_baseline`

The MOTChallenge export writes:

- `gt/<clip_id>/gt/gt.txt`
- `gt/<clip_id>/det/det.txt`
- `trackers/<candidate_id>/data/<clip_id>.txt`
- `seqmaps/<benchmark_set>.txt`

Use those files with TrackEval/HOTA once the labeled pack is stable.
The export is filtered to labeled GT frames, so formal metrics are only as representative as the annotation pack.

## Promotion Gate

Do not promote a new player detector/tracker default unless the candidate:

- improves player recall toward the target without unacceptable precision loss
- reduces or preserves ID switches and fragmentation
- does not inflate global player IDs in the integrated output
- keeps review overlays visually sane
- is compared like-for-like on the same clips, calibration, thresholds, and GT labels

## Initial Benchmark Pack

Recommended first pack:

- regression anchor: a known good game4/prokick segment
- daylight holdout: Pro Kick QF-1 segment
- same-family holdout: another January 19 or game4 family clip
- night/domain-shift segment
- near-touchline / lower-band segment where projection support is weak

Label both cameras separately. Start sparse, then densify around miss windows and ID-switch windows.
