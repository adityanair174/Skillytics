# Global ReID V2 — OSNet De-Crossing A/B (2026-07-12)

## Objective

Test whether the residual game4 identity floor is primarily caused by the torso-color
de-crossing feature, without changing person detections, ByteTrack outputs, calibration,
or the frozen runtime default.

## Scope

- Source detections: `output/game4_prokick_90s_bridged_phase2i`
- GT: `data_output/player_tracking_gt/player_tracking_v1_game4_bootstrap/manifest.json`
- Baseline product run: `output/game4_prokick_90s_production_v4`
- Selected accuracy run: `output/game4_prokick_90s_reid_osnet_split_v5_th030_dedup`
- Candidate flags: `--identity-mode reid --identity-split-feature osnet` plus
  `--identity-split-change-threshold 0.30`
- Default remains `split_feature: torso`.

No detector, tracker, calibration, team-classification, ball-tracker, or metric defaults
were changed.

## Baseline Reproduction And Failure Read

The latest productized torso-split + OSNet-merge run reproduced exactly against the frozen
GT pack:

| Metric | Torso split baseline |
|---|---:|
| Global IDF1 (approximate evaluator) | 0.771 |
| Global ID switches | 72 |
| Cross-camera conflicts | 20 / 165 (0.121) |
| Oracle IDF1 | 0.907 |
| Impure evaluated local tracks | 16 |
| Global identities in runtime manifest | 27 |

The oracle retained 19 of the 20 conflict frames, showing that the dominant conflict source
was impure local tracks rather than global-ID labeling alone. High-impact examples included
cam1 split track 26 mixing p13/p02, cam1 track 16 mixing p05/p03/p09, and cam0 track 16
mixing p05/p06.

Baseline evidence:

- `data_output/player_tracking_gt/global_reid_v2/game4_v4_baseline/player_tracking_global_identity_summary.json`
- `data_output/player_tracking_gt/global_reid_v2/game4_v4_baseline/player_tracking_global_identity_oracle_summary.json`
- `data_output/player_tracking_gt/global_reid_v2/game4_v4_baseline/global_identity_review/`

## Controlled Splitter A/B

OSNet used the same validated MSMT17-combineall embedding and preprocessing as the merge
stage. At the same `0.35` change threshold it produced 120 tracks versus 117 for the torso
baseline, so the comparison has a closely matched fragmentation budget.

| Splitter ceiling metric | Torso | OSNet |
|---|---:|---:|
| Oracle IDF1 | 0.907 | **0.951** |
| Impure evaluated local tracks | 16 | **9** |
| Oracle-residual conflicts | 19 | **2** |

Offline OSNet merge on the OSNet-split tracks reached 0.866 global IDF1, 45 switches, and
9/165 conflicts.

## Product-Path Iterations

The full product association path was rerun from saved detections. It includes temporal
physics gates, goal-zone links, geometry links, singleton handling, and normal bundle
exports. Two additional fixes followed the first OSNet result:

1. reciprocal-near-best geometry links recover sequential fragments instead of forcing one
   strict cross-camera winner; a one-frame same-camera overlap tolerance admits ByteTrack
   handoffs while sustained overlaps remain a hard rejection;
2. OSNet samples are remapped from pre-split to post-split ids and reused by the merger,
   avoiding a duplicate video embedding pass;
3. short duplicate-box tracks are suppressed only when they overlap a much longer track for
   most of their lifetime, repeatedly contain the same player box, and share the same field
   position. Sustained crossing tracks are not eligible.

| Metric | Torso baseline | OSNet 0.35 v1 | Constrained 0.35 v2 | Selected 0.30 | 0.30 + dedup | 0.28 stress |
|---|---:|---:|---:|---:|---:|---:|
| Global IDF1 | 0.771 | 0.854 | 0.878 | **0.896** | **0.896** | 0.903 |
| Global ID switches | 72 | 48 | 32 | **26** | **26** | 30 |
| Cross-camera conflicts | 20 | 10 | 3 | **2** | **2** | 3 |
| Oracle IDF1 | 0.907 | 0.951 | 0.951 | **0.964** | **0.964** | 0.964 |
| Runtime global identities | 27 | 24 | 25 | 29 | **28** | 28 |
| Association CPU time | 292 s | 550 s | **313 s** | 357 s | comparable | higher |

The 0.28 stress candidate crosses the 0.90 global-IDF1 target but regresses switches and
conflicts versus 0.30, so it is rejected as the balanced candidate. The 0.30 candidate
removes the repeated p03 conflict cluster completely (15 switches and 7 conflict frames in
v1 -> 0/0), but its additional fragments inflate global identity count and raw cluster
teleport diagnostics. It remains an accuracy experiment, not a production promotion.

Detection recall (`0.978` pack-level) and precision (`0.803`) are unchanged. Applying
`score_min=0.42` clears precision (`0.901`) but lowers global IDF1 from `0.896` to `0.889`,
so confidence filtering is not combined with this candidate. The detection-precision gap
needs non-player/team filtering instead.

Candidate evidence:

- `output/game4_prokick_90s_reid_osnet_split_v3_th030/run_manifest.json`
- `output/game4_prokick_90s_reid_osnet_split_v3_th030/review_combo_overlay.mp4`
- `data_output/player_tracking_gt/global_reid_v2/game4_runtime_osnet_split_v3_th030/player_tracking_global_identity_summary.json`
- `data_output/player_tracking_gt/global_reid_v2/game4_runtime_osnet_split_v3_th030/player_tracking_global_identity_oracle_summary.json`
- `data_output/player_tracking_gt/global_reid_v2/game4_runtime_osnet_split_v3_th030/global_identity_review/`
- `output/game4_prokick_90s_reid_osnet_split_v5_th030_dedup/run_manifest.json`
- `data_output/player_tracking_gt/global_reid_v2/game4_runtime_osnet_split_v5_th030_dedup/player_tracking_global_identity_summary.json`

Representative residual review frames show valid detections of the same real player with
different global IDs across cameras. They do not look like gross detector false positives.

## Independent QF1 Smoke And Holdout Pack

The selected 0.30 candidate was also run on the independent calibrated QF1 10-second pair.
The first visual audit found one player represented by a full track plus a simultaneous short
contained-box fragment in both cameras. Conservative duplicate suppression removed 20 left
and 17 right detections belonging to that duplicate identity.

- global identities: `19` geometry baseline -> `16` ReID -> `15` ReID + dedup;
- unlinked-twin diagnostic: `0`;
- teleport events: `0`;
- production continuity: fail before dedup -> **pass** after dedup;
- mean/worst sustained presence: **1.0 / 1.0** after dedup;
- longest rendered identity gap: **0 frames**;
- identity association: `36.8 s` on CPU.

The reviewed contact sheet resolves the 15 identities as 12 players and three non-players
(two sideline figures and the referee). A seeded team-filtered run has no warnings and also
passes the continuity gate. Evidence:

- `output/qf1_10s_reid_osnet_th030_dedup_seeded_v2/run_manifest.json`
- `output/qf1_10s_reid_osnet_th030_dedup_seeded_v2/review_combo_overlay.mp4`
- `data_output/player_tracking_gt/global_reid_v2/qf1_10s_holdout/qf1_team_seeds.json`
- `data_output/player_tracking_gt/global_reid_v2/qf1_10s_holdout/team_seed_helper_dedup_v1/team_seed_contact_sheet.png`

This remains a visually reviewed GT-free smoke, not an independent IDF1 promotion result.
The 78-frame GT files are still intentionally `todo`; copying candidate IDs into them would
make the holdout circular.

## Decision

Keep OSNet de-crossing, constrained fragment association, and conservative duplicate
suppression in the opt-in ReID path. Keep the torso splitter and `0.35` configured threshold
as defaults. Do not promote ReID as the global default from game4 plus an unlabeled smoke.

At threshold 0.30 the remaining ceiling decomposition is 0.896 actual vs 0.964 oracle,
26 switches vs 16 under the oracle, and 2 conflicts vs 1 under the oracle. The zero-switch
gate is not reachable through association alone on these impure local tracks.

Before promotion, complete the QF1 holdout labels and repeat the same torso-vs-OSNet A/B.
Production-readiness presence figures from these runs are not comparable to v4 because the
candidates intentionally used `--skip-team-detection`, while v4 evaluated only seeded
team-player identities.
