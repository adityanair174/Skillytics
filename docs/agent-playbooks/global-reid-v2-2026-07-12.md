# Global ReID V2 — OSNet De-Crossing A/B (2026-07-12)

## Objective

Test whether the residual game4 identity floor is primarily caused by the torso-color
de-crossing feature, without changing person detections, ByteTrack outputs, calibration,
or the frozen runtime default.

## Scope

- Source detections: `output/game4_prokick_90s_bridged_phase2i`
- GT: `data_output/player_tracking_gt/player_tracking_v1_game4_bootstrap/manifest.json`
- Baseline product run: `output/game4_prokick_90s_production_v4`
- Candidate product run: `output/game4_prokick_90s_reid_osnet_split_v1`
- Candidate flag: `--identity-mode reid --identity-split-feature osnet`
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

## Product-Path A/B

The full product association path was rerun from saved detections. It includes temporal
physics gates, goal-zone links, geometry-strong links, singleton handling, and normal bundle
exports.

| Metric | Torso split | OSNet split | Delta |
|---|---:|---:|---:|
| Global IDF1 | 0.771 | **0.854** | **+0.083** |
| Global ID switches | 72 | **48** | **-24** |
| Cross-camera conflicts | 20 / 165 | **10 / 165** | **-10** |
| Conflict rate | 0.121 | **0.061** | **-0.060** |
| Oracle IDF1 | 0.907 | **0.951** | **+0.044** |
| Impure evaluated tracks | 16 | **9** | **-7** |
| Runtime global identities | 27 | **24** | **-3** |
| Unlinked-twin diagnostic | 11 | **7** | **-4** |
| Identity association time (CPU) | 292 s | **550 s** | **+258 s** |

Detection recall (`0.978` pack-level) and precision (`0.803`) were unchanged. This is an
identity-only gain, but the candidate still fails the 0.90 IDF1, zero-switch, zero-conflict,
and 0.90 detection-precision promotion gates.

Candidate evidence:

- `output/game4_prokick_90s_reid_osnet_split_v1/run_manifest.json`
- `output/game4_prokick_90s_reid_osnet_split_v1/review_combo_overlay.mp4`
- `data_output/player_tracking_gt/global_reid_v2/game4_runtime_osnet_split_v1/player_tracking_global_identity_summary.json`
- `data_output/player_tracking_gt/global_reid_v2/game4_runtime_osnet_split_v1/player_tracking_global_identity_oracle_summary.json`
- `data_output/player_tracking_gt/global_reid_v2/game4_runtime_osnet_split_v1/global_identity_review/`

Representative residual review frames show valid detections of the same real player with
different global IDs across cameras. They do not look like gross detector false positives.

## Decision

Keep OSNet de-crossing as an explicit opt-in candidate. Do not change the torso default or
promote from one game.

The next accuracy task is association on the cleaner fragments: the candidate still has
0.097 IDF1 of oracle association headroom, 48 switches, and 8 association-recoverable
conflicts. The next efficiency task is to reuse OSNet samples between split and merge instead
of embedding both videos twice.

Before promotion, label at least one independent two-camera game and repeat the same
torso-vs-OSNet A/B. Production-readiness presence figures from this run are not comparable to
v4 because the candidate intentionally used `--skip-team-detection`, while v4 evaluated only
seeded team-player identities.

