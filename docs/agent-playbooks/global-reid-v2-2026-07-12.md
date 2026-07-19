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
- At the time of this original A/B, the configured default remained
  `split_feature: torso`; the 2026-07-19 promotion below supersedes that ReID-path recipe.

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

## 2026-07-19 QF2 Cross-Game Promotion

The QF2 follow-up used 70 synchronized timestamps from two frozen 90-second clips. The
first human proposal was created without product candidate IDs. For the conservative scoring
pack, only 1,049 high-confidence identity boxes were retained; 98 medium-confidence and 729
unknown boxes became ignore regions at overlap threshold `0.8`. This makes the pack useful
for identity association, not for detector precision/recall claims. An independent second
pass saved a proposal-blind roster/ambiguity ledger before opening the proposal and confirmed
the critical white-number-20 versus bright-pink-boot overlap distinction. The remaining
second-pass work was interrupted by the agent service limit, so QF2 is still explicitly
provisional.

OSNet samples were extracted once from each camera after duplicate suppression. The complete
splitter replay covered thresholds `0.20` through `0.35`, including a narrow `0.005` sweep
from `0.20` through `0.275`. The cached `0.30` replay reproduced the formal QF2 result exactly
(`0.9217306757` IDF1), which validates the replay path. Because QF2 becomes tuning data after
that sweep, the selected setting was then replayed from the exact bridged Game4 detector and
projection anchor against the existing Game4 GT.

| Dataset / recipe | Global IDF1 | Switches | Conflicts | Oracle IDF1 | Raw global IDs |
|---|---:|---:|---:|---:|---:|
| Game4 — OSNet `0.30`, handoff on | 0.896 | 26 | 2 / 165 (1.21%) | 0.964 | 30 |
| Game4 — OSNet `0.20`, handoff off | 0.913 | 29 | 2 / 165 (1.21%) | 0.971 | 38 |
| Game4 — OSNet `0.20`, handoff on | **0.930** | **28** | **1 / 165 (0.61%)** | **0.971** | 39 |
| QF2 — OSNet `0.30`, handoff on | 0.922 | 31 | 10 / 361 (2.77%) | 0.965 | 30 |
| QF2 — OSNet `0.20`, handoff off | 0.936 | 22 | 3 / 361 (0.83%) | 0.969 | 46 |
| QF2 — OSNet `0.20`, handoff on | **0.959** | **22** | **3 / 361 (0.83%)** | **0.969** | 46 |

The promotion gate is global IDF1 `>=0.90`, switches `<=30`, and cross-camera conflict rate
`<=0.02`. OSNet `0.20` plus the guarded handoff passes all three criteria on both scored
games. The handoff A/B is positive on both games, raising IDF1 by 0.016 on Game4 and 0.022
on QF2. Detector inputs and ball weights are unchanged.

The more sensitive splitter emits many tiny leftover fragments. On Game4, 16 of the 39 raw
global IDs have fewer than 15 total camera frames, versus seven at `0.30`; on QF2 the counts
are 24 of 46 versus seven. This does not create active minimap players or core-player
portraits: the product gates require at least 15 track frames for the active field map and
45 frames for a core player. Among sustained identities, `0.20` improves the measured
identity result rather than trading accuracy for raw ID count.

QF1 remains a visually reviewed smoke only. Its two GT files contain `todo` frames and zero
labeled boxes, so a third IDF1 result cannot honestly be reported.

## Current Decision

Geometry remains the overall `run_game` identity default. When a caller explicitly selects
`--identity-mode reid`, promote the validated recipe to:

- `split_feature: osnet`;
- `split_change_threshold: 0.20`;
- `handoff_overlap_trim_enabled: true`;
- persistence `2`, window `8`, duplicate suppression, constrained cluster consistency, and
  the sustained-tail guard unchanged.

The negative handoff flag and splitter CLI overrides remain available for rollback and
controlled experiments. ReID must not replace geometry globally until a third fully labeled
game validates the recipe and product portraits are reviewed on a full match.

Durable metric evidence is recorded in
`evidence/benchmarks/reid-osnet-default-promotion-2026-07-19.json`.

The promoted config was also exercised through a fresh full product run using only
`--identity-mode reid` (no feature, threshold, or handoff override). It resolved to the
selected recipe, reproduced QF2 IDF1 `0.959` / 22 switches / 3 conflicts, and produced four
complete 2,700-frame, 30 fps, 90-second videos at
`output/qf2_reid_holdout_v1/qf2_90s_reid_default_osnet_th020_handoff_v1/`, including
`review_combo_overlay.mp4` for visual QA.
