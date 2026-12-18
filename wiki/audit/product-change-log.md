---
title: Product Change Log
page_type: log
status: canonical
updated: 2026-12-12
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

## [2026-12-12] finish-queue-retry | A live match whose finish failed to send is sent again instead of waiting forever

- change_type: `product`
- summary: `live_slices.maybe_queue_finish` wrote `live/finish_queued.json` (a conditional put, so only one caller sends) before sending the finish job. If that send raised (an SQS error, throttling), the marker was already there: the slice job failed and SQS retried it, but every retry, and the ingest, read the marker as "queued" and stopped. The match never finished and nothing said so. Now each try is claimed in `live/finish_send/attempt_NN.json` (a conditional put), a failed send marks its try failed and raises, the next caller claims the next try, and `finish_queued.json` is written only after a send has gone through. A caller that finds a try in flight waits for it to end (about a second when two slices finish together) and takes it over after 5 minutes, when its machine stopped mid-send. A redelivered slice job whose `done.json` exists no longer tracks the slice again: it clears its failed mark and only retries the finish. Needs only get and put on the bucket (the cloud worker policy has no delete). Matches queued before this change keep their marker and are not queued again.
  - Checked: tests for a failed send retried once (one finish sent), a send in flight waited for (not sent twice), a machine stopped mid-send taken over after 5 minutes or at once when redelivered later, an old marker respected, and a done slice that only retries the finish (its segments would fail to fetch). The 122 tests on the live, ingest, upload, tags and publish paths pass.
- affected_areas: [[wiki/core/outputs-and-data-contract]]
- decision_refs: [[wiki/audit/decisions/ADR-0002-thin-s3-api-sqs-worker-backend]]
- evidence: [live_slices.py](../../product_pipeline/src/product_pipeline/gpu/live_slices.py), [test_live_slices.py](../../product_pipeline/tests/test_live_slices.py), [deploy/ground/README.md](../../deploy/ground/README.md)

## [2026-12-12] stuck-camera-retry | A slice camera stuck on a spare ball is tracked again with the still-lock rule (opt-in per ground)

- change_type: `pipeline`
- summary: with `--ball-stuck-retry on` (ground setting `ball_stuck_retry`, default off), each live slice judges its cameras after the ball pass. A camera is stuck when one spot holds at least 40% of the slice, lies off the pitch by the still-lock rule's own 0.5-m guard, and was held for the rule's 30-s learning time over the pass, warm-up included. Only a stuck camera is tracked again with the still-lock settings (`still_lock_split.json`'s three fields added to the run's config). The retry is kept only if it is no longer stuck. Any failure keeps the first pass, so the retry never fails a slice. Decisions go to `chunk.json` (`ball.stuck_retry`) and `match_chunks.json` (`ball_stuck_retry`).
  - Why: the still-lock rule frees QF-2's stuck camera on the labelled windows (team touches within 20% on 10/10 team-windows vs 6/10), but as a default it failed the benchmark of record (29 Nov). Running it only on stuck slices keeps every other slice byte-for-byte as today.
  - Checked: replaying the trigger on the AWS QF-1/QF-2 slice outputs retries 12 of 15 QF-2 right slices and 0 of the other 45 slice-cameras; the largest off-pitch spot on those 45 is 10.6%. 22 unit, chunk-run and harness tests. Whole match on a T4 (12 Dec, QF-2): all four pre-set rules pass; 12/12 stuck slices keep the retry, the report's stuck check clears (right camera 76% -> 3.7% on one spot), right-camera kept ball frames x2.95, about 1.4 T4-hours extra.
- affected_areas: [[wiki/core/outputs-and-data-contract]]
- decision_refs: [[wiki/audit/decisions/ADR-0010-ball-static-spots-and-pitch-filter-default]]
- evidence: [BALL_STUCK_RETRY_2026_12.md](../../product_pipeline/BALL_STUCK_RETRY_2026_12.md), [summary.json](../../evidence/benchmarks/stuck-retry-trigger-2026-12-12/summary.json), [whole match](../../evidence/benchmarks/stuck-retry-qf2-whole-match-2026-12-12/summary.json), [ball_stuck_retry.py](../../product_pipeline/src/product_pipeline/ball_stuck_retry.py)

## [2026-12-12] per-window-pose | A moved camera can be projected with the pose measured around each frame (built, off until approved)

- change_type: `calibration`
- summary: the pose check (`run_pose_check/1.2.0`) can project a `corrected` camera with a pose per window instead of one pose per game: the gate records when each window's pose was measured (`pose_time_s`), the camera's fps and the step between consecutive windows (`max_window_step_p90_m`); `pose_schedule` gives each frame `H_game . M_game . M(t)^-1` with the rotation interpolated between windows. Proposed policy `per_window_pose_inheritance/1.0.0`: the evidence counts when consecutive windows are within 0.25 m (p90) instead of the whole game, and the correction is under 2 m. Off by default: `per_window_pose: true` in a ground entry (the cloud finish follows it) or `run_game --per-window-pose on|off`. No ground entry turns it on.
  - Why: one pose per game cannot follow a creeping mount. The 10 Oct practice's `cam0` spread 0.24 m in 33 minutes against the 0.25 m limit, so a 60-minute pilot game would likely lose its held-out evidence; QF-2's `cam1` already fails (spread 0.35 m).
  - Checked: static cones on the 10 Oct practice, worst p90 per camera: one pose 0.26-0.33 / 0.22-0.25 m, per window 0.08-0.10 / 0.09-0.10 m (also half-way between windows, which the gate never measures). Leave one window out: per window 0.13 m worst (QF-2 `cam1`), one pose 0.35 m. QF-2 whole match: off = `in_sample_only` as before; on = `held_out_validated`, distance/heatmap/work rate withheld -> directional, left-camera positions identical, right-camera positions move 0.07 m median. Switched off, nothing else changes. (QF-2 rerun with the switch off: every output file byte-identical to the PR #74 code apart from the report's run name and time). 1033 tests pass.
  - Not yet: the policy needs the user's approval before any ground switches it on; a knock between two windows is not followed (it fails the step rule); the ball tracker's pitch mask keeps the game pose.
- affected_areas: [[wiki/core/outputs-and-data-contract]]
- decision_refs: [[wiki/audit/decisions/ADR-0008-per-game-pose-check-and-corrected-pose-inheritance]] (unchanged while off; per-window pose is a proposed extension, not yet approved)
- evidence: [README.md](../../evidence/benchmarks/per-window-pose-2026-12-12/README.md), [summary.json](../../evidence/benchmarks/per-window-pose-2026-12-12/summary.json), [pose_schedule.py](../../product_pipeline/src/product_pipeline/pose_schedule.py), [calibration_pose_check.py](../../product_pipeline/src/product_pipeline/calibration_pose_check.py), [GROUND_REGISTRY_AND_DRIFT_GATE.md](../../product_pipeline/calibration/GROUND_REGISTRY_AND_DRIFT_GATE.md)

## [2026-12-12] night-reference | Night games can pass the pose check once a floodlit reference is tied on by a dusk bridge

- change_type: `calibration`
- summary: the drift gate (1.0.0 -> 1.1.0) accepts `extra_references` in a ground entry (a floodlit frame, CLAHE before matching, and the camera rotation from the daylight reference). Each window is tried against the daylight reference first; only a window it cannot verify is tried against the others, and that match is carried back to the daylight pose by the stored rotation, so spreads, corrections and the inheritance policy are unchanged. New `calibration_night_reference` builds the night reference from a dusk bridge (a 25 s clip every 5 minutes into full floodlight); new `skillytics_ground.bridge` records those clips on the Pi into a test spool (refuses the uplink's spool).
  - Why: some January pilot games are under floodlights. On a Pro Kick day/night pair (2 Jan 2026) the daylight reference matched 0 of 50 night windows, with or without CLAHE, so every night game would be `not_verified` and all metres-based metrics withheld. The floodlit frame cannot be matched to the daylight frame directly, hence the bridge.
  - Checked: night game through the new gate with a floodlit reference 25/25 windows on both cameras (CLAHE; without it cam1 failed 5/25); day practice still all via the daylight reference. Chaining 17-25 clips vs a direct match: 0.05-0.07 m p90 on the 10 Oct practice (Marking-3 calibration), 0.01-0.04 m on the night game. Old vs new gate on the 10 Oct practice: identical decisions and numbers; game calibration differs only in `gate_version`.
  - Not yet: Pro Kick's floodlit reference (bridge not recorded), so Pro Kick night games stay withheld; dusk-to-floodlight games (recorder locks exposure at kick-off); the bridge under real changing light.
- affected_areas: [[wiki/core/outputs-and-data-contract]]
- decision_refs: [[wiki/audit/decisions/ADR-0008-per-game-pose-check-and-corrected-pose-inheritance]] (unchanged: night windows are carried back to the daylight pose before it applies)
- evidence: [README.md](../../evidence/benchmarks/night-reference-2026-12-12/README.md), [summary.json](../../evidence/benchmarks/night-reference-2026-12-12/summary.json), [calibration_drift_gate.py](../../product_pipeline/src/product_pipeline/calibration_drift_gate.py), [calibration_night_reference.py](../../product_pipeline/src/product_pipeline/calibration_night_reference.py), [GROUND_REGISTRY_AND_DRIFT_GATE.md](../../product_pipeline/calibration/GROUND_REGISTRY_AND_DRIFT_GATE.md)

## [2026-11-28] stuck-camera-check | The report measures directly how long each camera's tracker sat at one spot

- change_type: `product`
- summary: `ball_static_object_filter` reports, per camera and before any filter, the spot holding most of the tracker's ball sightings (`top_spot`: of the 5 most crowded 12-px cells, the most sightings within 16 px, so two balls side by side count as one) and the camera's frame count (`track_frames`); `run_game` carries both into the manifest. The report's `camera_stuck_on_still_object` check now also fires when that spot holds over 25% of a camera's frames and at least 2 minutes (`stuck_spot_share_pct` in `team_ball_stats.checks`).
  - Why: the old measure (detections the static-object filter removed) fires only when one 12-px cell stays within 8 px for half the recording. On QF-2 one of four cells around two spare balls did; a camera stuck for less than half a match was missed, and team touches (now shown) would read low without a warning.
  - Checked: QF-2's AWS run 76.0% (withheld, as before); QF-2 with the still-lock fix spliced into three windows 27.7% (old measure 0.7%: now withheld); QF-1 3.5-5.9% and Pro Kick 90-s clips 5-6% (shown). Clips under 8 minutes need the 2-minute floor: a resting ball is a large share of them.
- affected_areas: [[wiki/core/outputs-and-data-contract]]
- decision_refs: [[wiki/audit/decisions/ADR-0011-touch-classifier-and-directional-possession]]
- evidence: [summary.json](../../evidence/benchmarks/stuck-camera-check-2026-11-28/summary.json), [ball_static_object_filter.py](../../product_pipeline/src/product_pipeline/ball_static_object_filter.py), [post_game_report.py](../../product_pipeline/src/product_pipeline/post_game_report.py)

## [2026-11-28] team-touches-open | Each team's touch count is shown as an estimate, opened on the QF-1 and QF-2 windows

- change_type: `product`
- summary: adityanair174 opened team touches on the labelled windows' evidence before the pilot rig is checked ("Open it now", 2026-11-28). `configs/dead_ball_filter.v1.json` `validation.team_touches.passes` is now true, with the approval recorded (`opened`); `research/train_dead_ball_filter --open-team-touches` writes it and refuses when the labelled windows fail.
  - The report's `team_ball_stats.touches` becomes directional (`team_ball_estimate`: "an estimate, not an exact count") on a 30 fps match whose other checks pass: QF-1 shows team A 284, team B 221 for the whole match; QF-2 stays withheld for its calibration alone. Team passes and tackles stay withheld; nothing else in the report changes.
  - Evidence: every team's touch count within 20% on all five labelled windows, leave-one-window-out (worst -18.5%). QF-1 and QF-2 come from another camera pose, recorder and year: two labelled windows of a pilot-rig match re-check it, and team touches close again if either team is outside 20% there.
  - The app does not show team touches yet; its display is a separate change.
- affected_areas: [[wiki/core/outputs-and-data-contract]]
- decision_refs: [[wiki/audit/decisions/ADR-0011-touch-classifier-and-directional-possession]]
- evidence: [summary.json](../../evidence/benchmarks/team-touches-opened-2026-11-28/summary.json), [dead_ball_filter.v1.json](../../product_pipeline/configs/dead_ball_filter.v1.json), [train_dead_ball_filter.py](../../product_pipeline/src/product_pipeline/research/train_dead_ball_filter.py), [ball-events-benchmark-v1.md](../../docs/agent-playbooks/ball-events-benchmark-v1.md)

## [2026-11-28] dead-ball-filter | Touches while the ball is dead are marked and not counted (on by default); team touches keep their gate

- change_type: `product`
- summary: The touch stage marks each decided touch `dead_ball` with the dead-ball filter, rule C of the ball-stats benchmark: a logistic model over 12 features (time since the ball was seen leaving the pitch and how far, ball and player speed, the teams' speed against the match's, distance to a line, contacts nearby, the cameras' disagreement, the previous touch), each touch's log-odds averaged with its neighbours within 5 s (its own counted 3 times), threshold set to lose 10% of real touches. Model `configs/dead_ball_filter.v1.json` (`research/train_dead_ball_filter`, which reproduces it exactly), referenced from `configs/touch_classifier.v1.json` `decisions.dead_ball`: on by default.
  - A marked touch still holds the ball: possession, possession segments and who had more of the ball are unchanged (identical on QF-1 and QF-2). It is not counted as a touch, pass or tackle (`game_analytics` totals, `team_ball_stats`, per-player touches, the touch scorer). QF-1: touches 695 -> 505, passes 359 -> 260, tackles 78 -> 56; QF-2: 829 -> 611, 412 -> 299, 66 -> 44.
  - Evidence: with each window's model trained on the other windows, every team's touch count is within 20% on all five labelled windows of QF-1 and QF-2 (worst -18.5%; playbook rounds 24, 28 and 29). The model holds the team touches verdict (`validation.team_touches.passes: false`) until two labelled windows of a pilot-rig match pass the same check, so the report still withholds team touches (`ball_events_unvalidated`) on every match. Nothing in the app changes.
  - `touch_events.csv` gains `dead_ball` and `dead_ball_score`; the touch-sequence render draws marked touches grey; the passing network places players by counted touches; `diagnose_ball_events` lists marked touches per window and names the cause of a labelled touch lost to the filter; `ball_events_evidence --timelines-only` draws them as grey ticks.
- affected_areas: [[wiki/core/outputs-and-data-contract]]
- decision_refs: [[wiki/audit/decisions/ADR-0011-touch-classifier-and-directional-possession]]
- evidence: [dead_ball_filter.py](../../product_pipeline/src/product_pipeline/dead_ball_filter.py), [dead_ball_filter.v1.json](../../product_pipeline/configs/dead_ball_filter.v1.json), [ball-events-benchmark-v1.md](../../docs/agent-playbooks/ball-events-benchmark-v1.md), [BALL_STATS_PLAN_2026_12.md](../../docs/product/BALL_STATS_PLAN_2026_12.md)

## [2026-11-28] touch-teams | Teamless players can be credited with touches (opt-in, off by default)

- change_type: `product`
- summary: `team_detection` gains `touch_team_min_observations` (0 = off). On, a row the report leaves teamless (a split-off piece of a player's track with enough colour samples, or a player left unassigned because the two kits are close) gets a team for the touch stage only: the nearer kit inside the auto-seed kit gate, unless the call is a coin flip; with seeds from a file, the display's margin floor.
  - `run_game` fills these teams in on the positions it hands `detect_touches` (`touch_detection.with_touch_teams`); `touch_internals` and `reanalyse_touches` read them from `team_identification.json`. Player rows, team maps, renders, metrics, readiness gates and the report do not change, and with the option off the team step writes exactly what it did.
  - On the still-lock runs with rule C: right player and right team each up 1-4 points on four of five labelled windows, more labelled touches found where teamless players touch the ball; team touch counts stay within 20% but less tight; QF-1 03:00 team passes still fail. `research/touch_teams` re-runs the team step on a bundle and checks the touch teams against the labels.
- affected_areas: [[wiki/core/canonical-two-camera-pipeline]]
- decision_refs: none
- evidence: [summary.json](../../evidence/benchmarks/touch-teams-2026-11-28/summary.json), [team_detection.py](../../product_pipeline/src/product_pipeline/team_detection.py), [touch_detection.py](../../product_pipeline/src/product_pipeline/touch_detection.py), [ball-events-benchmark-v1.md](../../docs/agent-playbooks/ball-events-benchmark-v1.md)

## [2026-11-28] still-lock-split | The still-lock test failed (two spare balls in one place); an opt-in fix hands a still neighbour its own place

- change_type: `benchmark`
- summary: The still-lock setting, scored on the five labelled touch windows on Colab, fails the rule fixed before the run: the right camera's lock went on one QF-2 window of three. The "spare ball" is two balls about 10 px apart, which the rule pools into one place.
  - Evidence: `evidence/benchmarks/still-lock-window-test-2026-11-28/summary.json`; record `product_pipeline/BALL_TRACKER_STILL_LOCK_2026_11.md`; playbook round 20.
  - Where the lock went (QF-2 00:00-05:00), touches found rose 0.68 -> 0.74 and the touch count went -3% -> +15%: the touch stage over-counts whenever the ball is seen (QF-1 +35% to +41%).
  - New opt-in `static_spot_split_neighbours` (config `...field_of_play.still_lock_split.json`): off the pitch, a place's still neighbour gets a place of its own instead of starting it over. Default tracking and the still-lock config are unchanged. On the stuck QF-2 15:00 clip's first 90 s (real tracker, Mac) the right camera's ball frames on the spare balls fell from 76% to 0.7%.
  - `research/still_lock_decision --candidate` judges any results folder against base and also reports a rule on what the tracker controls; `product_pipeline/colab/ball_still_lock_split_window_test.ipynb` re-runs only the new config (about 4 T4-hours).
  - Re-run (28 Nov): passes the rule written in its notebook: lock gone on all three QF-2 windows (spare-ball share 74-83% -> 0-1%), QF-2 touches found +7 points, QF-1 unchanged. With QF-2 unstuck, rule C keeps every team's touch count within 20% on all five windows (`evidence/benchmarks/still-lock-split-window-test-2026-11-28/summary.json`). Not the default yet.
- affected_areas: [[wiki/catalogs/benchmarks-and-gt]]
- decision_refs: none
- evidence: [BALL_TRACKER_STILL_LOCK_2026_11.md](../../product_pipeline/BALL_TRACKER_STILL_LOCK_2026_11.md), [ball_track_manager_v2.py](../../product_pipeline/src/product_pipeline/ball_track_manager_v2.py), [still_lock_decision.py](../../product_pipeline/src/product_pipeline/research/still_lock_decision.py), [notebook](../../product_pipeline/colab/ball_still_lock_split_window_test.ipynb)

## [2026-11-28] team-ball-stats-gates | Each team's touches, passes and tackles in the report, each withheld behind its own gate

- change_type: `product`
- summary: Report and gates 0.10.0 (built as 0.9.0; renumbered when main was merged in, where 0.9.0 is the top-speed rule): `team_ball_stats` (touches, passing, tackles per team) with its own eligibility, directional at best and withheld today on every match.
  - Withheld when the touch classifier's team checks have not passed (`configs/touch_classifier.v1.json` `validation.team_touches/team_passing/team_tackles`, all false: team touches pass 1 of 5 labelled windows, team passes 0 of 5), when the ball is found in under 60% of the analysed frames, or when the post-filter removes over 25% of a camera's ball detections as a still object.
  - `game_analytics.team_ball_counts`; research tools for the ball-stats plan (`diagnose_ball_events`, `person_touch_counts`, `touch_harness`, `ball_events_evidence`, `refuse_ball`, `dead_ball_touches`, `count_rules`: each team's counts under the dead-ball filter and a same-player merge, playbook round 21); the touch scorer also reports passes like for like with the labels' known players (round 22); `quick_touches` shows what the 0.4 s merge drops (round 23); the dead-ball filter can average each touch with its neighbours within a few seconds (round 24); `team_errors` splits wrong-team touches by cause (round 25); `tackles` explains the run's tackles against the labels (round 27). Nothing changes in the app.
- affected_areas: [[wiki/core/outputs-and-data-contract]]
- decision_refs: [[wiki/audit/decisions/ADR-0011-touch-classifier-and-directional-possession]]
- evidence: [BALL_STATS_PLAN_2026_12.md](../../docs/product/BALL_STATS_PLAN_2026_12.md), [post_game_report.py](../../product_pipeline/src/product_pipeline/post_game_report.py), [ball-events-benchmark-v1.md](../../docs/agent-playbooks/ball-events-benchmark-v1.md), [summary.json](../../evidence/benchmarks/ball-stats-diagnosis-2026-11-28/summary.json)
## [2026-11-27] top-speed-tag-anchored | A player's top speed waits for their own tags; the app says why

- change_type: `product`
- summary: Before the 30 Nov pilot. A top speed is a row's single fastest moment, and no gate made a row one person. On QF-1 with the pilot's settings (`qf1_heldout_validated`: ReID, automatic half-time and teams, no tags), all 13 rows passing the other gates showed a top speed; the hand labels show 7 of them mix players, including the fastest (7.00 m/s, about 25 km/h in the app, from a row that is 30% one player; PR #65).
  - `post_game_report` 0.9.0 (schema and gates): a player's `sustained_top_speed` is withheld with `identity_not_tag_anchored` unless the run manifest's `identity.identity_seeds.player_global_ids` names the row (`run_game --identity-seeds`, from the app's player tags). `coverage_policy` records the rule and the tag-anchored ids. Other metrics, their gates and the run-level statuses are unchanged.
  - A match's first publish has no tags, so every top speed is held back there. A tagged refinish (`requeue_finish_with_seeds`) shows it for the rows the players' tags name, when their other gates pass.
  - Player app: a held-back top speed says why; the fastest second (story diagram marker, moments, numbers) shows only when the top speed itself does. The story's speed diagram used to mark it even when the number was held back.
  - Measured on QF-1 hand labels (AWS bundle, pilot identity settings, rows passing the player-level gates):
    - Without tags, 6 of 16 rows are one person; the fastest, 7.04 m/s, is 48% one.
    - Tagged rows are one person in 10 of 13 with all 18 players tapping, and in 4 of 7 with 9 tapping; p18's row is only 38% p18.
    - Rows whose tags fall in both halves are one person in 13 of 15 cases; rows with tags in one half only, in 1 of 5. Requiring tags in every period is the candidate next rule, not applied.
- affected_areas: [[wiki/core/outputs-and-data-contract]]
- decision_refs: none
- evidence: [post_game_report.py](../../product_pipeline/src/product_pipeline/post_game_report.py), [trust.ts](../../player-app/src/data/trust.ts), [match.tsx](../../player-app/src/data/match.tsx), [results.json](../../evidence/benchmarks/top-speed-tag-anchored-2026-11-27/results.json)

## [2026-11-28] app-team-touches | The player app shows each team's touches where the report opens them

- change_type: `product`
- summary: The app bundle carries the run's team ball stats (`app_bundle.team_ball_payload` -> `team_ball`): only the stats the report shows (post_game_report `team_ball_stats`, directional or available), with the report's status, reason codes and exact counts; nothing when every stat is withheld or the report has no block. The app shows each team's touches under "The ball" on the Match screen, your team first, rounded and always "about" while directional, with the report's own explanation. Nothing changes until a report carries the block: the team-touches gate is built on `feature/ball-stats`, not on main yet.
- affected_areas: [[wiki/core/outputs-and-data-contract]]
- decision_refs: none
- evidence: [app_bundle.py](../../product_pipeline/src/product_pipeline/app_bundle.py), [test_app_publish.py](../../product_pipeline/tests/test_app_publish.py), [trust.ts](../../player-app/src/data/trust.ts), [PLAYER_APP_V2.md](../../docs/product/PLAYER_APP_V2.md)

## [2026-11-27] sprints-vs-usual | Your sprints vs your usual: how big a match-to-match change must be to beat the noise (research)

- change_type: `benchmark`
- summary: The research module `research/sprint_profile_vs_usual.py` scores three numbers per player per match: top speed, hard accelerations per 10 observed minutes, and late drop-off (last-quarter over first-quarter high-speed share). It uses the product's own `distance_metrics` and `post_game_report` player gates, and compares each player with their own earlier matches against measured noise. Pipeline unchanged.
  - No two whole matches of one player are on disk: QF-1 and QF-2 are four different teams. The Jan-19 red-bib team, in 90-s clips of games 2 and 4, is linked by an unconfirmed manual map; every change there is within noise.
  - Whole-match MDC95 on QF-1 rows that the hand labels show to be one person: top speed ±0.48 m/s (9%), hard accelerations ±5.4 per 10 min (60%), drop-off ratio ±1.5 (125%).
  - 7 of 13 rows that pass the product's player gates mix players, and those rows hold the fastest top speeds.
  - Verdict: top speed is worth showing against a player's usual later, for tag-anchored identities over whole matches only. Hard accelerations and late drop-off are not.
- affected_areas: [[wiki/catalogs/benchmarks-and-gt]], [[wiki/core/outputs-and-data-contract]]
- decision_refs: none
- evidence: [SPRINTS_VS_USUAL_2026_11.md](../../product_pipeline/SPRINTS_VS_USUAL_2026_11.md), [sprint_profile_vs_usual.py](../../product_pipeline/src/product_pipeline/research/sprint_profile_vs_usual.py), [test_sprint_profile_vs_usual.py](../../product_pipeline/tests/test_sprint_profile_vs_usual.py), [player_map_jan19_red_bibs.json](../../docs/research/sprints_vs_usual_2026_11/player_map_jan19_red_bibs.json)

## [2026-11-27] prokick-app-publish | Pro Kick's matches publish to the player app: consent recorded, storage switched on

- change_type: `product`
- summary: Pro Kick's registry entry now records consent (`app: {publish: true, consent: ...}`), so each finished match at the ground goes into app.skillytics.pro by itself once `1_setup.sh` republishes the profile. Until then, the published profile keeps publishing off.
  - Consent, as confirmed by Aditya on 2026-11-27: Pro Kick management, the players and their parents or guardians agreed. It covers every finished match at the ground; take it out (and run `product-app-publish unpublish` for published matches) if any of them withdraw.
  - The app's `MATCHES` and `TAGS` R2 bindings are on (`skillytics-app-matches` and `skillytics-player-tags`, both private, Asia Pacific). The finish reads its R2 token from the SecureString `/skillytics/app-store`, saved with `deploy/aws/pilot/app_store_secret.sh`, which checks the token can write to the bucket first. `TAGS_SALT` is set.
  - First use: a 5-minute real-rig test at Pro Kick, about $1 of on-demand T4 time, checking the upload, the cloud processing and the app in one go.
- affected_areas: [[wiki/core/outputs-and-data-contract]]
- decision_refs: none
- evidence: [prokick.yaml](../../product_pipeline/calibration/grounds/prokick.yaml), [app_publish.py](../../product_pipeline/src/product_pipeline/app_publish.py), [ground_ingest.py](../../product_pipeline/src/product_pipeline/ground_ingest.py), [wrangler.toml](../../player-app/wrangler.toml), [app_store_secret.sh](../../deploy/aws/pilot/app_store_secret.sh)

## [2026-11-24] proposer-colab-test | A Colab test of the ball proposer on the labelled windows, with and without it in one session

- change_type: `benchmark`
- summary: Colab is where tests run; AWS is the pilot. On AWS (24 Nov, QF-2's first slice) the proposer made ball tracking 1.7x faster, but QF-2's right camera kept 8.5% fewer ball frames after the post-filter. This test checks it on the windows with touch labels.
  - `research/ball_window_test` (the 1 Nov held-out test) `run` takes `--ball-config`, `--ball-proposer`, `--log-sweeps` (each broad search's model time), `--matches` and `--limit-frames` (smoke test). Each result keeps its wall time. With the proposer off it calls the detector and tracker as `run_game` does.
  - `product_pipeline/colab/ball_proposer_window_test.ipynb` runs the proposer and the baseline on the six clips (QF-2 first, then QF-1) on one T4, writing to Drive clip by clip, then prints the speed table.
  - The rule is fixed before the run: at least 1.4x faster here. On the Mac, after splicing into the AWS bundles, QF-1's per-camera kept ball frames stay within 2% and the touch ceiling and touches found within 2 points. QF-2's stuck right camera is reported, not judged.
  - Mac smoke run (one QF-2 clip, 30 frames, CPU): both labels write match frame numbers. The proposer took 20 s against 28 s, with 10 proposal searches.
- affected_areas: [[wiki/catalogs/benchmarks-and-gt]]
- decision_refs: none
- evidence: [ball_window_test.py](../../product_pipeline/src/product_pipeline/research/ball_window_test.py), [notebook](../../product_pipeline/colab/ball_proposer_window_test.ipynb), [tests](../../product_pipeline/tests/test_ball_window_test.py)

## [2026-11-24] ball-proposer-wiring | The ball proposer, the still-lock rule and small GPU traces are on main, off; one switch turns the proposer on per ground

- change_type: `product`
- summary: The proposer's speed-up (BALL_PROPOSER_2026_11.md: 2.04x less ball model time on the benchmark, an estimated 1.7-1.8x on a whole match, about $2 of $6.20 per 60-min match on demand) can now run in the cloud. Nothing changes until a ground is switched on.
  - Merged `feature/ball-proposer-still-lock` (Antigravity agent, 22 Nov): the opt-in proposer (`proposer_enabled` in a ball config, `--ball-proposer` weights) through `run_game`, live slices and the job worker; 2- and 4-tile GPU traces for proposer searches (built only when the proposer is on); the opt-in still-lock rule (`static_spot_still_fraction`, default 0.0 = the strict rule).
  - With the proposer off, `run_game` and `match_chunks` call the detector and the trackers exactly as before. The finish job drops `ball_config` and `ball_proposer` with `ball_weights` (it runs no ball model).
  - `1_setup.sh`: uploads `models/ball-proposer-v2.pt` when present; `BALL_PROPOSER=<ground,...>` publishes those grounds with the proposer-only config (`/app/configs/...field_of_play.proposer.json`) and the weights (`/models/ball-proposer-v2.pt`), and refuses without the weights. The still-lock rule has no switch (its GPU clip test is pending).
  - Not yet measured on a T4: the proposer's whole-match run (about $1.20) and the 341-frame labelling its record asks for come before switching the real rig on.
- affected_areas: [[wiki/core/canonical-two-camera-pipeline]]
- decision_refs: none
- evidence: [BALL_PROPOSER_2026_11.md](../../product_pipeline/BALL_PROPOSER_2026_11.md), [ball_track_manager_v2.py](../../product_pipeline/src/product_pipeline/ball_track_manager_v2.py), [1_setup.sh](../../deploy/aws/pilot/1_setup.sh)

## [2026-11-24] pilot-1080p30-prokick | The pilot records 1080p at 30 fps, the cloud refuses any other format, and the real rig's profile is published

- change_type: `product`
- summary: Before the 30 Nov Pro Kick pilot. Every accuracy number is from 1080p30 footage, the identity timing and the tracker's frame counts assume 30 fps, and the calibrations are 1920x1080; the Pi was set to 4608x2592 at 15 fps.
  - `deploy/ground/record_match.py` records 1920x1080 at 30 fps, 10 Mbit/s per camera, by default (QF-1 is 7 Mbit/s). `--floodlights` caps the shutter at 10 ms for 50 Hz lights; `--resolution`, `--fps`, `--bitrate` and `--max-shutter-us` are for format tests.
  - `ground_ingest.check_pipeline_fps`: a match recorded more than 10% from 30 fps is refused when a segment lands (no slice is queued, so no GPU starts) and when its manifest lands (`ingest_status.json` FAILED, with the reason).
  - `run_game` stops before any model runs when a video's size differs from the `image_size_px` its calibration or intrinsics declare, in live slices too.
  - `1_setup.sh` publishes the real rig's `prokick` profile (Marking-3, the tracked registry entry) next to the QF-era `prokick-qf`, with the same settings; app publishing stays off until consent is recorded. The scripts' default ground stays `prokick-qf`, so the QF-2 smoke test keeps its calibration.
  - Recorder and size check written by the Antigravity agent (`feature/dec-release`, daf19cc), taken without its research changes.
- affected_areas: [[wiki/core/canonical-two-camera-pipeline]]
- decision_refs: none
- evidence: [record_match.py](../../deploy/ground/record_match.py), [ground_ingest.py](../../product_pipeline/src/product_pipeline/ground_ingest.py), [metric_projection.py](../../product_pipeline/src/product_pipeline/metric_projection.py), [1_setup.sh](../../deploy/aws/pilot/1_setup.sh)

## [2026-11-03] possession-segments-tackles | Who had the ball 5 minutes at a time; tackles gated per player (ADR-0011)

- change_type: `product`
- summary: For the player app's ball views (option A: personal ball stats stay dark until each passes its check).
  - `game_analytics.possession_segments` gives each team's frames on the ball in 5-minute stretches; a last stretch under half as long joins the one before.
  - `post_game_report/0.8.0`: `team_possession.edge.segments` gives the call per stretch, with no call where the ball was held for under a fifth of it (breaks, the end).
  - A per-player `tackles` metric (won, lost; from `tackle_events`) has its own gate, withheld (`ball_events_unvalidated`) until the touch model passes a tackles check; practice sessions mark it not applicable. `run_game` carries `tackles_won` / `tackles_lost` into `player_metrics`.
  - QF-1: team_a in four stretches, even in the last.
- affected_areas: [[wiki/core/canonical-two-camera-pipeline]]
- decision_refs: [[wiki/audit/decisions/ADR-0011-touch-classifier-and-directional-possession]]
- evidence: [game_analytics.py](../../product_pipeline/src/product_pipeline/game_analytics.py), [post_game_report.py](../../product_pipeline/src/product_pipeline/post_game_report.py)

## [2026-11-02] touch-stoppage-rule | No touch while play is stopped (ADR-0011)

- change_type: `model`
- summary: `touch_detection` drops touch candidates while the team median speed over ±8 s is under 0.7 m/s (config `decisions.stoppage`; team speed is computed as the position frames stream past).
  - The rule passed the check set before the fresh window (QF-2 00:00-05:00) was labelled.
  - On the five labelled windows it reproduces the tested numbers. QF-1 16:00-21:00 touches go from +61% to +33% and passes from +57% to +39%; the other windows are unchanged or within a point.
  - Whole matches lose about a tenth of their touches, mostly in unlabelled stoppages such as half-time.
  - The model config's evidence is refreshed with the rule on. Possession call 5/5; possession share still withheld (16.3 points off on one window); passing still withheld (QF-1).
- affected_areas: [[wiki/core/canonical-two-camera-pipeline]], [[wiki/catalogs/benchmarks-and-gt]]
- decision_refs: [[wiki/audit/decisions/ADR-0011-touch-classifier-and-directional-possession]]
- evidence: [touch_detection.py](../../product_pipeline/src/product_pipeline/touch_detection.py), [touch_classifier.v1.json](../../product_pipeline/configs/touch_classifier.v1.json), [ball-events-benchmark-v1.md](../../docs/agent-playbooks/ball-events-benchmark-v1.md)

## [2026-11-02] possession-edge | Possession shown as who had more of the ball (ADR-0011)

- change_type: `model`
- summary: At adityanair's request the report shows possession as who had more of the ball, not a percentage.
  - The rule is `game_analytics.possession_call`: even when team A's share is within 5 points of 50%, otherwise the team with more.
  - It matched all five labelled windows (even / B / A / A / A).
  - `post_game_report/0.7.0`: possession is directional with `possession_edge_only`, `team_possession.edge` carries the call, and no percentage is shown.
  - The model config records the evidence (`validation.possession_edge`) with the caveat that the rule was chosen after seeing the windows. The touch-label scorer checks the call on every window, so the next labelled window is its test.
- affected_areas: [[wiki/core/canonical-two-camera-pipeline]], [[wiki/catalogs/benchmarks-and-gt]]
- decision_refs: [[wiki/audit/decisions/ADR-0011-touch-classifier-and-directional-possession]]
- evidence: [game_analytics.py](../../product_pipeline/src/product_pipeline/game_analytics.py), [post_game_report.py](../../product_pipeline/src/product_pipeline/post_game_report.py), [touch_classifier.v1.json](../../product_pipeline/configs/touch_classifier.v1.json), [ball-events-benchmark-v1.md](../../docs/agent-playbooks/ball-events-benchmark-v1.md)

## [2026-11-02] touch-fresh-window | Fresh labelled window: team possession withheld again; the stoppage rule passes its test (ADR-0011)

- change_type: `model`
- summary: adityanair labelled QF-2 00:00-05:00 (178 touches, all answered) as the fresh test.
  - The stoppage rule (no touch while the team's median speed over ±8 s is under 0.7 m/s) passes its rule set in advance. Adopted; not yet in the pipeline.
  - Passes and completion pass the bar on all three QF-2 windows: count +7%, completion 5.9 points off here.
  - Team possession is 16.3 points off: yellow 72.9% by the labels, 56.6% by the run. Wrong-team touches pull a lopsided split toward 50/50, and dead time is held as possession. So by ADR-0011's rule the model config now records `possession_share.passes: false`, and reports withhold team possession (`ball_events_unvalidated`).
  - Holding rules do not fix it (10-16 points). A share of touches is within 9.1 points on all five windows, but it was chosen after seeing this one.
- affected_areas: [[wiki/catalogs/benchmarks-and-gt]], [[wiki/core/canonical-two-camera-pipeline]]
- decision_refs: [[wiki/audit/decisions/ADR-0011-touch-classifier-and-directional-possession]]
- evidence: [touch_classifier.v1.json](../../product_pipeline/configs/touch_classifier.v1.json), [ball-events-benchmark-v1.md](../../docs/agent-playbooks/ball-events-benchmark-v1.md)

## [2026-11-02] touch-round-12 | Stoppage and who-touched-it studies; a fresh labelling window (research)

- change_type: `benchmark`
- summary: Retraining the touch classifier on all four labelled windows with a stoppage signal does not beat the current model on QF-2. The matches want different thresholds.
  - A rule (no touch while the team's median speed over ±8 s is under 0.7 m/s) removes 25 dead-ball extras on QF-1 16:00-21:00 for 2 real touches and changes nothing elsewhere. It waits for a fresh window, with its decision rule set in advance.
  - Who touched it: learned choices (pitch or image) match the nearest player (63-84% right). Of the wrong ones, 30% are duels, 25% ball position or timing, 17% one person under two ids, 19% teammates, 10% the player not tracked.
  - New labelling pack `qf2_touches_v3` (QF-2 00:00-05:00), registered as test set `qf2_w0` in `touch_classifier`.
  - Pipeline unchanged.
- affected_areas: [[wiki/catalogs/benchmarks-and-gt]]
- decision_refs: none
- evidence: [ball-events-benchmark-v1.md](../../docs/agent-playbooks/ball-events-benchmark-v1.md), [touch_classifier.py](../../product_pipeline/src/product_pipeline/research/touch_classifier.py)

## [2026-11-02] ball-move-definitions | Passes, interceptions and tackles counted as football stats count them (ADR-0011)

- change_type: `model`
- summary: adityanair set the definitions; `game_analytics.classify_ball_moves` applies them to the touch-label scorer (labels and runs) and to the pipeline's classifier passes.
  - To a teammate: a completed pass. To the other team after the ball moved at least 3 m: intercepted.
  - To the other team where the ball moved under 3 m: a tackle, not a failed pass.
  - Before the other team's restart: out of play, unsuccessful.
  - A player's own next touch: not a pass.
  - Classifier passes lose the plausibility filter, so `implausible_pass_candidates_rejected` no longer fires on them. New `tackle_events`, and per-player `tackles_won` / `tackles_lost`.
  - Against the labels, the classifier's passes pass the bar on QF-2, never trained on: counts 0% / -2%, completion 3.6 / 7.0 points off. QF-1 fails: counts +44% / +57%, completion 12.9 / 15.2 points off, from extra touches.
  - "Touches close in time and place are the same player's" was tried and left off: it changed little, and the right player fell with wider settings.
  - Passing stays withheld (`ball_events_unvalidated`).
- affected_areas: [[wiki/core/canonical-two-camera-pipeline]], [[wiki/catalogs/benchmarks-and-gt]]
- decision_refs: [[wiki/audit/decisions/ADR-0011-touch-classifier-and-directional-possession]]
- evidence: [game_analytics.py](../../product_pipeline/src/product_pipeline/game_analytics.py), [evaluate_touch_labels.py](../../product_pipeline/src/product_pipeline/research/evaluate_touch_labels.py), [ball-events-benchmark-v1.md](../../docs/agent-playbooks/ball-events-benchmark-v1.md)

## [2026-11-01] ball-window-test | Held-out test of ball weights: same clips, same code, same GPU, then a Mac re-run

- change_type: `benchmark`
- summary: New `research/ball_window_test`, to judge phase2j against phase2i on the labelled touch windows, from which no training data came.
  - `pack` cuts each camera's window with 10 s of pre-roll, starting on a keyframe. It uses stream copy, so the clips keep the source's pixels: checked frame-exact at frame 0 and 5,000 on two clips. It also copies each match's calibration and writes a plan.
  - `run`, on a GPU, calls `run_ball_tracking_single_camera` as `run_game` does: same calibration, transforms, promoted config and compute profile. The clip's first frame is declared, so frames keep the match's numbers. Each clip runs with every weights file before the next clip, decision match first, and finished results are skipped on a rerun.
  - `splice` copies a match bundle and swaps in the window frames of a result, so `run_game --reuse-detections-from` re-runs post-filter and fusion.
  - Dry run on the Mac: 40 QF-2 frames came back with match frame numbers. At frame 8701 the ball was within 0.2 px of the AWS run; confidence differed between full and half precision, which is why both weights run on one GPU.
  - Package: QF-1 03:00-08:00 and 16:00-21:00, QF-2 05:00-10:00, six clips of about 275 MB each, in `data_output/ball_track_v2_gt/phase2j_test_colab`.
- affected_areas: [[wiki/catalogs/benchmarks-and-gt]]
- decision_refs: none
- evidence: [ball_window_test.py](../../product_pipeline/src/product_pipeline/research/ball_window_test.py), [tests](../../product_pipeline/tests/test_ball_window_test.py)

## [2026-11-01] touch-picks-rescore | Who-touched-it answers scored: team possession holds, per-player ball stats miss their bars (research)

- change_type: `benchmark`
- summary: adityanair answered all 626 tapped touches in the four labelled windows (all clicks; 3 team corrections on QF-1). Scored for the old rule and the classifier:
  - About 40% of labelled touch pairs are one player's own next touch, so labelled completion on real passes is 60-76%, not 72-84%.
  - Team possession from the classifier: 4.2 / 6.0 / 4.6 / 1.2 points off. The old rule: 0.5 / 16.0 / 8.0 / 9.8.
  - Per player, the classifier credits the right player on 63-82% of touches (old rule 42-52%). Only 0-46% of players are within 25% of their touch count, and completion is 8-28 points off.
  - The model config's evidence (`validation`) now uses the corrected labels; the gates are unchanged (possession directional; touches and passing withheld).
- affected_areas: [[wiki/catalogs/benchmarks-and-gt]]
- decision_refs: [[wiki/audit/decisions/ADR-0011-touch-classifier-and-directional-possession]]
- evidence: [ball-events-benchmark-v1.md](../../docs/agent-playbooks/ball-events-benchmark-v1.md), [touch_classifier.v1.json](../../product_pipeline/configs/touch_classifier.v1.json)

## [2026-11-01] touch-classifier-product | Match touches come from the touch classifier; team possession shown as directional (ADR-0011)

- change_type: `model`
- summary: `run_game --touch-detector classifier` (the default) takes a match's touches from ball contact kept by the learned classifier (`touch_detection.py`, model `configs/touch_classifier.v1.json`). Each touch holds the ball for its team until the next, at most 10 s.
  - Keepers take their own team from the touches around them, voted per keeper; teams switch ends at half-time.
  - Practice sessions and runs without Team A / Team B keep the proximity rule.
  - Team A's possession share on four labelled windows of QF-1 and QF-2: 6.9 / 6.0 / 4.6 / 1.2 points off (proximity rule: 2.2 / 16.0 / 8.0 / 9.8).
  - `post_game_report/0.6.0` shows team possession as directional (new `team_possession` block, never available). Touches and passing in a match are withheld (`ball_events_unvalidated`) until the model config records a passing check for them; touch counts are still 39-61% high on QF-1.
  - A player's possession time follows touches. Runs at frame rates the model was not checked at (only 30 fps) get no validated stat.
  - `research/reanalyse_touches.py` redoes a finished run's touch stage in seconds, for scoring.
- affected_areas: [[wiki/core/canonical-two-camera-pipeline]], [[wiki/catalogs/benchmarks-and-gt]]
- decision_refs: [[wiki/audit/decisions/ADR-0011-touch-classifier-and-directional-possession]]
- evidence: [touch_detection.py](../../product_pipeline/src/product_pipeline/touch_detection.py), [touch_classifier.v1.json](../../product_pipeline/configs/touch_classifier.v1.json), [post_game_report.py](../../product_pipeline/src/product_pipeline/post_game_report.py), [ball-events-benchmark-v1.md](../../docs/agent-playbooks/ball-events-benchmark-v1.md)

## [2026-11-01] touch-player-picks | Who touched it: the touch labeller asks for each tapped touch's player; passes scored as a player counts them (research)

- change_type: `benchmark`
- summary: The touch labeller gets a second mode, "Who touched it". It replays the 1.2 s before each tapped touch, stops on it, and takes one answer: a click on the player (on any frame within 45 of the touch, kept as `pick_frame`), `s` for the same player as the previous touch, or `n` for cannot tell. `z` zooms 3×.
  - The scorer resolves the answers to the run's players. It adds right player for every answered touch, real passes (two different players, no stoppage between) and touches per player.
  - Why: the labels counted a player's own next touch (control, then pass) as a pass, which the run never reports. By a nearest-player estimate that is about a third of the labelled pairs, which is why passes found read 25-43%.
  - The proposed bar is now one check per stat a player sees: possession share within 10 points, touch and pass counts within 20%, completion on real passes within 10 points, and 80% of players within 25% of their touches. Pass and player checks wait for 90% of the answers to be known. Aditya decides; the old checks stay as diagnostics.
  - Labelling the four windows (about 620 touches) takes about 45-60 minutes. Labels stay compatible: tapped-only touches are valid, as before.
  - Pipeline code and defaults are unchanged.
- affected_areas: [[wiki/catalogs/benchmarks-and-gt]]
- decision_refs: none
- evidence: [serve_touch_labeler.py](../../product_pipeline/src/product_pipeline/research/serve_touch_labeler.py), [evaluate_touch_labels.py](../../product_pipeline/src/product_pipeline/research/evaluate_touch_labels.py), [ball-events-benchmark-v1.md](../../docs/agent-playbooks/ball-events-benchmark-v1.md)

## [2026-11-01] touch-classifier-merge | Touch classifier merges candidates within 12 frames; a clean held-out QF-2 window (research)

- change_type: `benchmark`
- summary: The touch classifier keeps the likeliest candidate within 12 frames instead of 8. On QF-1, 30% of its false touches were a second touch within 0.5 s of a real one, and 45% were dead balls.
  - Player-activity features (players walk in a stoppage) helped on QF-1 but not on QF-2, whose stoppages are 1-14 s quick restarts. They were dropped after seeing QF-2 05:00-10:00.
  - adityanair labelled a new window, QF-2 15:00-20:00 (`qf2_touches_v2`: 216 touches, 17 stoppages; never tuned on), registered as test set `qf2_w2`. Unlabelled sets are skipped.
  - On it, the 12-frame merge raises real touches 65.6% -> 78.0% and F1 0.691 -> 0.732, and moves completion from 50.4% to 59.6% (labels 81.8%). Touches found go 73.1% -> 69.0% and passes found 33.3% -> 26.3%: passes need both touches, and the 70% pass bar needs about 84% of touches found, above the 77% candidate ceiling.
  - Rescored with the merge, phase2j still trails phase2i on QF-2 05:00-10:00 (F1 0.693 vs 0.714).
  - Cross-camera fusion variants did not change touches on QF-1 (within ±0.05 of the product), so fusion stays.
  - The labeller's hint now matches how all three packs were labelled: every touch counts, a player's next one too.
  - Pipeline code and defaults are unchanged.
- affected_areas: [[wiki/catalogs/benchmarks-and-gt]]
- decision_refs: none
- evidence: [touch_classifier.py](../../product_pipeline/src/product_pipeline/research/touch_classifier.py), [serve_touch_labeler.py](../../product_pipeline/src/product_pipeline/research/serve_touch_labeler.py), [ball-events-benchmark-v1.md](../../docs/agent-playbooks/ball-events-benchmark-v1.md)

## [2026-11-01] contact-touches | Touches from ball contact beat the proximity rule on QF-1's labelled touches (research)

- change_type: `benchmark`
- summary: First scores against real touch labels: adityanair tap-labelled two 5-minute QF-1 windows (w1 124 touches, w2 95). The pipeline's touches, which start whenever a player is closest to the ball, do poorly against them. Over both windows they find 59% of real touches, 39% of them are real, 64% go to the right team, and completion reads 25% against 76% labelled. In w1, the ball was visible for 40 of the 48 missed touches, and the wrong-team touches are short flickers next to opponents, so the touch rule is the problem, not the ball detector. New research prototype `contact_touches`: a touch is a velocity change of at least 2 m/s in the smoothed ball track with the nearest player within 2 m. Settings were tuned on w1 only. On the unseen w2, touches found go 56% -> 69%, real 32% -> 58%, right team 71% -> 82%, completion 19% -> 41% (labels 72%), and red-bib possession share 51.5% -> 46.0% (labels 35.5%). Round 2: keepers take the team that plays the ball just before and after them, and only players with a team or the keeper role are credited. This lifts completion to 51% / 57% (w1 / w2) and red-bib possession on w2 to 43.6%, at 2-4 points of touches found. Dead-ball detection was tried and left off: line crossings miss most stoppages on this caged pitch (the goal at 19:22 was only 0.15-0.5 m past the line), and a walking-pace rule trades recall for precision. Round 3 looked at the ball lost at missed touches: only 5 of 23 were balls the model never saw. Six were real detections that fusion rejected; putting fusion's 1,493 rejected frames back (projection clamp near the lines, velocity jitter) made touches worse, so it was not adopted. Twelve were the ball seen in patches at the feet, which a 15-frame gap fill bridges: touches found 83% / 68%, passes found 42% / 28%, at some precision and team. It still misses the proposed bar: passes found need touches found and real both near 90%, and the remaining limit is extra contacts, not ball tracking. Round 4 adds a second match: adityanair labelled QF-2 05:00-10:00 (191 touches, busier play). There, untuned, the contact rules beat the pipeline: touches found 43% -> 59%, real 61% -> 73%, right team 69% -> 91%, completion 30% -> 59% (labels 84%). New `touch_classifier`: a numpy logistic regression over generous contact candidates, trained on QF-1, threshold chosen on QF-1 only. On QF-2 it reaches touches found 72%, real 67%, passes found 27%, completion 52%. Only 77% of QF-2's touches have any contact candidate within 0.5 s (89-95% on QF-1): ball tracking in crowds caps this approach on busy play. The pipeline and its defaults are unchanged; the prototype runs offline from a run's ball and position timelines.
- affected_areas: [[wiki/catalogs/benchmarks-and-gt]]
- decision_refs: none
- evidence: [contact_touches.py](../../product_pipeline/src/product_pipeline/research/contact_touches.py), [test_contact_touches.py](../../product_pipeline/tests/test_contact_touches.py), [ball-events-benchmark-v1.md](../../docs/agent-playbooks/ball-events-benchmark-v1.md)

## [2026-10-31] touch-labels | Touch labelling pack, labeller and scorer for touches, passes and possession

- change_type: `benchmark`
- summary: Touches, possession and passing are withheld on every report (`analytics_low_confidence`), and nothing measured how wrong they are. On QF-1 the run finds the ball in 73% of frames, has a player holding it 37% of the match, rejects 461 of 807 pass candidates as implausible, and completes 26% of the 346 it keeps (107 with no team). New research tooling:
  - `build_touch_label_pack` cuts chosen windows of a finished run into side-by-side clips of both cameras, frame for frame. On QF-1 the best-matching source frame was the expected one on both cameras.
  - `serve_touch_labeler` is a local page where a person marks every touch while the clip plays at half speed: `1`/`2` for a team A/B touch, `x` for a stoppage. Pausing and clicking on the player is optional; it records who made the touch. It autosaves with a backup and snapshots, and serves the clip with byte ranges so it can be scrubbed. On narrow screens the marks list sits under the video.
  - `evaluate_touch_labels` scores any run over the same videos: touch recall/precision (one-to-one in time, 15 frames), right player (clicked touches only: the click is resolved to the run's person box and global id), team (A/B paired the way more touches agree), passes and turnovers (consecutive touches without a stoppage, matched at both ends), possession share (holds capped at 10 s), and checks a proposed bar (not yet decided).
  - The QF-1 pack has two windows (03:00-08:00, 16:00-21:00), stored locally in `data_output/ball_events_gt/qf1_touches_v1`. It is unlabelled, so no accuracy numbers are claimed.
  - No pipeline code or defaults change.
- affected_areas: [[wiki/catalogs/benchmarks-and-gt]]
- decision_refs: none
- evidence: [build_touch_label_pack.py](../../product_pipeline/src/product_pipeline/research/build_touch_label_pack.py), [serve_touch_labeler.py](../../product_pipeline/src/product_pipeline/research/serve_touch_labeler.py), [evaluate_touch_labels.py](../../product_pipeline/src/product_pipeline/research/evaluate_touch_labels.py), [test_touch_labels.py](../../product_pipeline/tests/test_touch_labels.py), [ball-events-benchmark-v1.md](../../docs/agent-playbooks/ball-events-benchmark-v1.md)
## [2026-11-03] app-ball-views | Who had the ball 5 minutes at a time, and your own ball stats held back slot by slot

- change_type: `product`
- summary: Option A, chosen by adityanair: personal ball stats stay dark until each passes its own check.
  - The bundle carries `possession.segments` (the call 5 minutes at a time, from `post_game_report/0.8.0`) and each player's `tackles` (won, lost).
  - Go deeper has a new "The ball" section with a strip: one block per stretch, in the kit colour of the team that had more, grey when even, open where the ball was barely in play. Never by how much.
  - My Game has a "You on the ball" card with a slot each for touches, passes and tackles. Each reads "Held back" until the report lights it, then "about N" when estimated. It replaces the single held-back note.
  - Go deeper's "Still in the dark" list names touches, passing, tackles and "How much possession" with their own reasons.
- affected_areas: [[wiki/core/canonical-two-camera-pipeline]]
- decision_refs: none
- evidence: [BallStrip.tsx](../../player-app/src/components/BallStrip.tsx), [trust.ts](../../player-app/src/data/trust.ts), [app_bundle.py](../../product_pipeline/src/product_pipeline/app_bundle.py)

## [2026-11-03] app-ball-stats | The player app shows who had more of the ball

- change_type: `product`
- summary: The match bundle now carries the report's team possession (`possession`: status, the call, and the shares only when the report has them).
  - My Game shows "The ball", soft-lit: "Your team had more of the ball", "<other team> had more of the ball" or "The ball was shared about evenly", with no percentage while only the call is validated (`post_game_report/0.7.0`, ADR-0011).
  - Your touches and passes stay held back, with one line saying so; "How sure are we?" explains it.
  - Bundles from older reports have no `possession` and show the held-back note as before.
- affected_areas: [[wiki/core/canonical-two-camera-pipeline]]
- decision_refs: none
- evidence: [app_bundle.py](../../product_pipeline/src/product_pipeline/app_bundle.py), [trust.ts](../../player-app/src/data/trust.ts), [Numbers.tsx](../../player-app/src/components/game/Numbers.tsx)

## [2026-10-31] app-publish | A finished cloud match goes into the player app by itself, with no deploy (QF-1 published locally in 105 s, 2.9 GB)

- change_type: `pipeline`
- summary: Track C of the Pro Kick pilot plan. Until now a match reached the app only through the Mac: `export_match_bundle.py` into `public/data/`, an entry in the compiled `matches.json` and a `deploy` typed by hand. Now the live finish ends by publishing (`app_publish.publish_finish`, after the outputs are in S3): it builds the bundle with the same builder, moved into the pipeline (`app_bundle.py`; the worker image only has `product_pipeline/`), and writes it with the slices' app footage to an R2 bucket the app binds as `MATCHES`, under `matches/<match>/runs/<run>/`, then `catalog/<match>.json` last. The app reads its list from `/api/matches` at start (shipped matches, then published ones; `edge/store.ts`), serves the files from `/store/` with byte ranges straight from R2, and opens on the match you claimed, else the one a `?match=<id>` link named, else the newest published one; a claim only counts in its own match (before, a claim of `p8` would have carried over to `p8` of whatever match was main). `<match>` = `app_match_id(ground, match)`, the id the tag store files taps under, so a re-run with tags (`player_tags refinish`, whose job keeps the app block) publishes a new run of the same match and claims follow tags. Only for grounds whose registry entry records consent (`app: {publish: true, consent: ...}`; `ground_ingest.app_settings` refuses publish without consent), standing in for the per-upload "type deploy" consent prompt; without it the finish records `skipped`. Statuses are the run's own `post_game_report.json`, unchanged: the cloud path has no preview assumption (only the Mac export keeps `--assume-calibration-validated`). A failed publish never fails the finish (`job_status.json -> detail.app`); `product-app-publish publish --from-s3` retries, `unpublish` takes a match out. The R2 credentials are an SSM SecureString read by the machines' role (stack: `ssm:GetParameter` on `AppStoreParameter`). Shipped matches' orders became dates (19 Jan 2026 + game number) so published matches sort by when they were played. Timelines are read a frame at a time and frames grabbed between the ones cut: QF-1 (held-out validated outputs, AWS footage) published to a local folder store in 105 s at 2.9 GB peak (the finish itself peaks at 6.4 GB), 300 files / 1.04 GB, 18 claimable players, 239 tag moments, movement metrics directional and ball metrics withheld as in the report; the app lists it and opens Find yourself on it. Game 4 and Game 2 export byte-identically with the moved builder. Not done: R2 bucket, token, SSM parameter, stack update and consent (user), no AWS run, the whole-match (non-live) job path doesn't publish, and tags are still asked only in your first-claimed match.
- affected_areas: [[wiki/core/canonical-two-camera-pipeline]]
- decision_refs: none
- evidence: [publish](../../product_pipeline/src/product_pipeline/app_publish.py), [bundle builder](../../product_pipeline/src/product_pipeline/app_bundle.py), [finish](../../product_pipeline/src/product_pipeline/gpu/live_slices.py), [app store](../../player-app/edge/store.ts), [QF-1 run](../../evidence/benchmarks/app-publish-qf1-2026-10-31/README.md), [setup](../../docs/launch/skillytics-pro.md), [tests](../../product_pipeline/tests/test_app_publish.py)

## [2026-10-31] player-tags | Players tag themselves in the app, and their tags name the identities (QF-1 simulated: 0.66 -> 0.82)

- change_type: `pipeline`
- summary: Follow-up to identity-seeds, which nothing produced. In the player app, after "Yes, that's me" a player gets one moment from each of 5 stretches of the match (`player_tags.select_tag_moments`, written into the app bundle as `tag_moments.json` plus a crop per moment by `export_match_bundle.py`): the camera picture around the identity they claimed, a clear box on that identity's longest track, everyone in the crop outlined and the guess lit. They tap themselves (the guess or whoever is really them) or say they're not in it, which brings up to 2 back-ups from the same stretch; "Later" leaves it for a card on My Game (`/follow`). A tap is the pipeline's own box (camera, frame index, box), so it resolves to its track exactly. Answers stay on the phone and go to `PUT /api/tags/<match>` (Pages Function, `edge/tags.ts`): one `player_tags/1` file per player per match in R2 under a salted hash of the sign-in email, no photo, name or email; until the bucket and `TAGS_SALT` exist it answers 503 and the phone sends again on the next visit. `python -m product_pipeline.player_tags seeds` turns a match's files (folder or R2/S3 prefix) into `identity_seeds/1`, dropping a box two players both tagged and flagging players with few tags or tags within one half; `player_tags refinish` sends the live match's finish job again with the seeds (`live_slices.seeded_finish_job`: same slices and videos, no GPU, outputs under `<job id>_tags_<stamp>`, dry run unless `--send`). A run renumbers everyone, so the bundle carries `identity.run` and `identity.tagged` (tag store id -> key): a tagged player's claim follows their tags to their new key, an untagged claim from another run is dropped and the player finds themselves again. Proof on QF-1 (the AWS bundle, `run_game --reuse-detections-from`, break at 725 s; `research/simulate_player_tag_taps.py` plays the flow from the labels: each player claims their main identity of the first run and answers every moment truthfully, boxes known by their labelled track): all 18 players tapping gave 66 tags in 102 moments (61 our guess, 5 someone else in the crop, 36 not there; 9 players reached 5, because where a player's identity is someone else for a whole stretch its moments there aren't them), and the finish went from 0.66 to 0.82 on crops not on a tapped track (black/white 0.49 -> 0.75, red bibs 0.82 -> 0.87, main-id share 0.68 -> 0.81, players with a stats row holding at least 75% of their sightings 8 -> 12); tallest-box moments instead of longest-track gave 0.80, moments only at the label pack's frames (as the offline study) 0.82. The first run on all labels is 0.68, the offline 5 labelled tags per player 0.85. Half the roster tapping (two draws) helps them and costs the others: overall 0.68 -> 0.71 and 0.67 -> 0.68, tapping players 0.59 -> 0.70 and 0.71 -> 0.77, the rest 0.75 -> 0.72 and 0.64 -> 0.58, players with a stats row holding at least 75% of their sightings 8 -> 7 and 6 (an untagged look-alike's tracks near a tagged player's appearance are named after them). One match, simulated players, thresholds from identity-seeds; no player has tapped yet, nothing deployed, no R2 bucket, no cloud run.
- affected_areas: [[wiki/core/canonical-two-camera-pipeline]], [[wiki/catalogs/benchmarks-and-gt]]
- decision_refs: none
- evidence: [player tags](../../product_pipeline/src/product_pipeline/player_tags.py), [finish again](../../product_pipeline/src/product_pipeline/gpu/live_slices.py), [simulation](../../product_pipeline/src/product_pipeline/research/simulate_player_tag_taps.py), [QF-1 results](../../evidence/benchmarks/player-tags-qf1-2026-10-31/results.json), [app](../../player-app/README.md), [setup](../../docs/launch/skillytics-pro.md), [tests](../../product_pipeline/tests/test_player_tags.py)
## [2026-10-31] identity-seeds-partial-roster | Player tags no longer cost the players who did not tag

- change_type: `pipeline`
- summary: With `--identity-seeds`, when 9 of QF-1's 18 players tapped, the others lost (0.75 -> 0.72 and 0.64 -> 0.58 over two draws) because a track in a cluster not mostly one player's was named after the nearest tagged player within 0.2, and a cluster could be named a player whole from proximity alone: an untagged player has no prototype, so a tagged look-alike took their tracks (draw 0: 403 untagged players' labelled crops named a tagger against 221 named right; nearly all in clusters holding no tag of that player). Comparing each track with its own cluster's mean, guarding only tagless clusters, and margins on either each cost the all-18 result (0.79-0.80 at the margins that kept the others flat), since a tagless fragment of a tagged player looks as much like its cluster as like them. New `seed_together_min` (0.5): a cluster holding no tag that is on camera with a tagged player (their records in clusters holding their tag) at least half as often as chance is someone else, so it is not named that player whole and a track goes to them only when closer to them than to the rest of its cluster; a fragment is never on camera with its player, so fragments still join. Full `run_game` runs, QF-1 AWS bundle, break 725, scored on untagged crops: 9 of 18, draw 0, 0.675 -> 0.735 (was 0.708; tagging 0.59 -> 0.72, others 0.751 -> 0.749, was 0.716; stats rows 8 -> 8, was 7); draw 1 0.672 -> 0.716 (was 0.676; tagging 0.705 -> 0.793, others 0.637 -> 0.634, was 0.577; others' stats rows 3 -> 3, was 2); all 18 tapping 0.657 -> 0.819 (was 0.815; tallest-box taps 0.798, unchanged; pack frames 0.821 -> 0.822). The others' net change is -2 labelled crops of 744 / 678 (was -26 / -41). Threshold 0.25-0.75 give the same scores; one match. Not fixed: tagged p14 falls 0.63 -> 0.41 in both versions (their tags share a cluster with p05's). Without tags: output identical.
- affected_areas: [[wiki/core/canonical-two-camera-pipeline]], [[wiki/catalogs/benchmarks-and-gt]]
- decision_refs: none
- evidence: [study](../../evidence/benchmarks/identity-seeds-partial-roster-2026-10-31/), [identity](../../product_pipeline/src/product_pipeline/associate_global_reid.py), [tests](../../product_pipeline/tests/test_associate_global_reid.py), [README](../../product_pipeline/README.md)
## [2026-10-31] corrected-pose-apply | A run whose camera moved projects with the corrected pose when it qualifies, and counts its held-out evidence

- change_type: `calibration`
- summary: The per-run pose check (per-run-pose-check) withdrew the held-out evidence whenever a camera had moved, even when the gate's corrected pose qualifies under `corrected_pose_inheritance/1.0.0` (ADR-0008), because the run kept projecting with the reference pose. Now (`run_pose_check/1.1.0`) when every camera is `unchanged` or `corrected` and qualifying (steady within the game, spread p90 <= 0.25 m; correction <= 2 m), and the run's lens model (fisheye K, D, P) is the ground's for every corrected camera, `run_game` projects with the gate's game calibration (the reference re-aimed by the measured rotation, `pose_inheritance` recorded) and the evidence counts. Players, the ball and its pitch mask, and the projection-support region all use it. `run_game` resolves its projection config and lens transforms from the given calibration before the check (the stem check, the adjacent `camera_intrinsics.json` and the declared mode depend on that path). The record says `projection: given|corrected`, with the sha256 of `pose_check/game_calibration.yaml` when corrected; `inputs.calibration_points` stays the given file. A run given a corrected game calibration binds to its ground (re-aimed points and `pose_inheritance` masked) and counts only if this run's cameras qualify and each given pose is within 0.25 m (p90) of the pose the run measures; it projects with the file it was given. Team-identification reruns re-solve the file the run projected with, checked against its sha. Everything else fails closed as before. Live matches need no slice change: the finish re-projects the ball from saved pixels (infra log, finish-corrected-pose). Real corrected-and-qualifying footage, the 10 Oct practice (33 min, 17 windows) against Marking-3: both cameras `corrected` (`cam0` creeps 0.03 -> 0.44 m p90 over the session, spread 0.24 m; `cam1` up to 0.28 m, spread 0.19 m); before, `in_sample_only`; now `passed`, `projection: corrected`, `held_out_validated`. Measured against each window's own pose (p90 at the support points), the corrected pose cuts the worst window from 0.44 to 0.23 m (`cam0`) and 0.28 to 0.19 m (`cam1`), the mean from 0.24 to 0.13 m and 0.10 to 0.09 m; one pose per game is worse than the reference in the early windows (5/17 and 9/17, by up to 0.21 m on `cam0` at kick-off where the reference fits best). Check time 48.7 s on the Mac. PR #44's runs are unchanged (`run_game` from the AWS finish bundles, same settings): QF-1 `passed`, both cameras unchanged, `projection: given`, `held_out_validated`; QF-2 `failed` (`cam1` corrected 0.57 m, spread p90 0.35 m does not qualify), `projection: given`, `in_sample_only`; for both, all eleven projected outputs (detections, ball tracks and timeline, field positions, field maps, global tracks, player metrics, game analytics) are byte-identical to PR #44's. The gate's game calibration is now written without YAML anchors.
- affected_areas: [[wiki/core/calibration]], [[wiki/core/canonical-two-camera-pipeline]]
- decision_refs: [[wiki/audit/decisions/ADR-0008-per-game-pose-check-and-corrected-pose-inheritance]]
- evidence: [gate doc](../../product_pipeline/calibration/GROUND_REGISTRY_AND_DRIFT_GATE.md), [pose check](../../product_pipeline/src/product_pipeline/calibration_pose_check.py), [run_game](../../product_pipeline/src/product_pipeline/run_game.py), [tests](../../product_pipeline/tests/test_calibration_pose_check.py), [rerun test](../../product_pipeline/tests/test_rerun_team_identification.py); run outputs (local, not in git): `output/corrected_pose_apply_2026_10_31/{qf1,qf2,practice}`

## [2026-10-31] per-run-pose-check | Every run checks its own camera pose before it counts a calibration's held-out evidence

- change_type: `calibration`
- summary: Until now `run_game` and the cloud jobs took any calibration at its word: given `calibration_qf_era_heldout.yaml`, QF-2 would have read `held_out_validated` although its left camera creeps within the match (qf-era-heldout-calibration). Now, whenever a calibration claims held-out evidence, `run_game` runs the drift gate (`calibration_drift_gate`, ADR-0008, 2-min windows) on its own two videos before solving it (`calibration_pose_check`). The run's ground is the `calibration/grounds/` entry whose `reference_calibration` is this calibration (same content, a gate's `pose_check` block aside: a cloud job's byte copy and the gate's own game calibration for an unchanged game both bind); no entry or two fail closed. The evidence counts only when both cameras are `unchanged`; otherwise (moved, not verified, gate error) `held_out_validation` becomes `unavailable` with the reason and the reference block kept, so the run reads `in_sample_only` and metres-based metrics stay withheld. Projection is unchanged: a `corrected` camera does not count even when its corrected pose would inherit under `corrected_pose_inheritance/1.0.0`, because the run does not project with that pose (applying it is a follow-up: live slices project the ball before the match ends). The run writes `pose_check/` (report, game calibration, overlays) and `distance_quality.calibration_pose_check`; team-identification reruns keep the run's record, only for the same file. Calibrations with no held-out claim are not checked. Results, `run_game` from the AWS finish bundles with the `qf1-fisheye` tuple and the held-out calibration swapped in (production finish settings): QF-1 `held_out_validated` (both cameras unchanged, shift p90 0.09 / 0.21 m, 13 windows; the same numbers as the manual gate); QF-2 `in_sample_only` (`cam0` unchanged 0.12 m; `cam1` corrected, shift p90 up to 0.57 m, within-game spread p90 0.35 m > 0.25 m, so its corrected pose would not inherit either; 12 windows, the same numbers as the manual gate); the Marking-3 clip with its own calibration `held_out_validated` (unchanged, 0.0002 / 0.0004 m; detections mocked, the verdict is made before detection). Cost: the check reads 9 frames per 2-min window per camera: on the Mac (Apple M5) 35.3 s of a 363 s `run_game` on QF-1 (24.4 min, about 10%) and 33.6 s of 331 s on QF-2, 88.5 CPU-s (about 2.5 cores busy), 0.96 GB; the run's peak (5.98 GB) is unchanged because the check runs before the heavy stages. It grows with match length (about 1.5 min for 60 min on the Mac). The finish machine (r7i.xlarge, 4 vCPUs) was not measured: estimated 1-2 min per 24-min match, 2.5-5 min per 60 min (macOS OpenCV ignores a thread cap, so 4 vCPUs could not be imitated).
- affected_areas: [[wiki/core/calibration]], [[wiki/core/canonical-two-camera-pipeline]]
- decision_refs: [[wiki/audit/decisions/ADR-0008-per-game-pose-check-and-corrected-pose-inheritance]]
- evidence: [gate doc](../../product_pipeline/calibration/GROUND_REGISTRY_AND_DRIFT_GATE.md), [pose check](../../product_pipeline/src/product_pipeline/calibration_pose_check.py), [run_game](../../product_pipeline/src/product_pipeline/run_game.py), [tests](../../product_pipeline/tests/test_calibration_pose_check.py), [QF-era record](../../product_pipeline/calibration/QF_ERA_HELDOUT_VALIDATION_2026_10_31.md); run outputs (local, not in git): `output/run_pose_check_2026_10_31/{qf1,qf2,marking3}`
## [2026-10-31] worker-idle-exit | `job_worker` can exit once it has had no message for a while

- change_type: `infra`
- summary: `job_worker --exit-when-idle-seconds N` (default 0: never) returns with status 0 once no message has come for N seconds, counted from the end of the last job rather than its start. The autoscaled slice workers run it with 600 and then switch themselves off (infra log, cloud-autoscale). A job's handling, its message, its status files and the outputs are unchanged, and without the option the loop runs as before. Checked with a fake queue and clock.
- affected_areas: [[wiki/core/api-and-worker-flow]]
- decision_refs: none
- evidence: [worker](../../product_pipeline/src/product_pipeline/job_worker.py), [tests](../../product_pipeline/tests/test_cloud_autoscale.py)

## [2026-11-01] phase2j-verdict | phase2j ball weights not promoted: more ball, no more touches

- change_type: `benchmark`
- summary: phase2j (phase2i's dataset plus 166 crowded boxes, trained on a Colab T4 with phase2i's call) against phase2i on the six labelled touch windows, the same clips, code and GPU.
  - On QF-2 (held out), the fused ball goes 68.5% -> 77.8% of frames and 76.7% -> 84.8% near labelled touches. The right camera is largely freed from a spare ball behind the goal line (kept frames 1,745 -> 5,648).
  - But the touch classifier finds 70.7% against 71.7%, real touches fall 67.8% -> 61.9%, and passes found stay at 26%.
  - Rescored with the 12-frame merge, F1 is 0.693 against 0.714.
  - It fails all three measured rules of the decision fixed before the run (candidate ceiling at least 85%, touches found up 5 points, real down at most 3). phase2i stays.
- affected_areas: [[wiki/core/ball-tracker-and-game-analytics]], [[wiki/catalogs/benchmarks-and-gt]]
- decision_refs: none
- evidence: [BALL_PHASE2J_HELDOUT_TEST_2026_11.md](../../product_pipeline/BALL_PHASE2J_HELDOUT_TEST_2026_11.md)

## [2026-11-01] ball-window-test | Held-out test of ball weights: same clips, same code, same GPU, then a Mac re-run

- change_type: `benchmark`
- summary: New `research/ball_window_test`, to judge phase2j against phase2i on the labelled touch windows, from which no training data came.
  - `pack` cuts each camera's window with 10 s of pre-roll, starting on a keyframe. It uses stream copy, so the clips keep the source's pixels: checked frame-exact at frame 0 and 5,000 on two clips. It also copies each match's calibration and writes a plan.
  - `run`, on a GPU, calls `run_ball_tracking_single_camera` as `run_game` does: same calibration, transforms, promoted config and compute profile. The clip's first frame is declared, so frames keep the match's numbers. Each clip runs with every weights file before the next clip, decision match first, and finished results are skipped on a rerun.
  - `splice` copies a match bundle and swaps in the window frames of a result, so `run_game --reuse-detections-from` re-runs post-filter and fusion.
  - Dry run on the Mac: 40 QF-2 frames came back with match frame numbers. At frame 8701 the ball was within 0.2 px of the AWS run; confidence differed between full and half precision, which is why both weights run on one GPU.
  - Package: QF-1 03:00-08:00 and 16:00-21:00, QF-2 05:00-10:00, six clips of about 275 MB each, in `data_output/ball_track_v2_gt/phase2j_test_colab`.
- affected_areas: [[wiki/catalogs/benchmarks-and-gt]]
- decision_refs: none
- evidence: [ball_window_test.py](../../product_pipeline/src/product_pipeline/research/ball_window_test.py), [tests](../../product_pipeline/tests/test_ball_window_test.py)

## [2026-11-01] phase2j-dataset | Ball detector training set phase2j (phase2i + 166 crowded balls) and a training script with phase2i's call

- change_type: `benchmark`
- summary: adityanair labelled the crowded pack: 166 balls boxed (33 partial slivers where only part is visible) and 408 fully hidden.
  - New `build_ball_phase2j_dataset` copies phase2i's dataset unchanged and adds each box as a 960x960 crop. Crops are placed (seeded) so that no resting spot from the tracker's static-object filter falls inside them. When that is impossible (39 crops, 69 spots: spare balls by the fence and junk alike), the spots are inpainted out, so the crop teaches neither "ignore this ball" nor "this junk is a ball". A spot on the labelled ball itself is kept.
  - 16 crops (10 of 69 gaps, split by gap) go to valid. Totals: train 1,757 images / 1,394 boxes, valid 195 / 157.
  - New `train_ball_rfdetr` repeats phase2i's notebook call exactly (Colab Tesla T4, rfdetr 1.4.3: `RFDETRBase(pretrain_weights=phase1_hardneg20_best_ema, num_classes=1)`, `train(epochs=6, batch_size=1, grad_accum_steps=8, lr=2e-5, resolution=728)`).
  - A 1-epoch probe on this Mac's M5 GPU (`mps`) works at about 2.3 s per image, against 0.58 s on a T4. A full phase2j run would take about 7 h here or about 1.7 h on a T4.
  - Nothing trained yet. The dataset and a Colab notebook are local (`data_output/ball_track_v2_gt/phase2j_colab`).
- affected_areas: [[wiki/catalogs/benchmarks-and-gt]]
- decision_refs: none
- evidence: [build_ball_phase2j_dataset.py](../../product_pipeline/src/product_pipeline/research/build_ball_phase2j_dataset.py), [train_ball_rfdetr.py](../../product_pipeline/src/product_pipeline/research/train_ball_rfdetr.py), [tests](../../product_pipeline/tests/test_build_ball_phase2j_dataset.py)

## [2026-11-01] crowded-ball-pack | Ball labelling pack of crowded ball-lost moments, with a last-seen hint and zoom

- change_type: `benchmark`
- summary: On labelled touches, most of the ball the tracker loses is lost among players: about a quarter of QF-2's touches leave no contact in the ball track. This adds the material for retraining the ball detector on those moments.
  - New `build_crowded_ball_pack`: in each camera's own post-filtered ball track, it finds gaps of 5-90 frames that start right after a detection with at least 2 players within 2 m. Held-out touch windows (plus 5 s either side) are excluded. It samples up to 3 frames per gap and writes them with a `hard_mining_manifest.json`. Each frame carries `hint_px`, where that camera last saw the ball.
  - `serve_ball_hard_mining_labeler` now draws a dashed circle at `hint_px` and zooms 4x around it with `z`. Its canvas follows its container on narrow screens. Labels keep their format, and `export_ball_training_coco` exports them unchanged (checked on a test label).
  - Pack built locally from QF-1 and QF-2: `data_output/ball_track_v2_gt/ball_crowded_mining_v1`, 574 frames from 223 crowded gaps (QF-1 left 147, right 183; QF-2 left 190, right 54). It is unlabelled.
  - No pipeline code or defaults change.
- affected_areas: [[wiki/catalogs/benchmarks-and-gt]]
- decision_refs: none
- evidence: [build_crowded_ball_pack.py](../../product_pipeline/src/product_pipeline/research/build_crowded_ball_pack.py), [serve_ball_hard_mining_labeler.py](../../product_pipeline/src/product_pipeline/research/serve_ball_hard_mining_labeler.py), [tests](../../product_pipeline/tests/test_build_crowded_ball_pack.py)

## [2026-10-31] qf1-heldout-profile | QF-1 runs with the held-out QF-era calibration (`--profile qf1-heldout`); QF-2 and Game 2 do not

- change_type: `calibration`
- summary: New launch profile `qf1-heldout`: the `qf1-fisheye` tuple (QF-era lens file, fisheye, balance 0.0, `left_video` = the `cam0` file) with `calibration_qf_era_heldout.yaml` (qf-era-heldout-calibration) in place of the all-clicks fit, so a QF-1 run reads `held_out_validated` and its physical metrics can leave withheld. Neither `run_game` nor the cloud jobs run the drift gate, so a calibration is trusted for every match it is given; the held-out evidence carries over to QF-1 only (QF-2's left camera creeps within the match, Game 2 was never checked), so `qf1-fisheye` is unchanged and stays the profile for QF-2 and Game 2 (in_sample_only, metrics withheld). The untracked AWS pilot ground entry (`output/aws_pilot/ground_prokick-qf.yaml`) now names the held-out calibration by its repo path, with a note that it is for QF-1 only; it takes effect at the next `1_setup.sh`, from a checkout whose code includes PR #41 (the evidence images resolve against the code's own root). Checked: the launcher dry-run passes the held-out calibration with the same lens tuple; `publish_ground` against a stub S3 picks up the held-out file.
- affected_areas: [[wiki/core/calibration]]
- decision_refs: none
- evidence: [profile](../../product_pipeline/configs/profiles/qf1-heldout.yaml), [record](../../product_pipeline/calibration/QF_ERA_HELDOUT_VALIDATION_2026_10_31.md), [profiles README](../../product_pipeline/configs/profiles/README.md), [tests](../../product_pipeline/tests/test_qf_era_heldout_calibration.py)

## [2026-10-31] qf-era-heldout-calibration | QF-era Pro Kick calibration with held-out evidence; QF-1 inherits it, QF-2 does not

- change_type: `calibration`
- summary: Added `calibration_qf_era_heldout.yaml`, the lens-fixed camera model of qf-era-camera-model-calibration fitted to the QF-1 line clicks (far touchline, near touchline, halfway) and one full point per camera, the goal-post base at the camera's own goal nearer the cameras (W = 15.625 m); the other four full points per camera are held out of the fit. Held out: `cam0` (right half) n=4 mean `0.359m` / max `0.604m`, `cam1` (left half) n=4 mean `0.309m` / max `0.368m`; fits start from the Marking-3 pose and the January pose gives the same answer, so no withheld point enters through the starting values; decision `pass` (adityanair, 2026-10-31, after reviewing the two evidence images). At the clicks this fit differs from the all-clicks fit by 0.15 / 0.37 m (`cam0`, median / p90) and 0.07 / 0.10 m (`cam1`). No line was clicked along a goal line, so folds that keep the camera's own far corner or the halfway point on the far touchline leave camera height and tilt free (held-out means 2.2-172 m); this is an identifiability limit of the click set, recorded with every fold in `heldout_report.json`; the shipped fold was chosen after the table was seen and the far-post fold passes too. Also adds the ground entry `grounds/prokick_qf_era.yaml` with QF-1 reference frames. Drift gate over each whole match against this pose: QF-1 both cameras unchanged (shift p90 <= 0.09 / 0.21 m), so it inherits the validation; QF-2 `cam1` corrected from 0.57 m at kick-off to 0.13 m by the end (inlier ratio 0.92-0.95, a real camera creep), within-game spread p90 0.35 m > 0.25 m, so QF-2 stays unvalidated under `corrected_pose_inheritance/1.0.0`. QF-1 re-run from its AWS bundle with the gate's game calibration: calibration `held_out_validated`; heatmap, distance, work rate, sustained speed, speed zones and physical efforts move from withheld to directional (match-mode readiness gates presence/max gap/teleports, projection support 76.6% < 80%, speed clamps and per-player coverage keep them from available); touches, possession and passing stay withheld for ball confidence; identity 0.66 -> 0.69, total distance +0.2%. Limitations: one frame of one session (interpolation within the pose), one full point in each fit, `cam1`'s near band checked by line clicks only. No runtime default or profile references the new file yet: `qf1-fisheye` still uses `calibration_qf_era_camera_model.yaml`.
- affected_areas: [[wiki/core/calibration]], [[wiki/research/calibration-evolution]]
- decision_refs: none
- evidence: [record](../../product_pipeline/calibration/QF_ERA_HELDOUT_VALIDATION_2026_10_31.md), [calibration](../../product_pipeline/calibration/calibration_qf_era_heldout.yaml), [cam0 held-out image](../../product_pipeline/calibration/evidence/qf_era_heldout/qf1_cam0_heldout.jpg), [cam1 held-out image](../../product_pipeline/calibration/evidence/qf_era_heldout/qf1_cam1_heldout.jpg), [report](../../product_pipeline/calibration/evidence/qf_era_heldout/heldout_report.json), [ground entry](../../product_pipeline/calibration/grounds/prokick_qf_era.yaml), [script](../../scripts/validate_qf_era_calibration_heldout.py), [tests](../../product_pipeline/tests/test_qf_era_heldout_calibration.py)

## [2026-10-30] auto-team-seeds | Teams can be identified without a person (`--team-seeds auto`)

- change_type: `pipeline`
- summary: Cloud match runs skipped team identification (a person had to pick seeds), so no player was "confirmed" and the report withheld every metric for it. `--team-seeds auto` splits the core outfield players' kit features in two (weighted 2-means, keepers left out; refused when the halves are closer than 0.1 or one has under 3 players), seeds each team with its most typical members and runs the seeded method; an inferred player whose kit is further from its team than max(0.04, 3x the team's seed spread) gets no team (a referee in a near-team kit). The ingest keeps team identification on for a ground with `"team_seeds": "auto"` (the pilot's `prokick-qf` now has it). Found on the way: over a whole match the keeper test (elected to a goal slot for 90 frames) marked 20 of QF-1's 23 core identities as goalkeepers; an identity is now a keeper only when elected for at least half the frames it was seen (QF-1 keepers 0.74 and 0.85, outfield 0.10 or less). QF-1 against the labels: 93% of outfield sightings get a team, 97.9% right (red bibs 96.6%, black/white 99.3%), referee none (0 of 142), keepers goalkeeper, 19 confirmed players. QF-2 checked by eye: all 18 team-labelled identities in the right kit, the fluorescent referee none, 18 confirmed players; 4 player identities left without a team. The reports now withhold metrics only for calibration accuracy (and low ball confidence for touches). The QF-1 referee cleared the kit gate narrowly (0.050 against 0.040). Mac only, from the AWS bundles.
- affected_areas: [[wiki/core/team-identification]], [[wiki/core/canonical-two-camera-pipeline]]
- decision_refs: none
- evidence: [team identification](../../product_pipeline/src/product_pipeline/team_detection.py), [README](../../product_pipeline/README.md)

## [2026-10-30] ground-auto-halftime | A ground can turn on automatic half-time for its live finishes

- change_type: `pipeline`
- summary: The live finish took half-time only from a match's job input, which nothing fills. It now also reads `period_breaks_s` from the job's settings, which come from the ground profile (`publish-ground --settings-json`), so a ground where teams change ends can set `"period_breaks_s": "auto"` once. The pilot's `prokick-qf` profile does (`deploy/aws/pilot/1_setup.sh`), for the QF-2 run. Slices ignore the setting (job_worker maps only known settings to run_game). A match's own `period_breaks_s` input still wins. Tested with fakes on the Mac; not run on AWS yet.
- affected_areas: [[wiki/core/canonical-two-camera-pipeline]]
- decision_refs: none
- evidence: [live finish](../../product_pipeline/src/product_pipeline/gpu/live_slices.py), [pilot setup](../../deploy/aws/pilot/1_setup.sh)

## [2026-10-30] finish-memory | The live finish peaks at 6.4 GB instead of 16.2 GB on QF-1, with the same outputs

- change_type: `pipeline`
- summary: Found by the first AWS run: QF-1's finish job (24.4 min) ran out of memory on a g4dn.xlarge (16 GB) and needed 15.6 GB on the Mac. Profiled on the Mac per stage (`deploy/aws/pilot/profile_finish.py`, physical footprint sampled every 0.2 s): the peak, 16.21 GB, came from writing the outputs with `json.dumps(indent=2)`, which holds every piece of the text before joining (writing the 1.4 GB global timeline took 10.8 to 16.2 GB), on top of 9.3 GB held, of which 2.37 GB were the identity features (a memory-mapped store copied into memory by reordering it to the order it already had) and 1.7 GB four derived timelines kept to the end of the run. Now `report_export` writes each output as it is encoded (the same encoder, so the same bytes) and the field positions as they are derived, `FeatureStore` keeps an already-ordered store memory-mapped, and `run_game` counts the debug view when it is made and frees the metrics' view and the bridged and smoothed render timelines after their last use. QF-1: peak 6.42 GB, joining the slices 3.63 GB (was 6.19), same run time (316 s of run_game on the Mac). 28 of 30 output files byte-identical; `run_manifest.json` and `post_game_report.json` differ only in `created_at_utc`, timings and the code's location; the joined bundle, identity tables included, byte-identical. On QF-1's first 4 and 8 slices the peak is 2.43 and 5.25 GB: about 0.28 GB per minute of match, so about 16 GB for a 60-min match (about 40 GB before). The finish also runs with the standard compute profile now (it runs no model), recorded in its run manifest.
- affected_areas: [[wiki/core/canonical-two-camera-pipeline]]
- decision_refs: none
- evidence: [profiles and comparisons](../../evidence/benchmarks/finish-memory-2026-10-30/), [pilot README, "Finish memory"](../../deploy/aws/pilot/README.md), [writer](../../product_pipeline/src/product_pipeline/report_export.py), [feature store](../../product_pipeline/src/product_pipeline/gpu/identity_features.py), [tests](../../product_pipeline/tests/test_field_positions_export.py)

## [2026-10-30] identity-seeds | Player tags can name the identities (opt-in `--identity-seeds`)

- change_type: `pipeline`
- summary: Study of the look-alike black/white kit on the QF-1 labels (0.55 against 0.84 for red bibs, with the half-time cut): the tracker's fragments are clean (1 of 187 labelled black/white crops off) and OSNet separates those players nearly as well as the red bibs (nearest true player mean right for 93% of fragments, 96% for red bibs); 197 of 227 mixed black/white crops come from the greedy merge chaining two players' clusters within a half. Tried and rejected: tighter per-link appearance limits (0.2: overall 0.67, black/white 0.49), a cluster-mean gate (0.2: black/white 0.56 but red bibs 0.84 -> 0.72), a long-gap cluster re-join (no black/white change). New: `run_game --identity-seeds TAGS.json` (schema `identity_seeds/1`; the live finish reads `identity_seeds_s3_uri`) names identities after a few tagged boxes per player: tags resolve to person tracks by IoU, a player's appearance is the mean of their tagged tracks, a cluster mostly one player's is named member by member (kept within 0.35, moved to a player 0.06 closer and within 0.2), other fragments only within 0.2, and a player is never on one camera twice at once. QF-1 scored on untagged crops, break at 725 s: 5 tags per player spread over the match 0.68 -> 0.85 (draws 0.82-0.87; black/white 0.55 -> 0.81, red bibs 0.84 -> 0.89), 3 tags 0.78; players with a stats row holding at least 75% of their sightings 6 -> 9-14. Tags from only the first minutes do much worse offline (0.60-0.64). Thresholds chosen on QF-1; one match. Without tags: output identical. Mac only; no app or ground sends tags yet.
- affected_areas: [[wiki/core/canonical-two-camera-pipeline]], [[wiki/catalogs/benchmarks-and-gt]]
- decision_refs: none
- evidence: [identity](../../product_pipeline/src/product_pipeline/associate_global_reid.py), [README](../../product_pipeline/README.md)

## [2026-10-30] halftime-auto | Half-time can be found from the footage (opt-in `--period-breaks auto`)

- change_type: `pipeline`
- summary: Follow-up to halftime-identity, which needed the break given by hand. `period_breaks_s: auto` (`run_game --period-breaks auto`; the live finish passes `"auto"` from the job input) scores each moment for an end change: the mean OSNet appearance in each goal area over 4 minutes before and after it, cos(left before, right after) + cos(right before, left after) - cos(left before, left after) - cos(right before, right after). Within a half the score sits near -0.2; above 0 the cut goes to the slowest minute within two minutes of the best moment. QF-1: +0.08 at 11:20, cut at 12:20, inside the real break (about 11:10-13:00); identity accuracy 0.66 (0.52 before, 0.68 with the break given by hand; cuts at 680/725/740 s gave 0.67/0.68/0.66), players with a stats row holding at least 75% of their sightings 3 -> 6. QF-1's first 10 minutes alone (no break): at most -0.22, nothing cut, identical output. About 1 s per match. Checked on one match only, finds at most one break and needs 4 minutes of play on each side, so it is opt-in; no ground or job sets it yet. Mac only, no cloud run.
- affected_areas: [[wiki/core/canonical-two-camera-pipeline]], [[wiki/catalogs/benchmarks-and-gt]]
- decision_refs: none
- evidence: [identity](../../product_pipeline/src/product_pipeline/associate_global_reid.py), [README](../../product_pipeline/README.md)

## [2026-10-30] halftime-identity | ReID identities are no longer re-dealt at half-time when the break is given

- change_type: `pipeline`
- summary: The user's QF-1 whole-match identity labels (1,896 of 2,094 crops; local `data_output/player_tracking_gt/qf1_identity_v1`) showed ids re-dealt at the break: id 2 was one player in the first half and another in the second, and the keepers changed ids. Re-running only the identity step from the AWS bundle, goal-zone links (no time limit) made 22 of the 27 unions that first joined a first-half identity to a second-half one: after the teams change ends, the same goal area holds the other team's keeper and defenders. A time limit on goal-zone links is not the fix (300 s: accuracy 0.52 -> 0.43; 12-60 s: 0.44), because the same links join one player's fragments within a half. New identity setting `period_breaks_s` (`run_game --period-breaks`, the live finish reads `period_breaks_s` from the job input): no link crosses a break, then each period's identities are paired one-to-one with the next period's by mean OSNet appearance, most similar first, within `appearance_distance_max`, only for identities with at least `period_relink_min_detections` (600). QF-1 with the break at 725 s: identity accuracy 0.52 -> 0.68, ids per player 5.6 -> 4.8, red bibs 0.68 -> 0.84, black/white kit 0.37 -> 0.52, players with a stats row holding at least 75% of their sightings 3 -> 6 (both keepers now one clean row). A cut 2 min off the real break gave 0.60. Default empty: QF-1 output identical to before. The break is not detected: a job must be told when half-time was. Mac only, from the bundle; no cloud run.
- affected_areas: [[wiki/core/canonical-two-camera-pipeline]], [[wiki/catalogs/benchmarks-and-gt]]
- decision_refs: none
- evidence: [identity](../../product_pipeline/src/product_pipeline/associate_global_reid.py), [README](../../product_pipeline/README.md)

## [2026-10-30] whole-match-identity-labels | Whole-match player identity labelling pack, labeller and scorer

- change_type: `benchmark`
- summary: Adds research tooling to measure identity over a whole match rather than a 90-second clip. `build_player_identity_label_pack` samples one frame every 20 s per camera from a finished run and the exact videos it read, cuts every person box at those frames, and groups the crops by the run's global id; it refuses to rebuild over existing labels. `serve_player_identity_labeler` is a local page where a person builds a roster and paints crops with real players or non-player labels (referee, not a player, can't tell, two people), with conflict outlines, undo, a whole-frame view and atomic autosave with backups. `evaluate_player_identity_labels` scores the pack's run or any later run over the same videos (IoU box matching): IDF1 on crops, each player's main-id share and ids used, each id's player mix, and how many stats rows are one player. Built for QF-1's AWS live-path run (2,094 crops, 50 id groups); unlabeled so far, so no identity numbers are claimed. No pipeline code or defaults change.
- affected_areas: [[wiki/catalogs/benchmarks-and-gt]]
- decision_refs: none
- evidence: [build_player_identity_label_pack.py](../../product_pipeline/src/product_pipeline/research/build_player_identity_label_pack.py), [serve_player_identity_labeler.py](../../product_pipeline/src/product_pipeline/research/serve_player_identity_labeler.py), [evaluate_player_identity_labels.py](../../product_pipeline/src/product_pipeline/research/evaluate_player_identity_labels.py), [test_player_identity_labels.py](../../product_pipeline/tests/test_player_identity_labels.py), [player-tracking-benchmark-v1.md](../../docs/agent-playbooks/player-tracking-benchmark-v1.md)

## [2026-10-30] ball-proposer | An opt-in motion heatmap tells the ball tracker's broad searches where to look: half the ball model time on the benchmark

- change_type: `pipeline`
- summary: A 0.34 M-parameter U-Net on the last three frames (scaled to a 960-px working frame at any recording size; 7.2 GFLOP) proposes where a moving ball is. Behind `proposer_enabled` (off by default) the tracker's global and full-frame searches and their probation checks run the RF-DETR ball model only on crops of their own tile size around the top 7 proposals plus where the camera last had the ball, with an ordinary sweep every 15 frames; the local search and the static-spot survey are unchanged. Trained on the hand labels behind the RF-DETR fine-tune's diverse crops and on confident detections of the production tracker (tonight's AWS QF-1 run and earlier local runs), with paired_benchmark_v2's clips located in their source videos and held out (two matches wholly unseen). On paired_benchmark_v2 per camera (Mac, priced at T4 model-call times): ball model time 1,162 -> 570 s (2.04 times less, broad searches 2.31 times); ball within 2 ball widths 78 -> 81 of 133 boxed frames, IoU >= 0.25 71 -> 74, reports on another object 13 -> 6, false-sighting frames 107 -> 79; loose visible hits 403 -> 394, with 3-4-frame losses on four cameras that the benchmark cannot place (no boxes). A whole match should gain less (1.7-1.8 times, estimated). The production re-run with the new search-log flag reproduces the run of record exactly on all 10 clips. Not a default: the record asks for 341 benchmark boxes (focus list ready), a T4 whole-match run (about $1.20, needs approval) and live-slice wiring first.
- affected_areas: [[wiki/core/ball-tracker-and-game-analytics]], [[wiki/research/ball-tracker-program]], [[wiki/catalogs/benchmarks-and-gt]]
- decision_refs: none
- evidence: [record](../../product_pipeline/BALL_PROPOSER_2026_11.md), [proposer](../../product_pipeline/src/product_pipeline/ball_proposer.py), [tracker](../../product_pipeline/src/product_pipeline/ball_track_manager_v2.py), [config](../../product_pipeline/configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.static_spots.field_of_play.proposer.json), [tests](../../product_pipeline/tests/test_ball_proposer.py), [evidence](../../evidence/benchmarks/ball-proposer-2026-11/)

## [2026-10-30] app-footage-old-ffmpeg | App footage encodes with the GPU image's FFmpeg 4.4

- change_type: `pipeline`
- summary: Found by the first AWS run (QF-1 on one T4): every live slice tracked for about 20 minutes and then failed encoding its app footage, because `-fps_mode` only exists from FFmpeg 5.1 and the GPU image (Ubuntu 22.04) ships FFmpeg 4.4; the Mac's Homebrew FFmpeg is newer, so every test passed. `app_replay` now asks the FFmpeg it runs which option it has and uses `-vsync passthrough` on older builds. Checked inside the GPU image: a 45-frame piece encodes correctly on 4.4. Hot-fixed into the pilot's running worker the same evening.
- affected_areas: [[wiki/core/canonical-two-camera-pipeline]]
- decision_refs: none
- evidence: [app footage](../../product_pipeline/src/product_pipeline/gpu/app_replay.py), [pilot](../../deploy/aws/pilot/README.md)

## [2026-10-24] live-stalled-matches | A live slice given up on marks its match stalled instead of leaving it waiting silently

- change_type: `pipeline`
- summary: Review finding on PRs #20/#21. A slice job that failed on every attempt (the jobs queue's `maxReceiveCount`, 3) went to `skillytics-pipeline-jobs-dlq`, and the finish, which waits for every slice's `done.json`, was never queued, with nothing saying so. `job_worker` now asks SQS for each message's receive count and reads the queue's redrive policy at start-up, and a failed live slice's `failed.json` carries `attempt`, `max_attempts` and `gave_up`. That file's S3 event reaches the ingest, which marks the slice `failed` in `live/state.json` and sets `"stalled": true` with `failed_slices` (slice, attempts, error) in `ingest_status.json`, during recording as well as after the manifest; the manifest's own status writes keep the mark. A slice that succeeds after a failed attempt (for example once its message is redriven from the dead-letter queue) rewrites `failed.json` as `RECOVERED`, which clears the mark and lets that slice queue the finish. A worker that dies mid-job writes nothing; the dead-letter alarms in the infra log cover that case.
- affected_areas: [[wiki/core/canonical-two-camera-pipeline]], [[wiki/core/api-and-worker-flow]]
- decision_refs: none
- evidence: [live slices](../../product_pipeline/src/product_pipeline/gpu/live_slices.py), [ingest](../../product_pipeline/src/product_pipeline/ground_ingest.py), [worker](../../product_pipeline/src/product_pipeline/job_worker.py), [tests](../../product_pipeline/tests/test_live_slices.py)

## [2026-10-24] ingest-joins-off-the-event-thread | The ingest joins whole videos off its event thread

- change_type: `pipeline`
- summary: Review finding on PR #20. The single ingest consumer joined a match's whole videos inline when its manifest landed (download, checksum, remux and upload of both cameras: minutes for a 60-min match), and other grounds' segment events, with the slices they queue, waited behind it. `product-ground-ingest run` now handles a manifest's quick part on its event thread (checks, and for a live match the last slices, queued at once as before) and joins the videos on a pool thread (`--join-workers`, default 2), keeping the manifest's message on the queue with its visibility extended until the join is done, so a crash mid-join still hands the manifest to the next run. Chosen over a second queue or a separate manifest consumer: S3 cannot route manifests and sidecars to different queues (one prefix and suffix per rule, overlapping rules refused), and two processes writing the same `state.json` lose updates (a last sidecar and its manifest arrive seconds apart). One process keeps one writer: its threads take a per-match lock for every rewrite of `state.json` and `ingest_status.json`, and one match's joins run one at a time, so a manifest delivered twice is still joined and queued once (the join re-checks `DISPATCHED` under the lock). `process_manifest` and `dispatch` behave as before (`accept_manifest` then `assemble_manifest`).
- affected_areas: [[wiki/core/api-and-worker-flow]]
- decision_refs: [[wiki/audit/decisions/ADR-0002-thin-s3-api-sqs-worker-backend]]
- evidence: [ingest](../../product_pipeline/src/product_pipeline/ground_ingest.py), [tests](../../product_pipeline/tests/test_ground_upload.py), [ground guide](../../deploy/ground/README.md)

## [2026-10-24] live-footage-seek | App footage pieces seek past the warm-up instead of decoding it

- change_type: `pipeline`
- summary: Review finding on PR #21. `encode_piece` decoded every frame from the start of a slice's file (the ball warm-up of 960 frames and up to a segment more) and dropped them in a `trim` filter. It now reads the file's packet timestamps with ffprobe (nothing decoded) and input-seeks with `-ss` halfway between the frame before the piece and its first frame: an accurate seek, decoding only from the keyframe before. Frame-for-frame identical (framemd5) to the old full decode at 30.000 and 15.012 fps with a piece starting mid-GOP; a file without timestamps falls back to the old `trim`. Not timed on cloud hardware.
- affected_areas: [[wiki/core/canonical-two-camera-pipeline]]
- decision_refs: none
- evidence: [app footage](../../product_pipeline/src/product_pipeline/gpu/app_replay.py), [tests](../../product_pipeline/tests/test_app_replay.py)

## [2026-10-24] live-failed-work-cleanup | Failed slices and finishes no longer fill the worker's disk

- change_type: `pipeline`
- summary: Review finding on PR #21. `process_live_slice` removed its work directory (fetched segments, tracking results, footage pieces) only on success, and so did `process_live_finish` (both whole videos, gigabytes for a full match). Both now remove it in a `finally` block, so a slice retried on the same worker, or a run of failures, no longer fills its disk.
- affected_areas: [[wiki/core/canonical-two-camera-pipeline]]
- decision_refs: none
- evidence: [live slices](../../product_pipeline/src/product_pipeline/gpu/live_slices.py), [tests](../../product_pipeline/tests/test_live_slices.py)

## [2026-10-24] cloud-frame-times | Cloud jobs can pair the cameras' frames by sensor time (opt-in per ground)

- change_type: `pipeline`
- summary: Follow-up to camera-drift-measured, which left the cloud path out. A ground profile now has `pair_frames_by` (`offset`, the default, or `frame_times`; `publish-ground --pair-frames-by`). For a `frame_times` ground the ingest fetches every segment sidecar named in the uplink's manifest (which carries no per-frame `pts_us`), writes `matches/<ground>/<match>/video/frame_times.json` and adds `frame_times_s3_uri` to the job input; `build_queue_payload` keeps it, job_worker downloads it and runs `run_game --frame-times`, and so does the live finish (slices are per camera and unchanged). The match falls back to the offset, with a warning in `ingest_status.json`, when a segment has no encoder timestamps (nothing is fetched then), a sidecar is missing, or a camera's times do not count its video's frames or do not increase (run_game would only find either after tracking the match). Paired by time, the drift warning is not raised; `ingest_status.json` records `pair_frames_by` and `frame_times_s3_uri`. Tested on the Mac only, with fakes and real H.264: one camera losing five frames gives a job whose pairs after the loss are five frames apart from the constant offset's; the live end-to-end test runs with frame times and still matches the whole-video run. No cloud run. Every ground stays on `offset` until the recording-format test picks a format.
- affected_areas: [[wiki/core/canonical-two-camera-pipeline]]
- decision_refs: none
- evidence: [design](../../product_pipeline/CAMERA_DRIFT_2026_10.md), [ingest](../../product_pipeline/src/product_pipeline/ground_ingest.py), [tests](../../product_pipeline/tests/test_ground_upload.py), [live tests](../../product_pipeline/tests/test_live_slices.py)

## [2026-10-24] camera-drift-measured | 1080p30 recordings do not drift; frames can be paired by sensor time (opt-in)

- change_type: `pipeline`
- summary: Follow-up to ingest-camera-drift. Measured from the pictures (the MP4s' timestamps are synthetic), with a new probe that cross-correlates motion in the view both cameras share, keyframes masked. Nine 1080p30 matches (Jul-2025 QF-1, QF-2, Games 1-2; Jan-2026 Games 1-5): no window moves a whole frame from the start offset and stays there (drift start to end at most 0.38 frames). The right constant offset is not 0: QF-1 needs -1, Jul Game 1 -2. The June 12-MP clip (one player) cannot be measured this way; the ground format test's sidecars will measure every format. Injected drops on QF-1 are recovered exactly. The design (CAMERA_DRIFT_2026_10.md) recommends pairing each left frame with the right frame nearest in sensor time over filling dropped frames at decode or re-encoding at constant rate (12 MP: 44-152 ms a frame on 4 M5 threads). Prototype behind `run_game --frame-times`, off by default: geometry and ReID association, ball fusion, keeper labels and the review overlay pair by the map; `ground_ingest assemble` writes `frame_times.json` from the sidecars. With no dropped frames a run writes the same outputs (videos and images byte-identical; JSON outputs differ only by the alignment's new `pairing` summary). The cloud ingest and job worker do not pass frame times yet.
- affected_areas: [[wiki/core/canonical-two-camera-pipeline]]
- decision_refs: none
- evidence: [design and measurements](../../product_pipeline/CAMERA_DRIFT_2026_10.md), [per-match results](../../evidence/benchmarks/camera-drift-2026-10/), [frame map](../../product_pipeline/src/product_pipeline/frame_alignment.py), [tests](../../product_pipeline/tests/test_frame_alignment.py)

## [2026-10-24] live-slice-settings | Every slice of a live match runs with the same settings

- change_type: `pipeline`
- summary: Review finding on PR #21. Slices queued while a match was being recorded took the ground's settings without the session type, `videos: none` or `skip_team_detection`, while the tail slices queued at the manifest had all three, so one match's slices could run differently. Both now come from one function (`ground_ingest.run_settings`, also behind `job_settings`), and the session type is known from the first segment because the uplink copies it into every sidecar. Sidecars from older uplinks count as `match`, the manifest's own default.
- affected_areas: [[wiki/core/canonical-two-camera-pipeline]]
- decision_refs: none
- evidence: [ingest](../../product_pipeline/src/product_pipeline/ground_ingest.py), [tests](../../product_pipeline/tests/test_live_slices.py)

## [2026-10-24] ingest-camera-drift | The ingest measures how far the two cameras drift apart over a match

- change_type: `pipeline`
- summary: Review finding on PR #20. The pipeline pairs left frame N with right frame N + offset, one offset per match from the sensor clocks, so every frame one camera drops and the other keeps shifts all later pairs. The ingest now counts each camera's dropped frames from the sidecars' timestamps (frame slots between first and last frame at the median interval, minus frames recorded) and reports the drift between the cameras (`camera_alignment` in the ingest status, the assembly summary and the job's `source`). A drift above 3 frames, or no timestamps, adds a warning. This flags the problem; it does not realign the frames. A timestamp-based alignment is the real fix and depends on the recording format (the Pi dropped 6-8% of frames at 12 MP in June).
- affected_areas: [[wiki/core/canonical-two-camera-pipeline]]
- decision_refs: none
- evidence: [ingest](../../product_pipeline/src/product_pipeline/ground_ingest.py), [tests](../../product_pipeline/tests/test_ground_upload.py)

## [2026-10-17] live-after-whistle-estimate | Live processing: about 43 min after the whistle on 10 T4s, not 20-30; the last full slice sets it

- change_type: `pipeline`
- summary: Corrects the 2026-10-14 live-split-processing estimate (20-30 min from the final whistle to results, about 20 T4s at the whistle). `plan_slices` queues a slice only once the uploaded frames pass its end, so the slice ending in a match's last 2.5 min is queued when the segment after its end has uploaded, between about 1 min before and 1 min after the whistle; its 20-30 min of work (QF-1's slices took 24-37 min before the 2026-10-15 ball speed-ups), not the 40-s tail slices, is the critical path, and the finish adds about 15 min. For a 60-min match that is about 41 min after the whistle (P95 45) however many GPUs run, about 43 min (P95 48) on 10 T4s and about 52 (P95 58) on 8, so 8-10 T4s meet a 60-min target and more than 10 barely help. New `deploy/gpu/live_after_whistle.py` reproduces these numbers from the real `plan_slices` over match lengths of 57.5-62.5 min (segments landing 1 min after they close, GPU workers already running); they are estimates, not yet measured live. The deploy, GPU and ground guides and the `LivePlan` comment now give these numbers, and the deploy guide the 60-min target (30-40 min until 2026-10-17). The live branch now also carries PR #17's ball speed-ups and TensorRT opt-in (merged through PR #20); no behaviour changes here, 659 tests pass.
- affected_areas: [[wiki/core/canonical-two-camera-pipeline]], [[wiki/core/api-and-worker-flow]]
- decision_refs: none
- evidence: [GPU guide](../../deploy/gpu/README.md), [estimate script](../../deploy/gpu/live_after_whistle.py), [live slices](../../product_pipeline/src/product_pipeline/gpu/live_slices.py), [QF-1 record](../../product_pipeline/MATCH_CHUNKS_2026_10_13.md), [deploy guide](../../deploy/README.md)

## [2026-10-17] ball-sweep-budget | Why the ball tracker runs its broad searches: off-pitch junk at every cold start, and a ball the other camera can see

- change_type: `benchmark`
- summary: No tracker decision or default changed. New opt-in search log (`BallTrackManagerV2(log_sweeps=True)`, `run_ball_tracking_single_camera(log_sweeps=True)`; off by default, byte-identical ball output with it off or on, unit-tested and checked on QF-1 frames 9000-9300 against the code before) records every detector search with its trigger, tiles, candidates, outcome and the tracker state; `research/ball_sweep_budget.py` runs it, joins both cameras' logs with their projected timelines and prices each search at T4 model-call time. QF-1 frames 9000-10800, both cameras, production config, MacBook: 89% of ball model time is broad searches; on the cold start (as every live slice's warm-up starts) 37% of both cameras' ball model time went on off-pitch junk (a spare ball and bags behind the far touchline, an object at the near-right corner; the left camera reported the spare ball in 627 frames before the 30-s static-spot rule learned it), and the first 960 frames cost 2.2x the later ones. Of 1,126 broad searches for the ball 76 gave a ball the camera kept (48 of 287 after the cold start). The cross-camera gate would skip 3% / 2% / 0% of ball model time at 5 / 10 / 15 m and 0% after the cold start (the cameras share one pole and 60% of the pitch); it is safe on the paired ground truth but rarely fires. In the steady state 53% of ball model time is spent searching for a ball the other camera shows inside this camera's view, and its projection lands a median 4-12 px from where the search found it. The 960-frame warm-up adds 47% of a 2.5-min slice's ball model time, 174% of a 40-s tail slice's, 54% over a 60-min match. Upper bounds: static spots known at slice start 32% of a match's ball model time; cue from the other camera 35% of the steady state; bounded lost-track search 26%; gate under 3%. The paired-benchmark scorer now also reports the centre distance in pixels and ball widths on the 133 boxed frames: production 91 found, 78 within 2 ball widths, 13 more than 5 away (another object), none in between; IoU>=0.25 71.
- affected_areas: [[wiki/core/canonical-two-camera-pipeline]]
- decision_refs: [[wiki/audit/decisions/ADR-0004-paired-benchmark-v2-benchmark-of-record]]
- evidence: [record](../../product_pipeline/BALL_SWEEP_BUDGET_2026_10.md), [search log](../../product_pipeline/src/product_pipeline/ball_track_manager_v2.py), [budget script](../../product_pipeline/src/product_pipeline/research/ball_sweep_budget.py), [log tests](../../product_pipeline/tests/test_ball_sweep_log.py), [centre distance](../../product_pipeline/src/product_pipeline/research/evaluate_ball_track_v2_gt.py), [evidence](../../evidence/benchmarks/ball-sweep-budget-2026-10/)

## [2026-10-15] ball-tensorrt-trial | TensorRT ball engines on trial as the opt-in compute profile gpu-tensorrt

- change_type: `pipeline`
- summary: New compute profile `gpu-tensorrt`: the gpu profile with the ball model as TensorRT 10.13 half-precision engines of the traces' batch sizes (1, 8, 16, 24, 32 images; rfdetr's ONNX export, opset 17; one working memory shared by the five), built on first use per GPU type and TensorRT version and kept in a cache folder (SKILLYTICS_TENSORRT_CACHE; 12.5 min for the five on a T4, 12 s to load). `gpu` stays the default and the GPU image does not include TensorRT yet. Model call on a T4: 186 against 227-236 ms for 32 tiles, 5.9 against 9.5-10.0 ms for one crop. QF-1, 60 s, one T4 with 4 CPUs, against the traces on the same machine: one camera 93 -> 76 ms a frame, both cameras 165 -> 135 ms a frame pair. Its scores move about twice as far from a full-precision run as the traces' (11 against 2 of ~200 raw detections cross the 0.06 threshold). Ball benchmark of record on T4s: 396 found / 66 IoU>=0.25 / 106 false sightings against the traces' 396 / 64 / 105: level in total, noisier per clip (found -3 to +2 against about +-1 between faithful runs). Adopting it needs TensorRT in the GPU image, engines built once per GPU type and shipped with the workers, and a decision.
- affected_areas: [[wiki/core/canonical-two-camera-pipeline]]
- decision_refs: none
- evidence: [record](../../product_pipeline/GPU_COMPUTE_PROFILE_2026_10_13.md), [engines](../../product_pipeline/src/product_pipeline/gpu/ball_tensorrt.py), [profile](../../product_pipeline/src/product_pipeline/compute_profile.py), [tests](../../product_pipeline/tests/test_compute_profile.py), [benchmark script](../../deploy/gpu/cloud_tests/ball_parity.py), [speed script](../../deploy/gpu/cloud_tests/ball_speed_ab.py)

## [2026-10-15] ball-search-batches | Ball searches run in batches that fit their tiles: less padding, the same benchmark score

- change_type: `pipeline`
- summary: Gpu compute profile only. A broad search skips the tiles wholly off the pitch (QF-1: 28 real tiles of 32 per sweep on the left camera, 23 on the right, 15 in full-frame searches) but every call computed 32, so 28% of the tile model's work was padding, and a trace's time grows with its batch (61, 118, 178, 236 ms for 8, 16, 24, 32 tiles on a T4). The ball detector now keeps half-precision traces of 8, 16, 24 and 32 tiles (`TILE_BATCH_STEP`) and a search uses the smallest that holds its tiles. QF-1, 60 s, one T4 with 4 CPUs, same machine: one camera 94 -> 87 ms a frame, both cameras 185 -> 152 ms a frame pair; detector start-up 18 -> 35 s. Not byte-identical, since each batch size runs its own GPU kernels: on the ten benchmark clips four are identical, five differ only by rounding (scores up to 0.0005, boxes up to 0.25 px, the ball shown on the same frames), and on jan19_g2_cam0 3 of 1,350 frames change whether the ball is shown. The ball benchmark of record, run on T4s for the first time, scores the same before and after on every clip: 396 found / 64 IoU>=0.25 / 105 false sightings (Mac 403 / 71 / 107; L4 on 2026-10-13 397 / 64 / 106).
- affected_areas: [[wiki/core/canonical-two-camera-pipeline]]
- decision_refs: none
- evidence: [record](../../product_pipeline/GPU_COMPUTE_PROFILE_2026_10_13.md), [detector](../../product_pipeline/src/product_pipeline/ball_track_manager_v2.py), [tests](../../product_pipeline/tests/test_compute_profile.py), [model-call measurements](../../deploy/gpu/cloud_tests/ball_tensorrt.py), [benchmark script](../../deploy/gpu/cloud_tests/ball_parity.py)

## [2026-10-15] ball-model-feeding | The GPU feeds the ball model without waiting on every image: 19% faster per camera, same answers

- change_type: `pipeline`
- summary: Gpu compute profile only; the standard (Mac) profile is unchanged. The ball detector uploads each upscaled tile as it is and swaps its colour channels on the GPU (it was copied on the CPU first, about a fifth of the tracker's time in the 2026-10-14 profile), and replaces RF-DETR's `predict` with the same steps in the same order (normalise, resize, trace, postprocess, score threshold) without its waits for the GPU on every image: one copy back per model call, queued before the model is released and waited for on its own, so the other camera's call runs right behind it. QF-1, 60 s, one T4 with 4 CPUs, before and after on the same machine: one camera 116 -> 94 ms a frame (GPU 71% -> 87% busy), both cameras at once 205 -> 185 ms a frame pair (GPU 86% -> 95% busy); every frame of both cameras' ball output byte-identical.
- affected_areas: [[wiki/core/canonical-two-camera-pipeline]]
- decision_refs: none
- evidence: [record](../../product_pipeline/GPU_COMPUTE_PROFILE_2026_10_13.md), [detector](../../product_pipeline/src/product_pipeline/ball_track_manager_v2.py), [tests](../../product_pipeline/tests/test_compute_profile.py), [comparison script](../../deploy/gpu/cloud_tests/ball_speed_ab.py)

## [2026-10-14] ball-tracker-profile | On a real match the ball tracker is held back by the GPU, not by Python

- change_type: `benchmark`
- summary: `deploy/gpu/cloud_tests/ball_profile.py` profiled the production ball tracker (gpu profile) over 60 s of QF-1 on a T4 with 4 CPUs: 120 ms a frame for one camera with the GPU 73% busy, 217 ms a frame pair for both cameras at once with the GPU 87% busy and 1.6 of 4 CPU cores busy. About 67% of one camera's time is model calls, nearly all in the 32-tile broad search (467 sweeps in 1,800 frames plus surveys and full-frame searches, about 8 ms a tile); about 18% is copying each upscaled tile to reorder its colour channels before the model call; about 6% is RF-DETR `predict`'s per-image loop; decoding, the tracker's own logic and projection are a few percent. This corrects `GPU_COMPUTE_PROFILE_2026_10_13.md`'s reading that one GPU is held back by per-frame Python logic (that was the practice slice's whole run), and with it the advice that a faster GPU would not help: for the ball tracker on a real match it would. No pipeline change.
- affected_areas: [[wiki/core/canonical-two-camera-pipeline]]
- decision_refs: none
- evidence: [record](../../product_pipeline/GPU_COMPUTE_PROFILE_2026_10_13.md), [profiling script](../../deploy/gpu/cloud_tests/ball_profile.py)

## [2026-10-14] live-split-processing | A match is tracked in slices on several GPUs while it is recorded

- change_type: `pipeline`
- summary: Grounds published with `product-ground-ingest publish-ground --processing live` are processed during the match (`gpu/live_slices.py`). Every segment sidecar's S3 event makes the ingest record the segment and queue a slice job as soon as both cameras cover a 2.5-min slice (strictly inside the uploaded frames, so the match's last frame always lands in a slice queued at the end); the manifest queues the rest as 40-s tail slices (the last 6,240 frames at most; a longer remainder after a slow upload gets full slices first) before the whole videos are joined. A slice job fetches only the segments its frames and warm-up need and runs `match_chunks slice`, whose files start mid-recording (`video_frames.set_first_frame`; frame numbers stay the recording's), then encodes its stretch of both cameras for the app (`gpu/app_replay.py`, the encoding `player-app/scripts/export_replay.py` uses). The last slice to finish queues the finish job once (conditional S3 write): `match_chunks merge` (live slices accepted once they cover the match end to end), `run_game --reuse-detections-from` without review videos, and the app's footage joined without re-encoding. `job_worker` runs `live_slice` and `live_finish` messages and keeps extending a running job's visibility. Tested on the Mac end to end with a real 48-s two-camera H.264 recording cut into Pi-style segments: same people in the same frames as one whole-video run, every frame of the app's footage; 655 tests pass. Not yet run on AWS. Estimated from the QF-1 run: about 20-30 min from the final whistle to results, with about 20 T4 machines at once at the whistle for a 60-min match.
- affected_areas: [[wiki/core/canonical-two-camera-pipeline]], [[wiki/core/api-and-worker-flow]]
- decision_refs: none
- evidence: [live slices](../../product_pipeline/src/product_pipeline/gpu/live_slices.py), [app footage](../../product_pipeline/src/product_pipeline/gpu/app_replay.py), [match chunks](../../product_pipeline/src/product_pipeline/gpu/match_chunks.py), [ground ingest](../../product_pipeline/src/product_pipeline/ground_ingest.py), [worker](../../product_pipeline/src/product_pipeline/job_worker.py), [tests](../../product_pipeline/tests/test_live_slices.py), [GPU guide](../../deploy/gpu/README.md)

## [2026-10-14] review-videos-optional | run_game can skip the review videos; matches from the ground do

- change_type: `pipeline`
- summary: New `run_game --videos {all,none}` (default `all`: local runs unchanged). `none` skips the four review videos (camera overlay, field map, field-map debug, review combo), which took 41 of the 50 finishing minutes on the 24-min QF-1 match on a T4 machine; every timeline, statistic, readiness gate and report is written exactly as before (end-to-end test: identical bytes), `required_outputs` then omits `global_overlay.mp4` and the manifest records `skipped`. The player app never used these videos: it plays the original footage and draws its own overlays from the timelines. Worker jobs take `"videos"`; matches from the ground default to `none` unless the ground's profile settings say `"all"`.
- affected_areas: [[wiki/core/canonical-two-camera-pipeline]]
- decision_refs: none
- evidence: [run_game](../../product_pipeline/src/product_pipeline/run_game.py), [output bundle](../../product_pipeline/src/product_pipeline/report_export.py), [e2e test](../../product_pipeline/tests/test_e2e_smoke.py), [worker](../../product_pipeline/src/product_pipeline/job_worker.py), [ground ingest](../../product_pipeline/src/product_pipeline/ground_ingest.py)

## [2026-10-14] goal-zone-window-off | Goal-zone identity links have no time limit again by default

- change_type: `pipeline`
- summary: `goal_zone_link_max_gap_s` now defaults to null (any gap), the identity behaviour before 2026-10-13; the 5-minute window stays available as a setting. Decided by adityanair174 on 2026-10-14 after the first real full-match measurement (QF-1, 24.4 min): the 300-s window regrouped a third of the player boxes against the unbounded rule (696 against 681 identities) and saved 7 of 140 s, with no ground truth to say which grouping is right. The window was added for speed on a synthetic 60-min match built from the practice, where people stand in the goal areas far more than in a match. Outputs on clips up to 5 minutes are unchanged either way. The QF-1 cases where the two settings disagree are being reviewed visually.
- affected_areas: [[wiki/core/canonical-two-camera-pipeline]]
- decision_refs: none
- evidence: [record](../../product_pipeline/MATCH_CHUNKS_2026_10_13.md), [identity config](../../product_pipeline/src/product_pipeline/associate_global_reid.py), [test](../../product_pipeline/tests/test_associate_global_reid.py)

## [2026-10-14] qf1-full-match-on-gpus | First real full match on cloud GPUs: QF-1 in 91 minutes on 10 T4s; a null goal-zone window now means any gap

- change_type: `benchmark`
- summary: Pro Kick QF-1 (24.4 min, two cameras, QF-era calibration) split into 10 chunks of 2.5 min on 10 T4s (4 CPUs each), joined and finished on one more: 90.8 min after the upload (chunks 37.5 min, join 0.7, finish 50.4 of which videos 41.3 and identity 4.0), 6.1 GPU-hours, $5.92 on Modal; uploading the two videos from the MacBook took 6.8 min. Ball tracking is 80% of every chunk (18-31 min per 2.5-min chunk) and runs about 1.5 times slower per frame than on the practice, so a 60-min match needs about 15 GPU-hours (about $8.60 on-demand, $3.40 spot on AWS Mumbai T4s; about 1.5 times the practice-based estimate) and its chunks alone take about 37 min. The 5-minute goal-zone window, measured on a real full match for the first time: against the unbounded rule it regroups a third of the player boxes (purity 0.666, coverage 0.667; 696 against 681 identities) and saves 7 of 140 s; which grouping is right is unknown without full-match ground truth. Fix found on the way: `merge_identity_config` dropped every null override, so `goal_zone_link_max_gap_s: null` in a config silently kept 300 s; nulls of that setting now reach the identity stage as "any gap" (`NULLABLE_IDENTITY_KEYS`). Earlier window comparisons were unaffected (all their clips were 5 minutes or shorter).
- affected_areas: [[wiki/core/canonical-two-camera-pipeline]]
- decision_refs: none
- evidence: [record](../../product_pipeline/MATCH_CHUNKS_2026_10_13.md), [identity config](../../product_pipeline/src/product_pipeline/associate_global_reid.py), [test](../../product_pipeline/tests/test_associate_global_reid.py), [cloud test script](../../deploy/gpu/cloud_tests/chunked_match.py)

## [2026-10-13] ground-ingest | Matches uploaded from the ground become pipeline jobs, and worker jobs carry the calibration tuple

- change_type: `pipeline`
- summary: New `product_pipeline.ground_ingest` (`product-ground-ingest`), the cloud end of the ground uplink. For each match manifest a rig uploads, S3 announces it on an SQS queue. The worker checks every segment's SHA-256 and size, joins each camera's segments and tags them as an MP4 at the frame rate measured from the sensor timestamps. That is the same `ffmpeg -fflags +genpts -r <fps> -c copy` remux the Pi recorder ran, and on the 2026-01-19 Pro Kick match (2 x 27 min, 48,987 frames, 28 segments per camera) the result is byte-identical to the recorder's own MP4. It derives `right_offset_frames` from the Pi's shared sensor clock, with the sign `associate_global.build_alignment_plan` reads. It then queues a standard run_game job for `job_worker`: practice sessions in one step, matches as the identity-discovery pass, because team seeds still need a person. A segment that fails its checksum fails the match with a reason; it never produces a video with a hole. Other subcommands: `publish-ground` copies a ground registry entry's calibration tuple to S3 with SHA-256s and the source commit, `dispatch` ingests one manifest by hand, and `assemble` builds the MP4s offline from a match folder copied off the Pi. `job_worker` jobs take an optional `camera_intrinsics_s3_uri` input (passed as `--camera-intrinsics`) and the settings `undistort_mode`, `fisheye_balance`, `session_type`, `identity_mode`, `ball_weights`, `ball_config` and `skip_team_detection`. Before this a worker could not run a fisheye calibration such as Pro Kick's Marking-3. Jobs without the new fields build the same run_game arguments as before.
- affected_areas: [[wiki/core/api-and-worker-flow]], [[wiki/core/outputs-and-data-contract]]
- decision_refs: [[wiki/audit/decisions/ADR-0002-thin-s3-api-sqs-worker-backend]]
- evidence: [ingest](../../product_pipeline/src/product_pipeline/ground_ingest.py), [worker](../../product_pipeline/src/product_pipeline/job_worker.py), [tests](../../product_pipeline/tests/test_ground_upload.py), [worker tests](../../product_pipeline/tests/test_job_worker_contract.py), [ground rig](../../deploy/ground/README.md)

## [2026-10-13] goal-zone-link-window | Goal-zone identity links only between records at most 5 minutes apart

- change_type: `model`
- summary: New identity setting `goal_zone_link_max_gap_s`, default 300 s: `_goal_zone_link_pairs` pairs only goal-zone records whose time gap is at most 5 minutes (found by a sorted sweep, so the work grows with match length; None restores the unbounded rule exactly). The unbounded rule paired every two same-zone records from different cameras however far apart in time, and its output grows with the square of match length (21.5 million pairs, about 8 of the 11.7 min identity stage, on a synthetic 60-min match). 5 minutes changes no identity on any clip available: the Game 4 identity ground truth (90 s) scores identically (approximate IDF1 0.930, 28 switches, 1 cross-camera conflict; 30 s scored 0.929, 30 switches) and the 4.9-min Pro Kick practice's identity output is byte-identical apart from the setting itself (windows of 30 s-2 min regrouped 9-16% of its player boxes, with no ground truth to judge, so they are not used). Synthetic 60-min match: identity 11.7 -> 6.3 min, peak memory 9.7 GB. On real full matches it drops links between moments more than 5 minutes apart, unmeasured for lack of full-match ground truth; those are the links most likely to join two people who took turns in goal on appearance alone. The setting applies on the MacBook and the GPU machines alike.
- affected_areas: [[wiki/core/canonical-two-camera-pipeline]]
- decision_refs: none
- evidence: [record](../../product_pipeline/MATCH_CHUNKS_2026_10_13.md), [identity stage](../../product_pipeline/src/product_pipeline/associate_global_reid.py), [identity tests](../../product_pipeline/tests/test_associate_global_reid.py)

## [2026-10-13] gpu-code-layout | GPU-only code and the Mac and GPU run instructions get their own folders

- change_type: `pipeline`
- summary: Reorganisation only; no behaviour changes. The two modules only GPU production uses move into a subpackage, `product_pipeline/src/product_pipeline/gpu/` (`match_chunks.py`, now run as `python -m product_pipeline.gpu.match_chunks`, and `identity_features.py`); everything else in `product_pipeline/` stays shared by the MacBook and the GPU machines, with the compute profile choosing how it runs (the pipeline is deliberately not copied per machine, so a fix cannot reach one and miss the other). New `deploy/`: `deploy/README.md` (which folder to use, what is shared, status), `deploy/mac/README.md` (running on the MacBook, the validated reference path) and `deploy/gpu/` (production on NVIDIA GPU machines: README, the GPU image `deploy/gpu/Dockerfile`, formerly `product_pipeline/Dockerfile.gpu`, and the Modal measurement scripts in `deploy/gpu/cloud_tests/`, formerly `product_pipeline/scripts/modal_gpu/`). The root README's "Mac or GPU machine" section and repository map, the pipeline README and the GPU records point to the new places.
- affected_areas: [[wiki/core/canonical-two-camera-pipeline]]
- decision_refs: none
- evidence: [deploy guide](../../deploy/README.md), [Mac](../../deploy/mac/README.md), [GPU](../../deploy/gpu/README.md), [GPU-only package](../../product_pipeline/src/product_pipeline/gpu/__init__.py), [match chunks](../../product_pipeline/src/product_pipeline/gpu/match_chunks.py)

## [2026-10-13] identity-pairwise-speedups | The identity stage's pairwise steps compare far fewer pairs, with byte-identical output

- change_type: `pipeline`
- summary: The identity stage compared every pair of track pieces in Python (3.6 million pairs on the 4.9-min practice), which grows with the square of match length. Rewritten with identical output: `_feasible_candidate_pairs` replaces `_candidate_pairs` + `_filter_physically_feasible_pairs` (same kept pairs, order and rejected count: same-camera pairs beyond the 12-s physics gap are only counted, by one matrix product per camera with near-threshold pairs re-decided exactly; the rest keep the original per-pair checks with per-record norms; cross-camera pairs need overlapping field-frame spans); `_merge_clusters` keeps cluster frames as runs and stops the overlap count at the tolerance; `_geometry_strong_pairs` compares only records whose spans overlap by the co-occurrence minimum; `_trim_overlap_handoffs` looks outgoing tracks up by end frame. The identity output on the practice bundle is byte-identical (fingerprint dcc0f107df401f3d before and after) and randomised tests check the new pair finder against the original. Practice identity stage 58 s -> 15.6 s; a synthetic 60-min match (the practice repeated 12 times) 11.7 min instead of about 3 h. The remaining super-linear cost is the goal-zone linker, whose output grows with the square of match length (21.5 million pairs on the synthetic match, about 8 of the 11.7 min); bounding it changes identity results and needs the identity GT.
- affected_areas: [[wiki/core/canonical-two-camera-pipeline]]
- decision_refs: none
- evidence: [record](../../product_pipeline/MATCH_CHUNKS_2026_10_13.md), [identity stage](../../product_pipeline/src/product_pipeline/associate_global_reid.py), [cluster merge](../../product_pipeline/src/product_pipeline/merge_player_tracklets_reid.py), [identity tests](../../product_pipeline/tests/test_associate_global_reid.py)

## [2026-10-13] identity-features-in-chunks | Match chunks compute the identity appearance features; the finish no longer reads video for identity

- change_type: `pipeline`
- summary: With ReID identity, `match_chunks chunk` stores an appearance feature for every tracked person box it reports (new `gpu/identity_features.py`: a `FeatureStore` keyed by frame and box, since a chunk cannot know where in a stitched track its boxes fall), `merge` joins the stores into the bundle, and `run_game --reuse-detections-from` passes them to `associate_global_tracks_reid(features_from=...)`, which takes exactly the boxes its video pass would sample (every `stride`-th box of each track) from the store, without loading the appearance model; passes the store does not cover still read the video. The identity summary reports `feature_passes_from_match_chunks`. On synthetic video the stored features are bit-identical to the video pass's and the identity result is identical. 4.9-min Pro Kick practice, 4 chunks on T4s: features cost 86-93 s per chunk, the finish's identity stage fell from 390 s to 111 s and the run from 29.8 to 24.6 min, with the same identity outcome as reading the video (96 identities, 29 merge clusters, same splits, same 9 confirmed players and distances). Profiling the remaining 111 s found the identity stage quadratic in the number of track pieces (3.6 million pairs from 2,648 pieces in `_candidate_pairs` alone): a 60-min match would need about 3 h for identity on any setup, which the earlier linear projection missed; making it scale with identical results is the next step.
- affected_areas: [[wiki/core/canonical-two-camera-pipeline]]
- decision_refs: none
- evidence: [record](../../product_pipeline/MATCH_CHUNKS_2026_10_13.md), [identity features](../../product_pipeline/src/product_pipeline/gpu/identity_features.py), [identity stage](../../product_pipeline/src/product_pipeline/associate_global_reid.py), [match chunks](../../product_pipeline/src/product_pipeline/gpu/match_chunks.py), [identity tests](../../product_pipeline/tests/test_associate_global_reid.py), [chunk tests](../../product_pipeline/tests/test_match_chunks.py)

## [2026-10-13] match-chunks | Split a match into time chunks that track on separate GPUs, then stitch them

- change_type: `pipeline`
- summary: New `gpu/match_chunks.py`: `chunk --chunk-index K --chunks N <run_game inputs>` tracks players (detection + ByteTrack) and the ball on both cameras over one stretch of the match plus a warm-up (players 120 frames, longer than a lost track is kept; ball 960 frames, longer than the 30-s static-spot rule), keeping whole-video frame indices; `merge` stitches the chunks into a bundle for `run_game --reuse-detections-from` (identity, statistics, renders over the whole match). Boundaries fall every 120 frames, so the player detector batches the same frames as a whole run and the detections two chunks share in a warm-up are identical: player tracks are linked through them (at least 3 shared frames, one to one) and numbered as a whole run numbers them; ball frames are joined, static-spot positions are dropped across chunks, and each chunk's ball track numbers move to their own range. `VideoDetectorTracker.process_video` and `run_ball_tracking_single_camera` take a frame range (`video_frames.frame_reader`, frame-exact seeks checked on both Pro Kick practice videos); `run_game` reuses bundles with only raw ball tracks and refuses `--ball-weights` with a stitched bundle (it would track the whole match again). 4.9-min Pro Kick practice, T4s with 4 CPUs capped: whole on one 47.5 min, 4 chunks + finish 29.8 min (GPU time 57 min); 9 confirmed players of 23 in both, 7 of 9 distances identical and two within 3%, ball shown in 6,467 against 6,497 of 8,806 frames. Chunk 0, tracked exactly like the whole run, shows the difference two GPU machines make on their own (per-camera ball sighting disagreements 0.9% / 9.4%); the stitched chunks differ no more (0.8% / 4.0%). Projected 60-min match on 12 T4s: ~3.6 h instead of ~9.7 h, the finish (identity 81 min + renders 94 min) now the bottleneck. The standard and gpu paths are unchanged when no frame range is given.
- affected_areas: [[wiki/core/canonical-two-camera-pipeline]]
- decision_refs: none
- evidence: [record](../../product_pipeline/MATCH_CHUNKS_2026_10_13.md), [match chunks](../../product_pipeline/src/product_pipeline/gpu/match_chunks.py), [frame reader](../../product_pipeline/src/product_pipeline/video_frames.py), [chunk tests](../../product_pipeline/tests/test_match_chunks.py), [Modal chunked run](../../deploy/gpu/cloud_tests/chunked_match.py)

## [2026-10-13] gpu-parallel-cameras | The gpu profile tracks both cameras at once

- change_type: `pipeline`
- summary: Under `--compute-profile gpu` the two cameras' player detection, identity (ReID) split and ball tracking now run at the same time on two threads (`parallel_cameras.py`); `--sequential-cameras` runs them one after the other. The cameras share each model, which serves one call at a time (each detector and featurizer holds a lock), so GPU memory stays that of one camera (10.1 GB peak both ways). The tracking library numbers tracks from one process-wide counter, so player track ids are renumbered to what one camera after the other gives, and the traced detectors are warmed up before the first frame so that no camera's frames run on a trace's unoptimised first calls. On the 30-s two-camera Pro Kick slice, one container per machine running both modes with hard CPU caps: T4 4 vCPU 313 -> 268 s (14%), T4 8 vCPU 299 -> 273 s, L4 4 vCPU 307 -> 256 s (16%), L4 8 vCPU 284 -> 247 s. Output files were identical byte for byte, apart from the post-game report's run metadata, in 17 of 18 comparisons; in the other, one L4 machine gave 4 of 1,800 ball frames a slightly different confidence with every position identical. Player detection does not speed up (the GPU is its limit), ball tracking gains most, and more CPUs do not help. Ball benchmark after the warm-up: 396 / 64 / 106 (before: 397 / 64 / 106). Correction to the gpu-compute-profile entry below: its "4 CPUs per GPU" were a 4-CPU reservation, and Modal containers could use up to 20; the slice script now caps them like the AWS machines (a hard-capped T4 took 313 s one camera after the other, against 321 s then). The standard (Mac) path is unchanged.
- affected_areas: [[wiki/core/canonical-two-camera-pipeline]]
- decision_refs: none
- evidence: [record](../../product_pipeline/GPU_COMPUTE_PROFILE_2026_10_13.md), [parallel cameras](../../product_pipeline/src/product_pipeline/parallel_cameras.py), [player detector](../../product_pipeline/src/product_pipeline/detect_track.py), [ball tracking](../../product_pipeline/src/product_pipeline/ball_tracking.py), [identity](../../product_pipeline/src/product_pipeline/associate_global_reid.py), [profile tests](../../product_pipeline/tests/test_compute_profile.py), [Modal slice script](../../deploy/gpu/cloud_tests/slice_runtime.py)

## [2026-10-13] gpu-compute-profile | A GPU compute profile for NVIDIA machines; the Mac path unchanged

- change_type: `pipeline`
- summary: `run_game --compute-profile {standard,gpu}` (also a launch setting and a worker job setting; default `standard`, the validated Mac path, unchanged). The code already ran on CUDA, but the standard profile drives the models one image at a time from Python, and on a cloud GPU machine's few CPU cores that overhead set the speed (a T4 at 0% use, players at 0.55 frames/s against the MacBook's 8.7). The `gpu` profile runs the player detector 8 frames per call and the ball tracker's broad search 32 tiles per call, both as half-precision TorchScript traces of that fixed batch size (short batches padded, image conversion on the GPU), and the OSNet ReID model on the GPU; it changes how the models run, never what the pipeline decides, and refuses to start without CUDA. On a 30-s two-camera Pro Kick practice slice (4 CPUs per GPU): MacBook 1,000 s, T4 321 s, L4 299 s, about 10-11x real time on one GPU. Parity on that slice: 6 confirmed players on all three, distances within 1 m, ball shown in 722 / 718 / 717 of 900 frames. Paired ball benchmark (production config): MacBook 403 found / 71 IoU>=0.25 / 107 false sightings, L4 unchanged standard profile 393 / 63 / 104, L4 gpu profile 397 / 64 / 106; the gpu profile matches the unchanged code on the same machine, and the drop from the Mac comes with the NVIDIA machine, so the ball benchmark of record must be re-run on the production GPU before it becomes the runner. Full precision was 30% slower, no more accurate, and did not fit a T4. Adds `Dockerfile.gpu` (PyTorch 2.8 + CUDA 12.8, cv2 pinned to 4.10) and the Modal scripts used for the measurements.
- affected_areas: [[wiki/core/canonical-two-camera-pipeline]]
- decision_refs: [[wiki/audit/decisions/ADR-0004-paired-benchmark-v2-benchmark-of-record]]
- evidence: [record](../../product_pipeline/GPU_COMPUTE_PROFILE_2026_10_13.md), [compute profile](../../product_pipeline/src/product_pipeline/compute_profile.py), [profile tests](../../product_pipeline/tests/test_compute_profile.py), [GPU image](../../deploy/gpu/Dockerfile), [Modal scripts](../../deploy/gpu/cloud_tests/README.md)

## [2026-10-13] qf-era-camera-model-calibration | QF-era Pro Kick calibration from a lens-fixed camera model

- change_type: `calibration`
- summary: New calibration for the 2025-07-05 Pro Kick games (Game 2, QF-1, QF-2 share one camera pose), replacing `calibration_qf1_fisheye.yaml` in the `qf1-fisheye` profile. The Marking-3 calibration cannot be reused by a camera turn: image matching across the 15 months finds too few features, and with the checkerboard lens every calibration puts the cameras on the same pole (halfway line, near touchline) but the QF-era cameras about 0.8 m lower (5.6-5.8 m vs 6.4-6.6 m at Marking-3, 6.8-6.9 m in January 2026), so a turn alone leaves QF-1's full points 0.7-1.3 m out on average (up to 2.4 m). Each camera is now fitted to the QF-1 clicks as a physical camera with the lens fixed (6 parameters instead of a free 8-parameter homography; clicks within 50 px of the frame border dropped). It also corrects the lenses: the QF-era files label the cameras the other way round from the bodies, so `camera_intrinsics_qf_era.json` gives each file label its body's lens (the earlier file was solved with the lenses by label). Leave-one-out over the full points: right half 0.37 m (earlier file 0.54 m), left half 0.31 m (earlier 0.62 m). Accuracy state unchanged: `in_sample_only`, held-out validation unavailable, so metres-based metrics stay withheld on these games. Runs keep `left_video` = the `cam0` file.
- affected_areas: [[wiki/core/canonical-two-camera-pipeline]]
- decision_refs: none
- evidence: [record](../../product_pipeline/calibration/QF_ERA_CAMERA_MODEL_2026_10_13.md), [solver](../../scripts/solve_qf_era_calibration.py), [solve report](../../product_pipeline/calibration/evidence/qf_era_camera_model/solve_report.json), [tests](../../product_pipeline/tests/test_qf_era_calibration_solver.py)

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
