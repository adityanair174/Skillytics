# Ball stats for the Pro Kick pilot (end of December 2026): what is wrong, and a staged plan

Written 28 Nov 2026 on `feature/ball-stats` (from main 337e3b2). A decision document: nothing is built yet except two
research tools that produced the numbers below. Aditya decides the gates and the stages.

## Where the stats come from today

| Step | Code |
|---|---|
| Touches | `touch_detection.detect_touches` (ADR-0011): peaks in the fused ball track's velocity change with a team player within 3 m, kept by a 14-feature logistic classifier trained on QF-1 (`configs/touch_classifier.v1.json`), 0.4 s merge, ±8 s stoppage rule |
| Passes, interceptions, tackles | `game_analytics.classify_ball_moves` over consecutive touches: teammate = completed; other team after >= 3 m = intercepted; under 3 m = tackle |
| Report gate | `post_game_report._metric_eligibility`: touches, passing and tackles are `withheld` (`ball_events_unvalidated`) unless `validation.<stat>.passes` is true in the model config. There is no directional tier for them: passing would jump straight to `available` |
| App | `app_bundle.public_metrics` -> `trust.onTheBall`. A directional value already renders as "about N" (rounded to 5), so the personal slots need a passing gate and data, not new UI |

## Measured on the labels we have

Main's touch classifier, reanalysed on the AWS runs (`research/reanalyse_touches`), scored with
`research/evaluate_touch_labels` on all five labelled windows (25 minutes, two matches of the 2025 QF tournament):

| Window | Touch count | Pass count | Completion gap (points) | Tackles, labels / run | Right player |
|---|---|---|---|---|---|
| QF-1 03:00-08:00 | +39% | +44% | 12.9 | 3 / 20 | 63% |
| QF-1 16:00-21:00 | +33% | +39% | 13.9 | 3 / 12 | 78% |
| QF-2 05:00-10:00 | -9% | 0% | 3.6 | 13 / 9 | 82% |
| QF-2 15:00-20:00 | -12% | -2% | 7.0 | 10 / 11 | 69% |
| QF-2 00:00-05:00 | -3% | +7% | 5.9 | 8 / 21 | 78% |

Team-level touches, passes and completion pass the proposed bar on all three QF-2 windows and fail on both QF-1 windows.
Tackles are 73 against 37 labelled over the five windows.

**Per person** (new `research/person_touch_counts`: QF-1's ten labelled minutes, counted per person through the identity
labels, on the 27 Nov re-runs with no tags, 9 of 18 players tapping, and all 18 tapping):

| QF-1, 10 min | No tags | 9 tapping | All 18 tapping |
|---|---|---|---|
| Players within 25% of their labelled touches | 14% | 8% | 42% |
| Median error per player | 77% | 43% | 50% |
| Touches credited to that person's row | 40% | 49% | 56% |

The run-row check in `evaluate_touch_labels` (18-46% of players within 25% per window) flatters this, because a row
that holds two people over a match is also the row the labels resolve to. Even a coarse claim ("busier than most of
your team", thirds within a team) has a rank correlation of 0.0-0.43 here. The person truth comes partly from the run's
own rows (68% of touches; 19% from labelled tracklets), so it is an estimate.

## Why: one cause per error

New `research/diagnose_ball_events` redoes the touch stage with its internals kept (it reproduces the pipeline's 749
QF-2 touches exactly) and gives each error one cause. Five windows pooled:

| Extra touches (250) | Share |
|---|---|
| In a labelled dead ball (out, foul, goal, until the restart) | 44% |
| Duplicate within 1 s of a real touch: same player 23%, opponent 16%, teammate 9% | 48% |
| Timing, other | 7% |
| Ball-track jump | 1% (14 of 250 have any jump or camera switch within ±7 frames) |

| Missed touches (219) | Share |
|---|---|
| Ball lost while a camera sat on a spare ball (79 of QF-2's 185 misses, 1 on QF-1; 52 of the 63 with a known place are in that camera's end) | 37% |
| Two real touches within ~0.9 s, one kept | 29% |
| The touching player has no team label | 6% |
| The real ball was rejected by fusion (clamp or velocity) | 6% |
| No contact signal in the ball track | 6% |
| Ball 3 m or more from the player | 5% |
| Other (classifier, stoppage rule, not detected) | 11% |

| Wrong player (149 of 567 matched touches with a known player) | Share |
|---|---|
| Duel: an opponent nearer the ball | 36% |
| Ball position 3 m or more off | 26% |
| One person split into two ids at one spot | 16% |
| Ball-track jump, teammate, not tracked, timing | 21% |
| Fusion picked the other camera's ball | 1% |

The suspected causes, ranked:
1. **Spare-ball lock**: the biggest ball-tracking cause, on QF-2. The still-lock rule is on main (PR #59) but off by
   default (`...static_spots.field_of_play.still_lock.json`), and was never scored on the labelled windows. Caution: phase2j also un-stuck that camera and found more
   ball frames but no more touches (the extra frames added false contacts).
2. **Identity**: 16% of wrong players inside a window, and the main reason per-person counts fail over a match.
3. **Ball-track jumps** and **fusion picking the wrong camera**: minor (1-6%). Not worth a fix for these stats.
4. Not on the list but the largest: **dead balls and duplicates** in the touch layer (92% of extra touches).

Game 4 has no touch labels: its ground truth scores the ball detector per camera, not touches or passes.

## Staged plan

**Stage 1: team touches, passes and completion as directional.** Decision around 12 Dec.
1. Spare-ball fix: run the still-lock config (already on main, off by default) on the labelled clips on Colab, decide
   by a rule written before the run. Asking before it becomes the ball default.
2. Dead-ball state: grow the ±8 s stoppage rule into a live/dead state (ball off the pitch, ball unseen, ball still at
   an edge or a spot, players standing), tuned leave-one-match-out.
3. Quick touches: decide the touch sequence jointly instead of candidate by candidate (duplicates against merged
   touches are the same trade-off).
4. Report: a directional tier for team ball stats and the run-level withholds below.
5. Clean test: a real match on the pilot rig, two 5-minute windows labelled (taps, then who touched it). Nothing is
   shown unless it passes there too: QF-1 and QF-2 are from another pose, recorder and year.
6. Evidence and display: a touch timeline strip with dead balls shaded, per-touch frames with the ball and the
   credited player, and the labelled comparison; the team line in the app's "The ball" card.

Likelihood: possible, about even. QF-2 already passes; QF-1 needs about 20 points of over-count removed without
pushing QF-2 under -20%.

**Update, 28 Nov (later the same day): lower than even.** Measured per team, as a team stat would show it, team
touches pass on one window of five and team passes on none: QF-2's pooled counts passed because one team's misses
cancelled the other's extras. A dead-ball state learned on one match does not transfer to the other (playbook round
18). The next evidence is the still-lock Colab test: with QF-2's stuck camera fixed, both matches should err the same
way (too many touches), and a precision fix can then be judged on both. The report's team gates are built (0.10.0 on main) and
stay closed until a team check passes.

**Update, 28 Nov (evening): the still-lock test failed its rule.** The lock stayed on two of QF-2's three windows: the
"spare ball" is two balls side by side, which the rule pools into one place (playbook round 20). On the window where
it let go, QF-2 over-counts like QF-1 (touches +15%, passes +30%). With the dead-ball filter on top, the windows where
the ball is seen run +6% to +31% on touches and +18% to +35% on passes; pooled over both teams, the ±20% bar is met on
one window of three. So Stage 1 needs, in order: the two-ball fix (built, opt-in: `static_spot_split_neighbours`; on
90 s of the stuck window the right camera's frames on the spare balls fell from 76% to 0.7%) and one Colab run of that
setting only (about 4 T4-hours, about 8 units; base results are reused), judged by a rule on what the tracker
controls; the duplicate fix; then the pilot-rig windows as the clean test. Ball defaults stay as they are until a rule
passes and the ADR-0004 per-camera benchmark is run.

**Update, 28 Nov (later): duplicate touches, and what Stage 1 can still deliver.** Duplicates cannot be told from real
touches one by one (timing, a player's run of touches and ball travel all overlap; playbook round 21, as rounds 11 and
16). Counts can still be right: with the dead-ball filter plus counting a player's touches within 0.8 s once, or the
dead-ball filter at 10% real loss alone, every team's touch count is within ±20% on the three windows where the ball
is seen (QF-1 both, QF-2 00:00). The rule fixed for the next check: each team within ±20% on all five windows once
QF-2's camera is unstuck (the split Colab run), then the pilot-rig windows decide. Team passes and completion are out
of reach for the pilot: QF-1's team A passes stay 24-65% over under every rule, from dead-ball knock-abouts and the
ball brushing past players, so Stage 1 narrows to team touches and passes move to Stage 3.

**Update, 28 Nov (night): passes.** The scorer's pass yardstick was unfair to the run (labelled pairs with a touch
that has no player never count, about a tenth of passes); it now also reports passes like for like, which moves each
team's error by 0-9 points. The real limit: even with the labels' player and team on every touch, team passes stay up
to 24% off, and with every extra touch removed they fall 14-40% under, because a pass needs two touches in a row found
and credited right (playbook round 22). Team passes and completion need touches found and real near 90% and the right
player near 90% (today 68-87%, 60-79%, 63-82%): after the pilot.

**Update, 28 Nov (night): quick touches.** Not recoverable on this ball track (playbook round 23): of the 507
candidates the 0.4 s merge drops, 9% are a missed touch, and they look exactly like the junk peaks around every real
contact; the contact peaks exist (75% of quick touches), so the limit is telling them apart, not finding them. Quick
touches are 10% of touches. Stage 1 item 3 (deciding the touch sequence jointly) is dropped for the pilot;
`research/quick_touches` re-checks it on a better ball track (the 12-MP recording test).

**Update, 28 Nov (night): dead balls judged with their neighbours.** Dead-ball touches come in runs, so averaging each
touch's dead-ball evidence with its neighbours within 5 s catches more of them for no more real touches lost (73%
against 63% at the 10% setting; playbook round 24). With it, every team's touch count is within 10% on the three
windows where the ball is seen, and team passes within 10% on two of them (QF-1 16:00 and QF-2 00:00); QF-1 03:00's
passes fail from team errors (identity). This is rule C in the check fixed for the split Colab results, next to rules
A and B. Passes still wait on identity, but less than round 22 suggested.

**Update, 28 Nov (night): team errors.** 11-25% of matched touches have the wrong team, about 80% from duels (the
touch given to an opponent beside the ball) and about a fifth from split-off rows with no team (playbook round 25).
The team of neighbouring touches, the ball's motion and image-space boxes did not improve who touched it. Giving
split-off rows a team from their colour is the one lever left (upper bound: +2-3 points of team accuracy, QF-1 03:00
passes to +20% / -18%); it changes the team step, so it is a follow-up, not part of Stage 1.

**Update, 28 Nov (night): touch teams, built and off by default.** `team_detection`'s `touch_team_min_observations`
gives teamless rows (split-off track pieces, and players whose two kits are too close for the minimap's colour floor)
the nearer kit for the touch stage only (playbook round 26). With rule C it puts the right player up 1-4 points and
the right team up 1-4 points on four windows, and finds more of the labelled touches where teamless players touch the
ball; team touch counts stay within 20% but less tight, and QF-1 03:00's team passes still fail. It is carried as a
variant for the split Colab results and the pilot-rig windows; turning it on is a separate decision.

**Update, 28 Nov (night): tackles.** 8 of the run's 58 tackles match one of the labels' 37 (playbook round 27). Every
touch on the wrong team makes up to two fake changes of team, and 14-20% of touches are on the wrong team, so tackles
(and balls won, about twice the labels' count) need touch-level team accuracy near 97% against 80-86% today.
Possession changes between spells of at least 1 s are within 30% on every window, but count how often the ball changes
hands, not who won it. Tackles stay withheld for the pilot (Stage 3).

**Update, 28 Nov (night): the still-lock re-run passes, and rule C passes the touch-count check.** The fix frees
QF-2's right camera on all three windows (spare-ball share 74-83% -> 0-1%) and finds 7 points more of the labelled
touches (playbook round 28). With QF-2 unstuck, rule C (the dead-ball filter judged with neighbours) keeps every
team's touch count within 20% on all five windows (worst -18.5%); rules A and B fail on QF-2 05:00. Team touches under
rule C are the pilot candidate. Still to do: rule C in the pipeline and the report's team touches gate, the still-lock
fix as the ball default (Aditya's OK and the ADR-0004 benchmark), and the pilot-rig windows as the clean test.

**Update, 28 Nov (late): rule C is in the pipeline; team touches stay gated.** The touch stage now marks touches while
the ball is dead (`dead_ball_filter`, `configs/dead_ball_filter.v1.json`, on by default; playbook round 29). A marked
touch keeps the ball for possession, so possession and who had more of the ball are unchanged, but it is not counted as
a touch, pass or tackle. The dead-ball model holds the team touches verdict: closed until two labelled windows of a
pilot-rig match keep both teams within 20%. Then its `validation.team_touches.passes` becomes true and the report
shows each team's touches as an estimate (directional); passes and tackles stay withheld. Still to do: the pilot-rig
windows (about an hour of labelling), the still-lock fix as the ball default, and the team touches line in the app.

**Update, 28 Nov (late): team touches opened now, on the QF-1 and QF-2 windows (Aditya: "Open it now").** The report
shows each team's touch count for the whole match as an estimate on a 30 fps match whose other checks pass (QF-1: team
A 284, team B 221; QF-2 stays withheld for its calibration). The pilot-rig windows are now a re-check rather than the
gate: if either team is outside 20% there, team touches close again (`passes: false`). The app does not show them yet.

**Update, 29 Nov: a stuck camera is caught, not fixed; the still-lock fix fails the benchmark of record.** The report
flags a camera whose tracker sat on one spot for over 25% of the match and at least 2 minutes, and withholds that
match's ball stats (playbook round 31: QF-2's right camera 76%; QF-1 3.5-5.9%, Pro Kick game 2 5.1-6.4%). The
still-lock fix frees QF-2's camera on its windows but failed the per-camera benchmark of record (round 32): on the Pro
Kick camera 0 clip it added 6 false sightings on players (bound 5) and found the ball in one more frame; the other
nine clips were unchanged. It stays opt-in (`product_pipeline/BALL_TRACKER_STILL_LOCK_2026_11.md`). A stricter
version is proposed, not started.

**Update, 29 Nov (research): retry stuck slices is proposed instead of a stricter fix.** The benchmark failed because
today's tracker sits on a spectator's two balls while the match ball is out of view (the post-filter then deletes
those frames), and the fix made it search instead; every other clip already has false sightings on 8-45% of its
labelled no-ball frames. On the labelled windows the fix is what puts QF-2's team touches within 20% (10 of 10
team-windows, against 6 of 10 with today's settings). A stuck camera shows on every 148-s slice (46-91% on one spot,
against at most 27% anywhere else in QF-1 and QF-2), so the proposal is to re-track only a camera's stuck slices
with the fix and leave the default alone. A short-chain filter against false sightings was tried and rejected: it
loses touches. Not built: needs Aditya's go-ahead and one T4 confirmation run on Colab (about 1.5 T4-hours).
QF-1, QF-2 and the failing clip are all Pro Kick, so spare balls beside the pitch are to be expected at the pilot.

**Stage 2: your touches, directional, for tagged players only.** Build the gate and the person-space check; expect the
slot to stay dark for the pilot. Moving from 42% to 80% of players within 25% needs better attribution in duels, ball
positions and identity, none of which is a December fix.

**Stage 3, after the pilot: your passes, and tackles** (team and personal). Tackles need the duplicate fix (opponent
duplicates make most of the extra tackles) and labelled pilot matches.

## Gates (proposed)

Every check must hold on every labelled window, including at least one from the pilot rig. "Available" (an exact
number) is out of scope for the pilot.

| Stat | Directional ("about", rounded) | Available |
|---|---|---|
| Team touches | count within ±20% | within ±10% |
| Team passes | count within ±20% | within ±10% |
| Team completion | within ±10 points | within ±5 points |
| Team tackles | count within ±25% pooled per match, and who won more right on every window | within ±10% |
| Your touches | tagged rows only; 80% of players within ±25% (per person, pooled per match); 80% of touches credited to the right person | 90% within ±10% |
| Your passes | tagged rows only; 80% of players within ±25% on attempts; completion within ±15 points | not before the pilot |
| Your tackles won | tagged rows only; 80% of players within ±1 | not before the pilot |

Run-level withholds (per match): ball found in under 70% of live play; a camera on a still object for over 20% of the
match (QF-2's right camera: 74%); touches with a team label under 90%; not 1080p30; calibration not validated
(existing). Per player: coverage under 60%; row not tag-anchored in every period.

## Cost

- Cloud: none needed. The touch layer runs on the Mac (about 10 s per match to reanalyse). GPU tests on Colab:
  still-lock on the labelled clips about 2-3 T4-hours (4-6 of the ~200 units); optional whole-match ball re-runs of QF-1
  and QF-2 about 4.5 T4-hours (about 9 units).
- Optional AWS, only with an OK: processing a pilot-rig test match before the pilot is a production run, about $1-2
  for a 10-minute recording or $6-7 for 50 minutes (on-demand T4).
- Aditya's time: about 1 hour to label two windows of a pilot-rig match; about 15 minutes to set the gates.
- Build: Stage 1 about a week; Stage 2's gate and display about three days.

## Reproduce

```bash
PYTHONPATH=product_pipeline/src .vision/bin/python -m product_pipeline.research.reanalyse_touches \
  --run-dir output/aws_pilot/qf2_auto_teams --out-dir <out>/qf2
PYTHONPATH=product_pipeline/src .vision/bin/python -m product_pipeline.research.evaluate_touch_labels \
  --pack-dir data_output/ball_events_gt/qf2_touches_v3 --run-dir <out>/qf2 --out-json score.json
PYTHONPATH=product_pipeline/src .vision/bin/python -m product_pipeline.research.diagnose_ball_events \
  --run-dir output/aws_pilot/qf2_auto_teams --pack-dir data_output/ball_events_gt/qf2_touches_v3 --out-json diag.json
PYTHONPATH=product_pipeline/src .vision/bin/python -m product_pipeline.research.person_touch_counts \
  --identity-pack data_output/player_tracking_gt/qf1_identity_v1 --touch-pack data_output/ball_events_gt/qf1_touches_v1 \
  --run-dir <reanalysed output/research_top_speed_tags_2026_11_27/{no_tags,half9,all18}> --out-json person.json
```

QF-1 windows use `output/aws_pilot/qf1_heldout_validated` and `qf1_touches_v1` (score each window with `--window`).

The dead-ball model is retrained from the still-lock evidence caches (`<still_lock>` is
`output/ball_events_evidence_2026_11_28/still_lock`); the output matches the shipped config exactly:

```bash
PYTHONPATH=product_pipeline/src .vision/bin/python -m product_pipeline.research.train_dead_ball_filter \
  --cache-dir <still_lock>/dead_ball_cache --timeline-root <still_lock> --run qf1_split:qf1_touches_v1 \
  --run qf2_split:qf2_touches_v1,qf2_touches_v2,qf2_touches_v3 \
  --count-check <still_lock>/count_rules_split_ruleC.json \
  --open-team-touches "adityanair174, 2026-11-28: Open it now" --out product_pipeline/configs/dead_ball_filter.v1.json
```
