---
title: ADR-0011 Touches From the Touch Classifier; Team Possession Shown as Directional
page_type: decision
status: canonical
updated: 2026-11-28
summary: Match touches come from ball contact kept by a learned classifier, and team possession is shown as a directional estimate; touches and passing stay withheld until their own labelled checks pass.
decision_id: ADR-0011
decision_date: 2026-11-01
decision_type: model
decision_status: accepted
supersedes:
superseded_by:
related_pages:
  - wiki/audit/decisions/ADR-0010-ball-static-spots-and-pitch-filter-default.md
  - wiki/audit/decisions/ADR-0009-practice-sessions-and-off-pitch-support.md
source_paths:
  - product_pipeline/src/product_pipeline/touch_detection.py
  - product_pipeline/src/product_pipeline/game_analytics.py
  - product_pipeline/src/product_pipeline/post_game_report.py
  - product_pipeline/src/product_pipeline/run_game.py
  - product_pipeline/configs/touch_classifier.v1.json
  - product_pipeline/src/product_pipeline/dead_ball_filter.py
  - product_pipeline/configs/dead_ball_filter.v1.json
  - docs/agent-playbooks/ball-events-benchmark-v1.md
artifact_paths:
  - product_pipeline/tests/test_touch_detection.py
  - product_pipeline/tests/test_post_game_report.py
---

# ADR-0011 Touches From the Touch Classifier; Team Possession Shown as Directional

## Context

Touches, possession and passing were withheld on every report. Labelled touches on four 5-minute windows of two
matches (QF-1 03:00-08:00 and 16:00-21:00, QF-2 05:00-10:00 and 15:00-20:00) measured why: the proximity rule
starts a touch whenever the nearest player within 2 m changes. Team A's possession share was 2.2, 16.0, 8.0 and 9.8
points off the labels. A logistic regression on 14 features of ball-contact candidates (velocity change next to a
team player), trained on the QF-1 labels, found more real touches and the right team more often on QF-2, which it
never saw.

## Decision

In a match `run_game --touch-detector classifier` (the default) takes touches from
`touch_detection.detect_touches` with `configs/touch_classifier.v1.json`. Each touch holds the ball for its team until
the next one, at most 10 s; keepers take their own team from the touches around them. Practice sessions and runs
without Team A / Team B keep the proximity rule.

Re-run on the two whole matches and scored per window, team A's share is 6.9, 6.0 (QF-1, training windows), 4.6 and
1.2 (QF-2, never trained on) points off: each within the 10-point bar. The report (`post_game_report/0.6.0`) shows
team possession as **directional**, with a `team_possession` block, and never as available. Touches and passing in a
match are withheld (`ball_events_unvalidated`) until the model config records a passing check for them; a player's
own time on the ball follows touches. A run at a frame rate the model was not checked at (only 30 fps so far) gets no
validated stat.

Passes are counted as football stats count them (`game_analytics.classify_ball_moves`, set by adityanair174 on
2026-11-02), for the pipeline and the labels alike. To a teammate is a completed pass. To the other team after the
ball moved at least 3 m is a pass intercepted. To the other team where the ball barely moved is a tackle: not a pass,
counted as a tackle won and a ball lost. A pass followed by the other team's restart went out of play (unsuccessful).
A player's own next touch is not a pass. Classifier passes have no plausibility filter. Approved by adityanair174 on 2026-11-01 ("move the touch classifier into the pipeline with team
possession as directional").

## Consequences

- 2026-11-02: a fifth labelled window (QF-2 00:00-05:00, fresh) put team possession 16.3 points off, so by this ADR's own rule possession is withheld again until a method passes every labelled window (benchmark playbook, round 13)
- 2026-11-02, by adityanair174: possession is shown as who had more of the ball (even within 5 points of 50%), which matched all five labelled windows; no percentage is shown. The next labelled window is its first clean test (round 14)
- 2026-11-02: the stoppage rule is in the pipeline: no touch while the team median speed over ±8 s is under 0.7 m/s (passed its pre-set check; round 15)
- 2026-11-28, approved by adityanair174 ("Yes, build it", for rule C and the team touches gate): the dead-ball filter is in the pipeline (`dead_ball_filter`, `configs/dead_ball_filter.v1.json`). A touch while the ball is dead is marked: it still holds the ball (possession unchanged) but is not counted as a touch, pass or tackle. Checked leave-one-window-out, every team's touch count was within 20% on all five labelled windows (worst -18.5%); team touches stay withheld until two labelled windows of a pilot-rig match pass the same check (rounds 24, 28, 29)
- 2026-11-28, by adityanair174 ("Open it now"): team touches are open on the labelled windows' evidence: each team's touch count is shown as directional on a 30 fps match whose other checks pass; two labelled windows of a pilot-rig match re-check it, and it closes again if either team is outside 20% there (round 30)

- team possession can reach the player app as an estimate; per-player touches and passes cannot yet
- touch counts are 39-61% high on QF-1 (dead balls, duplicates) and 9-12% low on QF-2, which is why touches stay
  withheld; the who-touched-it labels (benchmark playbook) are the next measurement
- the evidence is one ground, one camera era, 1080p30; a 15 fps or 12 MP recording needs its own labelled check
  before the frame-rate gate admits it
- in a match, a run that falls back to the proximity rule now shows no ball stat at all, where the old gates could
  have published one

## Review Triggers

- reopen when the who-touched-it answers are scored: touches and passing get their own checks, and the possession
  check gains per-player evidence
- re-check possession on the first labelled Pro Kick match, and on any recording format other than 1080p30
- reopen if a labelled window lands more than 10 points off team possession
- revisit the 10 s hold if long dead balls (keeper holding, ball out of the cage) inflate one team's share

## Read Next

- [[wiki/audit/decisions/ADR-0010-ball-static-spots-and-pitch-filter-default]]
- [[wiki/audit/decisions/ADR-0009-practice-sessions-and-off-pitch-support]]
- [[wiki/audit/decision-register]]
- [[wiki/audit/product-change-log]]
