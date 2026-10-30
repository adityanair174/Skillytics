---
title: ADR-0009 Practice Sessions and Off-Pitch Projection Support
page_type: decision
status: canonical
updated: 2026-10-11
summary: Practice sessions confirm players by presence and movement instead of team seeds, and detections far beyond the pitch no longer count against projection support.
decision_id: ADR-0009
decision_date: 2026-10-10
decision_type: product
decision_status: accepted
supersedes:
superseded_by:
related_pages:
  - wiki/core/calibration.md
source_paths:
  - product_pipeline/src/product_pipeline/practice_session.py
  - product_pipeline/src/product_pipeline/post_game_report.py
  - product_pipeline/src/product_pipeline/metric_projection.py
  - product_pipeline/src/product_pipeline/run_game.py
  - product_pipeline/PRODUCT_DECISIONS.md
artifact_paths:
  - product_pipeline/tests/test_practice_session.py
  - product_pipeline/tests/test_post_game_report.py
---

# ADR-0009 Practice Sessions and Off-Pitch Projection Support

## Context

The post-game report counts a player only once seeded into Team A or Team B,
because seeds separate players from referees and staff. A practice or kickabout
has no sides, so none of its players could ever be confirmed, and no individual
metric could publish. Separately, in daylight the Pro Kick cameras see people on
the neighbouring ground ~30 m beyond the far touchline; they counted against the
projection-support share (~40% exact) while on-pitch players sat at ~84%, below
the 80% publish gate.

## Decision

Add `run_game --session-type practice`. A practice decides players by presence
and movement: at least 45 frames, at least 15% of the polished minimap, at
least 10 m/min, and a sustained top speed of at least 1.5 m/s, which excludes
people sitting by the goal even when jitter or a brief ID swap fakes some distance. The report (schema and
gate policy 0.5.0) confirms practice players without teams, publishes touches
without team labels, and marks possession and passing withheld as
`not_applicable_practice_session`. A practice's production readiness skips the
presence and longest-gap continuity gates, because people step off and come back
and ReID correctly reconnects them across the gap (distance already splits at
gaps; the teleport and calibration gates still apply), and the 80% exact-projection
publish gate is graded on the confirmed players' positions only
(`projection_support_confirmed_players`), not on spectators by the sideline.
Practice touches also ignore the analytics warnings that only describe team labels
or pass candidates (`TEAM_OR_PASS_ANALYTICS_WARNINGS`); any other warning still
marks them low confidence. Match
semantics are unchanged.

In all sessions, projection-support percentages exclude detections projecting
more than 3 m outside the pitch, reported separately as `off_pitch_excluded_count`.
Approved by adityanair174 on 2026-10-10 (practice sessions, off-pitch filter) and 2026-10-11 (practice continuity and publish-gate basis).

## Consequences

- practice sessions can publish distance, speed, efforts, heatmaps and touches
  when calibration, coverage and identity gates pass
- identity quality becomes the binding constraint for practice metrics: a player
  split across IDs still fails the per-player coverage gates
- substitutes, keepers behind the line and sideline spectators within 3 m still
  count toward support; a broken calibration cannot hide behind the filter
  because the calibration gate is independent

## Review Triggers

- reopen if practice core-player rules admit spectators or drop real players in
  operator review
- revisit the 10 m/min movement floor if goalkeeper-style practice drills appear
- revisit the 3 m margin for grounds where players warm up further from the lines

## Read Next

- [[wiki/audit/decision-register]]
- [[wiki/audit/product-change-log]]
- [[wiki/core/canonical-two-camera-pipeline]]
