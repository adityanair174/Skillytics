---
title: ADR-0010 Ball Tracker Default With Learned Static Spots and a Pitch Filter
page_type: decision
status: canonical
updated: 2026-10-12
summary: The production ball-tracker config ignores objects that stay still for 30 s (including what it reported on them earlier) and keeps its broad searches on the pitch.
decision_id: ADR-0010
decision_date: 2026-10-12
decision_type: model
decision_status: accepted
supersedes:
superseded_by:
related_pages:
  - wiki/audit/decisions/ADR-0003-frozen-hybrid-moderate-ball-baseline.md
  - wiki/audit/decisions/ADR-0004-paired-benchmark-v2-benchmark-of-record.md
  - wiki/core/canonical-two-camera-pipeline.md
source_paths:
  - product_pipeline/BALL_TRACKER_STATIC_SPOTS_PITCH_FILTER_2026_10_12.md
  - product_pipeline/src/product_pipeline/ball_track_manager_v2.py
  - product_pipeline/src/product_pipeline/field_of_play.py
  - product_pipeline/src/product_pipeline/ball_tracking.py
  - product_pipeline/configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.static_spots.field_of_play.json
  - product_pipeline/PRODUCT_DECISIONS.md
artifact_paths:
  - product_pipeline/tests/test_ball_track_manager_v2.py
  - product_pipeline/tests/test_field_of_play.py
  - product_pipeline/tests/test_ball_tracking.py
---

# ADR-0010 Ball Tracker Default With Learned Static Spots and a Pitch Filter

## Context

ADR-0003 froze the hybrid_moderate tracker line as the baseline that candidates must beat on
the benchmark of record (ADR-0004); the phase2i weights with the 4x8 exit-gate config became the
production recipe on 2026-07-04. On the 2026-10-10 Pro Kick practice that recipe followed
marker discs, a spare ball and a turf mark while the real ball went untracked: while a track
is held only a local box is searched, so a confident static object is never let go. Freed
from those, the tracker then found the ball of the game on the neighbouring ground.

## Decision

The production ball-tracker config is
`ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.static_spots.field_of_play.json`
(weights unchanged). An object that stays within 6 px for 30 s becomes a static spot and is
never the ball; positions reported on it during its lifetime are dropped after the run; broad
searches skip what lies wholly more than 3 m off the pitch (mask from the game's calibration)
and drop candidates there, while the local search stays unfiltered so a ball in the air is
still followed. On the paired benchmark it scores 71 vs 59 of 133 IoU>=0.25 hits and 107 vs 115
of 512 false-sighting frames (loose found 403 vs 401 of 474); on the practice video the ball
marker sat on junk in 0 of 32 sampled moments (old: 9) and both cameras agree on the ball in 83%
of shared frames (old: 36%). Approved by adityanair174 on 2026-10-12.

## Consequences

- a ball resting untouched for 30 s or more is not shown while it rests
- ball tracking takes about 1.7x longer, because a tracker that cannot sit on a static object
  searches for the real one
- the pitch filter depends on a correct per-game calibration; the per-game pose check
  (ADR-0008) is what keeps a moved camera from hiding part of the pitch
- research runs of the promoted config need a mask (`research.build_field_of_play_mask`);
  the manager refuses to run the filter without one
- candidate trackers are now compared against this config, not the exit-gate config

## Review Triggers

- reopen if operator review finds resting match balls that matter (free kicks, corners held
  over 30 s) being dropped
- revisit the 3 m margin for grounds where play spills further past the lines
- measure the pitch filter at night once a night pose has a calibration
- revisit if ball-tracking runtime blocks post-match delivery

## Read Next

- [[wiki/audit/decisions/ADR-0003-frozen-hybrid-moderate-ball-baseline]]
- [[wiki/audit/decisions/ADR-0004-paired-benchmark-v2-benchmark-of-record]]
- [[wiki/audit/decision-register]]
- [[wiki/audit/product-change-log]]
