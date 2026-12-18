---
title: ADR-0012 Ball Tracker V3 on the Pilot Grounds, by the Owner's Decision Against Its Gates
page_type: decision
status: canonical
updated: 2026-12-18
summary: The pilot grounds' slices track the ball with V3 (stuck-camera retry kept as a V2 fallback); run_game's own default stays V2. Taken by the owner although V3 failed R1, R3 and the whole-match team-touch rule.
decision_id: ADR-0012
decision_date: 2026-12-18
decision_type: model
decision_status: accepted
supersedes:
superseded_by:
related_pages:
  - wiki/audit/decisions/ADR-0010-ball-static-spots-and-pitch-filter-default.md
  - wiki/audit/decisions/ADR-0011-touch-classifier-and-directional-possession.md
  - wiki/audit/decisions/ADR-0004-paired-benchmark-v2-benchmark-of-record.md
source_paths:
  - evidence/benchmarks/ball-v3-2026-12/PREREGISTRATION.md
  - evidence/benchmarks/ball-v3-2026-12/ROUND3_PLAN.md
  - evidence/benchmarks/ball-v3-2026-12/WHOLE_MATCH_CHECK.md
  - evidence/benchmarks/ball-v3-2026-12/RESULTS.md
  - product_pipeline/src/product_pipeline/ball_v3/solver.py
  - product_pipeline/src/product_pipeline/gpu/match_chunks.py
  - deploy/aws/pilot/1_setup.sh
artifact_paths:
  - evidence/benchmarks/ball-v3-2026-12/whole-match-qf2-2026-12-18/summary.json
  - evidence/benchmarks/ball-v3-2026-12/whole-match-qf2-2026-12-18/m4_touch_diagnosis.txt
  - product_pipeline/tests/test_ball_stuck_retry.py
---

# ADR-0012 Ball Tracker V3 on the Pilot Grounds, by the Owner's Decision Against Its Gates

## Context

Ball tracker V3 (`ball_v3/`) tracks a slice's ball as a whole, offline, with the motion proposer.
It was built to replace V2 for the January 2027 pilot. It was measured against rules signed
before each look:

- **Round 2 (13 Dec) and round 3 (18 Dec), fresh labelled clips.** R1 (no clip worse than V2)
  failed on one clip both times. R3 (false sightings) failed both times: 70 against a limit of
  48 in round 3. R2 passed. The round-3 stop rule, signed on 16 Dec, said V3 stays opt-in for
  the pilot if round 3 failed.
- **Whole match, QF-2, production slices (18 Dec).** The rule was signed before the Colab run.
  Every slice ran (C1). No camera was stuck (M2). Coverage held (M3). Possession held (M5). M4
  failed: team A's touches on the labelled window came out at 98 against 128 labelled, -23.4%,
  against a limit of 20%. The baseline, V2 + stuck retry, is at -8.6%. Team B is at -2.0%.
  Touch F1 rose, 0.680 to 0.695.
- **Why M4 failed.** V3 kept the ball around the touches it missed. It produced fewer false
  touches (34 against 51) and slightly fewer true ones (113 against 118). The shortfall sits in
  team A's busiest two minutes. The touch stage was tuned on V2's tracks; whether that is the
  cause has not been tested.

## Decision

The owner chose to switch anyway: "i thinnk 24% is fine", then "Switch to V3 anyway". This was
2026-12-18, after the whole-match result and a recommendation to keep V2 + stuck retry for the
pilot. This decision overrides R1, R3 and M4 for the pilot grounds. It does not change the
rules, the evidence or their verdicts.

- **Ground settings.** `deploy/aws/pilot/1_setup.sh` publishes both pilot grounds with
  `"ball_tracker": "v3"` and the proposer weights (`BALL_TRACKER_V3`, default
  `$RIG_GROUND_ID,prokick-qf`). The pilot grounds are `prokick`, the real rig, and `prokick-qf`,
  the QF replays. The ball config is unchanged: it is the product config, as in the whole-match
  check.
- **Stuck retry.** It stays on. It judges V3's pass as it judges V2's. For a stuck camera it
  runs V2's still-lock pass, which is what was tested on QF-2. V3 left no stuck camera on QF-2;
  its largest single spot was 23.4% of a slice, below the 40% trigger.
- **Other runs.** `run_game --ball-tracker` still defaults to `v2`. Every other ground, local
  run and benchmark keeps V2. `BALL_TRACKER_V3=none bash deploy/aws/pilot/1_setup.sh` puts the
  pilot grounds back on V2.

## Consequences

- **Team touches.** On V3 tracks they read low for the busier team: -23.4% on the one labelled
  whole-match window, outside the 20% they were opened on (2026-11-28). The report still shows
  them as an estimate wherever its other checks pass. The pilot-rig re-check of 2026-11-28 still
  applies: team touches close again if either team is outside 20% on a labelled pilot window.
- **Time.** V3's slice time on AWS is unmeasured. On Colab, V3's ball passes took 3.89 T4-hours
  against V2's 2.21 on AWS; that comparison is not like for like. On the same Colab T4, V3
  measured +31%. The 60-minute post-match target needs one AWS run with V3 before the pilot.
- **False sightings.** On the fresh clips V3 reports more false sightings than V2 (R3). The
  report's ball sections keep their own gates.
- **Going back.** Returning to V2 is a ground setting. No code change and no image rebuild are
  needed.

## Read Next

- [[wiki/audit/decisions/ADR-0011-touch-classifier-and-directional-possession]]
- [[wiki/audit/decisions/ADR-0010-ball-static-spots-and-pitch-filter-default]]
- [[wiki/audit/decision-register]]
- [[wiki/audit/product-change-log]]
