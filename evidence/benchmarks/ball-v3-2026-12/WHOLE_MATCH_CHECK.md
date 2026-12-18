# Ball V3: the whole-match check on QF-2 (written 2026-12-18, before the run)

**Signed off by the owner 2026-12-18, before the Colab run** ("Signed off"). The pass rule and baseline below are
fixed from here: any change after the results are seen needs the owner's sign-off again.

**Why.** Round 3 failed (RESULTS.md: R1 one clip, R3 false sightings 70 against a limit of 48), so under the signed
stop rule V3 stays opt-in through the pilot. On 18 Dec the owner asked to switch V3 on anyway ("Let's switch to V3 as
default!"). The recommendation was to check first, and the owner chose that ("Check first"). V3 has only ever run
on clips of up to six minutes. It has never run a whole match through the production path: slices, then the merge,
then the finish, then the report the app reads. This check does that once. If it passes, the switch goes to the
owner as **their decision against the labelled-clip gates**, recorded as such. A pass here does not turn R1 or R3
into passes.

**What it is not.** It is not an accuracy test. QF-2 has no ball labels over the whole match, so "more ball frames"
is not "better". It checks that V3 does no harm at match scale: it does not get stuck, does not lose the ball the
report needs, and does not move the team numbers the app would show. QF-2 is a 2025 tournament match, not the
pilot rig. It is used because it is the match with the spare balls that got V2 stuck (76% of the right camera on
one spot before the stuck retry).

## What runs

1. **Colab, T4** (`product_pipeline/colab/ball_v3_whole_match_qf2.ipynb`; package built by
   `output/ball_v3_2026_12/whole_match/build_colab_package.sh`).
   - `research/ball_v3_match_replay run` re-tracks the ball in all 15 of QF-2's saved AWS slices
     (`output/aws_pilot/finish_qf2`), both cameras.
   - It goes through `gpu/match_chunks.track_chunk_ball`, the code a production slice runs, with
     `--ball-tracker v3`, `--ball-proposer models/ball-proposer-v2.pt`, phase2i weights and the product ball config.
   - It uses the `gpu` profile: both cameras at once, one shared detector. Each slice runs from its warm-up to its end.
   - QF-2's last slice runs first as a quick check.
2. **Mac.**
   - `ball_v3_match_replay assemble` makes a copy of QF-2 whose slices hold V3's passes. Everything else is linked
     unchanged: player detections, identity features.
   - `output/ball_v3_2026_12/whole_match/finish.sh` runs the merge and the finish, with the pilot profile's finish
     settings, then scores the touches on QF-2's labelled window.
3. **The comparison: today's pilot setup, V2 + stuck retry.**
   - It uses QF-2's AWS slices with the 12 Dec Colab stuck-retry passes kept
     (`output/stuck_retry_qf2_2026_12_12/retry_work`).
   - It is finished again by the same `finish.sh` with the same code (label `v2retry`), so the two finishes differ
     only in the slices' ball passes.
4. `evidence/benchmarks/ball-v3-2026-12/whole_match_score.py` applies the rule below.

## The pass rule (fixed before the run)

All of these must hold:

| Rule | What | Bar |
|---|---|---|
| C1 | Every slice runs | 15 of 15 slices, both cameras, no error |
| M2 | Not stuck | The report's `camera_stuck_on_still_object` does not fire; stuck-spot share at most 25% on both cameras (the report's own line), with no stuck retry |
| M3 | Ball kept | Ball coverage at least 60% (the report's gate) and at most 5 points below V2 + retry's; ball frames kept after the post-filter at least 90% of V2 + retry's on each camera |
| M4 | Touches, labelled window | On QF-2 00:00-05:00 (`data_output/ball_events_gt/qf2_touches_v3`): each team's touch count within 20% of the labels (the rule that opened team touches, 28 Nov), and touch F1 at most 0.02 below V2 + retry's (R5's per-window bound) |
| M5 | Possession (what the app shows) | Over the match, before the report's gates: the same team has more of the ball as with V2 + retry, and its share is within 5 points |

**Baseline (V2 + retry, finished with this code on 18 Dec, before the run;
`output/ball_v3_2026_12/whole_match/out_v2retry`).** Identical to the 12 Dec finish of the same slices, so the
code change since then does not move the finish.

| Measure | V2 + retry | V3 must reach |
|---|---|---|
| Stuck-spot share, left / right | 3.8% / 3.7%, check does not fire | at most 25% each, check does not fire |
| Ball coverage | 77.8% | at least 72.8% (and 60%) |
| Ball frames kept after the post-filter, left / right | 30,416 / 29,775 | at least 27,375 / 26,798 |
| Labelled window: team touches (labels / run) | A 128 / 117 (-8.6%), B 50 / 52 (+4.0%) | each team within 20% of the labels |
| Labelled window: touch F1 | 0.680 (precision 0.698, recall 0.663) | at least 0.660 |
| Possession before the gates | team_b 58.3%, team_a 41.7% | team_b leads, 53.3-63.3% |
| Reported: frames the merge drops on another slice's static spot, left / right | 276 / 331 | |
| Reported: fused ball frames | 33,065 | |

**Reported, not judged.**
- V3's ball time on the Colab T4 per slice, against V2's on AWS: V2 took 2.21 T4-hours of ball tracking for QF-2,
  and a full slice 580-949 s. This bears on the pilot's turnaround: the last slice's ball pass is on the clock
  after the whistle.
- Each slice's top-spot share per camera. This shows whether the stuck retry's 40% trigger could fire on a V3 pass.
- Fused ball frames, and the pre-gate pass and tackle counts.
- The report sections' statuses. On QF-2 every ball section is withheld for `calibration_accuracy_unvalidated` in
  both finishes, so the app shows no ball numbers for this match either way. M4 and M5 compare the numbers the app
  would show on a ground whose calibration passes.
- A per-minute chart of ball frames (each camera and the minimap), V2 + retry against V3.

**If it passes:** the owner decides whether to switch V3 on for the pilot grounds, knowing R1 and R3 failed on the
labelled clips. The switch then needs:
- `feature/ball-v3` merged together with the stuck retry (PR #73);
- a decision on what the stuck retry does after a V3 pass;
- a per-ground setting in `1_setup.sh`;
- a worker image rebuild, and a PR.

**If it fails:** V3 stays opt-in for the pilot, as the stop rule already says, and the failure is recorded in
RESULTS.md.

## Inputs (hashes taken when the package was built, 18 Dec)

Package: `data_output/ball_track_v2_gt/ball_v3_whole_match_colab/` (SHA256SUMS there).

| File | sha256 (first 8) |
|---|---|
| `ball_v3_whole_match_qf2_upload.zip` (2.64 GB: QF-2 `run/` with state.json, the 15 slices' chunk.json and inputs/, phase2i and proposer-v2 weights) | b70e8391 |
| `ball_v3_whole_match_code.tar.gz` (feature/ball-v3 at 8932eeb plus uncommitted changes) | 54c8c373 |

Code in the tar: `ball_v3/solver.py` 972cccda (1.4.0, the round-3 solver), `ball_v3/candidates.py` fe0c0bc8,
`ball_v3/track.py` 8f4360ae, `gpu/match_chunks.py` d711f003, `research/ball_v3_match_replay.py` 56b3bd49,
`ball_tracking.py` 055c4b25, `ball_proposer.py` 6080f836. Ball config: the product's
(`ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.static_spots.field_of_play.json`), as on AWS.

**Checks before handing it over (18 Dec, Mac):**
- `ball_v3_match_replay run` on QF-2's last slice (1,201 frames a camera, warm-up included): both cameras
  tracked, top spot 4% left / 22% right over the slice's own 241 frames.
- The same command, run from the unpacked package alone on a 60-frame slice, works. The notebook's Progress and
  Results cells read its output.
- Routing test: a slice's ball pass with `--ball-tracker v3` calls V3 with the proposer, from the warm-up
  (`tests/test_match_chunks.py`).
- Finish smoke test: `assemble --partial` with V3's pass in the last slice and the saved first passes elsewhere.
  The merge, finish, report, touch scoring and `whole_match_score.py` all run on it (label `smoke`). Its rule
  results mean nothing: 14 slices were V2 without the retry, so it reads as stuck, like V2 alone.
- Parallel-vs-serial: on QF-2 frames 0-300, V3 with both cameras at once sharing one detector (as the `gpu` profile
  runs them) gives the same sightings as one camera after the other (300 left, 215 right, identical).
- Scorer test on the 12 Dec finishes: V2 without the retry, scored as if it were V3, fails M2, M3 and M4 (right
  camera 76% stuck, kept frames x0.34, team A touches -22.7%), so the rule catches the known stuck case.

## Result (2026-12-18): FAILS M4. V3 stays opt-in for the pilot

The owner ran the notebook on Colab on 18 Dec. Colab replaced the machine twice, after slices 2 and 3, and the job
carried on from the saved slices. All 15 slices finished: solver 1.4.0, `gpu` profile, both cameras. Results:
`data_output/ball_track_v2_gt/ball_v3_whole_match_results` (SHA256SUMS 578d395f). On the Mac,
`ball_v3_match_replay assemble` rebuilt QF-2 with V3's passes, `finish.sh v3` finished it, and
`whole_match_score.py` scored it. Evidence: `whole-match-qf2-2026-12-18/` (summary.json, the chart, the touch
scores and merge reports, and the M4 diagnosis).

| Rule | V2 + retry | V3 | |
|---|---|---|---|
| C1 every slice runs | | 15 of 15, both cameras | pass |
| M2 not stuck | 3.8% / 3.7%, check silent | 3.7% / 3.7%, check silent (no stuck retry) | pass |
| M3 coverage | 77.8% | 78.3% | pass |
| M3 kept ball frames, left / right | 30,416 / 29,775 | 27,914 / 28,406 (x0.918 / x0.954) | pass |
| M4 team touches on the labelled window, A / B | 117 / 52 (-8.6% / +4.0%) | 98 / 49 (**-23.4%** / -2.0%) | **FAIL** |
| M4 touch F1 on the labelled window | 0.680 (P 0.698, R 0.663) | 0.695 (P 0.769, R 0.635) | pass |
| M5 possession before the gates | team_b 58.3% | team_b 56.3% | pass |

**Reported.**
- **Time:** V3's ball passes took 3.89 T4-hours on Colab, against V2's 2.21 on AWS (x1.76; per slice x1.34-2.28).
  These are not like for like: Colab has 2 CPU cores and the AWS machine 4. On the same Colab T4, the window test
  measured V3 at +31% over V2. V3's AWS time is unmeasured.
- **Top spot per slice:** at most 23.4% (left, slice 12). Most slices are below 16%.
- **Merge drops** on another slice's static spot, left / right: 486 / 264 (V2 + retry 276 / 331).
- **Fused ball frames:** 33,277 (33,065).
- **Before the gates:** touches 703 (696), passes 321 (338), tackles 63 (57).
- **The report:** both finishes withhold every ball section, for `calibration_accuracy_unvalidated`.
- **Mac vs T4:** the same last slice tracked on the Mac and on the T4 agrees, 790 of about 794 sightings common
  on the left, 868 of 868 on the right (3 more than 5 px apart).

**Why M4 fails** (`m4_touch_diagnosis.txt`):
- **V3 does not lose the ball where it misses touches.** At each of the 13 labelled touches V2 + retry finds and V3
  misses, V3 has the fused ball on at least 12 of the 31 frames around it, about as often as V2.
- **V3's ball path yields fewer touches:**
  - 147 in the window against 169;
  - fewer false ones: 34 unmatched against 51;
  - slightly fewer right ones: 113 matched against 118.
- **V2's count sat near the labels partly because its false touches made up for its misses.**
- **The shortfall is in minutes 2-3 of the window,** team A's busiest stretch: 37 labelled touches in minute 3,
  V3 19 against V2 28. That is where the right camera's ball frames dip in the chart.
- **The touch stage was built and tuned on V2's ball tracks** (V3 did not exist then). Whether that is the cause is
  not tested here.

**Decision:** under the signed rule, V3 stays opt-in for the pilot, as the round-3 stop rule already said. The pilot
runs V2 + stuck retry.

## Owner decision (2026-12-18): switch to V3 on the pilot grounds anyway

After the result above and a recommendation to pilot on V2 + stuck retry, the owner said "i thinnk 24% is fine",
then "Switch to V3 anyway". The pilot grounds (`prokick`, `prokick-qf`) now run V3 in their slices, with the stuck
retry kept as a V2 still-lock fallback (`deploy/aws/pilot/1_setup.sh`, `BALL_TRACKER_V3`). This overrides M4 here, and
R1 and R3 from rounds 2 and 3. The rule and its verdict above stand unchanged. Record:
[ADR-0012](../../../wiki/audit/decisions/ADR-0012-ball-tracker-v3-on-the-pilot-grounds.md).
