# Ball V3, round 3: plan (2026-12-13, owner asked "Yes, plan round 3")

**Owner approval: "Yes, start building" (in chat, 13 Dec, after reading this plan), including the stop rule.**

This is the plan, not the pre-registration. As in round 2, the pre-registration is written after the fixes are
built and checked on development data, and before V3 runs on any new clip; the owner signs it off first.

## Where V3 stands

Round 2's one look (RESULTS.md) failed two rules: R1 on one clip (jan19_g3_cam1 lost 12 on-ball frames, limit
5.3) and R3 on the total (79 false sightings, limit 70). V3 beat V2 on every total (on-ball 81.0% vs 63.7%,
off-ball 17 vs 59, loose 392 vs 355, false 79 vs 140). R4, R5 (development windows) and R6 (T4) pass.
V3 stays opt-in; the pilot default is V2 with the stuck retry unless round 3 passes.

## What failed, from the round-2 labels (now development data)

1. **A nudged ball at rest (R1, jan19_g3_cam1).** The match ball rests at (1590, 588) for ~4.5 s, a player
   rolls it ~27 px (about 2.5 ball widths) to (1563, 579), and it rests there until the clip ends (frames
   1043-1340). That rest is the clip's only static cluster: not launched (the clip ends first), not arrived (the
   roll is under the 4-width reach), so it is judged a spare ball and dropped. 13 of the 20 frames V3 loses
   against V2 are this rest.
2. **A second ball during a stoppage (R1 and R3, jan19_g3 both cameras).** For ~6 s (frames 832-1010) a
   ball-like object (score ~0.67, 8 px, still) sits at (1135, 460) on cam1 / (1650, 450) on cam0 while the real
   ball rests partly hidden at (1590, 588). It rests for less than 8 s (`static_min_s`), so it is never a static
   cluster and never penalised; V3 follows it: 17 false sightings and most of the clip's off-ball frames.
   V2 follows it too on cam0.
3. **A resting match ball hidden under a player (R3, QF-1).** V3 keeps reporting the rest at its spot on frames
   labelled occluded: ~11 false sightings, at the right place but counted false by the rule.
4. **Short sits at a window's end and on other still objects (R3).** E.g. qf1_13m_cam1 sits 2 s at the bottom
   edge at the clip's end (11 false), jan19_g4_cam0 43 frames at one spot (6 false).

Of V3's 79 false sightings, only 7 are within 3 ball widths of a ball seen within 1.5 s (carrying through a short
occlusion); 49 come where no ball is seen for 1.5 s either side.

**Production has the same edge.** Each GPU chunk tracks the ball from 960 frames (32 s) before its start to its
end (`match_chunks.BALL_WARMUP_FRAMES`), with no frames after it; slices are 2.5 min (`slice_frames` 4440). A
ball resting at a slice's end would be dropped the same way.

## Fixes to build (solver only; Stage 1 and its cost unchanged)

Each starts from a unit test built from the observed case, like round 2's four solver tests.

- **F1. Arrival through a nudge.** A rest that begins within reach of where the match ball was last (a short
  rest or the path), soon after, inherits its match-ball standing, even when the roll is under 4 widths.
- **F2. Window edges.** A rest still going at the solve window's end cannot show a launch, so missing launch
  alone does not make it a spare ball there (likewise missing arrival for a rest present from the first frame);
  it is judged on what can be seen.
- **F3. Short still objects.** A still ball-like object that is neither launched nor arrived is penalised even
  when it rests under 8 s, so the path stays with the real ball (approach chosen on development data: a lower
  minimum for unlaunched, unarrived rests, or a continuity preference when two still candidates coexist).
- **F4. Hidden rests and edge sits.** Report a resting ball only on frames where it is detected; look at the
  window-end sits (cases 3 and 4) and fix them only if the cause is clear.

## Development checks before the pre-registration (no new clip involved)

- Round 2's fresh set (spent): every clip within its R1 limit and the totals passing with a margin (false
  sightings no more than ~60 against the limit of 70, so the new clips' different mix does not decide it).
- Old benchmark (spent) and the tuning set: no clip worse than 1.3.0 beyond noise.
- R4 and R5 on the 12 Colab windows re-solved: QF-2's spare ball must stay rejected (F1-F3 touch the same
  rules that fixed it) and touch F1 must not fall.
- R6: a solver-only change leaves Stage 1's calls unchanged, so round 2's T4 pricing stands; if F4 or anything
  else changes Stage 1, R6 is re-run on a T4.

## The round-3 test (same as round 2, with its lessons)

- **10 new clips**: the same mix (two Jan-19 games, a Pro Kick tournament game, QF-1, the Night Game; both
  cameras), on spans chosen by round 2's rule, now also at least 30 s from round 2's spans. **"Play on" is
  checked every 5 s across the whole 45 s on both cameras**, not on one thumbnail (round 2's night lesson).
  Candidate sources: later spans of Jan-19 Games 1-4, Pro Kick Game1/Game2, QF-1's free slices, the Night Game
  after 17:30.
- Both trackers run on this Mac exactly as in round 2 (~5 h for 10 clips); 75 frames per clip by the same rule;
  the owner labels 750 frames (~60-75 min); labels frozen; **one look**; gates R1-R6 unchanged.
- If it passes: before any ground switches, a whole-match Colab run (QF-2 for spare balls, the Night Game) to
  check the report's top-spot withholding and the app's outputs; then the owner decides the default per ground.

## Stop rule (recommended)

Round 3 is the last round before the pilot. If it fails, V3 stays opt-in through the pilot, and labelled pilot
matches become the material for any later round. More rounds before the pilot would mostly fit the test.

## Timeline (pilot: second week of January)

| when | what |
|---|---|
| 14-15 Dec | build F1-F4 with their tests; development checks |
| ~16 Dec | write the round-3 pre-registration (clip list by rule, code hashes); owner signs off; cut clips; Mac runs (~5 h) |
| ~17 Dec | owner labels 750 frames; one look; recorded |
| 18-22 Dec | if it passes: whole-match Colab check (owner runs it); owner decides the default per ground |
| by early Jan | wiring for the pilot grounds, or V2 + stuck retry as now |

## Cost

Mac time (~5 h of runs), ~60-75 min of the owner's labelling, and a Colab session only if round 3 passes.
No AWS or Modal.
