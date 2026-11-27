# Your sprints vs your usual: is a match-to-match change bigger than the noise? (2026-11-27)

Research for after the 30 Nov Pro Kick pilot. The idea, borrowed from FitWise AI's running-form work without its 3D
pose (players are about 80 px tall here): compare each player's sprints in this match with their own usual, using
only the position tracks the pipeline already writes. Nothing in the product path, the player app or any existing
output changed. No cloud GPU or AWS was used.

## In short

- **No two whole matches of the same player are on disk.** The only whole matches are QF-1 and QF-2 (5 Jul 2025),
  and they are four different teams (red bibs and a black/white split kit; yellow and white). The only same-player
  pair is the **red-bib team of the 19 Jan 2026 tournament, seen in 90-second clips of game 2 and game 4**. Those
  players were linked by a **manual mapping** (made by Claude from crop sheets, not confirmed by anyone who knows
  them; no app tags exist for any match on disk).
- **On those clips every change is within noise.** In 90 seconds a top speed is uncertain by about ±2 m/s, and
  "late in the match" does not exist.
- **Whole-match noise floor**, from the validated-calibration QF-1 run, on rows the user's hand labels show to be one
  person: a change between two matches is real only if it exceeds **±0.48 m/s top speed** (9% of a typical
  5.4 m/s), **±5.4 hard accelerations per 10 min** (60% of a typical 9), **±1.5 on the late drop-off ratio** (125%
  of a typical 1.2).
- **The product's per-player gates do not make a row one person.** 7 of 13 QF-1 rows that pass them mix players.
  Those rows hold the match's fastest "top speeds" (7.0 m/s from a row that is 30% one player). Top-speed
  test-retest reliability is 0.95 on one-person rows and 0.56 on all gate-passing rows. Calibration choice barely
  matters: two QF-1 calibrations move a labelled player's top speed by a median 0.01 m/s.

**Verdict.**
- **Top speed: worth showing later, with conditions.** Show it only for tag-linked players, over whole matches,
  with "about your usual" for changes under ±0.5 m/s.
- **Hard accelerations: not worth showing per match.** About 20 per match, so chance alone moves the count about
  ±20%.
- **Late drop-off: do not show.** Its noise is larger than the ratio itself.

## What was computed

`product_pipeline/src/product_pipeline/research/sprint_profile_vs_usual.py` recomputes, per player per match:
- **Top speed:** best fully observed 1 s window, capped at 9.5 m/s.
- **Hard accelerations:** ≥ 2.5 m/s² held for ≥ 0.4 s, also as a rate per 10 observed minutes.
- **Late drop-off:** the high-speed share of distance (≥ 4 m/s, the run and sprint zones) in the last quarter ÷
  the first quarter. Quarters split each half around the detected half-time cut.

It does so by calling `distance_metrics.compute_player_metrics_with_quality` on the polished field-map timeline
`run_game` feeds it. The whole-match numbers equal each run's `player_metrics.json` exactly: max difference 0.0
over 20-227 rows per run. Game 4's older run stores distance only, so only distance could be compared there.

A value counts only where `post_game_report`'s own player gates pass:
- the player is a confirmed core team-A/B player;
- coverage is ≥ 40% for top speed, plus ≥ 5 s of clean windows and no cap;
- coverage is ≥ 60% for accelerations;
- coverage is ≥ 70% for drop-off, plus each compared quarter ≥ 50% observed and a whole match (≥ 10 min).

Noise is measured four ways:
1. A block bootstrap (about 1-minute blocks, 1,000 resamples).
2. An odd/even-minute split-half (test-retest).
3. The same footage under two calibrations.
4. Identity purity from the user's QF-1 hand labels. The label pack's 1,941 tracked crops map to rows through
   their track ids, with 0 disagreements against the pack's own run.

MDC95 = 1.96 × √2 × whole-match error is the smallest change between two matches that noise alone produces less than
5% of the time. The floor takes the larger of the bootstrap and split-half estimates. The bootstrap alone
underestimates top-speed noise in short samples, because resampling can never produce a sprint faster than one seen.

| Match | Run | Length | Calibration | Counted (top / accel / drop-off) | Identity link |
|---|---|---|---|---|---|
| Jan-19 game 2 | `output/game2_prokick_90s_420s_seeded` | 90 s clip | bridged, unvalidated | 12 / 11 / 0 | manual map |
| Jan-19 game 4 | `output/game4_prokick_90s_production_v4` | 90 s clip | bridged (run predates the contract) | 9 / 6 / 0 | manual map |
| QF-1 | `output/aws_pilot/qf1_heldout_validated` | 24.4 min, cut 740 s | held-out validated | 13 / 10 / 7 | hand labels (noise only) |
| QF-1, older calibration | `output/aws_pilot/qf1_auto_teams_final` | same footage | in-sample only | 14 / 8 / 7 | hand labels (noise only) |
| QF-2 | `output/aws_pilot/qf2_auto_teams` | 23.6 min, cut 735 s | in-sample only | 14 / 8 / 6 | none (noise only) |

## The same players in two matches (Jan-19 red bibs, 90-s clips; game 2 = their usual)

Map: `docs/research/sprints_vs_usual_2026_11/player_map_jan19_red_bibs.json` (source `manual`, confidence per
player). Not the same person: game 2's G4 (white-blue shorts, black socks) and game 4's G3 (teal sleeves, white socks).

| Player (link confidence) | Game 2 row: top speed, efforts (per 10 min) | Game 4 row: top speed, efforts (per 10 min) | Top speed change ± 2 err | Verdict |
|---|---|---|---|---|
| White tee, hooped socks (high) | G14: 5.15 m/s, 2 (14.3) | G8: 5.06 m/s, 2 (15.4) | −0.09 ± 2.3 | within noise; accel +1.0 ± 28.6, within noise |
| Neon socks (high) | G2: 3.96 m/s, 0 (0.0) | G11: 5.21 m/s, 1: **not counted** | n/a | game 4 labels this row a goalkeeper, so it is not a confirmed player |
| Light-blue shorts (medium) | G11: 5.46 m/s, 1 (accel not counted, 55% coverage) | G2: 3.69 m/s, 0 (0.0) | −1.77 ± 2.0 | within noise (the bootstrap alone said "below usual", z = −2.5) |
| Dark shirt A (low) | G5: 4.23 m/s, 0 (0.0) | G5: 3.38 m/s, 1 (8.6) | −0.85 ± 2.0 | within noise; accel +8.6 ± 28.6 |
| Dark shirt B (low) | G15: 4.53 m/s, 2 (17.3) | G6: 4.05 m/s, 1 (8.1) | −0.48 ± 2.5 | within noise; accel −9.2 ± 28.6 |

Late drop-off is not counted for anyone: a 90-second clip has no late match.

![Change against the usual for the linked red-bib players](../docs/research/sprints_vs_usual_2026_11/sprints_vs_usual.png)

The plot leaves out the two low-confidence links. Error bars are ±2 × the noise of the change. The grey band is the
whole-match floor from QF-1's one-person rows. The clip changes sit inside error bars that are 4-5 times wider than
that band.

## Whole-match numbers (QF-1, validated calibration)

These come from one match each, so they set the noise floor; they are not a comparison. "One person" is the share of
the row's labelled sightings that are the named player.

| Labelled player | Row | One person | Coverage | Top speed | Efforts (per 10 min) | High-speed share Q1 → Q4 | Drop-off |
|---|---|---|---|---|---|---|---|
| p02 headband | G8 | 99% | 83% | 6.68 ± 0.22 | 22 (10.8 ± 2.0) | 39% → 7% | 0.17 ± 0.05 |
| p03 cheque shorts | G4 | 100% | 86% | 5.65 ± 0.23 | 24 (11.5 ± 1.7) | 13% → 14% | 1.05 ± 0.54 |
| p01 long sleeves | G22 | 100% | 85% | 5.40 ± 0.06 | 17 (8.2 ± 1.7) | 7% → 7% | 1.01 ± 0.51 |
| p12 tall | G5 | 96% | 66% | 5.36 ± 0.21 | 9 (5.6 ± 1.9) | 18% → 5% | not counted (coverage < 70%) |
| p04 tattoo leg | G1 | 95% | 89% | 5.26 ± 0.14 | 19 (8.7 ± 2.1) | 6% → 14% | 2.46 ± 4.11 |
| p07 10J | G30 | 100% | 51% | 4.13 ± 0.07 | 5 (not counted, < 60%) | 4% → 6% | not counted |
| *Rows that pass every product gate but mix players* | | | | | | | |
| p11 green shirt | G10 | 88% | 86% | 6.23 ± 0.34 | 12 (5.7 ± 1.5) | 11% → 18% | 1.72 ± 0.79 |
| p13 stockings | G9 | 74% | 70% | 6.53 ± 0.50 | 12 (7.0 ± 2.0) | 22% → 15% | 0.68 ± 0.23 |
| p09 43J | G25 | 45% | 85% | 5.56 ± 0.16 | 13 (6.3 ± 1.3) | 7% → 11% | 1.47 ± 0.56 |
| p07 10J (second row) | G20 | **30%** | 68% | **7.00** ± 0.83 | 12 (7.3 ± 2.3) | 11% → 11% | not counted |

Three more gate-passing rows (p15 ×2, p05) are 42-76% one person.

## Noise floor

| | Top speed | Hard accelerations / 10 min | Late drop-off ratio |
|---|---|---|---|
| Typical value, QF-1 one-person rows | 5.4 m/s | 9.0 | 1.17 |
| Whole-match error (bootstrap median / split-half) | 0.17 / 0.16 | 1.9 / 0.9 | 0.53 / none |
| **MDC95 between two whole matches** | **±0.48 m/s (9%)** | **±5.4 (60%)** | **±1.5 (125%)** |
| Split-half reliability (ICC), one-person rows / all gate-passing rows | 0.95 / 0.56 | 0.75 (5 players) / 0.12 | n/a |
| Between-player SD, one-person rows | 0.82 m/s | 2.3 | 0.95 |
| Same footage, two calibrations (median range per player) | 0.01 m/s | 0.6 | 0.15 |
| QF-2, all gate-passing rows (no labels) | ±1.84 (ICC 0.08) | ±5.3 | ±1.4 |
| 90-s clip, all gate-passing rows | ±1.7 to ±2.1 | ±25 to ±31 | not measurable |

## What it means for the app

- **Show top speed against the usual, but only:**
  - for players whose rows are tag-anchored (app tags feeding `run_game --identity-seeds`);
  - over whole matches;
  - as "faster" or "slower" only beyond ±0.5 m/s, and "about your usual" inside it.

  Without the tag anchor, the "new top speed" a player sees may be a teammate's sprint.
- **Do not show accelerations as a match-to-match change.** Even an infinitely long history leaves this match's own
  error, which is ±3.7 per 10 min (41%). The count could stay as a plain number, or become a several-match average.
- **Do not show late drop-off.** It cannot tell a player who faded from one who finished strong.

## Not measured, and the next step

Real match-to-match change for one player over whole matches was not observed: no such pair exists on disk. The
one open question is whether a real player's top speed changes between matches by more than the ±0.5 m/s band.

**Next step (decided 2026-11-27): wait for tagged Pro Kick pilot matches.**
- Collect 2-3 whole matches per player.
- Take identities from the players' app tags (`run_game --identity-seeds`), not from a manual map.
- Run the matches through `sprint_profile_vs_usual`.

**Parked: processing Jan-19 game 2 and game 4 in full.** Both pass the drift gate against the pose-recovered Game-4
calibration (14/14 and 12/12 windows unchanged per camera). Players-only processing would cost about 2.7 T4-hours
on Colab, or about 10 hours on the Mac. It was parked because:
- it cannot change the verdict on accelerations or drop-off;
- the red-bib map would stay an unconfirmed guess, since nobody here can name the youth team;
- about 5 linkable players is an anecdote, not a rate;
- the two games are about an hour apart on the same evening.

## Reproduce

From this checkout, with the `.vision` venv; runs and labels are the local, gitignored ones named above. It takes
2 min and peaks at 2 GB:

```bash
O=/Users/adityanair/Dev/skillytics/output
P=/Users/adityanair/Dev/skillytics/data_output/player_tracking_gt/qf1_identity_v1
PYTHONPATH=product_pipeline/src .vision/bin/python -m product_pipeline.research.sprint_profile_vs_usual \
  --run jan19_game2=$O/game2_prokick_90s_420s_seeded --run jan19_game4=$O/game4_prokick_90s_production_v4 \
  --run qf1=$O/aws_pilot/qf1_heldout_validated --run qf1_autoteams=$O/aws_pilot/qf1_auto_teams_final \
  --run qf2=$O/aws_pilot/qf2_auto_teams --identity-labels qf1=$P --identity-labels qf1_autoteams=$P \
  --player-map docs/research/sprints_vs_usual_2026_11/player_map_jan19_red_bibs.json \
  --floor-matches qf1 --out-dir $O/research_sprints_vs_usual_2026_11
```

Evidence lives in `output/research_sprints_vs_usual_2026_11/`:
- `summary.json`, `profiles_*.json` and `profiles.csv`;
- the plot;
- `mapping_evidence/`, the crop sheets behind the manual map and the two scripts that drew them.

The crops are of youth players, so they stay out of git. Test: `pytest -q
product_pipeline/tests/test_sprint_profile_vs_usual.py`.
