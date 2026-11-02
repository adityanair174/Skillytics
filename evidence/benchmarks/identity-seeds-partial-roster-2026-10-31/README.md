# Player tags when only part of the roster taps (QF-1, 2026-10-31)

With `run_game --identity-seeds`, when 9 of QF-1's 18 players tapped themselves the tagging players
gained but the others lost (0.75 -> 0.72 and 0.64 -> 0.58 over two draws), and players with a clean
stats row fell 8 -> 7 and 6. This folder holds the cause, the fix (`seed_together_min` in
`associate_global_reid.py`) and the full-run scores before and after.

## Cause

In `_apply_identity_seeds`, a record in a cluster that is not mostly one player's was named after
the nearest tagged player whenever it was within `seed_record_distance_max` (0.2), and a cluster
was named a player whole when 80% of its detections were within 0.2 of them, tag or no tag. With
every player tagged, the nearest prototype is a fair contest. With half tagged, an untagged player
has no prototype, so a look-alike teammate who tagged takes their tracks. Replaying the function on
the run's own inputs (same partition as the seeded runs below), labelled crops it named by distance
alone in non-whole clusters:

| Scenario | right | untagged player's, named a tagger | another tagger's |
|---|---|---|---|
| 9 of 18, draw 0 | 221 | 403 | 77 |
| 9 of 18, draw 1 | 169 | 432 | 60 |
| all 18, default | 171 | - | 65 |

Nearly all of the wrong ones sat in clusters holding no tag of the player they were named after:
in clusters with no tag at all, 359 / 346 untagged players' crops against 38 / 50 right. Draw 1
also named untagged p04's main cluster (71 crops) after tagged p12 as a whole, from proximity votes
alone.

Comparing a record with its own cluster's mean is not enough: a tagless fragment of a tagged player
looks as much like its own cluster as like the player, so the all-18 result fell to 0.79-0.80
(guarding every record without its player's tag) and margins on that test traded the two off.
Appearance alone cannot tell a look-alike's cluster from a fragment (draw 1: untagged p04 and p11's
clusters are 0.05-0.07 from tagged p12; real fragments in the all-18 run are 0.04 from their
player). Time can: a fragment of a player is never on camera with them, another player is.

## Fix

Where each tagged player is: the frames, per camera, of their records named in clusters holding
their tag. A cluster holding no tag that is on camera with a player at least `seed_together_min`
(0.5) times as often as chance would put them together (chance = the cluster's frames times the
share of the camera's frames the player is seen in) is someone else: it is not named that player
whole, and a member is named them only when closer to them than to the rest of its cluster
(detection-weighted mean without the record). Clusters holding a tag, and tagless clusters not seen
with the player, are named as before; so is the one-player-per-camera overlap step.

0.5 is halfway between never together (0, a fragment) and chance (1, another player). On QF-1 the
tagless clusters the old rule raided were together 0.5-1.8 of chance with the look-alike and the
fragments that lose to their own cluster 0-0.17; 0.25, 0.5 and 0.75 gave the same scores (offline
replay).

## What was run

1. **First run**: `run_game` from the AWS bundle (`output/aws_pilot/finish_profile`, the finish's
   own arguments via `deploy/aws/pilot/profile_finish.finish_argv`, compute profile `standard`) with
   `--period-breaks 725`, no tags (unchanged by this fix: without tags the output is identical).
2. **Taps**: `python -m product_pipeline.research.simulate_player_tag_taps --pack-dir
   data_output/player_tracking_gt/qf1_identity_v1 --run-dir <first run> --out-dir <dir>` (PR #45;
   options per scenario below). `seeds_<scenario>.json` here are the seeds the runs read, the same
   bytes as PR #45's `evidence/benchmarks/player-tags-qf1-2026-10-31/`.
3. **Seeded runs**: the same `run_game` with `--identity-seeds seeds_<scenario>.json`, once with
   the code before this fix (PR #45's study runs) and once with it.
4. **Score**: `evaluate_player_identity_labels.score_identity` on each scenario's
   `labels_untagged.json` (the labels local only, `data_output/`), as PR #45's study. "Tagging" and
   "untagged" are each group's crops on the identity the scorer assigns to each player; stats rows
   count players with a `player_metrics.json` row holding at least 75% of their sightings.

`results.json` has every score (per team, per half, per player) and each run's
`identity.identity_seeds` report.

## Results

Overall identity accuracy; then the tagging players' and the untagged players' share; stats rows
holding at least 75% of a player's sightings (in brackets: of untagged players). Each scenario is
scored on its own untagged labels, so the first-run column moves a little between rows.

| Scenario (simulator options) | First run | Seeded, before | Seeded, this fix |
|---|---|---|---|
| 9 of 18 tap, draw 0 (`--rank height --adoption 0.5 --draw 0`) | 0.675; 0.59 / 0.751; 8 (5) | 0.708; 0.70 / 0.716; 7 (5) | **0.735; 0.72 / 0.749; 8 (5)** |
| 9 of 18 tap, draw 1 (`--rank height --adoption 0.5 --draw 1`) | 0.672; 0.705 / 0.637; 8 (3) | 0.676; 0.768 / 0.577; 6 (2) | **0.716; 0.793 / 0.634; 7 (3)** |
| All 18 tap, longest clear track first (default; none) | 0.657; 8 | 0.815; 12 | **0.819; 12** |
| All 18 tap, tallest clear box first (`--rank height`) | 0.665; 8 | 0.798; 10 | **0.798; 10** |
| All 18 tap, pack frames only (`--frames pack --rank height`) | 0.669; 8 | 0.821; 12 | **0.822; 12** |

The untagged players' net change against the first run is -2 labelled crops of 744 (draw 0) and -2
of 678 (draw 1), was -26 and -41; per player at most -0.02 (p04 and p11, draw 1), and p18 +0.14 (draw 1). Black/white
kit, 9 of 18: 0.62 -> 0.63 and 0.58 -> 0.60; red bibs 0.79 -> 0.83 and 0.77 -> 0.83 (first run 0.84 /
0.83). Every full run reproduces the offline replay of `_apply_identity_seeds` on the dumped inputs
exactly (same partition, same scores).

Draw 1's stats rows are 7, not 8: tagged p14 falls 0.63 -> 0.41 before and after this fix (their
tags land in a cluster that also holds p05's tag), a tagging player's problem this change does not
touch.

Not shown: any match but QF-1 (the 0.5 is not tuned, but QF-1 is the only match with labels), real
taps, other adoption shares than 50%.
