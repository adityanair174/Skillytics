# Player tags on QF-1 (2026-10-31)

Does the app's tag flow, played by every labelled player, name QF-1's identities well? The players
are simulated from the user's whole-match labels (`data_output/player_tracking_gt/qf1_identity_v1`,
local only); everything after the taps is the product path.

## What was run

1. **First run** (what the app bundle would come from): `run_game` from the AWS bundle
   (`output/aws_pilot/finish_profile`, the finish's own arguments via
   `deploy/aws/pilot/profile_finish.finish_argv`, compute profile `standard`) with
   `--period-breaks 725`. On all labels: identity accuracy 0.679 (the 0.68 baseline).
2. **Taps**: `python -m product_pipeline.research.simulate_player_tag_taps --pack-dir <labels>
   --run-dir <first run> --out-dir <dir>` (options per scenario below). Each player claims the
   first run's identity holding most of their labelled crops, gets that identity's moments
   (`player_tags.select_tag_moments`: 5 stretches, 2 back-ups) and taps the box that is them, or
   says they're not there. A box is known by its tracker track's labelled crops (tracks are pure);
   only boxes the labels say who they are can be a moment's guess. `labels_untagged.json` leaves out
   every labelled crop on a tapped track.
3. **Seeded run**: the same `run_game` with `--identity-seeds <dir>/seeds.json`.
4. **Score**: `evaluate_player_identity_labels.score_identity` on `labels_untagged.json`, for the
   first run and the seeded run alike.

| Scenario | Simulator options | Tags | First run | Seeded |
|---|---|---|---|---|
| All 18 tap, longest clear track first (default) | (none) | 66 | 0.657 | **0.815** |
| All 18 tap, tallest clear box first | `--rank height` | 66 | 0.665 | 0.797 |
| All 18 tap, pack frames only | `--frames pack --rank height` | 64 | 0.669 | 0.821 |
| 9 of 18 tap, draw 0 | `--rank height --adoption 0.5 --draw 0` | 33 | 0.675 | 0.708 |
| 9 of 18 tap, draw 1 | `--rank height --adoption 0.5 --draw 1` | 38 | 0.672 | 0.676 |

`results.json` has every scenario's scores (per team, per half, tapping vs other players, stats
rows) and its tap summary; `taps_<scenario>.json` each player's claimed identity and answers per
stretch; `seeds_<scenario>.json` the seeds the run read (boxes only). Each first-run column is
scored on that scenario's own untagged labels, so it moves a little between rows.

Not shown here: real players (none has tapped yet), any match but QF-1, the R2 store (not set up)
and a cloud finish.
