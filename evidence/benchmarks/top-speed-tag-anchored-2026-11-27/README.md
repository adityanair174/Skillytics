# Top speed waits for the player's own tags (QF-1, 27 Nov 2026)

Question: does a row named by a player's own tags hold one person, so a top speed shown for it is theirs?
`results.json` has every row.

## What was run

1. `run_game` from `output/aws_pilot/finish_profile`: the AWS QF-1 bundle, with detections reused and no model run. It used the pilot's identity settings (`--identity-mode reid --team-seeds auto --period-breaks 725`, compute profile `standard`).
2. Three scenarios:
   - no tags, as at the pilot's first publish;
   - all 18 players tapping (`seeds_all_players_longest_track.json`);
   - 9 of 18 tapping (`seeds_half_players_draw0.json`).

   The seeds come from `evidence/benchmarks/identity-seeds-partial-roster-2026-10-31/`. The no-tag and all-18 runs used `main` at 8b33676. The 9-tag run used this branch, so it also shows the fix holding back untagged rows.
3. Purity uses the QF-1 hand labels (`data_output/player_tracking_gt/qf1_identity_v1`, local only). Labels are matched to each run's person boxes by IoU ≥ 0.5 (`evaluate_player_identity_labels.run_ids_for_crops`).
   - "One person" is the share of a row's labelled sightings that are its tagged player. For an untagged row, it is the share of the row's most common label.
   - "Can't tell" crops are ignored. Referee and non-player crops count against the row.

This bundle's calibration has no held-out evidence, so every top speed is withheld for the whole run. The rows below pass every player-level top-speed gate (coverage, sustained windows, cap). That is what would show with a validated calibration, such as the pilot's Marking-3.

## Results

| Scenario | Rows passing the player gates | Tagged rows ≥ 90% one person | Untagged rows ≥ 90% one person |
|---|---|---|---|
| No tags (first publish) | 16 | none tagged | 6 of 16. The fastest, 7.04 m/s, is 48% one person |
| All 18 tap | 14 | 10 of 13 | 1 of 1 (a referee's row) |
| 9 of 18 tap | 15 | 4 of 7 | 5 of 8, all now held back |

- **Mixed tagged rows:** p14 (55% with all 18 tapping, 61% with 9), p09 (84%, 76%) and p18 (83%, 38%).
- **Tag spread predicts purity.** Rows whose tags fall in both halves are one person in 13 of 15 cases. Rows with tags in one half only are one person in 1 of 5 cases.
- **A referee is counted as a player.** In all three runs, a row of referee sightings (96%) passes as a confirmed player.

## Conclusion

- Without tags, most rows that would show a top speed mix players. Gates 0.9.0 hold every one of them back (`identity_not_tag_anchored`).
- Tags help but do not guarantee one person: across both tagged scenarios, 14 of 20 tagged rows passing the gates are one person.
- **A candidate next rule, not applied:** also require the player's tags in every period. On these runs it would show 13 of 15 rows that are one person, and drop the 4 mixed one-half rows plus one clean row (p06). This is one match and 20 rows; it would need tag times recorded in the identity summary.
