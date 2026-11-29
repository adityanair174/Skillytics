"""Touches credited to the wrong team, by cause, from ``diagnose_ball_events`` and the run's player teams.

A wrong-team touch moves a pass between the teams or turns it into an interception, so team passes suffer most. With
the labels' "who touched it" clicks each matched touch with the wrong team is one of:

- ``given_to_an_opponent``: the run credited another row, of the other team (a duel or a crowd at the ball);
- ``labelled_row_teamless``: as above, and the labelled player's row has no team, so the run could not credit them;
  split-off pieces of a player's track are left out of the team step (``team_detection``: under 15% presence);
- ``row_on_the_wrong_team`` / ``row_mixes_two_teams``: the right row, whose team is wrong, or which the labels put on
  both teams (an identity merge across teams);
- ``labelled_player_unknown``: no player box under the click.

On the still-lock runs (28 Nov 2026), 11-25% of matched touches had the wrong team; about 80% were given to an
opponent and about 19% belonged to a teamless split-off row, while whole rows on the wrong team were near zero
(playbook round 25).

    PYTHONPATH=product_pipeline/src .vision/bin/python -m product_pipeline.research.team_errors \\
      --diag <diag_<run>_<pack>.json> --player-metrics <bundle>/player_metrics.json [--diag ... --player-metrics ...]
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

RUN_TEAMS = ("team_a", "team_b")


def label_to_run_teams(matched: Sequence[Mapping[str, Any]]) -> Dict[str, str]:
    """The labels' A/B as run teams: each letter goes to the run team it was most often matched with."""
    pairs = Counter((m["label_team"], m["team"]) for m in matched if m.get("team") in RUN_TEAMS)
    return {letter: max(RUN_TEAMS, key=lambda team: pairs[(letter, team)]) for letter in ("A", "B")}


def team_error_causes(matched: Sequence[Mapping[str, Any]], team_of_row: Mapping[int, Optional[str]]) -> Dict[str, int]:
    """Counts of matched touches by team outcome and, for wrong ones, by cause."""
    to_run = label_to_run_teams(matched)
    rows_labelled: Dict[int, Counter] = {}
    for m in matched:
        if m.get("labelled_player") is not None:
            rows_labelled.setdefault(int(m["labelled_player"]), Counter())[m["label_team"]] += 1
    out: Counter = Counter()
    for m in matched:
        if m.get("team") not in RUN_TEAMS:
            out["run_team_unknown"] += 1
            continue
        if to_run[m["label_team"]] == m["team"]:
            out["right_team"] += 1
            continue
        labelled = m.get("labelled_player")
        if labelled is None:
            out["labelled_player_unknown"] += 1
        elif int(labelled) == int(m["player"]):
            mixed = len(rows_labelled.get(int(labelled), {})) == 2
            out["row_mixes_two_teams" if mixed else "row_on_the_wrong_team"] += 1
        elif team_of_row.get(int(labelled)) is None:
            out["labelled_row_teamless"] += 1
        else:
            out["given_to_an_opponent"] += 1
    return dict(out)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Wrong-team touches by cause.")
    parser.add_argument("--diag", type=Path, action="append", required=True)
    parser.add_argument("--player-metrics", type=Path, action="append", required=True, help="One per --diag.")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args(argv)
    if len(args.diag) != len(args.player_metrics):
        parser.error("give one --player-metrics per --diag")
    result: Dict[str, Any] = {}
    for diag_path, metrics_path in zip(args.diag, args.player_metrics):
        rows = json.loads(metrics_path.read_text(encoding="utf-8"))
        team_of_row = {int(r["global_player_id"]): r.get("team_id") for r in rows}
        diag = json.loads(diag_path.read_text(encoding="utf-8"))
        for window_id, window in diag["windows"].items():
            counts = team_error_causes(window["events"]["matched"], team_of_row)
            known = sum(v for k, v in counts.items() if k != "run_team_unknown")
            wrong = known - counts.get("right_team", 0)
            key = f"{diag_path.stem}:{window_id}"
            result[key] = {"counts": counts, "wrong_team_share": round(wrong / known, 3) if known else None}
            print(f"{key:40} wrong team {wrong}/{known}: {counts}")
    if args.out_json:
        args.out_json.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
