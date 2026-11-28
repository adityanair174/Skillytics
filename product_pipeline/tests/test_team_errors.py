"""Wrong-team touches by cause."""

from __future__ import annotations

from product_pipeline.research.team_errors import label_to_run_teams, team_error_causes


def _m(label_team, run_team, player, labelled):
    return {"label_team": label_team, "team": run_team, "player": player, "labelled_player": labelled}


def test_wrong_team_touches_are_split_by_cause():
    matched = [
        _m("A", "team_b", 1, 1),  # right team (A is the run's team_b)
        _m("A", "team_b", 1, 1),
        _m("A", "team_b", 2, 2),
        _m("A", "team_b", 2, 2),
        _m("B", "team_a", 3, 3),
        _m("B", "team_a", 3, 3),
        _m("B", "team_a", 3, 3),
        _m("A", "team_a", 3, 1),  # given to row 3, an opponent: labelled row 1 has a team
        _m("A", "team_a", 3, 9),  # labelled row 9 has no team in the run
        _m("B", "team_b", 2, 2),  # row 2 is labelled on both teams: a row mixing two teams
        _m("A", "team_a", 3, None),  # no player box under the click
        _m("B", "goalkeeper", 5, 5),  # keeper not resolved to a team
    ]
    assert label_to_run_teams(matched) == {"A": "team_b", "B": "team_a"}
    teams = {1: "team_b", 2: "team_b", 3: "team_a", 5: "goalkeeper", 9: None}
    assert team_error_causes(matched, teams) == {
        "right_team": 7,
        "given_to_an_opponent": 1,
        "labelled_row_teamless": 1,
        "row_mixes_two_teams": 1,
        "labelled_player_unknown": 1,
        "run_team_unknown": 1,
    }
