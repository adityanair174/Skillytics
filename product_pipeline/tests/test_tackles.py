"""Tackle diagnostics: causes, balls won that stick, and smoothed possession changes."""

from __future__ import annotations

from product_pipeline.research.tackles import balls_won, possession_changes, tackle_causes


def _t(frame, team, player=1, restart=False):
    return {"frame": frame, "team": team, "player": player, "restart": restart}


def test_a_ball_won_counts_only_when_the_winner_keeps_it():
    seq = [_t(0, "A"), _t(30, "B"), _t(60, "A"), _t(90, "B"), _t(120, "B")]
    moves = [
        {"kind": "tackle", "from_frame": 0, "to_frame": 30},  # B wins it and loses it at once: not kept
        {"kind": "pass", "outcome": "intercepted", "from_frame": 30, "to_frame": 60},
        {"kind": "tackle", "from_frame": 60, "to_frame": 90},  # B wins it and plays on: kept
    ]
    assert balls_won(seq, moves, ("tackle",)) == {"B": 1}
    assert balls_won(seq, moves, ("tackle", "intercepted")) == {"B": 1}


def test_possession_folds_away_short_spells_and_joins_the_team_either_side():
    # A for 2 s, B for 0.3 s (a touch brushed by an opponent), A again for 2 s, then B for good.
    seq = [_t(0, "A"), _t(60, "B"), _t(69, "A"), _t(129, "B"), _t(200, "B")]
    assert possession_changes(seq, hold_s=1.0) == {"B": 1}  # A, then B: one change
    assert possession_changes(seq, hold_s=0.1) == {"B": 2, "A": 1}


def test_tackle_causes_tell_an_extra_touch_from_a_wrong_team():
    labelled = [_t(0, "A", 1), _t(30, "A", 2), _t(90, "B", 3)]
    labelled_moves = [{"kind": "tackle", "from_frame": 30, "to_frame": 90}]
    run = [_t(0, "A", 1), _t(31, "B", 7), _t(60, "A", 2), _t(91, "B", 3)]
    run_moves = [
        {"kind": "tackle", "from_frame": 0, "to_frame": 31},  # 31 is the labels' A touch at 30, credited to B
        {"kind": "tackle", "from_frame": 31, "to_frame": 60},  # 60 matches no labelled touch: an extra
        {"kind": "tackle", "from_frame": 60, "to_frame": 91},
    ]
    causes = tackle_causes(labelled, labelled_moves, run, run_moves, {60: "duplicate:opponent"}, tolerance=15)
    assert causes == {
        "labels_same_team": 1,
        "winning_touch_extra:duplicate:opponent": 1,
        "losing_touch_extra:duplicate:opponent": 1,
    }
