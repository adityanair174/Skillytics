"""Count rules for team touches: a player's quick repeat touches count once."""

from __future__ import annotations

from product_pipeline.research.count_rules import same_player_merge


def _touch(frame, player, probability):
    return {"aligned_frame_index": frame, "player_id": player, "probability": probability}


def test_a_players_quick_repeat_touches_count_once_keeping_the_likelier():
    touches = [
        _touch(100, 7, 0.3),
        _touch(118, 7, 0.6),  # 0.6 s later, same player: one touch, the likelier kept
        _touch(130, 4, 0.5),  # another player: kept
        _touch(140, 4, 0.2),  # 0.33 s after player 4: merged into it
        _touch(200, 7, 0.4),  # 2.3 s after player 7's last: a new touch
    ]
    kept = same_player_merge(touches, fps=30.0, seconds=0.8)
    assert [(t["aligned_frame_index"], t["player_id"]) for t in kept] == [(118, 7), (130, 4), (200, 7)]


def test_the_merge_is_off_at_zero_and_counts_the_boundary_as_within():
    touches = [_touch(100, 7, 0.3), _touch(124, 7, 0.2)]  # exactly 0.8 s apart at 30 fps
    assert len(same_player_merge(touches, fps=30.0, seconds=0.8)) == 1
    assert len(same_player_merge(touches, fps=30.0, seconds=0.0)) == 2
    assert touches[0] == _touch(100, 7, 0.3)  # inputs are not changed
