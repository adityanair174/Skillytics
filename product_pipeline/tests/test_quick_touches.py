"""Quick-touch diagnostics: the merge replay matches the touch stage, and the contact helpers."""

from __future__ import annotations

import numpy as np
from product_pipeline.research.quick_touches import least_squares_change, peak_recall, quick_set, replay_merge
from product_pipeline.touch_detection import decide


def _row(frame, player):
    return {
        "frame": frame,
        "player_id": player,
        "team_id": "team_a",
        "ball_xy_m": [0.0, 0.0],
        "player_xy_m": [0.0, 0.0],
        "distance_m": 0.5,
        "velocity_change_mps": 2.0,
    }


def test_the_merge_replay_keeps_what_the_touch_stage_keeps_and_names_the_keeper():
    rows = [_row(100, 1), _row(108, 2), _row(115, 1), _row(200, 3), _row(205, 3)]
    probability = np.array([0.3, 0.5, 0.2, 0.4, 0.1])
    kept, dropped = replay_merge(rows, probability, threshold=0.15, merge_frames=12)
    touches = decide(rows, probability, 0.15, 12, 7.5)
    assert [r["frame"] for r in kept] == [t["aligned_frame_index"] for t in touches] == [108, 200]
    # 100 lost to 108 (likelier), 115 to 108, and 205 is below the threshold, never a candidate.
    assert [(r["frame"], k) for r, k in dropped] == [(100, 0), (115, 0)]


def test_quick_touches_and_peak_recall():
    assert quick_set([100, 110, 200, 300, 330], 12) == {100, 110}
    assert peak_recall([102, 250], [100, 110, 200], 6) == {100: True, 110: False, 200: False}


def test_least_squares_change_sees_a_turn_and_not_a_straight_run():
    t = np.arange(40, dtype=float)
    straight = np.stack([t * 0.2, np.zeros(40)], axis=1)
    turn = straight.copy()
    turn[20:, 0] = turn[20, 0] - (t[20:] - 20) * 0.2  # the ball comes back at frame 20
    assert np.nanmax(least_squares_change(straight, 5, 30.0)) < 1e-9
    change = least_squares_change(turn, 5, 30.0)
    assert int(np.nanargmax(change)) == 20 and np.nanmax(change) > 10
