"""Touches from contact (research prototype): the ball changes velocity next to a player."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from product_pipeline.research.contact_touches import ContactSettings, ball_track, detect_touches, passes_from

V = 1.0 / 6.0  # 5 m/s at 30 fps


def ball_frames(xs):
    return [{"ball_detected": x is not None, "ball_xy_m": None if x is None else [x, 10.0]} for x in xs]


def bounce_path():
    """+x until frame 50, back -x until frame 70, then +x again: two reversals 20 frames (0.67 s) apart."""
    xs = []
    for f in range(120):
        if f <= 50:
            xs.append(10 + V * f)
        elif f <= 70:
            xs.append(10 + 50 * V - V * (f - 50))
        else:
            xs.append(10 + 30 * V + V * (f - 70))
    return xs


def positions(n, players):
    frame = {"players": [{"global_player_id": gid, "x_m": x, "y_m": y, "team_id": team} for gid, x, y, team in players]}
    return {f: frame for f in range(n)}


def test_ball_track_fills_short_gaps_only():
    xs = [float(i) for i in range(40)]
    for f in (10, 11, 12):  # 3-frame gap
        xs[f] = None
    for f in range(20, 35):  # 15-frame gap
        xs[f] = None
    xy = ball_track(ball_frames(xs), 0, 40, replace(ContactSettings(), smooth_frames=1))
    np.testing.assert_allclose(xy[10:13, 0], [10.0, 11.0, 12.0])
    assert np.isnan(xy[25, 0])


def test_a_reversal_next_to_a_player_is_a_touch_for_that_player():
    # Player 7 stands between the two reversal points (1.67 m from each); player 9 is far away.
    players = [(7, 10 + 40 * V, 10.0, "team_a"), (9, 30.0, 20.0, "team_b")]
    touches = detect_touches(ball_frames(bounce_path()), positions(120, players), 0, 120, ContactSettings())
    assert [t["player_id"] for t in touches] == [7, 7]  # receive and play on: two touches 0.67 s apart
    assert abs(touches[0]["aligned_frame_index"] - 50) <= 2 and abs(touches[1]["aligned_frame_index"] - 70) <= 2
    # With a longer spell the second contact is the same player dribbling, not a new touch.
    one = detect_touches(
        ball_frames(bounce_path()), positions(120, players), 0, 120, replace(ContactSettings(), new_spell_after_s=1.0)
    )
    assert len(one) == 1 and one[0]["last_contact_frame"] >= 68


def test_no_player_within_reach_means_no_touch():
    players = [(9, 30.0, 20.0, "team_b")]
    assert detect_touches(ball_frames(bounce_path()), positions(120, players), 0, 120, ContactSettings()) == []


def test_passes_follow_consecutive_touches():
    touches = [
        {"aligned_frame_index": 10, "player_id": 1, "team_id": "team_a"},
        {"aligned_frame_index": 40, "player_id": 2, "team_id": "team_a"},
        {"aligned_frame_index": 70, "player_id": 3, "team_id": "team_b"},
        {"aligned_frame_index": 90, "player_id": 3, "team_id": "team_b"},
        {"aligned_frame_index": 120, "player_id": 4, "team_id": None},
    ]
    passes = passes_from(touches)
    assert [(p["from_frame"], p["to_frame"], p["success"]) for p in passes] == [
        (10, 40, True),
        (40, 70, False),
        (90, 120, False),
    ]
    assert passes[-1]["from_team"] is None  # a pass to a player with no team is unknown, not a turnover
