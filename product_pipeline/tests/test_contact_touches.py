"""Touches from contact (research prototype): the ball changes velocity next to a player."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from product_pipeline.research.contact_touches import (
    ContactSettings,
    ball_track,
    dead_ball_triggers,
    detect_touches,
    passes_from,
    resolve_keeper_teams,
    restart_spot_ok,
)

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
    for f in range(17, 37):  # 20-frame gap: longer than the 15 frames filled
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


def test_only_players_with_a_team_or_the_keeper_role_are_credited():
    # An unassigned id (a referee or a fragment) stands on the reversal point; a team_a player is 1.5 m away.
    players = [(7, 10 + 50 * V, 10.0, "unassigned"), (8, 10 + 50 * V, 11.5, "team_a")]
    first = detect_touches(ball_frames(bounce_path()), positions(120, players), 0, 120, ContactSettings())[0]
    assert first["player_id"] == 8
    loose = replace(ContactSettings(), credit_teamless=True)
    assert detect_touches(ball_frames(bounce_path()), positions(120, players), 0, 120, loose)[0]["player_id"] == 7


def test_each_keeper_takes_the_team_that_plays_with_them():
    def t(frame, player, team, x):
        return {"aligned_frame_index": frame, "player_id": player, "team_id": team, "player_xy_m": [x, 13.0]}

    touches = [
        t(0, 3, "team_a", 8.0),
        t(30, 26, "goalkeeper", 1.0),  # left keeper, between two team_a touches
        t(60, 4, "team_a", 9.0),
        t(90, 9, "team_b", 30.0),
        t(120, 17, "goalkeeper", 36.0),  # right keeper: team_b plays the ball just before it
        t(150, 17, "goalkeeper", 36.0),
    ]
    resolve_keeper_teams(touches, (37.25, 27.75))
    assert touches[1]["team_id"] == "team_a" and touches[1]["keeper"]
    assert touches[4]["team_id"] == touches[5]["team_id"] == "team_b"


def test_dead_ball_triggers_name_the_line_and_restarts_need_their_place():
    def frames(points):
        return [
            {"ball_detected": p is not None, "ball_xy_m": p, "ball_xy_m_unclamped": p}
            if p
            else {"ball_detected": False}
            for p in points
        ]

    s = replace(ContactSettings(), dead_ball=True, out_frames=2, unseen_dead_s=0.1)
    pitch = (37.25, 27.75)
    goal = [[20.0, 13.0]] * 3 + [[-0.6, 13.9]] * 3
    goal_line = [[20.0, 13.0]] * 3 + [[-0.6, 5.0]] * 3
    touchline = [[20.0, 13.0]] * 3 + [[10.0, -0.6]] * 3
    unseen = [[20.0, 13.0]] * 3 + [None] * 5
    assert dead_ball_triggers(frames(goal), 0, 6, s, pitch) == [(3, "goal")]
    assert dead_ball_triggers(frames(goal_line), 0, 6, s, pitch) == [(3, "goal_line")]
    assert dead_ball_triggers(frames(touchline), 0, 6, s, pitch) == [(3, "touchline")]
    assert dead_ball_triggers(frames(unseen), 0, 8, s, pitch) == [(3, "unseen")]
    assert restart_spot_ok("goal", 18.6, 13.9, s, pitch) and not restart_spot_ok("goal", 3.0, 10.0, s, pitch)
    assert restart_spot_ok("goal_line", 4.0, 20.0, s, pitch) and not restart_spot_ok("goal_line", 18.0, 13.0, s, pitch)
    assert restart_spot_ok("touchline", 10.0, 27.0, s, pitch) and not restart_spot_ok("touchline", 10.0, 13.0, s, pitch)


def test_rejected_detections_and_median_smoothing_are_opt_in():
    frames = ball_frames([float(i) for i in range(10)])
    frames[4] = {
        "ball_detected": False,
        "ball_xy_m": [4.0, 10.0],
        "source": "rejected_velocity",
        "source_before_rejection": "detection",
    }
    frames[5] = {
        "ball_detected": False,
        "ball_xy_m": [50.0, 10.0],
        "source": "rejected_velocity",
        "source_before_rejection": "prediction",
    }
    plain = replace(ContactSettings(), gap_fill_frames=0, smooth_frames=1)
    assert np.isnan(ball_track(frames, 0, 10, plain)[4, 0])
    kept = ball_track(frames, 0, 10, replace(plain, use_rejected=True))
    assert kept[4, 0] == 4.0 and np.isnan(kept[5, 0])  # only rejected detections, never rejected predictions
    spike = ball_frames([0.0, 1.0, 2.0, 30.0, 4.0, 5.0, 6.0])
    median = ball_track(spike, 0, 7, replace(ContactSettings(), smooth_frames=3, smooth_median=True))
    assert median[3, 0] == 4.0  # a one-frame jump does not move the median
