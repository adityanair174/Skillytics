from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from product_pipeline.game_analytics import (
    compute_game_analytics,
    compute_possession_and_touches,
    detect_passes,
)


def _make_field_map_timeline(player_positions_per_frame):
    """Helper: list of [(gid, x, y)] per frame -> field_map_timeline dict."""
    frames = []
    for i, players in enumerate(player_positions_per_frame):
        frames.append({
            "aligned_frame_index": i,
            "left_frame_index": i,
            "right_frame_index": i,
            "players": [
                {"global_player_id": gid, "x_m": x, "y_m": y}
                for gid, x, y in players
            ],
        })
    return {"alignment": {}, "frames": frames}


def _make_ball_timeline(ball_positions):
    """Helper: list of (x, y) or None per frame -> ball timeline."""
    timeline = []
    for i, pos in enumerate(ball_positions):
        if pos is None:
            timeline.append({"aligned_frame_index": i, "ball_detected": False})
        else:
            timeline.append({
                "aligned_frame_index": i,
                "ball_detected": True,
                "ball_xy_m": [pos[0], pos[1]],
                "score": 0.9,
                "camera_id": "left",
            })
    return timeline


def test_possession_assigns_nearest_player():
    players = [
        [(1, 10.0, 10.0), (2, 20.0, 20.0)],  # frame 0
        [(1, 10.0, 10.0), (2, 20.0, 20.0)],  # frame 1
        [(1, 10.0, 10.0), (2, 20.0, 20.0)],  # frame 2
    ]
    ball = [
        (10.5, 10.5),  # near player 1
        (10.5, 10.5),  # near player 1
        (19.5, 19.5),  # near player 2
    ]

    result = compute_possession_and_touches(
        ball_timeline=_make_ball_timeline(ball),
        field_map_timeline=_make_field_map_timeline(players),
        proximity_m=2.0,
    )

    assert result["player_possession"][1] == 2  # 2 frames
    assert result["player_possession"][2] == 1  # 1 frame
    assert len(result["touch_events"]) == 2  # player 1 touch, player 2 touch


def test_no_possession_when_ball_far():
    players = [[(1, 0.0, 0.0)]]
    ball = [(50.0, 50.0)]  # way too far

    result = compute_possession_and_touches(
        ball_timeline=_make_ball_timeline(ball),
        field_map_timeline=_make_field_map_timeline(players),
        proximity_m=2.0,
    )

    assert result["player_possession"] == {}
    assert result["touch_events"] == []


def test_pass_detection_same_team():
    touch_events = [
        {"aligned_frame_index": 0, "player_id": 1, "ball_xy_m": [10, 10], "player_xy_m": [10, 10], "distance_m": 0.5},
        {"aligned_frame_index": 5, "player_id": 2, "ball_xy_m": [15, 15], "player_xy_m": [15, 15], "distance_m": 0.5},
    ]
    team_map = {1: 0, 2: 0}  # same team

    passes = detect_passes(touch_events, team_map)
    assert len(passes) == 1
    assert passes[0]["success"] is True
    assert passes[0]["same_team"] is True


def test_pass_detection_turnover():
    touch_events = [
        {"aligned_frame_index": 0, "player_id": 1, "ball_xy_m": [10, 10], "player_xy_m": [10, 10], "distance_m": 0.5},
        {"aligned_frame_index": 5, "player_id": 3, "ball_xy_m": [15, 15], "player_xy_m": [15, 15], "distance_m": 0.5},
    ]
    team_map = {1: 0, 3: 1}  # different teams

    passes = detect_passes(touch_events, team_map)
    assert len(passes) == 1
    assert passes[0]["success"] is False
    assert passes[0]["same_team"] is False


def test_full_game_analytics():
    players = [
        [(1, 10.0, 10.0), (2, 20.0, 20.0)],
        [(1, 10.0, 10.0), (2, 20.0, 20.0)],
        [(1, 10.0, 10.0), (2, 20.0, 20.0)],
        [(1, 10.0, 10.0), (2, 20.0, 20.0)],
    ]
    ball = [
        (10.5, 10.5),  # near player 1
        (10.5, 10.5),  # near player 1
        (19.5, 19.5),  # near player 2
        (19.5, 19.5),  # near player 2
    ]
    team_map = {1: 0, 2: 1}

    result = compute_game_analytics(
        ball_timeline=_make_ball_timeline(ball),
        field_map_timeline=_make_field_map_timeline(players),
        team_map=team_map,
        fps=30.0,
    )

    assert "player_analytics" in result
    assert "team_stats" in result
    assert "pass_events" in result
    assert "summary" in result

    # Team 0 (player 1) had ball 2 frames, team 1 (player 2) had ball 2 frames
    assert result["team_stats"][0]["possession_pct"] == 50.0
    assert result["team_stats"][1]["possession_pct"] == 50.0

    # 1 turnover (player 1 -> player 2, different teams)
    assert result["summary"]["turnovers"] == 1
