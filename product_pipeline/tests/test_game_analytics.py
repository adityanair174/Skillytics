from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from product_pipeline.game_analytics import (
    compute_game_analytics,
    compute_possession_and_touches,
    detect_passes,
    detect_passes_with_stats,
)


def _make_field_map_timeline(player_positions_per_frame):
    frames = []
    for i, players in enumerate(player_positions_per_frame):
        frames.append(
            {
                "aligned_frame_index": i,
                "left_frame_index": i,
                "right_frame_index": i,
                "players": [
                    {
                        "global_player_id": gid,
                        "x_m": x,
                        "y_m": y,
                        "trust_state": trust_state,
                    }
                    for gid, x, y, trust_state in players
                ],
            }
        )
    return {"alignment": {}, "frames": frames}


def _make_ball_timeline(ball_positions):
    timeline = []
    for i, pos in enumerate(ball_positions):
        if pos is None:
            timeline.append({"aligned_frame_index": i, "ball_detected": False})
        else:
            timeline.append(
                {
                    "aligned_frame_index": i,
                    "ball_detected": True,
                    "ball_xy_m": [pos[0], pos[1]],
                    "score": 0.9,
                    "camera_id": "left",
                }
            )
    return timeline


def test_possession_requires_stable_segment():
    players = [
        [(1, 10.0, 10.0, "fused_agree")],
        [(1, 10.0, 10.0, "fused_agree")],
        [(1, 10.0, 10.0, "fused_agree")],
        [(2, 20.0, 20.0, "fused_agree")],
        [(2, 20.0, 20.0, "fused_agree")],
        [(2, 20.0, 20.0, "fused_agree")],
    ]
    ball = [
        (10.3, 10.2),
        (10.2, 10.1),
        (10.1, 10.1),
        (20.1, 20.0),
        (20.0, 20.1),
        (20.2, 20.1),
    ]

    result = compute_possession_and_touches(
        ball_timeline=_make_ball_timeline(ball),
        field_map_timeline=_make_field_map_timeline(players),
        proximity_m=2.0,
        min_possession_frames=3,
    )

    assert result["player_possession"][1] == 3
    assert result["player_possession"][2] == 3
    assert len(result["touch_events"]) == 2


def test_possession_ignores_untrusted_players_by_default():
    players = [
        [(1, 10.0, 10.0, "best_by_weight_disagreement")],
        [(1, 10.0, 10.0, "best_by_weight_disagreement")],
        [(1, 10.0, 10.0, "best_by_weight_disagreement")],
    ]
    ball = [(10.1, 10.1), (10.2, 10.1), (10.1, 10.0)]

    result = compute_possession_and_touches(
        ball_timeline=_make_ball_timeline(ball),
        field_map_timeline=_make_field_map_timeline(players),
        proximity_m=2.0,
        min_possession_frames=3,
    )

    assert result["player_possession"] == {}
    assert result["touch_events"] == []


def test_pass_detection_rejects_micro_and_excessive_gap_candidates():
    touch_events = [
        {
            "aligned_frame_index": 0,
            "segment_end_frame": 4,
            "segment_length_frames": 5,
            "player_id": 1,
            "ball_xy_m": [10.0, 10.0],
            "player_xy_m": [10.0, 10.0],
            "distance_m": 0.4,
        },
        {
            "aligned_frame_index": 8,
            "segment_end_frame": 12,
            "segment_length_frames": 5,
            "player_id": 2,
            "ball_xy_m": [10.3, 10.1],
            "player_xy_m": [10.3, 10.1],
            "distance_m": 0.4,
        },
        {
            "aligned_frame_index": 90,
            "segment_end_frame": 95,
            "segment_length_frames": 6,
            "player_id": 3,
            "ball_xy_m": [21.0, 10.0],
            "player_xy_m": [21.0, 10.0],
            "distance_m": 0.5,
        },
    ]
    team_map = {1: 0, 2: 0, 3: 1}

    passes, stats = detect_passes_with_stats(
        touch_events=touch_events,
        team_map=team_map,
        min_pass_distance_m=1.0,
        max_pass_gap_frames=30,
    )

    assert passes == []
    assert stats["rejected_pass_candidates_by_reason"]["micro_distance"] == 1
    assert stats["rejected_pass_candidates_by_reason"]["excessive_gap"] == 1


def test_pass_detection_keeps_plausible_same_team_pass():
    touch_events = [
        {
            "aligned_frame_index": 0,
            "segment_end_frame": 4,
            "segment_length_frames": 5,
            "player_id": 1,
            "ball_xy_m": [10.0, 10.0],
            "player_xy_m": [10.0, 10.0],
            "distance_m": 0.4,
        },
        {
            "aligned_frame_index": 12,
            "segment_end_frame": 18,
            "segment_length_frames": 7,
            "player_id": 2,
            "ball_xy_m": [13.0, 11.5],
            "player_xy_m": [13.0, 11.5],
            "distance_m": 0.5,
        },
    ]
    team_map = {1: 0, 2: 0}

    passes = detect_passes(touch_events, team_map)
    assert len(passes) == 1
    assert passes[0]["success"] is True
    assert passes[0]["same_team"] is True
    assert passes[0]["pass_type"] == "standard"
    assert passes[0]["from_ball_xy_m"] == [10.0, 10.0]
    assert passes[0]["to_ball_xy_m"] == [13.0, 11.5]
    assert passes[0]["from_player_xy_m"] == [10.0, 10.0]
    assert passes[0]["to_player_xy_m"] == [13.0, 11.5]


def test_full_game_analytics_suppresses_collapsed_team_stats():
    players = [
        [(1, 10.0, 10.0, "fused_agree"), (2, 20.0, 20.0, "fused_agree")],
        [(1, 10.0, 10.0, "fused_agree"), (2, 20.0, 20.0, "fused_agree")],
        [(1, 10.0, 10.0, "fused_agree"), (2, 20.0, 20.0, "fused_agree")],
        [(1, 10.0, 10.0, "fused_agree"), (2, 20.0, 20.0, "fused_agree")],
        [(1, 10.0, 10.0, "fused_agree"), (2, 20.0, 20.0, "fused_agree")],
        [(1, 10.0, 10.0, "fused_agree"), (2, 20.0, 20.0, "fused_agree")],
    ]
    ball = [
        (10.1, 10.0),
        (10.0, 10.2),
        (10.1, 10.1),
        (10.2, 10.1),
        (10.0, 10.0),
        (10.1, 10.0),
    ]
    team_map = {1: 1, 2: 0}

    result = compute_game_analytics(
        ball_timeline=_make_ball_timeline(ball),
        field_map_timeline=_make_field_map_timeline(players),
        team_map=team_map,
        fps=30.0,
        min_possession_frames=3,
    )

    assert result["team_stats"] == {}
    assert result["quality"]["team_stats_suppressed"] is True
    assert "team_labels_sparse_for_touches" in result["quality"]["warnings"]
    assert result["summary"]["low_confidence"] is True
