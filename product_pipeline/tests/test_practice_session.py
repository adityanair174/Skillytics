"""Practice sessions decide who is playing from presence on the pitch and movement, not sides."""

from __future__ import annotations

from product_pipeline.practice_session import practice_core_players


def _timeline(presence: dict[int, int], frames: int = 100) -> dict:
    return {
        "frames": [
            {"players": [{"global_player_id": gid} for gid, seen in presence.items() if index < seen]}
            for index in range(frames)
        ]
    }


def test_players_spectators_and_passers_by_are_told_apart() -> None:
    metrics = [
        {"global_player_id": 1, "frames_seen": 3000, "distance_per_min_m": 75.0},  # playing
        {"global_player_id": 2, "frames_seen": 3000, "distance_per_min_m": 3.0},  # sitting by the goal
        {"global_player_id": 3, "frames_seen": 3000, "distance_per_min_m": 80.0},  # walked past once
        {"global_player_id": 4, "frames_seen": 20, "distance_per_min_m": 90.0},  # a flicker
        # sitting, but jitter and a brief ID swap faked some distance; never reached a walking pace
        {"global_player_id": 5, "frames_seen": 3000, "distance_per_min_m": 26.0, "sustained_top_speed_mps": 1.08},
    ]
    flags = practice_core_players(metrics, _timeline({1: 90, 2: 80, 3: 5, 4: 50, 5: 60}))

    assert flags[1]["is_core_player"] is True
    assert flags[2]["filtered_reason"] == "stationary_not_playing"
    assert flags[3]["filtered_reason"] == "low_polished_presence"
    assert flags[4]["filtered_reason"] == "low_frames_seen"
    assert flags[5]["filtered_reason"] == "stationary_not_playing"
