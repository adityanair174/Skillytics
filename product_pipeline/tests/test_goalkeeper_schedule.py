from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from product_pipeline.goalkeeper_schedule import (
    LEFT_GOAL,
    RIGHT_GOAL,
    compute_goalkeeper_schedule,
    is_keeper_at,
    summarize_goalkeeper_schedule,
)

FIELD_LEN = 37.25


def _timeline(entries_by_frame):
    return {
        "frames": [
            {
                "aligned_frame_index": idx,
                "players": [
                    {"global_player_id": gid, "x_m": float(x), "y_m": float(y)} for gid, x, y in players
                ],
            }
            for idx, players in enumerate(entries_by_frame)
        ]
    }


def test_elects_single_keeper_per_goal_over_bystander() -> None:
    # gid 1 keeps the left goal all clip; gid 9 loiters in the same zone for
    # the last window only; gid 2 keeps the right goal.
    frames = []
    for i in range(300):
        players = [(1, 2.0, 14.0), (2, 35.5, 14.0), (3, 18.0, 10.0)]
        if i >= 250:
            players.append((9, 1.0, 20.0))
        frames.append(players)
    schedule = compute_goalkeeper_schedule(
        _timeline(frames), FIELD_LEN, window_frames=100, min_window_zone_frames=30
    )

    left_gids = {seg["gid"] for seg in schedule["segments"][LEFT_GOAL]}
    right_gids = {seg["gid"] for seg in schedule["segments"][RIGHT_GOAL]}
    assert left_gids == {1}, "dominant keeper must win the slot; bystander never elected"
    assert right_gids == {2}
    assert 9 not in schedule["elected_frames_by_gid"]
    assert schedule["elected_frames_by_gid"][1] == 300
    assert is_keeper_at(schedule["intervals_by_gid"], 1, 150)
    assert not is_keeper_at(schedule["intervals_by_gid"], 9, 280)
    assert summarize_goalkeeper_schedule(schedule) == {
        "scheduled_goalkeeper_identity_count": 2,
        "active_goalkeeper_slot_count_max": 2,
        "active_goalkeeper_identity_count_max": 2,
    }


def test_keeper_rotation_yields_two_segments() -> None:
    # gid 1 keeps the left goal for the first half, gid 4 for the second half;
    # gid 1 then plays outfield.
    frames = []
    for i in range(400):
        if i < 200:
            players = [(1, 2.0, 14.0), (4, 20.0, 10.0)]
        else:
            players = [(1, 20.0, 10.0), (4, 2.0, 14.0)]
        frames.append(players)
    schedule = compute_goalkeeper_schedule(
        _timeline(frames), FIELD_LEN, window_frames=100, min_window_zone_frames=30
    )
    segs = schedule["segments"][LEFT_GOAL]
    assert [seg["gid"] for seg in segs] == [1, 4]
    assert is_keeper_at(schedule["intervals_by_gid"], 1, 50)
    assert not is_keeper_at(schedule["intervals_by_gid"], 1, 300)
    assert is_keeper_at(schedule["intervals_by_gid"], 4, 300)
    assert not is_keeper_at(schedule["intervals_by_gid"], 4, 50)


def test_schedule_bridges_one_window_hole() -> None:
    # keeper leaves the zone for one window (e.g. collects a ball) and returns.
    frames = []
    for i in range(300):
        if 100 <= i < 200:
            players = [(1, 10.0, 14.0)]
        else:
            players = [(1, 2.0, 14.0)]
        frames.append(players)
    schedule = compute_goalkeeper_schedule(
        _timeline(frames), FIELD_LEN, window_frames=100, min_window_zone_frames=30
    )
    segs = schedule["segments"][LEFT_GOAL]
    assert len(segs) == 1 and segs[0]["gid"] == 1
    assert segs[0]["start"] == 0 and segs[0]["end"] == 300


def test_empty_inputs_return_empty_schedule() -> None:
    schedule = compute_goalkeeper_schedule(None, FIELD_LEN)
    assert schedule["segments"] == {LEFT_GOAL: [], RIGHT_GOAL: []}
    schedule = compute_goalkeeper_schedule(_timeline([[(1, 2.0, 14.0)]]), None)
    assert schedule["intervals_by_gid"] == {}
