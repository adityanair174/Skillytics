"""Research tools for ball events: splicing clip results, the touch harness, and the evidence pictures."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from product_pipeline.research.ball_events_evidence import clock, crop_box, pick_events, where_to_look
from product_pipeline.research.refuse_ball import splice_results
from product_pipeline.research.touch_harness import players_in_frame, production_touches
from product_pipeline.touch_detection import load_touch_model


def test_splice_takes_only_window_frames_of_that_match_and_camera(tmp_path: Path):
    raw = {"frames": [{"frame_index": i, "tag": "run"} for i in range(30)]}
    results = tmp_path / "still"
    results.mkdir()
    clip = {"test": {"window_start": 10}, "frames": [{"frame_index": i, "tag": "clip"} for i in range(5, 20)]}
    (results / "qf2_w1_left.json").write_text(json.dumps(clip))
    (results / "qf2_w1_right.json").write_text(json.dumps(clip))
    (results / "qf1_w1_left.json").write_text(json.dumps(clip))
    assert splice_results(raw, results, "qf2", "left") == 10
    tags = [f["tag"] for f in raw["frames"]]
    assert tags == ["run"] * 10 + ["clip"] * 10 + ["run"] * 10  # the clip's pre-roll (5-9) is not spliced
    assert splice_results(raw, None, "qf2", "left") == 0


def _cache_with(rows, probability, stopped, n=400):
    pos_frame = np.asarray([100, 100, 101], dtype=np.int32)
    return {
        "fps": 30.0,
        "n": n,
        "field_size": (37.25, 27.75),
        "rows": rows,
        "raw_probability": np.asarray(probability, dtype=float),
        "stopped": np.asarray(stopped, dtype=bool),
        "peaks": [r["frame"] for r in rows],
        "pos_frame": pos_frame,
        "pos_gid": np.asarray([1, 2, 1], dtype=np.int32),
        "pos_xy": np.asarray([[1.0, 2.0], [3.0, 4.0], [1.5, 2.5]], dtype=np.float32),
        "pos_team": np.asarray([1, 2, 1], dtype=np.int8),
        "pos_start": np.searchsorted(pos_frame, np.arange(n + 1)),
        # What the dead-ball step reads: the touch stage's lag, the ball on the ground, the cameras' ball positions.
        "lag": 4,
        "raw_xy": np.tile(np.asarray([5.0, 5.0], dtype=np.float32), (n, 1)),
        "camera_xy": {},
    }


def _row(frame, player, team):
    return {
        "frame": frame,
        "player_id": player,
        "team_id": team,
        "ball_xy_m": [5.0, 5.0],
        "player_xy_m": [5.0, 5.5],
        "distance_m": 0.5,
        "velocity_change_mps": 3.0,
    }


def test_harness_players_and_production_decision_from_the_cache():
    rows = [_row(100, 1, "team_a"), _row(105, 2, "team_b"), _row(200, 2, "team_b")]
    cache = _cache_with(rows, [0.9, 0.5, 0.8], [False, False, True])
    assert players_in_frame(cache, 100) == {1: (1.0, 2.0, "team_a"), 2: (3.0, 4.0, "team_b")}
    assert players_in_frame(cache, 5) == {} and players_in_frame(cache, 9999) == {}
    touches = production_touches(cache, load_touch_model())["touch_events"]
    # 105 merges into 100 (within 0.4 s; 100 is likelier); 200 is inside a stoppage, so it is dropped.
    assert [(t["aligned_frame_index"], t["player_id"]) for t in touches] == [(100, 1)]
    assert touches[0]["segment_length_frames"] == 300  # held to the 10 s cap
    assert "dead_ball" in touches[0] and "dead_ball_score" in touches[0]  # judged, as detect_touches judges it


def test_evidence_picks_spread_events_and_crops_inside_the_frame():
    events = [{"frame": f} for f in range(0, 100, 5)]
    picked = pick_events(events, 4)
    assert [e["frame"] for e in picked] == [0, 25, 50, 75]
    assert pick_events(events[:3], 4) == events[:3]
    assert crop_box((10.0, 10.0), (1920, 1080)) == (0, 0, 360, 270)
    assert crop_box((1915.0, 1075.0), (1920, 1080)) == (1560, 810, 1920, 1080)
    assert clock(2475, 30.0) == "01:22.5"


def test_evidence_looks_where_the_click_or_the_fused_ball_is():
    click = {"frame": 50, "click": {"camera": "right", "x": 100.0, "y": 200.0, "frame": 52}}
    assert where_to_look(click, {}, {}) == ("right", (100.0, 200.0))
    timeline = {53: {"ball_detected": True, "center_px": [400.0, 300.0], "fusion_decision": "left_only"}}
    assert where_to_look({"frame": 50}, timeline, {}) == ("left", (400.0, 300.0))
    tracks = {"right": {48: {"ball_detected": True, "center_px": [10.0, 20.0]}}}
    assert where_to_look({"frame": 50}, {}, tracks) == ("right", (10.0, 20.0))
    assert where_to_look({"frame": 50}, {}, {}) is None
