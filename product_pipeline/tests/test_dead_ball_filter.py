"""The dead-ball filter of the touch stage (dead_ball_filter): its features, its marks and the shipped model."""

from __future__ import annotations

import json

import numpy as np
import pytest
from product_pipeline.dead_ball_filter import (
    DEAD_BALL_MODEL_SCHEMA,
    FEATURES,
    DeadBallModel,
    ball_outs,
    camera_ball_positions,
    counted,
    dead_ball_features,
    load_dead_ball_model,
    mark_dead_balls,
    neighbour_average,
    raw_ball_positions,
)
from product_pipeline.research.train_dead_ball_filter import team_touches_validation
from product_pipeline.touch_detection import DEFAULT_TOUCH_MODEL_PATH, load_touch_model

FIELD = (37.25, 27.75)
FPS = 30.0
N = 900


def _timeline():
    """The ball in play at (10, 10), out over the left line (1 m beyond it, clamped to the line) at frames 300-329,
    then back in 1 m inside the line; at frame 360 the cameras put it 2 m apart."""
    rows = []
    for i in range(N):
        if i < 300:
            row = {"ball_xy_m": [10.0, 10.0]}
        elif i < 330:
            row = {"ball_xy_m": [0.0, 10.0], "ball_xy_m_unclamped": [-1.0, 10.0]}
        else:
            row = {"ball_xy_m": [1.0, 10.0]}
        if i == 360:
            row["camera_xy_m"] = {"left": [1.0, 10.0], "right": [1.0, 12.0]}
        rows.append({"aligned_frame_index": i, **row})
    return rows


def _touches():
    return [
        {"aligned_frame_index": 100, "player_id": 1, "team_id": "team_a"},
        {"aligned_frame_index": 360, "player_id": 2, "team_id": "team_b"},  # 2 s after the ball went out
        {"aligned_frame_index": 375, "player_id": 2, "team_id": "team_b"},  # the same player half a second on
        {"aligned_frame_index": 800, "player_id": 3, "team_id": "team_a"},
    ]


def _candidates(touches):
    x = [0.0] * 14
    x[1], x[2], x[12] = 4.0, 1.0, 2.5  # ball speed before and after the contact, the player's speed
    return [{"frame": t["aligned_frame_index"], "x": list(x)} for t in touches]


def _recent_out_model(**overrides):
    """Dead when the ball went out lately: log-odds 5 - seconds since it went out."""
    weights = np.zeros(len(FEATURES) + 1)
    weights[0], weights[1 + FEATURES.index("since_out_s")] = 5.0, -1.0
    fields = dict(
        name="test",
        mean=np.zeros(len(FEATURES)),
        std=np.ones(len(FEATURES)),
        weights=weights,
        span_s=1.0,
        own_weight=3.0,
        threshold=0.0,
        validation={},
    )
    fields.update(overrides)
    return DeadBallModel(**fields)


def test_the_ball_goes_out_after_three_frames_over_the_margin():
    raw = np.full((12, 2), np.nan)
    raw[:, 1] = 10.0
    raw[:, 0] = [5, 5, -0.5, -0.6, -0.7, -0.8, 5, -0.4, -0.4, 5, np.nan, 5]
    outs, margin = ball_outs(raw, FIELD)
    assert outs.tolist() == [2]  # 7-8 are out for only two frames
    assert margin[2] == -0.5 and margin[0] == 5.0 and margin[10] == np.inf


def test_ball_positions_come_from_before_the_clamp_and_both_cameras():
    raw = raw_ball_positions(_timeline() + [{"aligned_frame_index": N + 5, "ball_xy_m": [1.0, 1.0]}], N)
    assert raw.shape == (N, 2) and raw[310].tolist() == [-1.0, 10.0] and raw[20].tolist() == [10.0, 10.0]
    assert np.isnan(raw_ball_positions([{"aligned_frame_index": 3, "ball_xy_m": None}], 5)).all()
    one_camera = {"aligned_frame_index": 7, "camera_xy_m": {"left": [1.0, 1.0]}}
    assert camera_ball_positions(_timeline() + [one_camera]) == {360: {"left": [1.0, 10.0], "right": [1.0, 12.0]}}


def test_features_describe_each_touch_against_the_last_time_the_ball_went_out():
    touches = _touches()
    activity = np.ones(N)
    activity[700:] = 0.5  # the teams slow down: relative to the match's median speed of 1
    X = dead_ball_features(
        touches,
        _candidates(touches),
        activity,
        raw_ball_positions(_timeline(), N),
        camera_ball_positions(_timeline()),
        FIELD,
        FPS,
    )
    rows = [dict(zip(FEATURES, row)) for row in X.tolist()]
    assert rows[0] == {
        "since_out_s": 60.0,  # the ball had not gone out yet
        "out_depth_m": 0.0,
        "ball_speed_before": 4.0,
        "ball_speed_after": 1.0,
        "team_rel_3s": 1.0,
        "team_rel_8s": 1.0,
        "edge_m": 10.0,
        "candidates_3s": 1.0,
        "camera_disagreement_m": -1.0,  # no two-camera position at the touch
        "same_player_as_previous": 0.0,
        "gap_to_previous_s": 10.0,
        "player_speed": 2.5,
    }
    assert rows[1]["since_out_s"] == 2.0 and rows[1]["out_depth_m"] == 1.0 and rows[1]["edge_m"] == 1.0
    assert rows[1]["camera_disagreement_m"] == 2.0 and rows[1]["candidates_3s"] == 2.0
    assert rows[1]["gap_to_previous_s"] == pytest.approx(260 / FPS)
    assert rows[2]["same_player_as_previous"] == 1.0 and rows[2]["gap_to_previous_s"] == 0.5
    assert rows[3]["since_out_s"] == pytest.approx(500 / FPS) and rows[3]["gap_to_previous_s"] == 10.0
    assert rows[3]["team_rel_3s"] == 0.5 and rows[3]["team_rel_8s"] == 0.5
    empty = dead_ball_features([], [], activity, raw_ball_positions([], N), {}, FIELD, FPS)
    assert empty.shape == (0, len(FEATURES))


def test_neighbour_average_weighs_the_touch_itself():
    out = neighbour_average(np.array([1.0, 3.0, 5.0]), np.array([0, 10, 100]), span_frames=30, own_weight=3.0)
    assert out.tolist() == [(3 * 1 + 3) / 4, (3 * 3 + 1) / 4, 5.0]  # 100 is too far from the others


def test_touches_are_marked_in_place_and_only_unmarked_ones_count():
    touches = _touches()
    dead = mark_dead_balls(touches, _recent_out_model(), _candidates(touches), np.ones(N), _timeline(), N, FIELD, FPS)
    # Log-odds 5 - since: 3 and 2.5 for the touches after the ball went out, each averaged with the other (own
    # weight 3); the touch before it and the one 16.7 s after it are clipped at log(1e-4 / (1 - 1e-4)).
    assert dead == 2 and [t["dead_ball"] for t in touches] == [False, True, True, False]
    assert [t["dead_ball_score"] for t in touches] == [-9.2102, 2.875, 2.625, -9.2102]
    assert [t["aligned_frame_index"] for t in counted(touches)] == [100, 800]
    assert mark_dead_balls([], _recent_out_model(), [], np.ones(N), _timeline(), N, FIELD, FPS) == 0
    # A neighbour's evidence decides a touch near the threshold: alone, frame 375's 2.5 is under 2.6.
    for span_s, expected in ((1.0, [False, True, True, False]), (0.0, [False, True, False, False])):
        near = _touches()
        model = _recent_out_model(threshold=2.6, span_s=span_s)
        mark_dead_balls(near, model, _candidates(near), np.ones(N), _timeline(), N, FIELD, FPS)
        assert [t["dead_ball"] for t in near] == expected


def test_loading_checks_the_schema_and_the_features(tmp_path):
    payload = {
        "schema": DEAD_BALL_MODEL_SCHEMA,
        "name": "m",
        "features": list(FEATURES),
        "standardise": {"mean": [0.0] * len(FEATURES), "std": [1.0] * len(FEATURES)},
        "weights": [0.0] * (len(FEATURES) + 1),
        "neighbours": {"span_s": 5.0, "own_weight": 3.0},
        "threshold_log_odds": -1.0,
    }
    path = tmp_path / "m.json"
    path.write_text(json.dumps(payload))
    model = load_dead_ball_model(path)
    assert model.summary() == {"model": "m", "span_s": 5.0, "own_weight": 3.0, "threshold": -1.0}
    assert model.validation == {}
    for broken in ({"schema": "dead_ball_filter/0"}, {"features": list(FEATURES)[::-1]}):
        path.write_text(json.dumps({**payload, **broken}))
        with pytest.raises(ValueError):
            load_dead_ball_model(path)


def test_the_shipped_touch_model_marks_dead_balls_and_opens_team_touches_on_the_labelled_windows():
    model = load_touch_model()
    assert model.dead_ball is not None and load_touch_model(with_dead_ball=False).dead_ball is None
    config = json.loads(DEFAULT_TOUCH_MODEL_PATH.read_text(encoding="utf-8"))
    assert config["decisions"]["dead_ball"]["model"] == "dead_ball_filter.v1.json"
    assert model.dead_ball.span_s == 5.0 and model.dead_ball.own_weight == 3.0
    assert np.isfinite(model.dead_ball.weights).all() and np.isfinite(model.dead_ball.threshold)
    team = model.dead_ball.validation["team_touches"]
    # Rule C passed on all five labelled windows of QF-1 and QF-2 (worst 18.5%); opened on them by Aditya's call
    # before the pilot rig is checked.
    assert team["labelled_windows"]["passes"] is True and team["labelled_windows"]["worst"] <= 0.20
    assert team["passes"] is True and "Open it now" in team["opened"]["approval"]
    assert team["this_ground"]["passes"] is None


def test_team_touches_open_only_with_an_approval_and_passing_windows():
    passing = {"qf1:w1": [0.15, -0.05], "qf2:w1": [-0.185, 0.0]}
    closed = team_touches_validation(passing)
    assert closed["passes"] is False and "opened" not in closed and closed["labelled_windows"]["passes"] is True
    opened = team_touches_validation(passing, "someone, 2026-11-28: open")
    assert opened["passes"] is True and opened["opened"]["approval"] == "someone, 2026-11-28: open"
    assert opened["labelled_windows"]["worst"] == 0.185 and opened["this_ground"]["passes"] is None
    failing = {"qf1:w1": [0.25, 0.0]}
    assert team_touches_validation(failing)["labelled_windows"]["passes"] is False
    with pytest.raises(ValueError):
        team_touches_validation(failing, "someone: open")
