"""Touches from ball contact, kept by the learned classifier (touch_detection), and their possession and passes."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from product_pipeline.game_analytics import compute_game_analytics, possession_call, possession_segments
from product_pipeline.touch_detection import (
    FEATURES,
    detect_touches,
    load_touch_model,
    resolve_keeper_teams,
    touch_model_summary,
)

FIELD = (37.25, 27.75)


def _keep_every_candidate():
    """The shipped model's settings, with weights that keep every candidate: the tests check the plumbing."""
    weights = np.zeros(len(FEATURES) + 1)
    weights[0] = 10.0
    return replace(load_touch_model(), weights=weights, threshold=0.5, stoppage_span_s=None)


def _ball_path():
    """Ball corners at frames 100 (next to player 1), 150 (next to a referee only) and 200 (next to player 2)."""
    legs = [(100, (4.0, 0.0)), (50, (0.0, 6.0)), (50, (-5.0, 0.0)), (100, (0.0, -3.0))]
    xy, frames = np.array([5.0, 5.0]), []
    for length, velocity in legs:
        for _ in range(length):
            frames.append(xy.copy())
            xy = xy + np.asarray(velocity) / 30.0
    return [
        {"aligned_frame_index": i, "ball_detected": True, "ball_xy_m": [float(x), float(y)]}
        for i, (x, y) in enumerate(frames)
    ]


def _positions(n):
    players = [
        {"global_player_id": 1, "x_m": 18.333, "y_m": 5.0, "team_id": "team_a", "projection_quality": "exact"},
        {"global_player_id": 2, "x_m": 10.0, "y_m": 15.0, "team_id": "team_b", "projection_quality": "exact"},
        {"global_player_id": 3, "x_m": 18.333, "y_m": 15.0, "team_id": "non_player", "projection_quality": "exact"},
        # An unsupported projection is not where the model was trained to look.
        {"global_player_id": 4, "x_m": 18.333, "y_m": 15.0, "team_id": "team_a", "projection_quality": "unsupported"},
    ]
    return [{"aligned_frame_index": i, "players": players} for i in range(n)]


def test_the_shipped_model_validates_only_what_its_evidence_passes():
    model = load_touch_model()
    assert model.validated_at(30.0) and not model.validated_at(15.0)
    at_30 = touch_model_summary(model, 30.0)
    # QF-2 00:00-05:00 put possession 16.3 points off (round 13), so no stat is validated for now.
    assert model.validation["possession_share"]["max_gap_points"] > 10.0
    assert at_30["possession_share_validated"] is False
    assert at_30["touches_validated"] is False and at_30["passing_validated"] is False
    # Each team's totals have their own checks. Team touches were checked with the dead-ball filter on (rule C) and
    # opened on 28 Nov 2026 on the labelled windows, so the filter's model holds their verdict; team passes and
    # tackles have not passed.
    assert at_30["dead_ball_filter"]["model"] == "dead_ball_filter.v1"
    assert at_30["team_touches_validated"] is True and at_30["touches_validated"] is False
    assert not at_30["team_passing_validated"] and not at_30["team_tackles_validated"]
    assert touch_model_summary(model, 15.0)["team_touches_validated"] is False  # only at a frame rate checked
    closed = replace(model, dead_ball=replace(model.dead_ball, validation={"team_touches": {"passes": False}}))
    assert touch_model_summary(closed, 30.0)["team_touches_validated"] is False
    # The classifier's own team_touches block decides only without the filter (its counts fail: QF-1 33-44% high).
    classifier_only = replace(closed, validation={"team_touches": {"passes": True}})
    assert touch_model_summary(classifier_only, 30.0)["team_touches_validated"] is False
    without_filter = touch_model_summary(replace(model, dead_ball=None), 30.0)
    assert without_filter["team_touches_validated"] is False and "dead_ball_filter" not in without_filter
    assert touch_model_summary(replace(classifier_only, dead_ball=None), 30.0)["team_touches_validated"] is True
    # Who had more of the ball matched on all five windows: the report shows that call alone.
    assert at_30["possession_edge_validated"] is True and at_30["possession_edge_even_band_pct"] == 5.0
    # A stat is validated only at a frame rate the model was checked at.
    passing = replace(model, validation={"possession_share": {"passes": True}})
    assert touch_model_summary(passing, 30.0)["possession_share_validated"] is True
    assert touch_model_summary(passing, 15.0)["possession_share_validated"] is False


def test_who_had_more_of_the_ball():
    assert [possession_call(s) for s in (50.0, 55.0, 55.1, 44.9, 45.0, None)] == [
        "even",
        "even",
        "team_a",
        "team_b",
        "even",
        None,
    ]
    assert possession_call(58.0, even_band_pct=10.0) == "even"


def test_a_contact_next_to_a_team_player_is_a_touch_that_holds_until_the_next():
    ball = _ball_path()
    out = detect_touches(ball, _positions(len(ball)), len(ball), 30.0, FIELD, _keep_every_candidate())
    touches = out["touch_events"]
    # Frame 150's corner has only a referee (and an unsupported projection) within reach: no touch.
    assert [(t["aligned_frame_index"], t["player_id"], t["team_id"]) for t in touches] == [
        (100, 1, "team_a"),
        (200, 2, "team_b"),
    ]
    assert out["contact_peaks"] == 3 and out["candidates"] == 2
    assert [(t["segment_length_frames"], t["segment_end_frame"]) for t in touches] == [(100, 199), (100, 299)]


def test_dead_ball_touches_are_marked_not_removed_so_possession_holds():
    ball, base = _ball_path(), _keep_every_candidate()
    positions = _positions(len(ball))
    weights = np.zeros(len(base.dead_ball.weights))
    weights[0] = 20.0  # every touch dead
    everything = replace(base.dead_ball, weights=weights, threshold=0.0)
    off = detect_touches(ball, positions, len(ball), 30.0, FIELD, replace(base, dead_ball=None))
    marked = detect_touches(ball, positions, len(ball), 30.0, FIELD, replace(base, dead_ball=everything))
    assert "dead_ball_touches" not in off and not any("dead_ball" in t for t in off["touch_events"])
    assert marked["dead_ball_touches"] == 2 and marked["model"]["dead_ball_touches"] == 2
    assert [t["dead_ball"] for t in marked["touch_events"]] == [True, True]
    assert marked["model"]["dead_ball_filter"]["threshold"] == 0.0
    # Everything else, the possession segments included, is as without the filter.
    unmarked = [
        {k: v for k, v in t.items() if k not in ("dead_ball", "dead_ball_score")} for t in marked["touch_events"]
    ]
    assert unmarked == off["touch_events"]


def test_no_touch_while_the_players_are_standing():
    """The stoppage rule: the shipped config drops candidates while the team median speed over +-8 s is under
    0.7 m/s. Four more team players far from the ball either stand or run at 2 m/s."""
    ball = _ball_path()
    model = replace(_keep_every_candidate(), stoppage_span_s=8.0, stoppage_max_team_speed_mps=0.7)

    def frames(speed_mps):
        out = _positions(len(ball))
        for frame in out:
            frame["players"] = frame["players"] + [
                {
                    "global_player_id": 10 + k,
                    "x_m": 2.0 + speed_mps * frame["aligned_frame_index"] / 30.0,
                    "y_m": 20.0 + 2 * k,
                    "team_id": "team_a" if k % 2 else "team_b",
                    "projection_quality": "exact",
                }
                for k in range(4)
            ]
        return out

    running = detect_touches(ball, frames(2.0), len(ball), 30.0, FIELD, model)
    assert [t["aligned_frame_index"] for t in running["touch_events"]] == [100, 200]
    assert running["candidates_in_stoppages"] == 0
    standing = detect_touches(ball, frames(0.0), len(ball), 30.0, FIELD, model)
    assert standing["touch_events"] == [] and standing["candidates_in_stoppages"] == 2
    assert load_touch_model().stoppage_span_s == 8.0 and load_touch_model().stoppage_max_team_speed_mps == 0.7


def test_keepers_take_their_own_team_though_ends_switch_at_half_time():
    def touch(frame, gid, team, x):
        return {"aligned_frame_index": frame, "player_id": gid, "team_id": team, "player_xy_m": [x, 10.0]}

    touches = [
        touch(100, 5, "team_a", 8.0),
        touch(130, 9, "goalkeeper", 1.0),  # keeper 9 at the left goal, first half: team_a around them
        touch(160, 6, "team_a", 10.0),
        touch(30000, 5, "team_a", 30.0),
        touch(30030, 9, "goalkeeper", 36.0),  # ends switched: keeper 9 at the right goal, still team_a
        touch(30060, 6, "team_a", 30.0),
        touch(30200, 7, "team_b", 8.0),
        touch(30230, 8, "goalkeeper", 1.0),  # keeper 8 at the left goal: team_b
        touch(30260, 7, "team_b", 9.0),
        touch(30400, 11, "goalkeeper", 1.5),  # a keeper with no team touch either side: the left goal's votes
        touch(30410, 12, "goalkeeper", 36.0),
    ]
    resolve_keeper_teams(touches, FIELD, fallback_window_frames=9000)
    assert [t["team_id"] for t in touches if t.get("keeper")] == ["team_a", "team_a", "team_b", "team_b", "team_a"]
    # A whole match of votes at the left goal would have given keeper 9 team_b in the second half.


def test_game_analytics_counts_possession_and_passes_from_classifier_touches():
    ball = [{"aligned_frame_index": i, "ball_detected": i % 2 == 0, "ball_xy_m": [10.0, 10.0]} for i in range(400)]
    events = [
        {"aligned_frame_index": 0, "player_id": 1, "team_id": "team_a", "ball_xy_m": [10.0, 10.0]},
        {"aligned_frame_index": 30, "player_id": 2, "team_id": "team_a", "ball_xy_m": [15.0, 10.0]},
        # A keeper whose team was resolved from their touches: their possession counts for team_b.
        {"aligned_frame_index": 60, "player_id": 9, "team_id": "team_b", "keeper": True, "ball_xy_m": [20.0, 10.0]},
        {"aligned_frame_index": 100, "player_id": 3, "team_id": "team_b", "ball_xy_m": [25.0, 10.0]},
        # Player 4 takes it off player 3 where it stood: a tackle, not a pass.
        {"aligned_frame_index": 130, "player_id": 4, "team_id": "team_a", "ball_xy_m": [26.0, 10.5]},
    ]
    for event, length in zip(events, (30, 30, 40, 30, 270)):
        event["segment_length_frames"] = length
        event["player_xy_m"] = event["ball_xy_m"]
    touches = {"touch_events": events, "model": {"detector": "classifier", "model": "test"}}
    team_map = {1: "team_a", 2: "team_a", 3: "team_b", 4: "team_a", 9: "goalkeeper"}
    out = compute_game_analytics(ball, {"frames": []}, team_map, fps=30.0, touches=touches)
    assert out["team_stats"]["team_a"]["possession_frames"] == 330
    assert out["team_stats"]["team_b"]["possession_frames"] == 70
    assert out["player_analytics"][9]["possession_frames"] == 40
    assert out["summary"]["ball_detected_frames"] == 200
    # 1 -> 2 completed; 2 -> keeper 9 (team_b by their touches) 5 m on, intercepted; 9 -> 3 completed.
    assert [(p["from_player"], p["to_player"], p["outcome"]) for p in out["pass_events"]] == [
        (1, 2, "completed"),
        (2, 9, "intercepted"),
        (9, 3, "completed"),
    ]
    assert [(t["won_by_player"], t["lost_by_player"]) for t in out["tackle_events"]] == [(4, 3)]
    assert out["player_analytics"][4]["tackles_won"] == 1 and out["player_analytics"][3]["tackles_lost"] == 1
    assert out["summary"]["total_tackles"] == 1
    # No plausibility filter on classifier passes, so no rejected-candidate warning.
    assert "implausible_pass_candidates_rejected" not in out["quality"]["warnings"]
    assert out["quality"]["touch_model"] == {"detector": "classifier", "model": "test"}
    assert out["quality"]["rejected_short_possession_segments"] == 0
    # Each team's totals: the keeper's touch counts for team_b, the tackle for team_a.
    assert out["team_ball_stats"] == {
        "team_a": {"touches": 3, "passes": 2, "passes_completed": 1, "passes_intercepted": 1, "tackles_won": 1},
        "team_b": {"touches": 2, "passes": 1, "passes_completed": 1, "passes_intercepted": 0, "tackles_won": 0},
    }


def test_a_dead_ball_touch_holds_the_ball_but_is_not_a_touch_pass_or_tackle():
    ball = [{"aligned_frame_index": i, "ball_detected": True, "ball_xy_m": [10.0, 10.0]} for i in range(300)]
    events = [
        {"aligned_frame_index": 0, "player_id": 1, "team_id": "team_a", "ball_xy_m": [10.0, 10.0]},
        {"aligned_frame_index": 60, "player_id": 2, "team_id": "team_a", "ball_xy_m": [16.0, 10.0]},
        # Player 3 fetches the ball after it went out: dead, though team_b has it until the restart.
        {"aligned_frame_index": 120, "player_id": 3, "team_id": "team_b", "ball_xy_m": [16.5, 10.0], "dead_ball": True},
        {"aligned_frame_index": 200, "player_id": 4, "team_id": "team_b", "ball_xy_m": [20.0, 10.0]},
    ]
    for event, length in zip(events, (60, 60, 80, 100)):
        event["segment_length_frames"] = length
        event["player_xy_m"] = event["ball_xy_m"]
    team_map = {1: "team_a", 2: "team_a", 3: "team_b", 4: "team_b"}
    touches = {"touch_events": events, "model": {"detector": "classifier", "model": "test"}}
    out = compute_game_analytics(ball, {"frames": []}, team_map, fps=30.0, touches=touches)
    assert out["team_stats"]["team_a"]["possession_frames"] == 120
    assert out["team_stats"]["team_b"]["possession_frames"] == 180
    assert out["player_analytics"][3]["possession_frames"] == 80 and out["player_analytics"][3]["touches"] == 0
    # Counted, player 3's touch would make 2 -> 3 a tackle half a metre on and 3 -> 4 a pass; without it 2 -> 4 is
    # an interception 4 m on.
    assert [(p["from_player"], p["to_player"], p["outcome"]) for p in out["pass_events"]] == [
        (1, 2, "completed"),
        (2, 4, "intercepted"),
    ]
    assert out["tackle_events"] == [] and out["summary"]["total_touches"] == 3
    assert out["team_ball_stats"]["team_b"] == {
        "touches": 1,
        "passes": 0,
        "passes_completed": 0,
        "passes_intercepted": 0,
        "tackles_won": 0,
    }
    assert [s["team_b_frames"] for s in out["possession_segments"]] == [180]


def test_possession_is_counted_in_five_minute_stretches():
    fps = 30.0
    events = [
        {"aligned_frame_index": 0, "player_id": 1, "team_id": "team_a", "segment_length_frames": 6000},
        {
            "aligned_frame_index": 8000,
            "player_id": 2,
            "team_id": "team_b",
            "segment_length_frames": 2000,
        },  # straddles 9000
        {
            "aligned_frame_index": 12000,
            "player_id": 3,
            "team_id": "goalkeeper",
            "segment_length_frames": 300,
        },  # no team
    ]
    # 22,000 frames: stretches 0-9000, 9000-18000, and the 4,000-frame remainder (under half a stretch) joins the last.
    out = possession_segments(events, {}, fps, 22000)
    assert [(s["start_s"], s["end_s"], s["frames"]) for s in out] == [(0.0, 300.0, 9000), (300.0, 733.3, 13000)]
    assert [(s["team_a_frames"], s["team_b_frames"]) for s in out] == [(6000, 1000), (0, 1000)]


def test_touch_teams_fill_only_teamless_players_and_copy_the_frame():
    from product_pipeline.touch_detection import touch_team_map_of, with_touch_teams

    frame = {
        "aligned_frame_index": 5,
        "players": [
            {"global_player_id": 8, "team_id": None, "x_m": 1.0, "y_m": 1.0},
            {"global_player_id": 2, "team_id": "team_b", "x_m": 2.0, "y_m": 1.0},
            {"global_player_id": 9, "team_id": None, "x_m": 3.0, "y_m": 1.0},
            {"global_player_id": 15, "team_id": "unassigned", "x_m": 4.0, "y_m": 1.0},  # as run_game renders them
            {"global_player_id": 16, "team_id": "non_player", "x_m": 5.0, "y_m": 1.0},  # a seeded referee stays so
        ],
    }
    teams = touch_team_map_of({"touch_team_map": {"8": "team_a", "2": "team_a", "15": "team_b", "16": "team_a"}})
    assert teams == {8: "team_a", 2: "team_a", 15: "team_b", 16: "team_a"}
    (out,) = list(with_touch_teams([frame], teams))
    # 2 keeps its own team, 9 has no touch team, 16 is a non-player
    assert [p["team_id"] for p in out["players"]] == ["team_a", "team_b", None, "team_b", "non_player"]
    assert frame["players"][0]["team_id"] is None  # the input is not edited
    assert list(with_touch_teams([frame], {})) == [frame] and touch_team_map_of(None) == {}
