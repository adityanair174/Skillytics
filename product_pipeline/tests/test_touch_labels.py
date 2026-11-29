"""Touch labelling pack, labeller store and scorer (research tooling for touches, passes and possession)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from product_pipeline.game_analytics import classify_ball_moves
from product_pipeline.research.build_touch_label_pack import clip_command, parse_window, window_frames
from product_pipeline.research.evaluate_touch_labels import (
    labelled_passes,
    labelled_players,
    labelled_possession,
    labelled_sequence,
    match_in_time,
    resolve_click,
    score_touch_labels,
    team_mapping,
)
from product_pipeline.research.serve_touch_labeler import TouchLabelStore, parse_range, validate_labels

PACK = {
    "schema": "touch_label_pack/1",
    "fps": 30.0,
    "alignment": {"left_start_frame": 1, "right_start_frame": 0, "aligned_frames": 1000},
    "panels": ["right", "left"],
    "source_size": {"left": [1920, 1080], "right": [1920, 1080]},
    "windows": [{"id": "w1", "label": "00:01-00:20", "start_aligned": 30, "end_aligned": 600, "clip": "clips/w1.mp4"}],
    "team_notes": {},
}


def touch(event_id, frame, team, camera="left", x=100.0, y=200.0):
    return {
        "id": event_id,
        "window": "w1",
        "kind": "touch",
        "aligned_frame": frame,
        "camera": camera,
        "x": x,
        "y": y,
        "team": team,
    }


def stoppage(event_id, frame):
    return {"id": event_id, "window": "w1", "kind": "stoppage", "aligned_frame": frame}


def tap(event_id, frame, team):
    """A touch marked with the team key while the clip plays: no click, so no camera or point."""
    return {"id": event_id, "window": "w1", "kind": "touch", "aligned_frame": frame, "team": team}


def test_windows_and_clip_seek_each_camera_to_its_own_first_frame():
    assert parse_window("03:00-08:00") == (180.0, 480.0)
    with pytest.raises(ValueError):
        parse_window("08:00-03:00")
    assert window_frames(180.0, 480.0, 30.0, 43968) == (5400, 14400)
    cmd = clip_command(
        {"left": "L.mp4", "right": "R.mp4"},
        {"left": 1, "right": 0},
        5400,
        9000,
        30.0,
        ["right", "left"],
        1280,
        Path("w1.mp4"),
    )
    # The right camera is shown first; aligned frame 5400 is right frame 5400 and left frame 5401.
    assert cmd[cmd.index("R.mp4") - 3 : cmd.index("R.mp4")] == ["-ss", f"{5400 / 30:.6f}", "-i"]
    assert cmd[cmd.index("L.mp4") - 3 : cmd.index("L.mp4")] == ["-ss", f"{5401 / 30:.6f}", "-i"]
    assert cmd.index("R.mp4") < cmd.index("L.mp4")
    assert cmd[cmd.index("-frames:v") + 1] == "9000"


def test_labels_are_validated_and_sorted():
    labels = validate_labels(
        {"events": [touch("e2", 300, "B"), stoppage("e1", 100), tap("e3", 400, "A")], "done_windows": ["w1"]}, PACK
    )
    assert [e["id"] for e in labels["events"]] == ["e1", "e2", "e3"]
    assert labels["events"][2] == tap("e3", 400, "A")
    with pytest.raises(ValueError):
        validate_labels({"events": [dict(tap("e1", 100, "A"), camera="left")]}, PACK)  # a click needs its point
    for bad in (
        touch("e1", 600, "A"),  # the window's end is exclusive
        touch("e1", 100, "C"),
        dict(touch("e1", 100, "A"), camera="middle"),
        dict(touch("e1", 100, "A"), window="w9"),
        dict(touch("e1", 100, "A"), x=5000.0),
    ):
        with pytest.raises(ValueError):
            validate_labels({"events": [bad]}, PACK)
    with pytest.raises(ValueError):
        validate_labels({"events": [touch("e1", 100, "A"), touch("e1", 200, "A")]}, PACK)


def test_who_touched_it_answers_are_validated():
    same = dict(tap("e2", 130, "A"), same_as_previous=True)
    unseen = dict(tap("e3", 160, "B"), unseen=True)
    off_frame = dict(touch("e4", 200, "A"), pick_frame=230)
    on_frame = dict(touch("e5", 300, "A"), pick_frame=300)
    labels = validate_labels({"events": [tap("e1", 100, "A"), same, unseen, off_frame, on_frame]}, PACK)
    by_id = {e["id"]: e for e in labels["events"]}
    assert by_id["e2"]["same_as_previous"] is True and "camera" not in by_id["e2"]
    assert by_id["e3"]["unseen"] is True
    assert by_id["e4"]["pick_frame"] == 230
    assert "pick_frame" not in by_id["e5"]  # a click on the touch's own frame needs no pick frame
    for bad in (
        dict(touch("e1", 100, "A"), same_as_previous=True),  # two answers
        dict(tap("e1", 100, "A"), same_as_previous=True, unseen=True),
        dict(touch("e1", 100, "A"), pick_frame=146),  # more than PICK_REACH_FRAMES from the touch
        dict(touch("e1", 40, "A"), pick_frame=20),  # before the window
    ):
        with pytest.raises(ValueError):
            validate_labels({"events": [bad]}, PACK)


def test_store_saves_atomically_with_a_backup(tmp_path):
    (tmp_path / "pack.json").write_text(json.dumps(PACK))
    store = TouchLabelStore(tmp_path)
    store.save({"events": [touch("e1", 100, "A")]})
    out = store.save({"events": [touch("e1", 100, "A"), stoppage("e2", 200)], "done_windows": ["w1"]})
    assert out["progress"]["per_window"]["w1"] == {"touches": 1, "stoppages": 1, "picked": 1}
    assert (tmp_path / "labels.json.bak").exists()
    assert len(TouchLabelStore(tmp_path).labels["events"]) == 2


def test_byte_ranges_for_video_seeking():
    assert parse_range("bytes=0-99", 1000) == (0, 99)
    assert parse_range("bytes=900-", 1000) == (900, 999)
    assert parse_range("bytes=-100", 1000) == (900, 999)
    assert parse_range("bytes=0-5000", 1000) == (0, 999)
    assert parse_range(None, 1000) is None
    assert parse_range("bytes=2000-", 1000) is None


def test_time_matching_is_one_to_one_and_closest_first():
    # 104 is closer to 100 than 95 is, so 95 is left without a pair; 300 has nothing within 15 frames.
    assert match_in_time([95, 100, 300], [104, 200], 15) == [(1, 0)]
    assert match_in_time([], [1], 15) == []


def test_passes_turnovers_and_possession_from_the_labels():
    events = [
        touch("e1", 100, "A"),
        touch("e2", 130, "A"),
        touch("e3", 160, "B"),
        stoppage("e4", 190),
        touch("e5", 250, "A"),
    ]
    passes = labelled_passes(events)
    assert [(p["from_frame"], p["to_frame"], p["completed"]) for p in passes] == [(100, 130, True), (130, 160, False)]
    # A holds 100-160 and 250-300; B holds 160-190 (the stoppage ends it).
    assert labelled_possession(events, 300) == {"A": 110, "B": 30}
    # Capped at 40 frames a touch: A 30 + 30 + 40, B 30.
    assert labelled_possession(events, 300, max_hold_frames=40) == {"A": 100, "B": 30}


def test_passes_interceptions_and_tackles_from_the_labels():
    events = [
        touch("e1", 100, "A"),  # player 1
        dict(tap("e2", 120, "A"), same_as_previous=True),  # player 1 again: control, then pass
        touch("e3", 150, "A", x=500.0),  # player 2: a completed pass from player 1
        touch("e4", 170, "B", x=900.0),  # player 3, 10 m on: the pass was intercepted
        touch("e5", 180, "A", x=950.0),  # player 4, 1 m away: a tackle, not a pass
        dict(tap("e6", 190, "A"), unseen=True),  # unknown: the pair 4 -> ? is not guessed
        stoppage("e7", 200),
        touch("e8", 250, "B", x=900.0),  # the other team restarts: team A's last pass went out of play
    ]
    ids = {100.0: 1, 500.0: 2, 900.0: 3, 950.0: 4}
    where = {100.0: [5.0, 5.0], 500.0: [15.0, 5.0], 900.0: [25.0, 5.0], 950.0: [26.0, 5.0]}
    players = labelled_players(events, lambda e: ids[e["x"]])
    assert players == {"e1": 1, "e2": 1, "e3": 2, "e4": 3, "e5": 4, "e6": None, "e8": 3}
    sequence = labelled_sequence(events, players, labelled_players(events, lambda e: where[e["x"]]))
    assert [t["restart"] for t in sequence] == [False] * 6 + [True]
    moves, counts = classify_ball_moves(sequence)
    assert [(m["kind"], m["outcome"], m["from_frame"], m["to_frame"]) for m in moves] == [
        ("pass", "completed", 120, 150),
        ("pass", "intercepted", 150, 170),
        ("tackle", "won", 170, 180),
        ("pass", "out_of_play", 190, 250),
    ]
    assert counts == {"pairs": 6, "same_player": 1, "unknown": 1}


def test_click_resolves_to_the_smallest_box_holding_it_or_the_nearest_box():
    boxes = [
        {"bbox_xyxy": [0, 0, 200, 400], "global_player_id": 1},
        {"bbox_xyxy": [50, 100, 120, 300], "global_player_id": 2},
        {"bbox_xyxy": [500, 100, 560, 220], "global_player_id": 3},
    ]
    assert resolve_click(boxes, 80, 200) == 2
    assert resolve_click(boxes, 590, 160) == 3  # outside, but 60 px from a 120 px-tall box's centre
    assert resolve_click(boxes, 1500, 900) is None


def test_team_mapping_follows_the_touches():
    assert team_mapping([("A", "team_b"), ("B", "team_a"), ("A", "team_a")]) == {"A": "team_b", "B": "team_a"}
    assert team_mapping([]) == {"A": "team_a", "B": "team_b"}


def test_score_on_a_small_run(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "run_manifest.json").write_text(
        json.dumps({"alignment": {"left_start_frame": 1, "right_start_frame": 0, "aligned_frames": 1000}})
    )
    touches = [
        {"aligned_frame_index": 102, "segment_end_frame": 125, "player_id": 7},  # e1, right player
        {"aligned_frame_index": 133, "segment_end_frame": 155, "player_id": 9},  # e2, wrong player
        {"aligned_frame_index": 162, "segment_end_frame": 170, "player_id": 9},  # e3, tapped: no player check
        {"aligned_frame_index": 400, "segment_end_frame": 420, "player_id": 7},  # nothing labelled here
    ]
    passes = [{"from_frame": 102, "to_frame": 133, "from_team": "team_b", "to_team": "team_b", "success": True}]
    (run / "game_analytics.json").write_text(json.dumps({"touch_events": touches, "pass_events": passes}))
    (run / "player_metrics.json").write_text(
        json.dumps([{"global_player_id": 7, "team_id": "team_b"}, {"global_player_id": 9, "team_id": "team_a"}])
    )
    labels = {
        "events": [touch("e1", 100, "A"), touch("e2", 130, "A", x=700.0), tap("e3", 160, "B")],
        "done_windows": ["w1"],
    }
    # Clicks are on the left camera; aligned frame f is left frame f + 1.
    boxes = {
        "left": {
            101: [{"bbox_xyxy": [80, 150, 140, 300], "global_player_id": 7}],
            131: [{"bbox_xyxy": [680, 150, 740, 300], "global_player_id": 8}],
        },
        "right": {},
    }
    report = score_touch_labels(PACK, labels, run, tolerance_frames=15, boxes_by_camera=boxes)
    assert report["touches"] == {
        "labelled": 3,
        "run": 4,
        "matched": 3,
        "recall": 1.0,
        "precision": 0.75,
        "median_run_minus_labelled_frames": 2,
    }
    # Only the two clicked touches are checked for the player: e1 right (7), e2 wrong (8, not 9).
    assert {k: report["player"][k] for k in ("matched_touches", "clicked", "right_player", "right_player_rate")} == {
        "matched_touches": 3,
        "clicked": 2,
        "right_player": 1,
        "right_player_rate": 0.5,
    }
    # Run teams of the matched touches: A -> team_b, A -> team_a, B -> team_a. Pairing A with team_b agrees twice.
    assert report["team"]["mapping"] == {"A": "team_b", "B": "team_a"}
    assert report["team"]["right"] == 2 and report["team"]["scored"] == 3
    assert report["passes"]["labelled"] == 2 and report["passes"]["labelled_completed"] == 1
    assert report["passes"]["matched"] == 1 and report["passes"]["outcome_agreement"] == 1.0
    assert report["proposed_bar"]["all_pass"] is False


def test_a_dead_ball_touch_is_not_scored_as_a_touch(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "run_manifest.json").write_text(
        json.dumps({"alignment": {"left_start_frame": 1, "right_start_frame": 0, "aligned_frames": 1000}})
    )
    touches = [
        {"aligned_frame_index": 102, "segment_end_frame": 125, "player_id": 7},
        {"aligned_frame_index": 400, "segment_end_frame": 420, "player_id": 7, "dead_ball": True},  # marked
    ]
    (run / "game_analytics.json").write_text(json.dumps({"touch_events": touches, "pass_events": []}))
    (run / "player_metrics.json").write_text(json.dumps([{"global_player_id": 7, "team_id": "team_b"}]))
    labels = {"events": [tap("e1", 100, "A")], "done_windows": ["w1"]}
    report = score_touch_labels(PACK, labels, run, tolerance_frames=15, boxes_by_camera={"left": {}, "right": {}})
    assert report["touches"]["run"] == 1 and report["touches"]["precision"] == 1.0


def test_score_with_who_touched_it_answers(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "run_manifest.json").write_text(
        json.dumps({"alignment": {"left_start_frame": 1, "right_start_frame": 0, "aligned_frames": 1000}})
    )
    # Player 7 controls then passes to 9 (team_b); 9 loses it to 5 (team_a). The run finds every touch, with the
    # right players, and one completed pass and one turnover.
    touches = [
        {"aligned_frame_index": 101, "segment_end_frame": 115, "player_id": 7, "ball_xy_m": [5.0, 10.0]},
        {"aligned_frame_index": 121, "segment_end_frame": 135, "player_id": 7, "ball_xy_m": [6.0, 10.0]},
        {"aligned_frame_index": 151, "segment_end_frame": 165, "player_id": 9, "ball_xy_m": [10.0, 10.0]},
        {"aligned_frame_index": 181, "segment_end_frame": 195, "player_id": 5, "ball_xy_m": [20.0, 10.0]},
    ]
    passes = [
        {"from_frame": 121, "to_frame": 151, "from_team": "team_b", "to_team": "team_b", "success": True},
        {"from_frame": 151, "to_frame": 181, "from_team": "team_b", "to_team": "team_a", "success": False},
    ]
    (run / "game_analytics.json").write_text(json.dumps({"touch_events": touches, "pass_events": passes}))
    (run / "player_metrics.json").write_text(
        json.dumps(
            [
                {"global_player_id": 7, "team_id": "team_b"},
                {"global_player_id": 9, "team_id": "team_b"},
                {"global_player_id": 5, "team_id": "team_a"},
            ]
        )
    )
    labels = {
        "events": [
            touch("e1", 100, "A"),
            dict(tap("e2", 120, "A"), same_as_previous=True),
            dict(touch("e3", 150, "A", x=500.0), pick_frame=160),  # clicked ten frames later
            touch("e4", 180, "B", x=900.0),
        ],
        "done_windows": ["w1"],
    }
    boxes = {  # left camera: aligned frame f is left frame f + 1
        "left": {
            101: [{"bbox_xyxy": [80, 150, 140, 300], "global_player_id": 7, "field_xy_m": [5.0, 10.0]}],
            161: [{"bbox_xyxy": [480, 150, 540, 300], "global_player_id": 9, "field_xy_m": [10.0, 10.0]}],
            181: [{"bbox_xyxy": [880, 150, 940, 300], "global_player_id": 5, "field_xy_m": [20.0, 10.0]}],
        },
        "right": {},
    }
    report = score_touch_labels(PACK, labels, run, tolerance_frames=15, boxes_by_camera=boxes)
    assert report["player"]["same_as_previous"] == 1 and report["player"]["right_player_rate"] == 1.0
    moves = report["passes_and_tackles"]
    assert (moves["labelled_pairs"], moves["same_player_pairs"], moves["labelled_passes"]) == (3, 1, 2)
    # 9 -> 5 is a change of team 10 m on, in the labels and the run alike: an intercepted pass.
    assert moves["labelled"] == moves["run"] == {"completed": 1, "intercepted": 1, "out_of_play": 0, "tackles": 0}
    assert moves["matched_passes"] == 2 and moves["pass_count_error"] == 0.0
    assert moves["labelled_completion_pct"] == 50.0 and moves["run_completion_pct"] == 50.0
    # Every-pair diagnostics still count the control-then-pass as a pass the run never reports.
    assert report["passes"]["labelled"] == 3 and report["passes"]["matched"] == 2
    # Fewer than MIN_PLAYER_TOUCHES each: no player is scored, so that check is not measured.
    assert report["player_touches"]["known_share"] == 1.0 and report["player_touches"]["players"] == []
    bar = report["proposed_bar"]
    assert bar["checks"]["completion"] is True and bar["checks"]["pass_count"] is True
    # Each team's own totals: labels A are the run's team_b. A touched it three times and passed twice (one
    # completed, one intercepted); B touched it once and made no pass, so B's pass checks are not measured.
    teams = report["team_totals"]
    assert teams["A"]["run_team"] == "team_b" and teams["A"]["touch_count_error"] == 0.0
    assert teams["A"]["labelled"] == {
        "touches": 3,
        "passes": 2,
        "completed": 1,
        "completion_pct": 50.0,
        "tackles_won": 0,
    }
    assert teams["A"]["run"] == teams["A"]["labelled"]
    assert teams["B"]["labelled"]["passes"] == 0 and teams["B"]["pass_count_error"] is None
    assert bar["checks"]["team_touch_counts"] is True
    assert bar["not_measured"] == ["player_touches", "team_completion", "team_pass_counts"]


def test_passes_like_for_like_leave_out_the_run_moves_at_a_labelled_touch_with_no_player(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "run_manifest.json").write_text(
        json.dumps({"alignment": {"left_start_frame": 1, "right_start_frame": 0, "aligned_frames": 1000}})
    )
    touches = [
        {"aligned_frame_index": 101, "segment_end_frame": 145, "player_id": 7, "ball_xy_m": [5.0, 10.0]},
        {"aligned_frame_index": 151, "segment_end_frame": 165, "player_id": 9, "ball_xy_m": [10.0, 10.0]},
        {"aligned_frame_index": 181, "segment_end_frame": 195, "player_id": 5, "ball_xy_m": [20.0, 10.0]},
    ]
    (run / "game_analytics.json").write_text(json.dumps({"touch_events": touches, "pass_events": []}))
    (run / "player_metrics.json").write_text(
        json.dumps(
            [
                {"global_player_id": 7, "team_id": "team_b"},
                {"global_player_id": 9, "team_id": "team_b"},
                {"global_player_id": 5, "team_id": "team_a"},
            ]
        )
    )
    labels = {
        "events": [touch("e1", 100, "A"), touch("e3", 150, "A", x=500.0), touch("e4", 180, "B", x=900.0)],
        "done_windows": ["w1"],
    }
    boxes = {  # e4's click lands on no player box: its pairs are unknown in the labels
        "left": {
            101: [{"bbox_xyxy": [80, 150, 140, 300], "global_player_id": 7, "field_xy_m": [5.0, 10.0]}],
            151: [{"bbox_xyxy": [480, 150, 540, 300], "global_player_id": 9, "field_xy_m": [10.0, 10.0]}],
        },
        "right": {},
    }
    report = score_touch_labels(PACK, labels, run, tolerance_frames=15, boxes_by_camera=boxes)
    moves = report["passes_and_tackles"]
    # Labels: 7 -> 9 completed; 9 -> e4 unknown. The run also counts 9 -> 5 (intercepted): one pass too many...
    assert moves["labelled_passes"] == 1 and moves["run_passes"] == 2 and moves["pass_count_error"] == 1.0
    # ... unless its moves at e4 are left out, as the labels' are.
    assert moves["known_players"]["run_passes"] == 1 and moves["known_players"]["pass_count_error"] == 0.0
    team_a = report["team_totals"]["A"]
    assert team_a["pass_count_error"] == 1.0 and team_a["pass_count_error_known_players"] == 0.0
    assert team_a["completion_gap_points_known_players"] == 0.0
