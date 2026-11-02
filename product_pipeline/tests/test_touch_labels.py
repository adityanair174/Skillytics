"""Touch labelling pack, labeller store and scorer (research tooling for touches, passes and possession)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from product_pipeline.research.build_touch_label_pack import clip_command, parse_window, window_frames
from product_pipeline.research.evaluate_touch_labels import (
    labelled_passes,
    labelled_players,
    labelled_possession,
    labelled_real_passes,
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


def test_players_and_real_passes_leave_out_a_players_own_next_touch():
    events = [
        touch("e1", 100, "A"),  # player 1
        dict(tap("e2", 120, "A"), same_as_previous=True),  # player 1 again: control, then pass
        touch("e3", 150, "A", x=500.0),  # player 2: a completed pass from player 1
        touch("e4", 170, "B", x=900.0),  # player 3: a turnover
        dict(tap("e5", 190, "B"), unseen=True),  # unknown: the pair 3 -> ? is not guessed
        stoppage("e6", 200),
        dict(tap("e7", 250, "A"), same_as_previous=True),  # after a stoppage: no previous touch
    ]
    ids = {100.0: 1, 500.0: 2, 900.0: 3}
    players = labelled_players(events, lambda e: ids[e["x"]])
    assert players == {"e1": 1, "e2": 1, "e3": 2, "e4": 3, "e5": None, "e7": None}
    passes, counts = labelled_real_passes(events, players)
    assert [(p["from_frame"], p["to_frame"], p["completed"]) for p in passes] == [(120, 150, True), (150, 170, False)]
    assert counts == {"pairs": 4, "same_player": 1, "unknown_player": 1}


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


def test_score_with_who_touched_it_answers(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "run_manifest.json").write_text(
        json.dumps({"alignment": {"left_start_frame": 1, "right_start_frame": 0, "aligned_frames": 1000}})
    )
    # Player 7 controls then passes to 9 (team_b); 9 loses it to 5 (team_a). The run finds every touch, with the
    # right players, and one completed pass and one turnover.
    touches = [
        {"aligned_frame_index": 101, "segment_end_frame": 115, "player_id": 7},
        {"aligned_frame_index": 121, "segment_end_frame": 135, "player_id": 7},
        {"aligned_frame_index": 151, "segment_end_frame": 165, "player_id": 9},
        {"aligned_frame_index": 181, "segment_end_frame": 195, "player_id": 5},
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
            101: [{"bbox_xyxy": [80, 150, 140, 300], "global_player_id": 7}],
            161: [{"bbox_xyxy": [480, 150, 540, 300], "global_player_id": 9}],
            181: [{"bbox_xyxy": [880, 150, 940, 300], "global_player_id": 5}],
        },
        "right": {},
    }
    report = score_touch_labels(PACK, labels, run, tolerance_frames=15, boxes_by_camera=boxes)
    assert report["player"]["same_as_previous"] == 1 and report["player"]["right_player_rate"] == 1.0
    real = report["real_passes"]
    assert (real["labelled_pairs"], real["same_player_pairs"], real["labelled"], real["matched"]) == (3, 1, 2, 2)
    assert real["labelled_completion_pct"] == 50.0 and real["run_completion_pct_known_team"] == 50.0
    assert real["count_error"] == 0.0
    # Every-pair diagnostics still count the control-then-pass as a pass the run never reports.
    assert report["passes"]["labelled"] == 3 and report["passes"]["matched"] == 2
    # Fewer than MIN_PLAYER_TOUCHES each: no player is scored, so that check is not measured.
    assert report["player_touches"]["known_share"] == 1.0 and report["player_touches"]["players"] == []
    bar = report["proposed_bar"]
    assert bar["checks"]["completion"] is True and bar["checks"]["pass_count"] is True
    assert bar["not_measured"] == ["player_touches"]
