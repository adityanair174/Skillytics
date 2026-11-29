"""Re-running the team step with touch teams: inputs, and the check against the labels."""

from __future__ import annotations

from pathlib import Path

from product_pipeline.research.touch_teams import check_against_labels, load_global_track_map, person_tracks_only


def test_detections_keep_only_what_the_colour_sampler_reads():
    detections = {
        "camera_id": "left",
        "other": "dropped",
        "frames": [
            {
                "frame_index": 3,
                "time_s": 0.1,
                "tracks": [
                    {"class_name": "person", "local_track_id": 7, "bbox_xyxy": [1, 2, 3, 4], "score": 0.9, "x": 1},
                    {"class_name": "sports ball", "local_track_id": 8, "bbox_xyxy": [5, 6, 7, 8], "score": 0.5},
                ],
            }
        ],
    }
    assert person_tracks_only(detections) == {
        "camera_id": "left",
        "frames": [
            {
                "frame_index": 3,
                "tracks": [{"class_name": "person", "local_track_id": 7, "bbox_xyxy": [1, 2, 3, 4], "score": 0.9}],
            }
        ],
    }


def test_global_track_map_reads_as_run_game_passes_it(tmp_path: Path):
    path = tmp_path / "global_track_map.csv"
    path.write_text(
        "global_player_id,left_track_id,left_frames,right_track_id,right_frames,match_count,median_distance_m,"
        "camera_support,left_member_track_ids,right_member_track_ids\n"
        "1,7,100,,0,0,0.25,left,7|9,\n",
        encoding="utf-8",
    )
    assert load_global_track_map(path) == [
        {
            "global_player_id": 1,
            "left_track_id": 7,
            "left_frames": 100,
            "right_track_id": None,
            "right_frames": 0,
            "match_count": 0,
            "median_distance_m": 0.25,
            "camera_support": "left",
            "left_member_track_ids": "7|9",
            "right_member_track_ids": None,
        }
    ]


def test_touch_teams_are_checked_against_the_labels_for_split_off_rows():
    def m(label_team, run_team, labelled):
        return {"label_team": label_team, "team": run_team, "player": 1, "labelled_player": labelled}

    matched = [m("A", "team_b", 1)] * 5 + [m("B", "team_a", 2)] * 5  # labels A = the run's team_b
    matched += [m("A", "team_a", 8), m("A", "team_a", 8), m("B", "team_a", 9), m("A", "team_a", 10)]
    teams = {1: "team_b", 2: "team_a", 8: None, 9: None, 10: None}
    out = check_against_labels({8: "team_b", 9: "team_b"}, matched, teams)
    # 8 is A (the run's team_b): right; 9 is B (team_a): wrong; 10 got no touch team.
    assert out == {"rows": 3, "teamed": 2, "right": 1, "wrong": 1, "touches_right": 2, "touches_wrong": 1}
