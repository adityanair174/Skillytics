import json
from pathlib import Path

from product_pipeline.evaluate_player_tracking_gt import evaluate_run


def _write_json(path: Path, payload):
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_evaluate_run_reports_detection_identity_and_continuity_metrics(tmp_path: Path):
    detections_path = tmp_path / "detections_left_tracks.json"
    gt_path = tmp_path / "player_gt.json"

    _write_json(
        detections_path,
        {
            "video_meta": {"fps": 25.0},
            "frames": [
                {
                    "frame_index": 0,
                    "tracks": [
                        {
                            "local_track_id": 10,
                            "class_name": "person",
                            "score": 0.9,
                            "bbox_xyxy": [0, 0, 10, 10],
                        },
                        {
                            "local_track_id": 20,
                            "class_name": "person",
                            "score": 0.8,
                            "bbox_xyxy": [100, 0, 110, 10],
                        },
                        {
                            "local_track_id": 99,
                            "class_name": "person",
                            "score": 0.7,
                            "bbox_xyxy": [200, 0, 210, 10],
                        },
                    ],
                },
                {
                    "frame_index": 1,
                    "tracks": [
                        {
                            "local_track_id": 10,
                            "class_name": "person",
                            "score": 0.88,
                            "bbox_xyxy": [2, 0, 12, 10],
                        },
                        {
                            "local_track_id": 100,
                            "class_name": "person",
                            "score": 0.65,
                            "bbox_xyxy": [200, 0, 210, 10],
                        },
                    ],
                },
                {
                    "frame_index": 2,
                    "tracks": [
                        {
                            "local_track_id": 11,
                            "class_name": "person",
                            "score": 0.86,
                            "bbox_xyxy": [4, 0, 14, 10],
                        }
                    ],
                },
                {
                    "frame_index": 3,
                    "tracks": [
                        {
                            "local_track_id": 2,
                            "class_name": "sports ball",
                            "score": 0.99,
                            "bbox_xyxy": [5, 5, 9, 9],
                        }
                    ],
                },
            ],
        },
    )
    _write_json(
        gt_path,
        {
            "clip_id": "unit_clip",
            "camera": "cam0",
            "frames": [
                {
                    "frame_index": 0,
                    "players": [
                        {"gt_id": "p01", "visibility": "visible", "bbox_xyxy": [0, 0, 10, 10]},
                        {"gt_id": "p02", "visibility": "visible", "bbox_xyxy": [100, 0, 110, 10]},
                    ],
                },
                {
                    "frame_index": 1,
                    "players": [
                        {"gt_id": "p01", "visibility": "visible", "bbox_xyxy": [2, 0, 12, 10]},
                        {"gt_id": "p02", "visibility": "visible", "bbox_xyxy": [102, 0, 112, 10]},
                    ],
                },
                {
                    "frame_index": 2,
                    "players": [
                        {"gt_id": "p01", "visibility": "visible", "bbox_xyxy": [4, 0, 14, 10]}
                    ],
                },
                {"frame_index": 3, "status": "todo", "players": []},
            ],
        },
    )

    report = evaluate_run(detections_path, gt_path)

    assert report["gt_info"]["evaluated_frame_count"] == 3
    assert report["gt_info"]["skipped_frame_count"] == 1
    assert report["gt_info"]["visible_gt_player_frames"] == 5
    assert report["detection_metrics"]["true_positives"] == 4
    assert report["detection_metrics"]["false_negatives"] == 1
    assert report["detection_metrics"]["false_positives"] == 2
    assert report["detection_metrics"]["recall"] == 0.8
    assert round(report["detection_metrics"]["precision"], 4) == 0.6667
    assert report["bbox_metrics"]["iou_at_0_50_count"] == 4
    assert report["identity_metrics"]["id_switches_total"] == 1
    assert report["identity_metrics"]["fragmentation_count_total"] == 1
    assert round(report["identity_metrics"]["identity_assignment_approx"]["idf1"], 4) == 0.6667

    p01 = next(row for row in report["identity_metrics"]["players"] if row["gt_id"] == "p01")
    assert p01["unique_pred_track_ids"] == [10, 11]
    assert p01["id_switches"] == 1

    p02_recall = next(row for row in report["continuity_metrics"]["gt_rows"] if row["gt_id"] == "p02")
    assert p02_recall["recall"] == 0.5
    assert report["continuity_metrics"]["top_miss_windows"][0]["gt_id"] == "p02"


def test_evaluate_run_can_score_identity_with_global_player_id(tmp_path: Path):
    detections_path = tmp_path / "detections_left_tracks.json"
    gt_path = tmp_path / "player_gt.json"

    _write_json(
        detections_path,
        {
            "frames": [
                {
                    "frame_index": 0,
                    "tracks": [
                        {
                            "local_track_id": 10,
                            "global_player_id": 7,
                            "class_name": "person",
                            "score": 0.9,
                            "bbox_xyxy": [0, 0, 10, 10],
                        }
                    ],
                },
                {
                    "frame_index": 1,
                    "tracks": [
                        {
                            "local_track_id": 11,
                            "global_player_id": 7,
                            "class_name": "person",
                            "score": 0.9,
                            "bbox_xyxy": [2, 0, 12, 10],
                        }
                    ],
                },
            ],
        },
    )
    _write_json(
        gt_path,
        {
            "frames": [
                {
                    "frame_index": 0,
                    "players": [
                        {"gt_id": "p01", "visibility": "visible", "bbox_xyxy": [0, 0, 10, 10]}
                    ],
                },
                {
                    "frame_index": 1,
                    "players": [
                        {"gt_id": "p01", "visibility": "visible", "bbox_xyxy": [2, 0, 12, 10]}
                    ],
                },
            ],
        },
    )

    local_report = evaluate_run(detections_path, gt_path)
    global_report = evaluate_run(
        detections_path,
        gt_path,
        prediction_id_field="global_player_id",
    )

    assert local_report["identity_metrics"]["id_switches_total"] == 1
    assert global_report["settings"]["prediction_id_field"] == "global_player_id"
    assert global_report["identity_metrics"]["id_switches_total"] == 0
    assert global_report["identity_metrics"]["players"][0]["unique_pred_track_ids"] == [7]


def test_evaluate_run_ignores_todo_frames_and_ignore_regions(tmp_path: Path):
    detections_path = tmp_path / "detections_right_tracks.json"
    gt_path = tmp_path / "player_gt.json"

    _write_json(
        detections_path,
        {
            "video_meta": {"fps": 30.0},
            "frames": [
                {
                    "frame_index": 0,
                    "tracks": [
                        {
                            "local_track_id": 1,
                            "class_name": "person",
                            "score": 0.95,
                            "bbox_xyxy": [10, 10, 30, 50],
                        },
                        {
                            "local_track_id": 2,
                            "class_name": "person",
                            "score": 0.80,
                            "bbox_xyxy": [100, 10, 130, 70],
                        },
                    ],
                },
                {
                    "frame_index": 1,
                    "tracks": [
                        {
                            "local_track_id": 99,
                            "class_name": "person",
                            "score": 0.99,
                            "bbox_xyxy": [300, 10, 330, 70],
                        }
                    ],
                },
            ],
        },
    )
    _write_json(
        gt_path,
        {
            "frames": [
                {
                    "frame_index": 0,
                    "players": [
                        {"gt_id": "p01", "visibility": "visible", "bbox_xyxy": [10, 10, 30, 50]},
                        {
                            "gt_id": "spectator_01",
                            "visibility": "visible",
                            "bbox_xyxy": [100, 10, 130, 70],
                            "ignore": True,
                        },
                    ],
                    "ignore_regions_xyxy": [[95, 5, 135, 75]],
                },
                {"frame_index": 1, "status": "todo", "players": []},
            ]
        },
    )

    report = evaluate_run(detections_path, gt_path)

    assert report["gt_info"]["evaluated_frame_count"] == 1
    assert report["gt_info"]["skipped_frame_count"] == 1
    assert report["detection_metrics"]["predicted_person_count"] == 1
    assert report["detection_metrics"]["ignored_prediction_count"] == 1
    assert report["detection_metrics"]["false_positives"] == 0
    assert report["detection_metrics"]["recall"] == 1.0
    assert report["detection_metrics"]["precision"] == 1.0


def test_evaluate_run_counts_bad_iou_as_miss_and_false_positive(tmp_path: Path):
    detections_path = tmp_path / "detections_left_tracks.json"
    gt_path = tmp_path / "player_gt.json"

    _write_json(
        detections_path,
        {
            "frames": [
                {
                    "frame_index": 0,
                    "tracks": [
                        {
                            "local_track_id": 5,
                            "class_name": "person",
                            "score": 0.9,
                            "bbox_xyxy": [50, 50, 60, 60],
                        }
                    ],
                }
            ]
        },
    )
    _write_json(
        gt_path,
        {
            "frames": [
                {
                    "frame_index": 0,
                    "players": [
                        {"gt_id": "p01", "visibility": "visible", "bbox_xyxy": [0, 0, 10, 10]}
                    ],
                }
            ]
        },
    )

    report = evaluate_run(detections_path, gt_path)

    assert report["detection_metrics"]["true_positives"] == 0
    assert report["detection_metrics"]["false_negatives"] == 1
    assert report["detection_metrics"]["false_positives"] == 1
    assert report["detection_metrics"]["recall"] == 0.0
    assert report["detection_metrics"]["precision"] == 0.0
    assert report["identity_metrics"]["id_switches_total"] == 0
