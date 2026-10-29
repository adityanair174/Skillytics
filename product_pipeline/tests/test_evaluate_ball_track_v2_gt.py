import json
from pathlib import Path

from product_pipeline.research.evaluate_ball_track_v2_gt import evaluate_run


def _write_json(path: Path, payload):
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_evaluate_run_reports_visible_recall_false_positives_and_iou(tmp_path: Path):
    meta_path = tmp_path / "meta.json"
    coco_path = tmp_path / "coco.json"
    gt_path = tmp_path / "gt.json"

    _write_json(
        meta_path,
        {
            "fps": 25.0,
            "manager_stats": {"track_resets": 3, "track_rejoins": 1},
            "config": {"max_prediction_gap": 2},
        },
    )
    _write_json(
        coco_path,
        {
            "images": [
                {"id": 1, "frame_index": 0},
                {"id": 2, "frame_index": 1},
                {"id": 3, "frame_index": 2},
                {"id": 4, "frame_index": 3},
                {"id": 5, "frame_index": 4},
                {"id": 6, "frame_index": 5},
            ],
            "annotations": [
                {
                    "image_id": 1,
                    "bbox": [10, 10, 8, 8],
                    "score": 0.88,
                    "track_id": 100001,
                    "source": "detection",
                    "mode": "visible",
                    "search_mode": "local",
                    "search_scope": "local",
                },
                {
                    "image_id": 2,
                    "bbox": [20, 10, 8, 8],
                    "score": 0.55,
                    "track_id": 100001,
                    "source": "prediction",
                    "mode": "short_occlusion",
                    "search_mode": "predicted",
                    "search_scope": "local",
                },
                {
                    "image_id": 4,
                    "bbox": [40, 10, 8, 8],
                    "score": 0.60,
                    "track_id": 100002,
                    "source": "detection",
                    "mode": "visible",
                    "search_mode": "r0c1",
                    "search_scope": "global_tiles_roi",
                },
                {
                    "image_id": 6,
                    "bbox": [61, 11, 8, 8],
                    "score": 0.90,
                    "track_id": 100003,
                    "source": "detection",
                    "mode": "reacquire",
                    "search_mode": "r1c0",
                    "search_scope": "global_tiles_full_frame",
                },
            ],
        },
    )
    _write_json(
        gt_path,
        {
            "video": "clip.mp4",
            "frames": [
                {"frame_index": 0, "visibility": "visible", "bbox_xyxy": [10, 10, 18, 18]},
                {"frame_index": 1, "visibility": "visible", "bbox_xyxy": [20, 10, 28, 18]},
                {"frame_index": 2, "visibility": "occluded"},
                {"frame_index": 3, "visibility": "out_of_frame"},
                {"frame_index": 4, "visibility": "visible", "bbox_xyxy": [50, 10, 58, 18]},
                {"frame_index": 5, "visibility": "visible", "bbox_xyxy": [60, 10, 68, 18]},
            ],
        },
    )

    report = evaluate_run(meta_path, coco_path, gt_path)

    assert report["gt_info"]["labeled_frame_count"] == 6
    assert report["gt_info"]["visibility_counts"]["visible"] == 4
    assert report["visible_frame_metrics"]["visible_hits"] == 3
    assert report["visible_frame_metrics"]["visible_misses"] == 1
    assert report["visible_frame_metrics"]["visible_recall"] == 0.75
    assert report["visible_frame_metrics"]["visible_hit_source_counts"] == {
        "detection": 2,
        "prediction": 1,
    }
    assert report["visible_frame_metrics"]["longest_visible_hit_streak_labeled_frames"] == 2
    assert report["visible_frame_metrics"]["longest_visible_miss_streak_labeled_frames"] == 1
    assert report["visible_frame_metrics"]["visible_miss_frame_indices_head"] == [4]
    assert report["non_visible_frame_metrics"]["non_visible_false_positive_frames"] == 1
    assert report["non_visible_frame_metrics"]["out_of_frame_false_positive_frames"] == 1
    assert report["bbox_metrics"]["visible_frames_with_gt_bbox"] == 4
    assert report["bbox_metrics"]["visible_hits_with_gt_bbox"] == 3
    assert report["bbox_metrics"]["iou_at_0_50_count"] == 3
    assert report["bbox_metrics"]["iou_stats"]["mean"] > 0.85


def test_evaluate_run_streaks_break_on_unlabeled_gaps(tmp_path: Path):
    meta_path = tmp_path / "meta.json"
    coco_path = tmp_path / "coco.json"
    gt_path = tmp_path / "gt.json"

    _write_json(meta_path, {"fps": 30.0})
    _write_json(
        coco_path,
        {
            "images": [
                {"id": 1, "frame_index": 0},
                {"id": 2, "frame_index": 2},
            ],
            "annotations": [],
        },
    )
    _write_json(
        gt_path,
        {
            "frames": [
                {"frame_index": 0, "visibility": "visible"},
                {"frame_index": 2, "visibility": "visible"},
            ]
        },
    )

    report = evaluate_run(meta_path, coco_path, gt_path)

    assert report["visible_frame_metrics"]["visible_misses"] == 2
    assert report["visible_frame_metrics"]["longest_visible_miss_streak_labeled_frames"] == 1


def test_evaluate_run_ignores_todo_frames_and_exposes_miss_windows(tmp_path: Path):
    meta_path = tmp_path / "meta.json"
    coco_path = tmp_path / "coco.json"
    gt_path = tmp_path / "gt.json"

    _write_json(meta_path, {"fps": 20.0})
    _write_json(
        coco_path,
        {
            "images": [
                {"id": 1, "frame_index": 0},
                {"id": 2, "frame_index": 1},
                {"id": 3, "frame_index": 2},
                {"id": 4, "frame_index": 3},
                {"id": 5, "frame_index": 4},
            ],
            "annotations": [
                {
                    "image_id": 1,
                    "bbox": [10, 10, 8, 8],
                    "score": 0.9,
                    "track_id": 100001,
                    "source": "detection",
                    "search_scope": "local",
                }
            ],
        },
    )
    _write_json(
        gt_path,
        {
            "frames": [
                {"frame_index": 0, "visibility": "visible"},
                {"frame_index": 1, "visibility": "visible"},
                {"frame_index": 2, "visibility": "todo", "notes": "not labeled yet"},
                {"frame_index": 3, "visibility": "visible"},
                {"frame_index": 4, "visibility": "visible"},
            ]
        },
    )

    report = evaluate_run(meta_path, coco_path, gt_path)

    assert report["gt_info"]["frame_entry_count_total"] == 5
    assert report["gt_info"]["labeled_frame_count"] == 4
    assert report["gt_info"]["todo_frame_count"] == 1
    assert report["visible_frame_metrics"]["visible_misses"] == 3
    assert report["visible_frame_metrics"]["longest_visible_miss_streak_labeled_frames"] == 2
    assert report["visible_frame_metrics"]["visible_miss_windows_head"][0]["start_frame_index"] == 3
    assert report["visible_frame_metrics"]["visible_miss_windows_head"][0]["end_frame_index"] == 4


def test_evaluate_run_reports_centre_distance_in_pixels_and_ball_widths(tmp_path: Path):
    """A 4-px ball: 3 px off fails IoU >= 0.25 yet is on the ball; 40 px off is another object."""
    meta_path = tmp_path / "meta.json"
    coco_path = tmp_path / "coco.json"
    gt_path = tmp_path / "gt.json"
    _write_json(meta_path, {"fps": 30.0})
    offsets = [3, 6, 40]
    _write_json(
        coco_path,
        {
            "images": [{"id": i + 1, "frame_index": i} for i in range(len(offsets) + 1)],
            "annotations": [
                {"image_id": i + 1, "bbox": [100 + dx, 100, 4, 4], "score": 0.8, "source": "detection"}
                for i, dx in enumerate(offsets)
            ],
        },
    )
    _write_json(
        gt_path,
        {
            "frames": [
                {"frame_index": i, "visibility": "visible", "bbox_xyxy": [100, 100, 104, 104]}
                for i in range(len(offsets) + 1)
            ]
        },
    )

    bbox = evaluate_run(meta_path, coco_path, gt_path)["bbox_metrics"]

    assert bbox["visible_frames_with_gt_bbox"] == 4
    assert bbox["visible_hits_with_gt_bbox"] == 3
    assert bbox["iou_at_0_25_count"] == 0
    assert bbox["centre_errors_ball_widths"] == [0.75, 1.5, 10.0]
    assert bbox["centre_error_px_stats"]["median"] == 6.0
    assert bbox["centre_within_1_ball_width_count"] == 1
    assert bbox["centre_within_2_ball_widths_count"] == 2
    assert bbox["centre_beyond_5_ball_widths_count"] == 1
