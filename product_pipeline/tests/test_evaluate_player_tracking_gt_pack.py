import json
from pathlib import Path

from product_pipeline.evaluate_player_tracking_gt_pack import evaluate_gt_pack


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _detections(frames):
    return {
        "video_meta": {"fps": 30.0},
        "frames": frames,
    }


def _gt(frames):
    return {
        "frames": frames,
    }


def test_evaluate_gt_pack_summarizes_clips_groups_and_promotion_gate(tmp_path: Path):
    det_good = tmp_path / "det_good.json"
    det_weak = tmp_path / "det_weak.json"
    gt_good = tmp_path / "gt_good.json"
    gt_weak = tmp_path / "gt_weak.json"
    gt_pending = tmp_path / "gt_pending.json"
    missing_gt = tmp_path / "missing_gt.json"
    missing_det = tmp_path / "missing_det.json"
    report_good = tmp_path / "reports" / "good.report.json"
    report_weak = tmp_path / "reports" / "weak.report.json"
    report_pending = tmp_path / "reports" / "pending.report.json"
    manifest_path = tmp_path / "manifest.json"

    _write_json(
        det_good,
        _detections(
            [
                {
                    "frame_index": 0,
                    "tracks": [
                        {
                            "local_track_id": 1,
                            "class_name": "person",
                            "score": 0.95,
                            "bbox_xyxy": [10, 10, 30, 50],
                        }
                    ],
                },
                {
                    "frame_index": 1,
                    "tracks": [
                        {
                            "local_track_id": 1,
                            "class_name": "person",
                            "score": 0.94,
                            "bbox_xyxy": [12, 10, 32, 50],
                        }
                    ],
                },
            ]
        ),
    )
    _write_json(
        det_weak,
        _detections(
            [
                {
                    "frame_index": 0,
                    "tracks": [
                        {
                            "local_track_id": 8,
                            "class_name": "person",
                            "score": 0.8,
                            "bbox_xyxy": [10, 10, 30, 50],
                        },
                        {
                            "local_track_id": 99,
                            "class_name": "person",
                            "score": 0.7,
                            "bbox_xyxy": [100, 10, 130, 60],
                        },
                    ],
                },
                {"frame_index": 1, "tracks": []},
            ]
        ),
    )
    _write_json(
        gt_good,
        _gt(
            [
                {
                    "frame_index": 0,
                    "players": [
                        {"gt_id": "p01", "visibility": "visible", "bbox_xyxy": [10, 10, 30, 50]}
                    ],
                },
                {
                    "frame_index": 1,
                    "players": [
                        {"gt_id": "p01", "visibility": "visible", "bbox_xyxy": [12, 10, 32, 50]}
                    ],
                },
            ]
        ),
    )
    _write_json(
        gt_weak,
        _gt(
            [
                {
                    "frame_index": 0,
                    "players": [
                        {"gt_id": "p02", "visibility": "visible", "bbox_xyxy": [10, 10, 30, 50]}
                    ],
                },
                {
                    "frame_index": 1,
                    "players": [
                        {"gt_id": "p02", "visibility": "visible", "bbox_xyxy": [12, 10, 32, 50]}
                    ],
                },
            ]
        ),
    )
    _write_json(gt_pending, _gt([{"frame_index": 0, "status": "todo", "players": []}]))
    _write_json(
        manifest_path,
        {
            "benchmark_set": "player_tracking_v1",
            "candidate_id": "unit_candidate",
            "workspace_dir": str(tmp_path),
            "clips": [
                {
                    "clip_id": "good_cam0",
                    "label": "good cam0",
                    "camera": "cam0",
                    "scenario": "anchor",
                    "detections_json": str(det_good),
                    "gt_json": str(gt_good),
                    "gt_eval_report_json": str(report_good),
                },
                {
                    "clip_id": "weak_cam1",
                    "label": "weak cam1",
                    "camera": "cam1",
                    "scenario": "holdout",
                    "detections_json": str(det_weak),
                    "gt_json": str(gt_weak),
                    "gt_eval_report_json": str(report_weak),
                },
                {
                    "clip_id": "pending",
                    "label": "pending",
                    "camera": "cam0",
                    "scenario": "anchor",
                    "detections_json": str(det_good),
                    "gt_json": str(gt_pending),
                    "gt_eval_report_json": str(report_pending),
                },
                {
                    "clip_id": "missing_gt",
                    "label": "missing gt",
                    "camera": "cam0",
                    "scenario": "night",
                    "detections_json": str(det_good),
                    "gt_json": str(missing_gt),
                    "gt_eval_report_json": str(tmp_path / "reports" / "missing_gt.report.json"),
                },
                {
                    "clip_id": "missing_det",
                    "label": "missing det",
                    "camera": "cam1",
                    "scenario": "night",
                    "detections_json": str(missing_det),
                    "gt_json": str(gt_good),
                    "gt_eval_report_json": str(tmp_path / "reports" / "missing_det.report.json"),
                },
            ],
        },
    )

    summary = evaluate_gt_pack(manifest_path)

    assert summary["benchmark_set"] == "player_tracking_v1"
    assert summary["candidate_id"] == "unit_candidate"
    assert summary["clip_count_total"] == 5
    assert summary["evaluated_clip_count"] == 2
    assert summary["pending_clip_count"] == 1
    assert summary["missing_gt_clip_count"] == 1
    assert summary["missing_detections_clip_count"] == 1
    assert summary["recall_stats"]["mean"] == 0.75
    assert summary["precision_stats"]["mean"] == 0.75
    assert round(summary["idf1_approx_stats"]["mean"], 4) == 0.8333
    assert report_good.exists()
    assert report_weak.exists()
    assert not report_pending.exists()

    assert summary["rankings"]["worst_recall_first"][0]["clip_id"] == "weak_cam1"
    assert summary["rankings"]["worst_idf1_first"][0]["clip_id"] == "weak_cam1"
    assert summary["top_miss_windows"][0]["clip_id"] == "weak_cam1"
    assert summary["top_miss_windows"][0]["gt_id"] == "p02"

    by_camera = summary["group_stats"]["by_camera"]
    assert [row["camera"] for row in by_camera] == ["cam0", "cam1"]
    assert by_camera[0]["recall_stats"]["mean"] == 1.0
    assert by_camera[1]["recall_stats"]["mean"] == 0.5

    gate = summary["promotion_gate"]
    assert gate["status"] == "fail"
    assert gate["passed"] is False
    assert "mean_recall_below_target" in gate["failures"]
    assert "mean_precision_below_target" in gate["failures"]
    assert "mean_idf1_below_target" in gate["failures"]
    assert gate["targets"]["recall"] == 0.95
    assert gate["observed"]["recall_mean"] == 0.75


def test_evaluate_gt_pack_can_pass_relaxed_gate(tmp_path: Path):
    detections_path = tmp_path / "det.json"
    gt_path = tmp_path / "gt.json"
    manifest_path = tmp_path / "manifest.json"
    report_path = tmp_path / "reports" / "clip.report.json"

    _write_json(
        detections_path,
        _detections(
            [
                {
                    "frame_index": 0,
                    "tracks": [
                        {
                            "local_track_id": 1,
                            "class_name": "person",
                            "score": 0.9,
                            "bbox_xyxy": [10, 10, 30, 50],
                        }
                    ],
                }
            ]
        ),
    )
    _write_json(
        gt_path,
        _gt(
            [
                {
                    "frame_index": 0,
                    "players": [
                        {"gt_id": "p01", "visibility": "visible", "bbox_xyxy": [10, 10, 30, 50]}
                    ],
                }
            ]
        ),
    )
    _write_json(
        manifest_path,
        {
            "clips": [
                {
                    "clip_id": "perfect",
                    "detections_json": str(detections_path),
                    "gt_json": str(gt_path),
                    "gt_eval_report_json": str(report_path),
                }
            ]
        },
    )

    summary = evaluate_gt_pack(
        manifest_path,
        target_recall=1.0,
        target_precision=1.0,
        target_idf1=1.0,
        max_id_switches_mean=0.0,
    )

    assert summary["promotion_gate"]["status"] == "pass"
    assert summary["promotion_gate"]["passed"] is True
    assert summary["promotion_gate"]["failures"] == []


def test_evaluate_gt_pack_can_use_global_player_id_for_identity(tmp_path: Path):
    detections_path = tmp_path / "det.json"
    gt_path = tmp_path / "gt.json"
    manifest_path = tmp_path / "manifest.json"
    report_path = tmp_path / "reports" / "clip.report.json"

    _write_json(
        detections_path,
        _detections(
            [
                {
                    "frame_index": 0,
                    "tracks": [
                        {
                            "local_track_id": 1,
                            "global_player_id": 10,
                            "class_name": "person",
                            "score": 0.9,
                            "bbox_xyxy": [10, 10, 30, 50],
                        }
                    ],
                },
                {
                    "frame_index": 1,
                    "tracks": [
                        {
                            "local_track_id": 2,
                            "global_player_id": 10,
                            "class_name": "person",
                            "score": 0.9,
                            "bbox_xyxy": [12, 10, 32, 50],
                        }
                    ],
                },
            ]
        ),
    )
    _write_json(
        gt_path,
        _gt(
            [
                {
                    "frame_index": 0,
                    "players": [
                        {"gt_id": "p01", "visibility": "visible", "bbox_xyxy": [10, 10, 30, 50]}
                    ],
                },
                {
                    "frame_index": 1,
                    "players": [
                        {"gt_id": "p01", "visibility": "visible", "bbox_xyxy": [12, 10, 32, 50]}
                    ],
                },
            ]
        ),
    )
    _write_json(
        manifest_path,
        {
            "clips": [
                {
                    "clip_id": "global_id_clip",
                    "detections_json": str(detections_path),
                    "gt_json": str(gt_path),
                    "gt_eval_report_json": str(report_path),
                }
            ]
        },
    )

    summary = evaluate_gt_pack(
        manifest_path,
        prediction_id_field="global_player_id",
        target_recall=1.0,
        target_precision=1.0,
        target_idf1=1.0,
        max_id_switches_mean=0.0,
    )

    assert summary["prediction_id_field"] == "global_player_id"
    assert summary["clips"][0]["prediction_id_field"] == "global_player_id"
    assert summary["clips"][0]["id_switches_total"] == 0
    assert summary["promotion_gate"]["status"] == "pass"
