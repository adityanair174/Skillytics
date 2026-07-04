import json
from pathlib import Path

from product_pipeline.evaluate_player_tracking_global_identity_gt_pack import (
    evaluate_global_identity_pack,
)


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _detections(local_id: int, global_id: int):
    return {
        "video_meta": {"fps": 30.0},
        "frames": [
            {
                "frame_index": 0,
                "tracks": [
                    {
                        "local_track_id": local_id,
                        "global_player_id": global_id,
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
                        "local_track_id": local_id,
                        "global_player_id": global_id,
                        "class_name": "person",
                        "score": 0.9,
                        "bbox_xyxy": [12, 10, 32, 50],
                    }
                ],
            },
        ],
    }


def _gt():
    return {
        "frames": [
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
        ],
    }


def test_evaluate_global_identity_pack_scores_shared_ids_across_cameras(tmp_path: Path):
    cam0_det = tmp_path / "cam0.det.json"
    cam1_det = tmp_path / "cam1.det.json"
    cam0_gt = tmp_path / "cam0.gt.json"
    cam1_gt = tmp_path / "cam1.gt.json"
    manifest = tmp_path / "manifest.json"

    _write_json(cam0_det, _detections(local_id=1, global_id=7))
    _write_json(cam1_det, _detections(local_id=2, global_id=7))
    _write_json(cam0_gt, _gt())
    _write_json(cam1_gt, _gt())
    _write_json(
        manifest,
        {
            "benchmark_set": "player_tracking_v1",
            "candidate_id": "unit",
            "clips": [
                {
                    "clip_id": "cam0",
                    "camera": "cam0",
                    "detections_json": str(cam0_det),
                    "gt_json": str(cam0_gt),
                },
                {
                    "clip_id": "cam1",
                    "camera": "cam1",
                    "detections_json": str(cam1_det),
                    "gt_json": str(cam1_gt),
                },
            ],
        },
    )

    global_summary = evaluate_global_identity_pack(manifest)
    local_summary = evaluate_global_identity_pack(
        manifest,
        prediction_id_field="local_track_id",
    )

    assert global_summary["identity_metrics"]["identity_assignment_approx"]["idf1"] == 1.0
    assert global_summary["identity_metrics"]["id_switches_total"] == 0
    assert global_summary["cross_camera_consistency"]["conflict_count"] == 0
    assert global_summary["promotion_gate"]["status"] == "pass"

    assert local_summary["cross_camera_consistency"]["conflict_count"] == 2
    assert local_summary["identity_metrics"]["id_switches_total"] == 3
    assert local_summary["promotion_gate"]["status"] == "fail"
