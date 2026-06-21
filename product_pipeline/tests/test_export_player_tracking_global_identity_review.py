import json
from pathlib import Path

import cv2
import numpy as np

from product_pipeline.export_player_tracking_global_identity_review import (
    export_global_identity_review,
)


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_video(path: Path) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(path), fourcc, 5.0, (80, 60))
    if not writer.isOpened():
        raise RuntimeError("Could not create unit test video")
    try:
        for index in range(2):
            frame = np.full((60, 80, 3), 40 + index * 50, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()


def _detections(video_path: Path, local_id: int, global_id: int):
    return {
        "video_meta": {"source_path": str(video_path), "fps": 5.0, "width": 80, "height": 60},
        "frames": [
            {
                "frame_index": 0,
                "tracks": [
                    {
                        "local_track_id": local_id,
                        "global_player_id": global_id,
                        "class_name": "person",
                        "score": 0.9,
                        "bbox_xyxy": [10, 10, 30, 45],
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
                        "bbox_xyxy": [12, 10, 32, 45],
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
                "status": "labeled",
                "players": [
                    {"gt_id": "p01", "visibility": "visible", "bbox_xyxy": [10, 10, 30, 45]}
                ],
            },
            {
                "frame_index": 1,
                "status": "labeled",
                "players": [
                    {"gt_id": "p01", "visibility": "visible", "bbox_xyxy": [12, 10, 32, 45]}
                ],
            },
        ]
    }


def test_export_global_identity_review_writes_conflicts_and_frames(tmp_path: Path):
    left_video = tmp_path / "left.avi"
    right_video = tmp_path / "right.avi"
    left_det = tmp_path / "left.det.json"
    right_det = tmp_path / "right.det.json"
    left_gt = tmp_path / "left.gt.json"
    right_gt = tmp_path / "right.gt.json"
    manifest = tmp_path / "manifest.json"
    out_dir = tmp_path / "review"

    _write_video(left_video)
    _write_video(right_video)
    _write_json(left_det, _detections(left_video, local_id=1, global_id=10))
    _write_json(right_det, _detections(right_video, local_id=2, global_id=20))
    _write_json(left_gt, _gt())
    _write_json(right_gt, _gt())
    _write_json(
        manifest,
        {
            "benchmark_set": "player_tracking_v1",
            "candidate_id": "unit",
            "clips": [
                {
                    "clip_id": "left_clip",
                    "camera": "cam0",
                    "video": str(left_video),
                    "detections_json": str(left_det),
                    "gt_json": str(left_gt),
                },
                {
                    "clip_id": "right_clip",
                    "camera": "cam1",
                    "video": str(right_video),
                    "detections_json": str(right_det),
                    "gt_json": str(right_gt),
                },
            ],
        },
    )

    summary = export_global_identity_review(
        manifest_json=manifest,
        out_dir=out_dir,
        repo_root=tmp_path,
        top_frames=2,
    )

    assert summary["cross_camera_conflict_count"] == 2
    assert summary["global_id_switch_count"] == 3
    assert len(summary["review_frames"]) == 2
    assert Path(summary["review_frames"][0]["image_path"]).exists()
    assert (out_dir / "cross_camera_conflicts.csv").exists()
    assert (out_dir / "global_id_switches.csv").exists()
    assert (out_dir / "global_identity_review_summary.json").exists()
