import json
from pathlib import Path

import cv2
import numpy as np

from product_pipeline.export_player_tracking_failure_review import export_pack_failure_review


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_video(path: Path, frame_count: int = 3) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (80, 60))
    assert writer.isOpened()
    for idx in range(frame_count):
        frame = np.full((60, 80, 3), (20 + idx * 20, 40, 80), dtype=np.uint8)
        writer.write(frame)
    writer.release()


def test_export_pack_failure_review_writes_csvs_images_and_summary(tmp_path: Path):
    video_path = tmp_path / "source.avi"
    detections_json = tmp_path / "detections_left_tracks.json"
    gt_json = tmp_path / "clip.gt.json"
    manifest_json = tmp_path / "manifest.json"
    _write_video(video_path)
    _write_json(
        detections_json,
        {
            "video_meta": {"source_path": str(video_path), "fps": 5.0, "width": 80, "height": 60},
            "frames": [
                {
                    "frame_index": 0,
                    "tracks": [
                        {
                            "local_track_id": 1,
                            "class_name": "person",
                            "score": 0.9,
                            "bbox_xyxy": [10, 10, 30, 40],
                        },
                        {
                            "local_track_id": 99,
                            "class_name": "person",
                            "score": 0.7,
                            "bbox_xyxy": [50, 10, 65, 40],
                        },
                    ],
                },
                {
                    "frame_index": 1,
                    "tracks": [
                        {
                            "local_track_id": 2,
                            "class_name": "person",
                            "score": 0.8,
                            "bbox_xyxy": [12, 10, 32, 40],
                        }
                    ],
                },
                {
                    "frame_index": 2,
                    "tracks": [],
                },
            ],
        },
    )
    _write_json(
        gt_json,
        {
            "clip_id": "clip_a",
            "frames": [
                {
                    "frame_index": 0,
                    "status": "labeled",
                    "players": [
                        {"gt_id": "p01", "visibility": "visible", "bbox_xyxy": [10, 10, 30, 40]}
                    ],
                },
                {
                    "frame_index": 1,
                    "status": "labeled",
                    "players": [
                        {"gt_id": "p01", "visibility": "visible", "bbox_xyxy": [12, 10, 32, 40]}
                    ],
                },
                {
                    "frame_index": 2,
                    "status": "labeled",
                    "players": [
                        {"gt_id": "p01", "visibility": "visible", "bbox_xyxy": [14, 10, 34, 40]}
                    ],
                },
            ],
        },
    )
    _write_json(
        manifest_json,
        {
            "benchmark_set": "player_tracking_v1",
            "candidate_id": "unit",
            "clips": [
                {
                    "clip_id": "clip_a",
                    "detections_json": str(detections_json),
                    "gt_json": str(gt_json),
                }
            ],
        },
    )

    summary = export_pack_failure_review(
        manifest_json=manifest_json,
        out_dir=tmp_path / "review",
        repo_root=tmp_path,
        top_frames=3,
    )

    assert summary["reviewed_clip_count"] == 1
    assert summary["total_false_positives"] == 1
    assert summary["total_false_negatives"] == 1
    assert summary["total_id_switches"] == 1
    clip = summary["clips"][0]
    assert clip["top_false_positive_frames"][0]["frame_index"] == 0
    assert clip["top_miss_frames"][0]["frame_index"] == 2
    assert clip["top_id_switch_frames"][0]["frame_index"] == 1
    assert Path(clip["csv_paths"]["false_positives"]).exists()
    assert Path(clip["csv_paths"]["misses"]).exists()
    assert Path(clip["csv_paths"]["id_switches"]).exists()
    assert clip["review_frames"]
    assert Path(clip["review_frames"][0]["image_path"]).exists()
