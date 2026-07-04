import json
from pathlib import Path

import cv2
import numpy as np

from product_pipeline.export_player_tracking_gt_frames import export_gt_frames, export_gt_pack_frames


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_video(path: Path, colors: list[tuple[int, int, int]]) -> None:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        5.0,
        (48, 32),
    )
    assert writer.isOpened()
    for color in colors:
        frame = np.full((32, 48, 3), color, dtype=np.uint8)
        writer.write(frame)
    writer.release()


def _detections(video_path: Path):
    return {
        "video_meta": {
            "source_path": str(video_path),
            "fps": 5.0,
            "width": 48,
            "height": 32,
        },
        "frames": [
            {
                "frame_index": 0,
                "tracks": [
                    {
                        "local_track_id": 10,
                        "global_player_id": 1,
                        "class_name": "person",
                        "score": 0.91,
                        "bbox_xyxy": [5, 5, 20, 26],
                    }
                ],
            },
            {
                "frame_index": 2,
                "tracks": [
                    {
                        "local_track_id": 11,
                        "class_name": "person",
                        "score": 0.72,
                        "bbox_xyxy": [22, 4, 40, 28],
                    },
                    {
                        "local_track_id": 2,
                        "class_name": "sports ball",
                        "score": 0.99,
                        "bbox_xyxy": [3, 3, 8, 8],
                    },
                ],
            },
        ],
    }


def _gt(clip_id: str):
    return {
        "clip_id": clip_id,
        "label": clip_id,
        "frames": [
            {
                "frame_index": 0,
                "status": "labeled",
                "players": [
                    {"gt_id": "p01", "visibility": "visible", "bbox_xyxy": [5, 5, 20, 26]}
                ],
                "notes": "seed frame",
            },
            {
                "frame_index": 2,
                "status": "todo",
                "players": [],
                "notes": "needs label",
            },
        ],
    }


def test_export_gt_frames_writes_player_images_and_index(tmp_path: Path):
    video_path = tmp_path / "source.avi"
    detections_json = tmp_path / "detections_left_tracks.json"
    gt_json = tmp_path / "clip.gt.json"
    out_dir = tmp_path / "frame_exports"

    _write_video(video_path, [(0, 0, 255), (0, 255, 0), (255, 0, 0)])
    _write_json(detections_json, _detections(video_path))
    _write_json(gt_json, _gt("clip_a"))

    result = export_gt_frames(
        detections_json=detections_json,
        gt_json=gt_json,
        out_dir=out_dir,
    )

    assert result["clip_id"] == "clip_a"
    assert result["frame_export_count"] == 2
    assert result["frames"][0]["prediction_count"] == 1
    assert result["frames"][1]["prediction_count"] == 1
    frames_dir = out_dir / "clip_a" / "frames"
    assert len(list(frames_dir.glob("*.jpg"))) == 2
    assert (out_dir / "clip_a" / "index.json").exists()


def test_export_gt_pack_frames_summarizes_player_clips(tmp_path: Path):
    video_path = tmp_path / "source.avi"
    _write_video(video_path, [(0, 0, 255), (0, 255, 0), (255, 0, 0)])

    clips = []
    for clip_id in ("clip_a", "clip_b"):
        detections_json = tmp_path / f"{clip_id}.detections.json"
        gt_json = tmp_path / f"{clip_id}.gt.json"
        _write_json(detections_json, _detections(video_path))
        _write_json(gt_json, _gt(clip_id))
        clips.append(
            {
                "clip_id": clip_id,
                "detections_json": str(detections_json),
                "gt_json": str(gt_json),
            }
        )

    manifest_json = tmp_path / "manifest.json"
    _write_json(
        manifest_json,
        {
            "benchmark_set": "player_tracking_v1",
            "candidate_id": "unit_candidate",
            "clips": clips,
        },
    )

    summary = export_gt_pack_frames(
        manifest_json=manifest_json,
        out_dir=tmp_path / "exports",
    )

    assert summary["clip_export_count"] == 2
    assert summary["benchmark_set"] == "player_tracking_v1"
    assert (tmp_path / "exports" / "frame_exports_manifest.json").exists()
