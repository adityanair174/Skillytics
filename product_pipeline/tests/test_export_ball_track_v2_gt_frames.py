import json
from pathlib import Path

import cv2
import numpy as np
from product_pipeline.research.export_ball_track_v2_gt_frames import export_gt_frames, export_gt_pack_frames


def _write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_video(path: Path, colors: list[tuple[int, int, int]]) -> None:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        5.0,
        (32, 24),
    )
    assert writer.isOpened()
    for color in colors:
        frame = np.full((24, 32, 3), color, dtype=np.uint8)
        writer.write(frame)
    writer.release()


def test_export_gt_frames_writes_images_and_index(tmp_path: Path):
    raw_video = tmp_path / "raw.avi"
    annotated_video = tmp_path / "annotated.avi"
    gt_json = tmp_path / "clip.gt.json"
    out_dir = tmp_path / "frame_exports"

    _write_video(raw_video, [(0, 0, 255), (0, 255, 0), (255, 0, 0)])
    _write_video(annotated_video, [(20, 20, 20), (40, 40, 40), (60, 60, 60)])
    _write_json(
        gt_json,
        {
            "clip_id": "clip_a",
            "label": "clip a",
            "video": str(raw_video),
            "tracker_artifacts": {
                "annotated_video": str(annotated_video),
            },
            "frames": [
                {"frame_index": 0, "visibility": "todo", "notes": "sparse_sample"},
                {"frame_index": 2, "visibility": "visible", "notes": "focus_window_top_1"},
            ],
        },
    )

    result = export_gt_frames(gt_json=gt_json, out_dir=out_dir)

    assert result["clip_id"] == "clip_a"
    assert result["frame_export_count"] == 2
    frames_dir = out_dir / "clip_a" / "frames"
    assert frames_dir.exists()
    assert len(list(frames_dir.glob("*.jpg"))) == 2
    assert (out_dir / "clip_a" / "index.json").exists()


def test_export_gt_pack_frames_summarizes_multiple_clips(tmp_path: Path):
    raw_video = tmp_path / "raw.avi"
    annotated_video = tmp_path / "annotated.avi"
    _write_video(raw_video, [(0, 0, 255), (0, 255, 0)])
    _write_video(annotated_video, [(20, 20, 20), (40, 40, 40)])

    gt_a = tmp_path / "a.gt.json"
    gt_b = tmp_path / "b.gt.json"
    for clip_id, path in [("clip_a", gt_a), ("clip_b", gt_b)]:
        _write_json(
            path,
            {
                "clip_id": clip_id,
                "label": clip_id,
                "video": str(raw_video),
                "tracker_artifacts": {
                    "annotated_video": str(annotated_video),
                },
                "frames": [
                    {"frame_index": 0, "visibility": "todo", "notes": "sparse_sample"},
                ],
            },
        )

    manifest_json = tmp_path / "manifest.json"
    _write_json(
        manifest_json,
        {
            "benchmark_set": "paired_benchmark_v2",
            "clips": [
                {"clip_id": "clip_a", "gt_json": str(gt_a)},
                {"clip_id": "clip_b", "gt_json": str(gt_b)},
            ],
        },
    )

    summary = export_gt_pack_frames(manifest_json=manifest_json, out_dir=tmp_path / "exports")

    assert summary["clip_export_count"] == 2
    assert (tmp_path / "exports" / "frame_exports_manifest.json").exists()
