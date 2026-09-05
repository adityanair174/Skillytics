import json
from pathlib import Path

import cv2
import numpy as np
from product_pipeline.research.mine_ball_track_v2_hard_negatives import mine_hard_negatives


def _write_video(path: Path) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (80, 60))
    assert writer.isOpened()
    try:
        for idx in range(3):
            frame = np.zeros((60, 80, 3), dtype=np.uint8)
            frame[:] = (idx * 20, idx * 30, idx * 40)
            cv2.circle(frame, (30 + idx, 20), 3, (255, 255, 255), -1)
            writer.write(frame)
    finally:
        writer.release()


def test_mine_hard_negatives_exports_oof_false_positive_crop_and_coco(tmp_path: Path) -> None:
    video_path = tmp_path / "clip.avi"
    coco_path = tmp_path / "detections_coco.json"
    meta_path = tmp_path / "meta.json"
    gt_path = tmp_path / "clip.gt.json"
    manifest_path = tmp_path / "manifest.json"
    out_dir = tmp_path / "hard_negatives"

    _write_video(video_path)
    meta_path.write_text(json.dumps({"fps": 5.0}), encoding="utf-8")
    coco_path.write_text(
        json.dumps(
            {
                "images": [
                    {"id": 1, "frame_index": 0, "file_name": "f000000.jpg"},
                    {"id": 2, "frame_index": 1, "file_name": "f000001.jpg"},
                    {"id": 3, "frame_index": 2, "file_name": "f000002.jpg"},
                ],
                "annotations": [
                    {
                        "id": 1,
                        "image_id": 2,
                        "category_id": 1,
                        "bbox": [20, 12, 8, 8],
                        "score": 0.91,
                        "source": "detection",
                        "mode": "visible",
                        "search_scope": "global_tiles_roi",
                        "track_id": 100001,
                    },
                    {
                        "id": 2,
                        "image_id": 3,
                        "category_id": 1,
                        "bbox": [42, 22, 8, 8],
                        "score": 0.93,
                        "source": "detection",
                        "mode": "visible",
                        "search_scope": "global_tiles_roi",
                        "track_id": 100001,
                    },
                ],
                "categories": [{"id": 1, "name": "ball"}],
            }
        ),
        encoding="utf-8",
    )
    gt_path.write_text(
        json.dumps(
            {
                "frames": [
                    {"frame_index": 0, "visibility": "visible", "bbox_xyxy": [10, 10, 18, 18]},
                    {"frame_index": 1, "visibility": "out_of_frame"},
                    {"frame_index": 2, "visibility": "occluded"},
                ]
            }
        ),
        encoding="utf-8",
    )
    manifest_path.write_text(
        json.dumps(
            {
                "clips": [
                    {
                        "clip_id": "clip_a",
                        "input_video": str(video_path),
                        "meta_json": str(meta_path),
                        "coco_json": str(coco_path),
                        "gt_json": str(gt_path),
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    summary = mine_hard_negatives(
        manifest_json=manifest_path,
        out_dir=out_dir,
        visibility_states=["out_of_frame"],
        crop_padding_px=4,
        export_frames=True,
    )

    assert summary["hard_negative_count"] == 1
    records = [json.loads(line) for line in (out_dir / "hard_negatives.jsonl").read_text().splitlines()]
    assert len(records) == 1
    assert records[0]["clip_id"] == "clip_a"
    assert records[0]["visibility"] == "out_of_frame"
    assert records[0]["frame_index"] == 1
    assert (out_dir / records[0]["crop_path"]).exists()
    assert (out_dir / records[0]["frame_path"]).exists()

    coco = json.loads((out_dir / "hard_negative_coco.json").read_text())
    assert len(coco["images"]) == 1
    assert coco["annotations"] == []


def _write_prediction_fixture(tmp_path: Path) -> Path:
    """Manifest whose only out-of-frame emission is a coasted prediction box."""
    video_path = tmp_path / "clip.avi"
    coco_path = tmp_path / "detections_coco.json"
    gt_path = tmp_path / "clip.gt.json"
    manifest_path = tmp_path / "manifest.json"

    _write_video(video_path)
    coco_path.write_text(
        json.dumps(
            {
                "images": [
                    {"id": 1, "frame_index": 0, "file_name": "f000000.jpg"},
                    {"id": 2, "frame_index": 1, "file_name": "f000001.jpg"},
                ],
                "annotations": [
                    {
                        "id": 1,
                        "image_id": 2,
                        "category_id": 1,
                        "bbox": [20, 12, 8, 8],
                        "score": 0.88,
                        "source": "prediction",
                        "mode": "short_occlusion",
                        "search_scope": "local",
                        "track_id": 100001,
                    }
                ],
                "categories": [{"id": 1, "name": "ball"}],
            }
        ),
        encoding="utf-8",
    )
    gt_path.write_text(
        json.dumps(
            {
                "frames": [
                    {"frame_index": 0, "visibility": "visible", "bbox_xyxy": [10, 10, 18, 18]},
                    {"frame_index": 1, "visibility": "out_of_frame"},
                ]
            }
        ),
        encoding="utf-8",
    )
    manifest_path.write_text(
        json.dumps(
            {
                "clips": [
                    {
                        "clip_id": "clip_pred",
                        "input_video": str(video_path),
                        "coco_json": str(coco_path),
                        "gt_json": str(gt_path),
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    return manifest_path


def test_coasted_prediction_excluded_by_default(tmp_path: Path) -> None:
    manifest_path = _write_prediction_fixture(tmp_path)

    summary = mine_hard_negatives(
        manifest_json=manifest_path,
        out_dir=tmp_path / "hn_default",
        visibility_states=["out_of_frame"],
        crop_padding_px=4,
    )
    assert summary["hard_negative_count"] == 0
    assert summary["include_sources"] == ["detection"]


def test_coasted_prediction_mined_with_all_sources(tmp_path: Path) -> None:
    manifest_path = _write_prediction_fixture(tmp_path)

    summary = mine_hard_negatives(
        manifest_json=manifest_path,
        out_dir=tmp_path / "hn_all",
        visibility_states=["out_of_frame"],
        crop_padding_px=4,
        include_sources=["all"],
    )
    assert summary["hard_negative_count"] == 1
    assert summary["include_sources"] == "all"
