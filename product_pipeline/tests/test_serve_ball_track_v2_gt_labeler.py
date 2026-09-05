import json
from pathlib import Path

from product_pipeline.research.serve_ball_track_v2_gt_labeler import BallTrackV2GtLabelStore


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_ball_track_v2_gt_label_store_updates_visibility_and_bbox(tmp_path: Path):
    gt_json = tmp_path / "clip.gt.json"
    coco_json = tmp_path / "detections_coco_highres.json"
    manifest_json = tmp_path / "manifest.json"
    video_path = tmp_path / "missing.mp4"

    _write_json(
        gt_json,
        {
            "clip_id": "clip_a",
            "video": str(video_path),
            "frames": [
                {
                    "frame_index": 10,
                    "visibility": "todo",
                    "notes": "focus",
                }
            ],
        },
    )
    _write_json(
        coco_json,
        {
            "images": [{"id": 1, "frame_index": 10}],
            "annotations": [{"image_id": 1, "bbox": [5, 6, 7, 8], "score": 0.9}],
        },
    )
    _write_json(
        manifest_json,
        {
            "clips": [
                {
                    "clip_id": "clip_a",
                    "label": "clip a",
                    "camera": "cam1",
                    "scenario": "smoke",
                    "gt_json": str(gt_json),
                    "coco_json": str(coco_json),
                }
            ]
        },
    )

    store = BallTrackV2GtLabelStore(manifest_json)
    state = store.state()
    assert state["progress"] == {"total": 1, "labeled": 0, "todo": 1}
    assert store.frame_data("clip_a", 10)["predictions"][0]["bbox_xyxy"] == [5.0, 6.0, 12.0, 14.0]

    updated = store.update_frame(
        clip_id="clip_a",
        frame_index=10,
        visibility="visible",
        bbox_xyxy=[1, 2, 11, 12],
    )

    assert updated["visibility"] == "visible"
    assert updated["bbox_xyxy"] == [1.0, 2.0, 11.0, 12.0]
    saved = json.loads(gt_json.read_text(encoding="utf-8"))
    assert saved["frames"][0]["visibility"] == "visible"
    assert saved["frames"][0]["bbox_xyxy"] == [1.0, 2.0, 11.0, 12.0]
    assert gt_json.with_suffix(".json.bak").exists()

    store.update_frame(clip_id="clip_a", frame_index=10, visibility="out_of_frame")
    saved = json.loads(gt_json.read_text(encoding="utf-8"))
    assert saved["frames"][0]["visibility"] == "out_of_frame"
    assert "bbox_xyxy" not in saved["frames"][0]
