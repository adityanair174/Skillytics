import json
from pathlib import Path

from product_pipeline.research.scale_ball_track_v2_gt_pack_labels import scale_gt_pack_labels


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_scale_gt_pack_labels_scales_boxes_and_updates_manifest(tmp_path: Path):
    source_gt = tmp_path / "source" / "labels" / "clip_a.gt.json"
    _write_json(
        source_gt,
        {
            "clip_id": "clip_a",
            "video": "/tmp/4k/clip_a.mp4",
            "frames": [
                {"frame_index": 0, "visibility": "visible", "bbox_xyxy": [100, 200, 140, 260]},
                {"frame_index": 1, "visibility": "occluded"},
            ],
        },
    )
    source_manifest = tmp_path / "source" / "manifest.json"
    _write_json(
        source_manifest,
        {
            "name": "gt_pack",
            "benchmark_set": "custom",
            "workspace_dir": str(tmp_path / "source"),
            "clips": [
                {
                    "clip_id": "clip_a",
                    "input_video": "/tmp/4k/clip_a.mp4",
                    "gt_json": str(source_gt),
                    "gt_eval_report_json": "/tmp/old_report.json",
                }
            ],
        },
    )

    manifest = scale_gt_pack_labels(
        source_manifest_json=source_manifest,
        out_dir=tmp_path / "scaled",
        scale_x=0.5,
        scale_y=0.25,
        target_video_root=tmp_path / "1080p",
    )

    clip = manifest["clips"][0]
    assert clip["input_video"].endswith("1080p/clip_a.mp4")
    assert clip["source_input_video"] == "/tmp/4k/clip_a.mp4"
    assert Path(clip["gt_json"]).exists()

    scaled_gt = json.loads(Path(clip["gt_json"]).read_text())
    assert scaled_gt["video"].endswith("1080p/clip_a.mp4")
    assert scaled_gt["source_video"] == "/tmp/4k/clip_a.mp4"
    assert scaled_gt["coordinate_transform"] == {
        "type": "scale_xy",
        "scale_x": 0.5,
        "scale_y": 0.25,
    }
    assert scaled_gt["frames"][0]["bbox_xyxy"] == [50.0, 50.0, 70.0, 65.0]
    assert scaled_gt["frames"][1]["visibility"] == "occluded"
