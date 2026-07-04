import json
from pathlib import Path

import cv2
import numpy as np

from product_pipeline.export_ball_hard_mining_frames import (
    core_miss_and_hard_neg,
    export_hard_mining_frames,
)


def _gt():
    return {
        "frames": [
            {"frame_index": 0, "visibility": "visible"},
            {"frame_index": 1, "visibility": "visible"},
            {"frame_index": 2, "visibility": "out_of_frame"},
            {"frame_index": 3, "visibility": "visible"},
            {"frame_index": 4, "visibility": "out_of_frame"},
        ]
    }


def _coco(ball_frames):
    images = [{"id": fi, "frame_index": fi, "width": 80, "height": 60} for fi in range(5)]
    annotations = [
        {"id": i, "image_id": fi, "category_id": 1, "bbox": [10, 10, 4, 4]}
        for i, fi in enumerate(ball_frames)
    ]
    return {"images": images, "annotations": annotations, "categories": [{"id": 1, "name": "ball"}]}


def test_core_miss_and_hard_neg_logic():
    # ball detected at frames 1 and 4.
    core_miss, hard_neg = core_miss_and_hard_neg(_gt(), _coco([1, 4]))
    assert core_miss == [0, 3]  # visible {0,1,3} minus ball {1,4}
    assert hard_neg == [4]  # out_of_frame {2,4} intersect ball {1,4}


def test_export_writes_frames_and_manifest(tmp_path: Path):
    clip = "anchor_jan19_cam0"
    gt_dir = tmp_path / "gt"
    runs_dir = tmp_path / "runs" / clip
    video_root = tmp_path / "videos"
    gt_dir.mkdir(parents=True)
    runs_dir.mkdir(parents=True)
    video_root.mkdir(parents=True)

    (gt_dir / f"{clip}.gt.json").write_text(json.dumps(_gt()), encoding="utf-8")
    (runs_dir / "detections_coco_hybrid_moderate.json").write_text(
        json.dumps(_coco([1, 4])), encoding="utf-8"
    )

    writer = cv2.VideoWriter(
        str(video_root / f"{clip}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (80, 60)
    )
    for index in range(5):
        writer.write(np.full((60, 80, 3), 30 + index * 40, dtype=np.uint8))
    writer.release()

    summary = export_hard_mining_frames(
        clips=[clip],
        gt_dir=gt_dir,
        runs_dir=tmp_path / "runs",
        video_root=video_root,
        out_dir=tmp_path / "pack",
        include_hard_neg=True,
    )

    assert summary["total_core_miss"] == 2
    assert summary["total_hard_neg"] == 1
    core_rows = [r for r in summary["frames"] if r["mining_role"] == "core_miss"]
    assert {r["frame_index"] for r in core_rows} == {0, 3}
    assert all(r["label_status"] == "needs_ball_bbox" for r in core_rows)
    for row in summary["frames"]:
        assert Path(row["image_path"]).exists()
    assert (tmp_path / "pack" / "hard_mining_manifest.json").exists()
