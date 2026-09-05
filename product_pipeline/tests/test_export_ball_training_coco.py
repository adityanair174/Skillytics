import json
from pathlib import Path

import cv2
import numpy as np
from product_pipeline.research.export_ball_training_coco import build_coco_dataset


def _img(path: Path, w=80, h=60):
    cv2.imwrite(str(path), np.full((h, w, 3), 120, dtype=np.uint8))


def test_build_coco_dataset_from_labels(tmp_path: Path):
    labels = {}
    for i, (clip, fi, bbox, status) in enumerate(
        [
            ("anchor_jan19_cam0", 10, [10, 12, 30, 34], "labeled"),
            ("anchor_jan19_cam0", 20, [40, 20, 52, 36], "labeled"),
            ("night_cam1", 5, [5, 5, 15, 18], "labeled"),
            ("night_cam1", 9, None, "no_ball"),  # excluded
        ]
    ):
        img = tmp_path / f"{clip}_f{fi:06d}.jpg"
        _img(img)
        labels[f"{clip}/{fi}"] = {
            "clip_id": clip,
            "frame_index": fi,
            "image_path": str(img),
            "bbox_xyxy": bbox,
            "status": status,
        }
    labels_json = tmp_path / "ball_labels.json"
    labels_json.write_text(json.dumps({"labels": labels}), encoding="utf-8")

    summary = build_coco_dataset(labels_json, tmp_path / "dataset", val_fraction=0.34, seed=1)

    assert summary["total_labeled"] == 3  # no_ball excluded
    assert summary["train"]["image_count"] + summary["valid"]["image_count"] == 3
    assert summary["valid"]["image_count"] >= 1

    train_coco = json.loads((tmp_path / "dataset" / "train" / "_annotations.coco.json").read_text())
    assert train_coco["categories"][0]["name"] == "ball"
    if train_coco["annotations"]:
        ann = train_coco["annotations"][0]
        # xyxy -> xywh conversion
        assert ann["bbox"][2] > 0 and ann["bbox"][3] > 0
        assert ann["category_id"] == 1
    # images were copied into the split dir
    copied = list((tmp_path / "dataset" / "train").glob("*.jpg"))
    assert len(copied) == summary["train"]["image_count"]
