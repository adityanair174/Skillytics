"""The one-key ball box picker (research/serve_ball_box_picker.py)."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import cv2
import numpy as np
from product_pipeline.research.serve_ball_box_picker import BoxPicker, merge_options
from product_pipeline.research.serve_ball_track_v2_gt_labeler import BallTrackV2GtLabelStore


def test_one_box_per_object_ordered_left_to_right_whatever_the_source() -> None:
    v2 = [[500, 100, 510, 110]]
    candidates = [[501, 101, 511, 111], [100, 300, 110, 310], [900, 50, 912, 62]]
    assert merge_options(v2 + candidates) == [[100, 300, 110, 310], [500, 100, 510, 110], [900, 50, 912, 62]]
    assert len(merge_options([[x, 0, x + 10, 10] for x in range(0, 400, 20)])) == 9


def _pack(tmp_path: Path) -> Path:
    video = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (320, 240))
    for _ in range(5):
        writer.write(np.zeros((240, 320, 3), np.uint8))
    writer.release()
    gt = tmp_path / "clip.gt.json"
    frames = [{"frame_index": f, "visibility": "visible"} for f in range(5)]
    frames[0]["bbox_xyxy"] = [10.0, 10.0, 22.0, 22.0]
    gt.write_text(json.dumps({"clip_id": "clip", "video": str(video), "frames": frames}))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"clips": [{"clip_id": "clip", "gt_json": str(gt), "coco_json": "none.json"}]}))
    with gzip.open(tmp_path / "clip.json.gz", "wt") as f:
        json.dump({"frames": [{"f": 3, "c": [[100.0, 50.0, 8.0, 8.0, 0.6, 1.0, "p"]]}]}, f)
    return manifest


def test_a_pick_is_saved_to_the_gt_file_like_the_old_labeller(tmp_path: Path) -> None:
    picker = BoxPicker(BallTrackV2GtLabelStore(_pack(tmp_path)), tmp_path, None)
    frame = picker.frame("clip", 3)
    assert frame["options"] == [[96.0, 46.0, 104.0, 54.0]] and frame["clip_ball_width"] == 12.0
    picker.save("clip", 3, "visible", frame["options"][0])
    picker.save("clip", 4, "skip")
    saved = {r["frame_index"]: r for r in json.loads((tmp_path / "clip.gt.json").read_text())["frames"]}
    assert saved[3] == {"frame_index": 3, "visibility": "visible", "bbox_xyxy": [96.0, 46.0, 104.0, 54.0]}
    assert "bbox_xyxy" not in saved[4] and saved[4]["visibility"] == "visible"  # a skip writes nothing
    picker.save("clip", 3, "visible", None)  # undo puts the frame back: visible, unboxed
    assert "bbox_xyxy" not in json.loads((tmp_path / "clip.gt.json").read_text())["frames"][3]
    picker.save("clip", 3, "visible", frame["options"][0])
    queue = picker.queue()
    assert queue["done"] == 2 and [r["skipped"] for r in queue["frames"]] == [False, False, False, False, True]


def test_review_mode_counts_frames_looked_at_and_remembers_them(tmp_path: Path) -> None:
    manifest = _pack(tmp_path)
    gt = tmp_path / "clip.gt.json"
    payload = json.loads(gt.read_text())
    for row in payload["frames"][1:]:
        row["visibility"] = "occluded"
    gt.write_text(json.dumps(payload))
    log = tmp_path / "review.jsonl"
    picker = BoxPicker(BallTrackV2GtLabelStore(manifest), tmp_path, None, review_log=log)
    assert picker.queue()["done"] == 0 and picker.frame("clip", 3)["review"]
    picker.save("clip", 3, "visible", [96.0, 46.0, 104.0, 54.0])  # the held ball
    picker.save("clip", 2, "occluded")  # really hidden: kept
    picker.save("clip", 4, "visible", [1.0, 1.0, 9.0, 9.0])
    picker.save("clip", 4, "occluded", None, undo=True)  # undone: back to occluded, not looked at
    again = BoxPicker(BallTrackV2GtLabelStore(manifest), tmp_path, None, review_log=log)
    assert {r["f"] for r in again.queue()["frames"] if r["done"]} == {2, 3}
    saved = {r["frame_index"]: r for r in json.loads(gt.read_text())["frames"]}
    assert saved[3]["visibility"] == "visible" and saved[4] == {"frame_index": 4, "visibility": "occluded"}
