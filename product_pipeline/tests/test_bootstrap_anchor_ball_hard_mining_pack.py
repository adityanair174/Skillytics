import json
from pathlib import Path

import cv2
import numpy as np
from product_pipeline.research.bootstrap_anchor_ball_hard_mining_pack import bootstrap_anchor_ball_hard_mining_pack


def _write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_video(path: Path, frame_count: int) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (32, 24))
    assert writer.isOpened()
    for idx in range(frame_count):
        frame = np.full((24, 32, 3), idx * 30, dtype=np.uint8)
        writer.write(frame)
    writer.release()


def test_bootstrap_anchor_ball_hard_mining_pack_builds_workspace(tmp_path: Path):
    raw_video = tmp_path / "raw.avi"
    _write_video(raw_video, frame_count=5)

    gt_json = tmp_path / "clip.gt.json"
    _write_json(
        gt_json,
        {
            "clip_id": "anchor_jan19_cam0",
            "label": "anchor cam0",
            "video": str(raw_video),
            "frames": [
                {"frame_index": 0, "visibility": "visible", "notes": "ctx"},
                {"frame_index": 1, "visibility": "visible", "notes": "core"},
                {"frame_index": 2, "visibility": "occluded", "notes": "neg"},
            ],
        },
    )

    coco_json = tmp_path / "detections_coco_hybrid_moderate.json"
    _write_json(
        coco_json,
        {
            "images": [
                {"id": 1, "frame_index": 0},
                {"id": 2, "frame_index": 1},
                {"id": 3, "frame_index": 2},
            ],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [5, 6, 4, 4],
                    "score": 0.9,
                    "source": "detection",
                    "search_scope": "local",
                }
            ],
            "categories": [{"id": 1, "name": "ball"}],
        },
    )
    gt_eval_report_json = tmp_path / "clip.gt_eval_report.json"
    _write_json(gt_eval_report_json, {"gt_json": str(gt_json), "coco_json": str(coco_json)})

    review_manifest = tmp_path / "review_manifest.json"
    _write_json(
        review_manifest,
        {
            "clip_id": "anchor_jan19_cam0",
            "label": "anchor cam0",
            "gt_json": str(gt_json),
            "gt_eval_report_json": str(gt_eval_report_json),
            "windows": [
                {
                    "window_id": "w01_000001_000001",
                    "frames": [
                        {"frame_index": 0, "visibility": "visible", "role": "context", "notes": "ctx"},
                        {"frame_index": 1, "visibility": "visible", "role": "core_miss", "notes": "core"},
                        {"frame_index": 2, "visibility": "occluded", "role": "context", "notes": "neg"},
                    ],
                }
            ],
        },
    )

    out_dir = tmp_path / "review_set"
    manifest = bootstrap_anchor_ball_hard_mining_pack(
        out_dir=out_dir,
        review_manifest_paths=[review_manifest],
        max_visible_context_per_window=2,
        max_negative_context_per_window=1,
    )

    assert manifest["counts"]["image_count"] == 3
    assert manifest["counts"]["positive_count"] == 2
    assert manifest["counts"]["negative_count"] == 1
    assert manifest["counts"]["seed_annotation_count"] == 1
    assert (out_dir / "annotations_seed.coco.json").exists()
    assert (out_dir / "triage.coco.json").exists()
    assert (out_dir / "manifest.json").exists()


def test_bootstrap_anchor_ball_hard_mining_pack_dedupes_across_windows(tmp_path: Path):
    raw_video = tmp_path / "raw.avi"
    _write_video(raw_video, frame_count=4)
    gt_json = tmp_path / "clip.gt.json"
    coco_json = tmp_path / "coco.json"
    gt_eval_report_json = tmp_path / "report.json"
    _write_json(gt_json, {"clip_id": "anchor_jan19_cam1", "label": "anchor", "video": str(raw_video), "frames": []})
    _write_json(coco_json, {"images": [], "annotations": [], "categories": [{"id": 1, "name": "ball"}]})
    _write_json(gt_eval_report_json, {"gt_json": str(gt_json), "coco_json": str(coco_json)})
    review_manifest = tmp_path / "review_manifest.json"
    _write_json(
        review_manifest,
        {
            "clip_id": "anchor_jan19_cam1",
            "label": "anchor",
            "gt_json": str(gt_json),
            "gt_eval_report_json": str(gt_eval_report_json),
            "windows": [
                {
                    "window_id": "w01",
                    "frames": [
                        {"frame_index": 1, "visibility": "visible", "role": "context", "notes": "ctx1"},
                    ],
                },
                {
                    "window_id": "w02",
                    "frames": [
                        {"frame_index": 1, "visibility": "visible", "role": "core_miss", "notes": "core"},
                    ],
                },
            ],
        },
    )

    manifest = bootstrap_anchor_ball_hard_mining_pack(
        out_dir=tmp_path / "review_set",
        review_manifest_paths=[review_manifest],
        max_visible_context_per_window=2,
        max_negative_context_per_window=0,
    )

    assert manifest["counts"]["image_count"] == 1
    assert manifest["examples"][0]["mining_role"] == "core_miss"
