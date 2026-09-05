import json
from pathlib import Path

import cv2
import numpy as np
from product_pipeline.research.export_ball_track_v2_gt_miss_review_pack import export_miss_review_pack


def _write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_video(path: Path, frame_count: int) -> None:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        5.0,
        (32, 24),
    )
    assert writer.isOpened()
    for idx in range(frame_count):
        frame = np.full((24, 32, 3), idx * 10, dtype=np.uint8)
        writer.write(frame)
    writer.release()


def test_export_miss_review_pack_writes_window_exports(tmp_path: Path):
    raw_video = tmp_path / "raw.avi"
    annotated_video = tmp_path / "annotated.avi"
    gt_json = tmp_path / "clip.gt.json"
    gt_eval_report = tmp_path / "clip.gt_eval_report.json"
    out_dir = tmp_path / "review_packs"

    _write_video(raw_video, frame_count=6)
    _write_video(annotated_video, frame_count=6)
    _write_json(
        gt_json,
        {
            "clip_id": "clip_a",
            "label": "clip a",
            "video": str(raw_video),
            "tracker_artifacts": {"annotated_video": str(annotated_video)},
            "frames": [
                {"frame_index": 0, "visibility": "visible", "notes": "sparse_sample"},
                {"frame_index": 1, "visibility": "visible", "notes": "focus_window_top_1"},
                {"frame_index": 2, "visibility": "visible", "notes": "focus_window_top_1"},
                {"frame_index": 3, "visibility": "occluded", "notes": "focus_window_top_1"},
            ],
        },
    )
    _write_json(
        gt_eval_report,
        {
            "gt_json": str(gt_json),
            "tracker_info": {"fps": 5.0},
            "visible_frame_metrics": {
                "visible_recall": 0.25,
                "visible_hits": 1,
                "visible_misses": 3,
                "visible_miss_windows_head": [
                    {
                        "start_frame_index": 1,
                        "end_frame_index": 2,
                        "length_labeled_frames": 2,
                        "start_sec": 0.2,
                        "end_sec": 0.4,
                        "duration_sec": 0.4,
                    }
                ],
            },
        },
    )

    manifest = export_miss_review_pack(
        gt_eval_report_json=gt_eval_report,
        out_dir=out_dir,
        top_n_windows=1,
        context_labeled_frames=1,
    )

    assert manifest["clip_id"] == "clip_a"
    assert manifest["top_window_count"] == 1
    review_dir = out_dir / "clip_a"
    assert (review_dir / "review_manifest.json").exists()
    assert (review_dir / "README.md").exists()
    exported = list(review_dir.glob("w01_*/*.jpg"))
    assert len(exported) == 4
