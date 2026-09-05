import json
from pathlib import Path

from product_pipeline.research.evaluate_ball_track_v2_gt_pack import evaluate_gt_pack


def _write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_evaluate_gt_pack_summarizes_evaluated_and_pending_clips(tmp_path: Path):
    meta_path = tmp_path / "meta.json"
    coco_path = tmp_path / "coco.json"
    gt_done_path = tmp_path / "clip_done.gt.json"
    gt_pending_path = tmp_path / "clip_pending.gt.json"
    report_done_path = tmp_path / "reports" / "clip_done.gt_eval_report.json"
    report_pending_path = tmp_path / "reports" / "clip_pending.gt_eval_report.json"
    manifest_path = tmp_path / "manifest.json"

    _write_json(meta_path, {"fps": 30.0})
    _write_json(
        coco_path,
        {
            "images": [
                {"id": 1, "frame_index": 0},
                {"id": 2, "frame_index": 1},
                {"id": 3, "frame_index": 2},
                {"id": 4, "frame_index": 3},
            ],
            "annotations": [
                {
                    "image_id": 1,
                    "bbox": [10, 10, 8, 8],
                    "score": 0.8,
                    "track_id": 100001,
                    "source": "detection",
                    "search_scope": "local",
                },
                {
                    "image_id": 4,
                    "bbox": [40, 10, 8, 8],
                    "score": 0.7,
                    "track_id": 100002,
                    "source": "detection",
                    "search_scope": "global_tiles_full_frame",
                },
            ],
        },
    )
    _write_json(
        gt_done_path,
        {
            "frames": [
                {"frame_index": 0, "visibility": "visible", "bbox_xyxy": [10, 10, 18, 18]},
                {"frame_index": 1, "visibility": "visible", "bbox_xyxy": [20, 10, 28, 18]},
                {"frame_index": 2, "visibility": "occluded"},
                {"frame_index": 3, "visibility": "out_of_frame"},
            ]
        },
    )
    _write_json(
        gt_pending_path,
        {
            "frames": [
                {"frame_index": 0, "visibility": "todo"},
                {"frame_index": 1, "visibility": "todo"},
            ]
        },
    )
    _write_json(
        manifest_path,
        {
            "workspace_dir": str(tmp_path),
            "preset": "hybrid_moderate",
            "clips": [
                {
                    "clip_id": "clip_done",
                    "label": "clip done",
                    "camera": "cam1",
                    "scenario": "canonical",
                    "meta_json": str(meta_path),
                    "coco_json": str(coco_path),
                    "gt_json": str(gt_done_path),
                    "gt_eval_report_json": str(report_done_path),
                },
                {
                    "clip_id": "clip_pending",
                    "label": "clip pending",
                    "camera": "cam0",
                    "scenario": "paired",
                    "meta_json": str(meta_path),
                    "coco_json": str(coco_path),
                    "gt_json": str(gt_pending_path),
                    "gt_eval_report_json": str(report_pending_path),
                },
            ],
        },
    )

    summary = evaluate_gt_pack(manifest_path)

    assert summary["evaluated_clip_count"] == 1
    assert summary["pending_clip_count"] == 1
    assert summary["missing_gt_clip_count"] == 0
    assert summary["visible_recall_stats"]["mean"] == 0.5
    assert summary["micro_metrics"]["visible_recall"] == 0.5
    assert summary["micro_metrics"]["iou_at_0_25_recall"] == 0.5
    assert summary["micro_metrics"]["iou_at_0_50_recall"] == 0.5
    assert summary["micro_metrics"]["out_of_frame_false_positive_frames"] == 1
    assert summary["micro_metrics"]["out_of_frame_false_positive_rate"] == 1.0
    assert summary["micro_metrics"]["occluded_false_positive_frames"] == 0
    assert report_done_path.exists()
    done = next(row for row in summary["clips"] if row["clip_id"] == "clip_done")
    assert done["visible_frames_with_gt_bbox"] == 2
    assert done["iou_at_0_50_count"] == 1
    assert done["out_of_frame_false_positive_frames"] == 1
    pending = next(row for row in summary["clips"] if row["clip_id"] == "clip_pending")
    assert pending["status"] == "pending_labels"
    by_camera = summary["group_stats"]["by_camera"]
    by_scenario = summary["group_stats"]["by_scenario"]
    assert by_camera[0]["camera"] == "cam1"
    assert by_camera[0]["visible_recall_stats"]["mean"] == 0.5
    assert by_camera[0]["iou_at_0_50_recall_stats"]["mean"] == 0.5
    assert by_scenario[0]["scenario"] == "canonical"
