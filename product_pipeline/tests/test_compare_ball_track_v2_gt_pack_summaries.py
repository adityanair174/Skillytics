import json
from pathlib import Path

from product_pipeline.compare_ball_track_v2_gt_pack_summaries import compare_gt_pack_summaries


def _write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_compare_gt_pack_summaries_advances_on_anchor_improvement(tmp_path: Path):
    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"
    common = [
        {
            "clip_id": "anchor_jan19_cam0",
            "status": "evaluated",
            "label": "anchor0",
            "camera": "cam0",
            "scenario": "regression_anchor",
            "visible_recall": 0.2,
            "longest_visible_miss_streak_labeled_frames": 2,
            "non_visible_false_positive_rate": 0.1,
            "iou_at_0_25_recall": 0.1,
            "iou_at_0_50_recall": 0.05,
            "out_of_frame_false_positive_frames": 1,
            "occluded_false_positive_frames": 0,
        },
        {
            "clip_id": "anchor_jan19_cam1",
            "status": "evaluated",
            "label": "anchor1",
            "camera": "cam1",
            "scenario": "regression_anchor",
            "visible_recall": 0.4,
            "longest_visible_miss_streak_labeled_frames": 2,
            "non_visible_false_positive_rate": 0.05,
            "iou_at_0_25_recall": 0.2,
            "iou_at_0_50_recall": 0.1,
            "out_of_frame_false_positive_frames": 0,
            "occluded_false_positive_frames": 1,
        },
        {
            "clip_id": "jan19_g2_cam0",
            "status": "evaluated",
            "label": "g2_0",
            "camera": "cam0",
            "scenario": "same_family_holdout",
            "visible_recall": 0.8,
            "longest_visible_miss_streak_labeled_frames": 1,
            "non_visible_false_positive_rate": 0.05,
            "iou_at_0_25_recall": 0.3,
            "iou_at_0_50_recall": 0.2,
            "out_of_frame_false_positive_frames": 0,
            "occluded_false_positive_frames": 0,
        },
        {
            "clip_id": "jan19_g2_cam1",
            "status": "evaluated",
            "label": "g2_1",
            "camera": "cam1",
            "scenario": "same_family_holdout",
            "visible_recall": 0.6,
            "longest_visible_miss_streak_labeled_frames": 1,
            "non_visible_false_positive_rate": 0.05,
            "iou_at_0_25_recall": 0.4,
            "iou_at_0_50_recall": 0.3,
            "out_of_frame_false_positive_frames": 0,
            "occluded_false_positive_frames": 0,
        },
    ]
    _write_json(
        baseline,
        {
            "clips": common,
            "visible_recall_stats": {"mean": 0.5},
            "micro_metrics": {
                "iou_at_0_50_recall": 0.2,
                "out_of_frame_false_positive_frames": 1,
            },
        },
    )
    _write_json(
        candidate,
        {
            "clips": [
                dict(common[0], visible_recall=0.3),
                dict(common[1], visible_recall=0.5),
                dict(common[2], visible_recall=0.8),
                dict(common[3], visible_recall=0.61),
            ],
            "visible_recall_stats": {"mean": 0.5525},
            "micro_metrics": {
                "iou_at_0_50_recall": 0.3,
                "out_of_frame_false_positive_frames": 2,
            },
        },
    )

    summary = compare_gt_pack_summaries(
        baseline_summary_json=baseline,
        candidate_summary_json=candidate,
    )

    assert summary["decision"]["anchor_pair_improved"] is True
    assert summary["decision"]["same_family_holdout_non_regression"] is True
    assert summary["decision"]["full_pack_mean_non_regression"] is True
    assert summary["decision"]["advance_candidate"] is True
    assert summary["micro_iou_at_0_50_recall_delta"] == 0.09999999999999998
    assert summary["out_of_frame_false_positive_frames_delta"] == 1
    anchor0 = next(row for row in summary["clip_deltas"] if row["clip_id"] == "anchor_jan19_cam0")
    assert anchor0["candidate_iou_at_0_50_recall"] == 0.05
    assert anchor0["out_of_frame_false_positive_frames_delta"] == 0
