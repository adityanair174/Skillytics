import json
from pathlib import Path

from product_pipeline.research.compare_ball_track_v2_gt_pack_summaries import compare_gt_pack_summaries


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
    # Recall-only candidate with no FP regression still advances.
    assert summary["decision"]["false_positive_non_regression"] is True


def test_compare_blocks_advance_on_false_positive_explosion(tmp_path: Path):
    """A big recall win must NOT advance if non-visible FP rate explodes (ghost balls)."""
    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"

    def _clip(clip_id, scenario, recall):
        return {
            "clip_id": clip_id,
            "status": "evaluated",
            "label": clip_id,
            "camera": "cam0",
            "scenario": scenario,
            "visible_recall": recall,
            "longest_visible_miss_streak_labeled_frames": 1,
            "non_visible_false_positive_rate": 0.05,
            "iou_at_0_25_recall": 0.2,
            "iou_at_0_50_recall": 0.1,
            "out_of_frame_false_positive_frames": 0,
            "occluded_false_positive_frames": 0,
        }

    common = [
        _clip("anchor_jan19_cam0", "regression_anchor", 0.2),
        _clip("anchor_jan19_cam1", "regression_anchor", 0.4),
        _clip("jan19_g2_cam0", "same_family_holdout", 0.8),
        _clip("jan19_g2_cam1", "same_family_holdout", 0.6),
    ]
    _write_json(
        baseline,
        {
            "clips": common,
            "visible_recall_stats": {"mean": 0.5},
            "micro_metrics": {"non_visible_false_positive_rate": 0.07, "out_of_frame_false_positive_frames": 18},
        },
    )
    _write_json(
        candidate,
        {
            "clips": [
                dict(common[0], visible_recall=0.5),
                dict(common[1], visible_recall=0.6),
                dict(common[2], visible_recall=0.9),
                dict(common[3], visible_recall=0.9),
            ],
            "visible_recall_stats": {"mean": 0.725},
            # recall way up, but ghost-ball rate explodes 0.07 -> 0.50
            "micro_metrics": {"non_visible_false_positive_rate": 0.50, "out_of_frame_false_positive_frames": 172},
        },
    )

    summary = compare_gt_pack_summaries(baseline_summary_json=baseline, candidate_summary_json=candidate)

    assert summary["decision"]["anchor_pair_improved"] is True
    assert summary["decision"]["full_pack_mean_non_regression"] is True
    assert summary["decision"]["false_positive_non_regression"] is False
    assert summary["decision"]["advance_candidate"] is False
    assert round(summary["non_visible_false_positive_rate_delta"], 3) == 0.43
