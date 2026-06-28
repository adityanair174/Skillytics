from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


PRIMARY_CLIP_IDS = {
    "anchor_jan19_cam0",
    "anchor_jan19_cam1",
    "jan19_g2_cam0",
    "jan19_g2_cam1",
}

# A candidate may not advance if it inflates the non-visible (out-of-frame +
# occluded) false-positive rate beyond this absolute increase over baseline.
# Recall gains must not come at the cost of painting "ghost balls" when the ball
# is genuinely absent. Tuned against the phase2g+4x8 run, where recall rose
# +0.194 but the non-visible FP rate jumped ~0.07 -> ~0.50 and the recall-only
# gate still said advance_candidate=True.
MAX_NON_VISIBLE_FP_RATE_INCREASE = 0.10


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _clip_map(summary: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for row in summary.get("clips", []):
        if str(row.get("status")) != "evaluated":
            continue
        out[str(row.get("clip_id", ""))] = row
    return out


def compare_gt_pack_summaries(
    *,
    baseline_summary_json: Path,
    candidate_summary_json: Path,
) -> Dict[str, Any]:
    baseline = _load_json(baseline_summary_json)
    candidate = _load_json(candidate_summary_json)
    baseline_clips = _clip_map(baseline)
    candidate_clips = _clip_map(candidate)

    all_clip_ids = sorted(set(baseline_clips) | set(candidate_clips))
    clip_deltas: List[Dict[str, Any]] = []
    primary_anchor_improvements: List[float] = []
    primary_holdout_improvements: List[float] = []
    regressions: List[str] = []

    for clip_id in all_clip_ids:
        base = baseline_clips.get(clip_id)
        cand = candidate_clips.get(clip_id)
        if base is None or cand is None:
            clip_deltas.append(
                {
                    "clip_id": clip_id,
                    "status": "missing_in_one_summary",
                    "baseline_present": bool(base is not None),
                    "candidate_present": bool(cand is not None),
                }
            )
            continue

        visible_recall_delta = float(cand["visible_recall"]) - float(base["visible_recall"])
        miss_delta = int(cand["longest_visible_miss_streak_labeled_frames"]) - int(
            base["longest_visible_miss_streak_labeled_frames"]
        )
        fp_delta = float(cand["non_visible_false_positive_rate"]) - float(base["non_visible_false_positive_rate"])
        iou25_delta = float(cand.get("iou_at_0_25_recall", 0.0)) - float(base.get("iou_at_0_25_recall", 0.0))
        iou50_delta = float(cand.get("iou_at_0_50_recall", 0.0)) - float(base.get("iou_at_0_50_recall", 0.0))
        oof_fp_delta = int(cand.get("out_of_frame_false_positive_frames", 0)) - int(
            base.get("out_of_frame_false_positive_frames", 0)
        )
        occluded_fp_delta = int(cand.get("occluded_false_positive_frames", 0)) - int(
            base.get("occluded_false_positive_frames", 0)
        )
        delta = {
            "clip_id": clip_id,
            "label": str(cand.get("label", base.get("label", clip_id))),
            "camera": str(cand.get("camera", base.get("camera", "unknown"))),
            "scenario": str(cand.get("scenario", base.get("scenario", "unknown"))),
            "baseline_visible_recall": float(base["visible_recall"]),
            "candidate_visible_recall": float(cand["visible_recall"]),
            "visible_recall_delta": visible_recall_delta,
            "baseline_longest_visible_miss": int(base["longest_visible_miss_streak_labeled_frames"]),
            "candidate_longest_visible_miss": int(cand["longest_visible_miss_streak_labeled_frames"]),
            "longest_visible_miss_delta": miss_delta,
            "baseline_non_visible_false_positive_rate": float(base["non_visible_false_positive_rate"]),
            "candidate_non_visible_false_positive_rate": float(cand["non_visible_false_positive_rate"]),
            "non_visible_false_positive_rate_delta": fp_delta,
            "baseline_iou_at_0_25_recall": float(base.get("iou_at_0_25_recall", 0.0)),
            "candidate_iou_at_0_25_recall": float(cand.get("iou_at_0_25_recall", 0.0)),
            "iou_at_0_25_recall_delta": iou25_delta,
            "baseline_iou_at_0_50_recall": float(base.get("iou_at_0_50_recall", 0.0)),
            "candidate_iou_at_0_50_recall": float(cand.get("iou_at_0_50_recall", 0.0)),
            "iou_at_0_50_recall_delta": iou50_delta,
            "baseline_out_of_frame_false_positive_frames": int(base.get("out_of_frame_false_positive_frames", 0)),
            "candidate_out_of_frame_false_positive_frames": int(cand.get("out_of_frame_false_positive_frames", 0)),
            "out_of_frame_false_positive_frames_delta": oof_fp_delta,
            "baseline_occluded_false_positive_frames": int(base.get("occluded_false_positive_frames", 0)),
            "candidate_occluded_false_positive_frames": int(cand.get("occluded_false_positive_frames", 0)),
            "occluded_false_positive_frames_delta": occluded_fp_delta,
        }
        clip_deltas.append(delta)

        if clip_id in {"anchor_jan19_cam0", "anchor_jan19_cam1"}:
            primary_anchor_improvements.append(visible_recall_delta)
        elif clip_id in {"jan19_g2_cam0", "jan19_g2_cam1"}:
            primary_holdout_improvements.append(visible_recall_delta)

        if visible_recall_delta < -1e-6:
            regressions.append(clip_id)

    baseline_mean = float(baseline.get("visible_recall_stats", {}).get("mean", 0.0))
    candidate_mean = float(candidate.get("visible_recall_stats", {}).get("mean", 0.0))
    mean_delta = candidate_mean - baseline_mean
    baseline_micro = baseline.get("micro_metrics", {})
    candidate_micro = candidate.get("micro_metrics", {})
    baseline_iou50 = float(baseline_micro.get("iou_at_0_50_recall", 0.0))
    candidate_iou50 = float(candidate_micro.get("iou_at_0_50_recall", 0.0))
    baseline_oof_fp = int(baseline_micro.get("out_of_frame_false_positive_frames", 0))
    candidate_oof_fp = int(candidate_micro.get("out_of_frame_false_positive_frames", 0))
    baseline_nv_fp_rate = float(baseline_micro.get("non_visible_false_positive_rate", 0.0))
    candidate_nv_fp_rate = float(candidate_micro.get("non_visible_false_positive_rate", 0.0))
    nv_fp_rate_delta = candidate_nv_fp_rate - baseline_nv_fp_rate
    anchor_mean_delta = (
        sum(primary_anchor_improvements) / len(primary_anchor_improvements) if primary_anchor_improvements else 0.0
    )
    holdout_mean_delta = (
        sum(primary_holdout_improvements) / len(primary_holdout_improvements) if primary_holdout_improvements else 0.0
    )

    false_positive_non_regression = bool(nv_fp_rate_delta <= MAX_NON_VISIBLE_FP_RATE_INCREASE)
    decision = {
        "anchor_pair_improved": bool(anchor_mean_delta > 0.0),
        "same_family_holdout_non_regression": bool(holdout_mean_delta >= -0.01),
        "full_pack_mean_non_regression": bool(mean_delta >= -0.01),
        "false_positive_non_regression": false_positive_non_regression,
        "advance_candidate": bool(
            anchor_mean_delta > 0.0
            and holdout_mean_delta >= -0.01
            and mean_delta >= -0.01
            and false_positive_non_regression
        ),
    }

    return {
        "baseline_summary_json": str(baseline_summary_json),
        "candidate_summary_json": str(candidate_summary_json),
        "baseline_visible_recall_mean": baseline_mean,
        "candidate_visible_recall_mean": candidate_mean,
        "visible_recall_mean_delta": mean_delta,
        "baseline_micro_metrics": baseline_micro,
        "candidate_micro_metrics": candidate_micro,
        "micro_iou_at_0_50_recall_delta": candidate_iou50 - baseline_iou50,
        "out_of_frame_false_positive_frames_delta": candidate_oof_fp - baseline_oof_fp,
        "baseline_non_visible_false_positive_rate": baseline_nv_fp_rate,
        "candidate_non_visible_false_positive_rate": candidate_nv_fp_rate,
        "non_visible_false_positive_rate_delta": nv_fp_rate_delta,
        "anchor_pair_visible_recall_mean_delta": anchor_mean_delta,
        "same_family_holdout_visible_recall_mean_delta": holdout_mean_delta,
        "regressed_clip_ids": regressions,
        "clip_deltas": clip_deltas,
        "decision": decision,
    }


def _print_summary(summary: Dict[str, Any]) -> None:
    print("== BallTrackV2 GT Pack Compare ==")
    print(
        f"visible_recall_mean_delta={summary['visible_recall_mean_delta']:+.3f} "
        f"anchor_pair_delta={summary['anchor_pair_visible_recall_mean_delta']:+.3f} "
        f"same_family_holdout_delta={summary['same_family_holdout_visible_recall_mean_delta']:+.3f}"
    )
    print(
        f"micro_iou50_delta={summary['micro_iou_at_0_50_recall_delta']:+.3f} "
        f"oof_fp_delta={summary['out_of_frame_false_positive_frames_delta']:+d} "
        f"non_visible_fp_rate_delta={summary['non_visible_false_positive_rate_delta']:+.3f}"
    )
    print(
        f"fp_non_regression={summary['decision']['false_positive_non_regression']} "
        f"advance_candidate={summary['decision']['advance_candidate']}"
    )
    if summary["regressed_clip_ids"]:
        print(f"regressed_clips={','.join(summary['regressed_clip_ids'])}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare two BallTrackV2 GT pack summary JSON files.")
    parser.add_argument("--baseline-summary-json", type=Path, required=True, help="Baseline gt_pack_summary.json.")
    parser.add_argument("--candidate-summary-json", type=Path, required=True, help="Candidate gt_pack_summary.json.")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional output comparison JSON.")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.baseline_summary_json.exists():
        raise FileNotFoundError(f"Baseline summary not found: {args.baseline_summary_json}")
    if not args.candidate_summary_json.exists():
        raise FileNotFoundError(f"Candidate summary not found: {args.candidate_summary_json}")

    summary = compare_gt_pack_summaries(
        baseline_summary_json=args.baseline_summary_json,
        candidate_summary_json=args.candidate_summary_json,
    )
    _print_summary(summary)

    out_json = args.out_json or args.candidate_summary_json.with_name(
        args.candidate_summary_json.stem + ".compare_vs_baseline.json"
    )
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved comparison: {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
