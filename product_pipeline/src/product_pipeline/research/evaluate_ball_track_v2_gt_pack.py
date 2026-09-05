from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Optional

from product_pipeline.research.evaluate_ball_track_v2_gt import evaluate_run


def _stats(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"count": 0, "mean": 0.0, "min": 0.0, "max": 0.0}
    return {
        "count": int(len(values)),
        "mean": float(mean(values)),
        "min": float(min(values)),
        "max": float(max(values)),
    }


def _safe_rate(numerator: int, denominator: int) -> float:
    return float(numerator / denominator) if denominator > 0 else 0.0


def _load_manifest(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    clips = payload.get("clips")
    if not isinstance(clips, list):
        raise ValueError(f"Manifest must contain a 'clips' list: {path}")
    return payload


def _group_evaluated_clips(rows: List[Dict[str, Any]], key: str) -> List[Dict[str, Any]]:
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        if row.get("status") != "evaluated":
            continue
        group_value = str(row.get(key, "unknown"))
        grouped.setdefault(group_value, []).append(row)

    out: List[Dict[str, Any]] = []
    for group_value, items in sorted(grouped.items()):
        out.append(
            {
                key: group_value,
                "clip_count": int(len(items)),
                "visible_recall_stats": _stats([float(item["visible_recall"]) for item in items]),
                "longest_visible_miss_stats": _stats(
                    [float(item["longest_visible_miss_streak_labeled_frames"]) for item in items]
                ),
                "non_visible_false_positive_rate_stats": _stats(
                    [float(item["non_visible_false_positive_rate"]) for item in items]
                ),
                "iou_at_0_25_recall_stats": _stats(
                    [
                        float(item["iou_at_0_25_recall"])
                        for item in items
                        if int(item.get("visible_frames_with_gt_bbox", 0)) > 0
                    ]
                ),
                "iou_at_0_50_recall_stats": _stats(
                    [
                        float(item["iou_at_0_50_recall"])
                        for item in items
                        if int(item.get("visible_frames_with_gt_bbox", 0)) > 0
                    ]
                ),
                "clips": [
                    {
                        "clip_id": str(item["clip_id"]),
                        "label": str(item["label"]),
                        "visible_recall": float(item["visible_recall"]),
                        "iou_at_0_25_recall": float(item.get("iou_at_0_25_recall", 0.0)),
                        "iou_at_0_50_recall": float(item.get("iou_at_0_50_recall", 0.0)),
                        "longest_visible_miss_streak_labeled_frames": int(
                            item["longest_visible_miss_streak_labeled_frames"]
                        ),
                    }
                    for item in sorted(items, key=lambda item: str(item["clip_id"]))
                ],
            }
        )
    return out


def evaluate_gt_pack(manifest_json: Path) -> Dict[str, Any]:
    manifest = _load_manifest(manifest_json)
    clips = manifest.get("clips", [])

    clip_summaries: List[Dict[str, Any]] = []
    top_visible_miss_windows: List[Dict[str, Any]] = []
    top_false_positive_windows: List[Dict[str, Any]] = []
    visible_recalls: List[float] = []
    visible_miss_streaks: List[int] = []
    iou_at_0_25_recalls: List[float] = []
    iou_at_0_50_recalls: List[float] = []
    totals = {
        "visible_labeled_frames": 0,
        "visible_hits": 0,
        "visible_misses": 0,
        "visible_frames_with_gt_bbox": 0,
        "visible_hits_with_gt_bbox": 0,
        "iou_at_0_25_count": 0,
        "iou_at_0_50_count": 0,
        "non_visible_labeled_frames": 0,
        "non_visible_false_positive_frames": 0,
        "occluded_labeled_frames": 0,
        "occluded_false_positive_frames": 0,
        "out_of_frame_labeled_frames": 0,
        "out_of_frame_false_positive_frames": 0,
    }

    for clip in clips:
        clip_id = str(clip.get("clip_id", "unknown"))
        gt_json = Path(str(clip.get("gt_json", "")))
        meta_json = Path(str(clip.get("meta_json", "")))
        coco_json = Path(str(clip.get("coco_json", "")))
        out_json = Path(str(clip.get("gt_eval_report_json", "")))

        if not gt_json.exists():
            clip_summaries.append(
                {
                    "clip_id": clip_id,
                    "label": str(clip.get("label", clip_id)),
                    "status": "missing_gt_json",
                    "gt_json": str(gt_json),
                }
            )
            continue

        report = evaluate_run(meta_json=meta_json, coco_json=coco_json, gt_json=gt_json)
        labeled_count = int(report["gt_info"]["labeled_frame_count"])
        todo_count = int(report["gt_info"].get("todo_frame_count", 0))
        if labeled_count <= 0:
            clip_summaries.append(
                {
                    "clip_id": clip_id,
                    "label": str(clip.get("label", clip_id)),
                    "status": "pending_labels",
                    "gt_json": str(gt_json),
                    "todo_frame_count": int(todo_count),
                }
            )
            continue

        out_json.parent.mkdir(parents=True, exist_ok=True)
        with out_json.open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        visible = report["visible_frame_metrics"]
        non_visible = report["non_visible_frame_metrics"]
        bbox = report["bbox_metrics"]
        visibility_counts = report["gt_info"].get("visibility_counts", {})

        visible_labeled_frames = int(visible["visible_labeled_frames"])
        visible_hits = int(visible["visible_hits"])
        visible_misses = int(visible["visible_misses"])
        visible_frames_with_gt_bbox = int(bbox.get("visible_frames_with_gt_bbox", 0))
        visible_hits_with_gt_bbox = int(bbox.get("visible_hits_with_gt_bbox", 0))
        iou_at_0_25_count = int(bbox.get("iou_at_0_25_count", 0))
        iou_at_0_50_count = int(bbox.get("iou_at_0_50_count", 0))
        iou_at_0_25_recall = _safe_rate(iou_at_0_25_count, visible_frames_with_gt_bbox)
        iou_at_0_50_recall = _safe_rate(iou_at_0_50_count, visible_frames_with_gt_bbox)

        non_visible_labeled_frames = int(non_visible.get("non_visible_labeled_frames", 0))
        non_visible_false_positive_frames = int(non_visible["non_visible_false_positive_frames"])
        occluded_labeled_frames = int(visibility_counts.get("occluded", 0))
        out_of_frame_labeled_frames = int(visibility_counts.get("out_of_frame", 0))
        occluded_false_positive_frames = int(non_visible.get("occluded_false_positive_frames", 0))
        out_of_frame_false_positive_frames = int(non_visible.get("out_of_frame_false_positive_frames", 0))

        summary = {
            "clip_id": clip_id,
            "label": str(clip.get("label", clip_id)),
            "camera": str(clip.get("camera", "unknown")),
            "scenario": str(clip.get("scenario", "unknown")),
            "status": "evaluated",
            "gt_json": str(gt_json),
            "gt_eval_report_json": str(out_json),
            "labeled_frame_count": labeled_count,
            "todo_frame_count": int(todo_count),
            "visible_recall": float(visible["visible_recall"]),
            "visible_labeled_frames": visible_labeled_frames,
            "visible_hits": visible_hits,
            "visible_misses": visible_misses,
            "longest_visible_miss_streak_labeled_frames": int(visible["longest_visible_miss_streak_labeled_frames"]),
            "non_visible_false_positive_rate": float(non_visible["non_visible_false_positive_rate"]),
            "non_visible_labeled_frames": non_visible_labeled_frames,
            "non_visible_false_positive_frames": non_visible_false_positive_frames,
            "occluded_labeled_frames": occluded_labeled_frames,
            "occluded_false_positive_frames": occluded_false_positive_frames,
            "occluded_false_positive_rate": _safe_rate(occluded_false_positive_frames, occluded_labeled_frames),
            "out_of_frame_labeled_frames": out_of_frame_labeled_frames,
            "out_of_frame_false_positive_frames": out_of_frame_false_positive_frames,
            "out_of_frame_false_positive_rate": _safe_rate(
                out_of_frame_false_positive_frames,
                out_of_frame_labeled_frames,
            ),
            "visible_frames_with_gt_bbox": visible_frames_with_gt_bbox,
            "visible_hits_with_gt_bbox": visible_hits_with_gt_bbox,
            "iou_at_0_25_count": iou_at_0_25_count,
            "iou_at_0_25_recall": iou_at_0_25_recall,
            "iou_at_0_50_count": iou_at_0_50_count,
            "iou_at_0_50_recall": iou_at_0_50_recall,
            "iou_stats": bbox.get("iou_stats", {}),
        }
        clip_summaries.append(summary)
        visible_recalls.append(float(visible["visible_recall"]))
        visible_miss_streaks.append(int(visible["longest_visible_miss_streak_labeled_frames"]))
        if visible_frames_with_gt_bbox > 0:
            iou_at_0_25_recalls.append(iou_at_0_25_recall)
            iou_at_0_50_recalls.append(iou_at_0_50_recall)

        totals["visible_labeled_frames"] += visible_labeled_frames
        totals["visible_hits"] += visible_hits
        totals["visible_misses"] += visible_misses
        totals["visible_frames_with_gt_bbox"] += visible_frames_with_gt_bbox
        totals["visible_hits_with_gt_bbox"] += visible_hits_with_gt_bbox
        totals["iou_at_0_25_count"] += iou_at_0_25_count
        totals["iou_at_0_50_count"] += iou_at_0_50_count
        totals["non_visible_labeled_frames"] += non_visible_labeled_frames
        totals["non_visible_false_positive_frames"] += non_visible_false_positive_frames
        totals["occluded_labeled_frames"] += occluded_labeled_frames
        totals["occluded_false_positive_frames"] += occluded_false_positive_frames
        totals["out_of_frame_labeled_frames"] += out_of_frame_labeled_frames
        totals["out_of_frame_false_positive_frames"] += out_of_frame_false_positive_frames

        for window in visible.get("visible_miss_windows_head", []):
            top_visible_miss_windows.append(
                {
                    "clip_id": clip_id,
                    "label": str(clip.get("label", clip_id)),
                    **window,
                }
            )
        for window in non_visible.get("false_positive_windows_head", []):
            top_false_positive_windows.append(
                {
                    "clip_id": clip_id,
                    "label": str(clip.get("label", clip_id)),
                    **window,
                }
            )

    evaluated = [row for row in clip_summaries if row.get("status") == "evaluated"]
    pending = [row for row in clip_summaries if row.get("status") == "pending_labels"]
    missing = [row for row in clip_summaries if row.get("status") == "missing_gt_json"]

    evaluated.sort(
        key=lambda row: (
            float(row["visible_recall"]),
            -int(row["longest_visible_miss_streak_labeled_frames"]),
            str(row["clip_id"]),
        )
    )
    top_visible_miss_windows.sort(
        key=lambda row: (
            -int(row["length_labeled_frames"]),
            str(row["clip_id"]),
            int(row["start_frame_index"]),
        )
    )
    top_false_positive_windows.sort(
        key=lambda row: (
            -int(row["length_labeled_frames"]),
            str(row["clip_id"]),
            int(row["start_frame_index"]),
        )
    )

    summary = {
        "manifest_json": str(manifest_json),
        "workspace_dir": str(manifest.get("workspace_dir", "")),
        "benchmark_set": str(manifest.get("benchmark_set", "")),
        "preset": str(manifest.get("preset", "")),
        "clip_count_total": int(len(clips)),
        "evaluated_clip_count": int(len(evaluated)),
        "pending_clip_count": int(len(pending)),
        "missing_gt_clip_count": int(len(missing)),
        "visible_recall_stats": _stats(visible_recalls),
        "longest_visible_miss_stats": _stats([float(v) for v in visible_miss_streaks]),
        "micro_metrics": {
            **totals,
            "visible_recall": _safe_rate(totals["visible_hits"], totals["visible_labeled_frames"]),
            "iou_at_0_25_recall": _safe_rate(
                totals["iou_at_0_25_count"],
                totals["visible_frames_with_gt_bbox"],
            ),
            "iou_at_0_50_recall": _safe_rate(
                totals["iou_at_0_50_count"],
                totals["visible_frames_with_gt_bbox"],
            ),
            "non_visible_false_positive_rate": _safe_rate(
                totals["non_visible_false_positive_frames"],
                totals["non_visible_labeled_frames"],
            ),
            "occluded_false_positive_rate": _safe_rate(
                totals["occluded_false_positive_frames"],
                totals["occluded_labeled_frames"],
            ),
            "out_of_frame_false_positive_rate": _safe_rate(
                totals["out_of_frame_false_positive_frames"],
                totals["out_of_frame_labeled_frames"],
            ),
        },
        "iou_at_0_25_recall_stats": _stats(iou_at_0_25_recalls),
        "iou_at_0_50_recall_stats": _stats(iou_at_0_50_recalls),
        "clips": clip_summaries,
        "rankings": {
            "worst_visible_recall_first": evaluated,
        },
        "group_stats": {
            "by_camera": _group_evaluated_clips(evaluated, "camera"),
            "by_scenario": _group_evaluated_clips(evaluated, "scenario"),
        },
        "top_visible_miss_windows": top_visible_miss_windows[:15],
        "top_false_positive_windows": top_false_positive_windows[:15],
    }
    return summary


def _print_summary(summary: Dict[str, Any]) -> None:
    print("== BallTrackV2 GT Pack Eval ==")
    print(
        f"clips_total={summary['clip_count_total']} "
        f"evaluated={summary['evaluated_clip_count']} "
        f"pending={summary['pending_clip_count']} "
        f"missing={summary['missing_gt_clip_count']}"
    )
    visible_recall_stats = summary["visible_recall_stats"]
    if int(visible_recall_stats["count"]) > 0:
        print(
            f"visible_recall_mean={visible_recall_stats['mean']:.3f} "
            f"min={visible_recall_stats['min']:.3f} "
            f"max={visible_recall_stats['max']:.3f}"
        )
        micro = summary["micro_metrics"]
        print(
            f"micro_visible_recall={micro['visible_recall']:.3f} "
            f"iou25_recall={micro['iou_at_0_25_recall']:.3f} "
            f"iou50_recall={micro['iou_at_0_50_recall']:.3f} "
            f"oof_fp={micro['out_of_frame_false_positive_frames']}/"
            f"{micro['out_of_frame_labeled_frames']} "
            f"occluded_fp={micro['occluded_false_positive_frames']}/"
            f"{micro['occluded_labeled_frames']}"
        )
        worst = summary["rankings"]["worst_visible_recall_first"][0]
        print(
            f"worst_clip={worst['clip_id']} visible_recall={worst['visible_recall']:.3f} "
            f"longest_visible_miss={worst['longest_visible_miss_streak_labeled_frames']}f"
        )
    if summary["top_visible_miss_windows"]:
        top_window = summary["top_visible_miss_windows"][0]
        print(
            f"top_visible_miss_window={top_window['clip_id']} "
            f"{top_window['start_frame_index']}-{top_window['end_frame_index']} "
            f"len={top_window['length_labeled_frames']}f"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate a BallTrackV2 GT workspace manifest and summarize miss windows."
    )
    parser.add_argument("--manifest-json", type=Path, required=True, help="GT pack manifest.json path.")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional summary JSON output path.")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.manifest_json.exists():
        raise FileNotFoundError(f"Manifest JSON not found: {args.manifest_json}")

    summary = evaluate_gt_pack(args.manifest_json)
    _print_summary(summary)

    out_json = args.out_json or (args.manifest_json.parent / "gt_pack_summary.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary: {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
