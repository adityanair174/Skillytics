from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Optional

from product_pipeline.evaluate_player_tracking_gt import evaluate_run


def _stats(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"count": 0, "mean": 0.0, "min": 0.0, "max": 0.0}
    return {
        "count": int(len(values)),
        "mean": float(mean(values)),
        "min": float(min(values)),
        "max": float(max(values)),
    }


def _load_manifest(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    clips = payload.get("clips")
    if not isinstance(clips, list):
        raise ValueError(f"Manifest must contain a 'clips' list: {path}")
    return payload


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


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
                "recall_stats": _stats([float(item["recall"]) for item in items]),
                "precision_stats": _stats([float(item["precision"]) for item in items]),
                "f1_stats": _stats([float(item["f1"]) for item in items]),
                "idf1_approx_stats": _stats([float(item["idf1_approx"]) for item in items]),
                "id_switch_stats": _stats([float(item["id_switches_total"]) for item in items]),
                "fragmentation_stats": _stats([float(item["fragmentation_count_total"]) for item in items]),
                "clips": [
                    {
                        "clip_id": str(item["clip_id"]),
                        "label": str(item["label"]),
                        "recall": float(item["recall"]),
                        "precision": float(item["precision"]),
                        "idf1_approx": float(item["idf1_approx"]),
                        "id_switches_total": int(item["id_switches_total"]),
                    }
                    for item in sorted(items, key=lambda item: str(item["clip_id"]))
                ],
            }
        )
    return out


def _promotion_gate(
    evaluated: List[Dict[str, Any]],
    *,
    target_recall: float,
    target_precision: float,
    target_idf1: float,
    max_id_switches_mean: float,
) -> Dict[str, Any]:
    if not evaluated:
        return {
            "status": "pending_labels",
            "passed": False,
            "failures": ["no_evaluated_clips"],
            "targets": {
                "recall": float(target_recall),
                "precision": float(target_precision),
                "idf1_approx": float(target_idf1),
                "max_id_switches_mean": float(max_id_switches_mean),
            },
        }

    recall_mean = float(mean([float(row["recall"]) for row in evaluated]))
    precision_mean = float(mean([float(row["precision"]) for row in evaluated]))
    idf1_mean = float(mean([float(row["idf1_approx"]) for row in evaluated]))
    id_switch_mean = float(mean([float(row["id_switches_total"]) for row in evaluated]))
    worst_recall = min(float(row["recall"]) for row in evaluated)
    worst_idf1 = min(float(row["idf1_approx"]) for row in evaluated)

    failures: List[str] = []
    if recall_mean < target_recall:
        failures.append("mean_recall_below_target")
    if precision_mean < target_precision:
        failures.append("mean_precision_below_target")
    if idf1_mean < target_idf1:
        failures.append("mean_idf1_below_target")
    if id_switch_mean > max_id_switches_mean:
        failures.append("mean_id_switches_above_target")

    return {
        "status": "pass" if not failures else "fail",
        "passed": not failures,
        "failures": failures,
        "targets": {
            "recall": float(target_recall),
            "precision": float(target_precision),
            "idf1_approx": float(target_idf1),
            "max_id_switches_mean": float(max_id_switches_mean),
        },
        "observed": {
            "recall_mean": recall_mean,
            "precision_mean": precision_mean,
            "idf1_approx_mean": idf1_mean,
            "id_switches_mean": id_switch_mean,
            "worst_recall": worst_recall,
            "worst_idf1_approx": worst_idf1,
        },
        "notes": [
            "This gate is a benchmark signal, not automatic production promotion.",
            "Pair this summary with review overlays before changing runtime defaults.",
        ],
    }


def evaluate_gt_pack(
    manifest_json: Path,
    *,
    iou_threshold: float = 0.5,
    score_min: Optional[float] = None,
    ignore_overlap_threshold: float = 0.5,
    prediction_id_field: str = "local_track_id",
    target_recall: float = 0.95,
    target_precision: float = 0.90,
    target_idf1: float = 0.90,
    max_id_switches_mean: float = 0.5,
) -> Dict[str, Any]:
    manifest = _load_manifest(manifest_json)
    clips = manifest.get("clips", [])

    clip_summaries: List[Dict[str, Any]] = []
    top_miss_windows: List[Dict[str, Any]] = []
    recalls: List[float] = []
    precisions: List[float] = []
    f1s: List[float] = []
    idf1s: List[float] = []
    id_switches: List[int] = []
    fragments: List[int] = []

    for clip in clips:
        clip_id = str(clip.get("clip_id", "unknown"))
        gt_json = Path(str(clip.get("gt_json", "")))
        detections_json = Path(str(clip.get("detections_json", "")))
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
        if not detections_json.exists():
            clip_summaries.append(
                {
                    "clip_id": clip_id,
                    "label": str(clip.get("label", clip_id)),
                    "status": "missing_detections_json",
                    "detections_json": str(detections_json),
                    "gt_json": str(gt_json),
                }
            )
            continue

        report = evaluate_run(
            detections_json=detections_json,
            gt_json=gt_json,
            iou_threshold=float(clip.get("iou_threshold", iou_threshold)),
            score_min=clip.get("score_min", score_min),
            ignore_overlap_threshold=float(clip.get("ignore_overlap_threshold", ignore_overlap_threshold)),
            prediction_id_field=str(clip.get("prediction_id_field", prediction_id_field)),
        )
        evaluated_count = int(report["gt_info"]["evaluated_frame_count"])
        visible_gt_count = int(report["gt_info"]["visible_gt_player_frames"])
        if evaluated_count <= 0 or visible_gt_count <= 0:
            clip_summaries.append(
                {
                    "clip_id": clip_id,
                    "label": str(clip.get("label", clip_id)),
                    "status": "pending_labels",
                    "gt_json": str(gt_json),
                    "detections_json": str(detections_json),
                    "evaluated_frame_count": int(evaluated_count),
                    "visible_gt_player_frames": int(visible_gt_count),
                }
            )
            continue

        out_json.parent.mkdir(parents=True, exist_ok=True)
        with out_json.open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        detection = report["detection_metrics"]
        identity = report["identity_metrics"]
        identity_assignment = identity["identity_assignment_approx"]
        continuity = report["continuity_metrics"]
        row = {
            "clip_id": clip_id,
            "label": str(clip.get("label", clip_id)),
            "camera": str(clip.get("camera", "unknown")),
            "scenario": str(clip.get("scenario", "unknown")),
            "prediction_id_field": str(clip.get("prediction_id_field", prediction_id_field)),
            "status": "evaluated",
            "detections_json": str(detections_json),
            "gt_json": str(gt_json),
            "gt_eval_report_json": str(out_json),
            "evaluated_frame_count": int(evaluated_count),
            "visible_gt_player_frames": int(visible_gt_count),
            "predicted_person_count": int(detection["predicted_person_count"]),
            "true_positives": int(detection["true_positives"]),
            "false_positives": int(detection["false_positives"]),
            "false_negatives": int(detection["false_negatives"]),
            "recall": float(detection["recall"]),
            "precision": float(detection["precision"]),
            "f1": float(detection["f1"]),
            "idf1_approx": float(identity_assignment["idf1"]),
            "id_switches_total": int(identity["id_switches_total"]),
            "fragmentation_count_total": int(identity["fragmentation_count_total"]),
            "longest_miss_streak_labeled_frames": int(continuity["longest_miss_streak_labeled_frames"]),
        }
        clip_summaries.append(row)
        recalls.append(float(row["recall"]))
        precisions.append(float(row["precision"]))
        f1s.append(float(row["f1"]))
        idf1s.append(float(row["idf1_approx"]))
        id_switches.append(int(row["id_switches_total"]))
        fragments.append(int(row["fragmentation_count_total"]))

        for window in continuity.get("top_miss_windows", []):
            top_miss_windows.append(
                {
                    "clip_id": clip_id,
                    "label": str(clip.get("label", clip_id)),
                    **window,
                }
            )

    evaluated = [row for row in clip_summaries if row.get("status") == "evaluated"]
    pending = [row for row in clip_summaries if row.get("status") == "pending_labels"]
    missing_gt = [row for row in clip_summaries if row.get("status") == "missing_gt_json"]
    missing_detections = [row for row in clip_summaries if row.get("status") == "missing_detections_json"]

    evaluated.sort(
        key=lambda row: (
            float(row["recall"]),
            float(row["idf1_approx"]),
            -int(row["id_switches_total"]),
            str(row["clip_id"]),
        )
    )
    top_miss_windows.sort(
        key=lambda row: (
            -int(row["length_labeled_frames"]),
            str(row["clip_id"]),
            str(row["gt_id"]),
            int(row["start_frame_index"]),
        )
    )

    summary = {
        "manifest_json": str(manifest_json),
        "workspace_dir": str(manifest.get("workspace_dir", "")),
        "benchmark_set": str(manifest.get("benchmark_set", "")),
        "candidate_id": str(manifest.get("candidate_id", manifest.get("preset", ""))),
        "prediction_id_field": str(prediction_id_field),
        "clip_count_total": int(len(clips)),
        "evaluated_clip_count": int(len(evaluated)),
        "pending_clip_count": int(len(pending)),
        "missing_gt_clip_count": int(len(missing_gt)),
        "missing_detections_clip_count": int(len(missing_detections)),
        "recall_stats": _stats(recalls),
        "precision_stats": _stats(precisions),
        "f1_stats": _stats(f1s),
        "idf1_approx_stats": _stats(idf1s),
        "id_switch_stats": _stats([float(v) for v in id_switches]),
        "fragmentation_stats": _stats([float(v) for v in fragments]),
        "clips": clip_summaries,
        "rankings": {
            "worst_recall_first": evaluated,
            "worst_idf1_first": sorted(
                evaluated,
                key=lambda row: (
                    float(row["idf1_approx"]),
                    float(row["recall"]),
                    str(row["clip_id"]),
                ),
            ),
            "most_id_switches_first": sorted(
                evaluated,
                key=lambda row: (
                    -int(row["id_switches_total"]),
                    float(row["idf1_approx"]),
                    str(row["clip_id"]),
                ),
            ),
        },
        "group_stats": {
            "by_camera": _group_evaluated_clips(evaluated, "camera"),
            "by_scenario": _group_evaluated_clips(evaluated, "scenario"),
        },
        "top_miss_windows": top_miss_windows[:20],
        "promotion_gate": _promotion_gate(
            evaluated,
            target_recall=float(target_recall),
            target_precision=float(target_precision),
            target_idf1=float(target_idf1),
            max_id_switches_mean=float(max_id_switches_mean),
        ),
        "notes": {
            "target_recall": "Default target is the user's desired 95% player-frame recall gate.",
            "scope": (
                "Single-camera player tracking pack evaluation; "
                "cross-camera global-ID quality needs a separate GT layer."
            ),
        },
    }
    return summary


def _print_summary(summary: Dict[str, Any]) -> None:
    print("== Player Tracking GT Pack Eval ==")
    print(
        f"clips_total={summary['clip_count_total']} "
        f"evaluated={summary['evaluated_clip_count']} "
        f"pending={summary['pending_clip_count']} "
        f"missing_gt={summary['missing_gt_clip_count']} "
        f"missing_detections={summary['missing_detections_clip_count']}"
    )
    recall_stats = summary["recall_stats"]
    precision_stats = summary["precision_stats"]
    idf1_stats = summary["idf1_approx_stats"]
    if int(recall_stats["count"]) > 0:
        print(
            f"recall_mean={recall_stats['mean']:.3f} "
            f"precision_mean={precision_stats['mean']:.3f} "
            f"idf1_approx_mean={idf1_stats['mean']:.3f}"
        )
        worst = summary["rankings"]["worst_recall_first"][0]
        print(
            f"worst_clip={worst['clip_id']} recall={worst['recall']:.3f} "
            f"idf1_approx={worst['idf1_approx']:.3f} "
            f"id_switches={worst['id_switches_total']}"
        )
    gate = summary["promotion_gate"]
    print(f"promotion_gate={gate['status']} failures={gate.get('failures', [])}")
    if summary["top_miss_windows"]:
        window = summary["top_miss_windows"][0]
        print(
            f"top_miss_window={window['clip_id']} gt={window['gt_id']} "
            f"{window['start_frame_index']}-{window['end_frame_index']} "
            f"len={window['length_labeled_frames']}f"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate a player-tracking GT pack manifest.")
    parser.add_argument("--manifest-json", type=Path, required=True, help="Player GT pack manifest JSON path.")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional summary JSON output path.")
    parser.add_argument("--iou-threshold", type=float, default=0.5, help="Default IoU threshold for all clips.")
    parser.add_argument("--score-min", type=float, default=None, help="Default detector score floor for all clips.")
    parser.add_argument(
        "--ignore-overlap-threshold",
        type=float,
        default=0.5,
        help="Default IoU threshold for suppressing predictions inside ignore regions.",
    )
    parser.add_argument(
        "--prediction-id-field",
        choices=["global_player_id", "local_track_id"],
        default="local_track_id",
        help="Prediction field to use for identity metrics.",
    )
    parser.add_argument("--target-recall", type=float, default=0.95, help="Promotion-gate mean recall target.")
    parser.add_argument("--target-precision", type=float, default=0.90, help="Promotion-gate mean precision target.")
    parser.add_argument("--target-idf1", type=float, default=0.90, help="Promotion-gate approximate IDF1 target.")
    parser.add_argument(
        "--max-id-switches-mean",
        type=float,
        default=0.5,
        help="Promotion-gate mean ID switch ceiling across evaluated clips.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.manifest_json.exists():
        raise FileNotFoundError(f"Manifest JSON not found: {args.manifest_json}")

    summary = evaluate_gt_pack(
        manifest_json=args.manifest_json,
        iou_threshold=float(args.iou_threshold),
        score_min=args.score_min,
        ignore_overlap_threshold=float(args.ignore_overlap_threshold),
        prediction_id_field=str(args.prediction_id_field),
        target_recall=float(args.target_recall),
        target_precision=float(args.target_precision),
        target_idf1=float(args.target_idf1),
        max_id_switches_mean=float(args.max_id_switches_mean),
    )
    _print_summary(summary)

    out_json = args.out_json or (args.manifest_json.parent / "player_tracking_gt_pack_summary.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary: {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
