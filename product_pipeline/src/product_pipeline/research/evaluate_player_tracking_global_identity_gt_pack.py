from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from product_pipeline.evaluate_player_tracking_gt import (
    SUPPORTED_PREDICTION_ID_FIELDS,
    _filter_ignored_predictions,
    _identity_summary,
    _load_detection_frames,
    _load_gt_frames,
    _match_frame,
    _safe_float,
)
from product_pipeline.evaluate_player_tracking_gt_pack import _load_manifest


def _visible_players(frame: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [
        player
        for player in frame.get("players", [])
        if str(player.get("visibility")) == "visible" and not bool(player.get("ignore", False))
    ]


def _promotion_gate(
    identity: Dict[str, Any],
    *,
    target_idf1: float,
    max_id_switches_total: int,
    max_conflict_rate: float,
    conflict_rate: float,
) -> Dict[str, Any]:
    assignment = identity["identity_assignment_approx"]
    idf1 = float(assignment["idf1"])
    switches = int(identity["id_switches_total"])
    failures: List[str] = []
    if idf1 < float(target_idf1):
        failures.append("global_idf1_below_target")
    if switches > int(max_id_switches_total):
        failures.append("global_id_switches_above_target")
    if float(conflict_rate) > float(max_conflict_rate):
        failures.append("cross_camera_conflict_rate_above_target")
    return {
        "status": "pass" if not failures else "fail",
        "passed": not failures,
        "failures": failures,
        "targets": {
            "global_idf1": float(target_idf1),
            "max_global_id_switches_total": int(max_id_switches_total),
            "max_cross_camera_conflict_rate": float(max_conflict_rate),
        },
        "observed": {
            "global_idf1": idf1,
            "global_id_switches_total": switches,
            "cross_camera_conflict_rate": float(conflict_rate),
        },
    }


def _conflict_summary(
    observations_by_gt_frame: Dict[Tuple[str, int], List[Dict[str, Any]]],
) -> Dict[str, Any]:
    shared_rows = []
    conflict_rows = []
    for (gt_id, frame_index), observations in sorted(observations_by_gt_frame.items()):
        cameras = {str(row["camera"]) for row in observations}
        pred_ids = sorted({int(row["pred_track_id"]) for row in observations if int(row["pred_track_id"]) >= 0})
        if len(cameras) < 2:
            continue
        row = {
            "gt_id": str(gt_id),
            "frame_index": int(frame_index),
            "camera_count": int(len(cameras)),
            "prediction_ids": pred_ids,
            "observations": observations,
        }
        shared_rows.append(row)
        if len(pred_ids) > 1:
            conflict_rows.append(row)
    conflict_rate = float(len(conflict_rows) / len(shared_rows)) if shared_rows else 0.0
    return {
        "shared_gt_frame_count": int(len(shared_rows)),
        "conflict_count": int(len(conflict_rows)),
        "conflict_rate": conflict_rate,
        "conflicts_head": conflict_rows[:20],
    }


def evaluate_global_identity_pack(
    manifest_json: Path,
    *,
    iou_threshold: float = 0.5,
    score_min: Optional[float] = None,
    ignore_overlap_threshold: float = 0.5,
    prediction_id_field: str = "global_player_id",
    target_idf1: float = 0.90,
    max_id_switches_total: int = 0,
    max_conflict_rate: float = 0.0,
) -> Dict[str, Any]:
    if prediction_id_field not in SUPPORTED_PREDICTION_ID_FIELDS:
        raise ValueError(
            f"Unsupported prediction_id_field={prediction_id_field!r}. "
            f"Expected one of: {', '.join(sorted(SUPPORTED_PREDICTION_ID_FIELDS))}"
        )

    manifest = _load_manifest(manifest_json)
    clips = manifest.get("clips", [])
    matches_all: List[Dict[str, Any]] = []
    clip_rows: List[Dict[str, Any]] = []
    observations_by_gt_frame: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
    totals = Counter()
    clip_count_for_sequence = max(1, len(clips))

    for clip_order, clip in enumerate(clips):
        clip_id = str(clip.get("clip_id", "unknown"))
        camera = str(clip.get("camera", "unknown"))
        gt_json = Path(str(clip.get("gt_json", "")))
        detections_json = Path(str(clip.get("detections_json", "")))
        if not gt_json.exists() or not detections_json.exists():
            clip_rows.append(
                {
                    "clip_id": clip_id,
                    "camera": camera,
                    "status": "missing_input",
                    "gt_json": str(gt_json),
                    "detections_json": str(detections_json),
                }
            )
            continue

        detections_by_frame, video_meta = _load_detection_frames(
            detections_json,
            score_min=clip.get("score_min", score_min),
        )
        gt_frames, _gt_metadata = _load_gt_frames(gt_json)
        clip_matches = 0
        clip_visible = 0
        clip_fp = 0
        clip_fn = 0
        clip_ignored = 0
        for frame in sorted(gt_frames.values(), key=lambda row: int(row["frame_index"])):
            if str(frame.get("status")) != "labeled":
                continue
            frame_index = int(frame["frame_index"])
            visible_players = _visible_players(frame)
            clip_visible += int(len(visible_players))
            predictions = list(detections_by_frame.get(frame_index, []))
            predictions, ignored_count = _filter_ignored_predictions(
                predictions,
                list(frame.get("ignore_regions_xyxy", [])),
                ignore_overlap_threshold=float(clip.get("ignore_overlap_threshold", ignore_overlap_threshold)),
            )
            clip_ignored += int(ignored_count)
            matches, missed, false_positives = _match_frame(
                visible_players,
                predictions,
                iou_threshold=float(clip.get("iou_threshold", iou_threshold)),
                prediction_id_field=str(clip.get("prediction_id_field", prediction_id_field)),
            )
            clip_matches += int(len(matches))
            clip_fn += int(len(missed))
            clip_fp += int(len(false_positives))
            for match in matches:
                source_frame_index = int(match["frame_index"])
                sequence_index = source_frame_index * clip_count_for_sequence + int(clip_order)
                match["source_frame_index"] = source_frame_index
                match["frame_index"] = int(sequence_index)
                match["clip_id"] = clip_id
                match["camera"] = camera
                matches_all.append(match)
                observations_by_gt_frame.setdefault(
                    (str(match["gt_id"]), source_frame_index),
                    [],
                ).append(
                    {
                        "clip_id": clip_id,
                        "camera": camera,
                        "pred_track_id": int(match["pred_track_id"]),
                        "pred_local_track_id": int(match["pred_local_track_id"]),
                        "pred_global_player_id": match.get("pred_global_player_id"),
                    }
                )

        totals["visible_gt_player_frames"] += int(clip_visible)
        totals["true_positives"] += int(clip_matches)
        totals["false_positives"] += int(clip_fp)
        totals["false_negatives"] += int(clip_fn)
        totals["ignored_predictions"] += int(clip_ignored)
        clip_rows.append(
            {
                "clip_id": clip_id,
                "camera": camera,
                "status": "evaluated",
                "detections_json": str(detections_json),
                "gt_json": str(gt_json),
                "fps": _safe_float(video_meta.get("fps"), 30.0),
                "visible_gt_player_frames": int(clip_visible),
                "true_positives": int(clip_matches),
                "false_positives": int(clip_fp),
                "false_negatives": int(clip_fn),
                "ignored_predictions": int(clip_ignored),
            }
        )

    visible_count = int(totals["visible_gt_player_frames"])
    identity = _identity_summary(matches_all, visible_gt_count=visible_count)
    conflicts = _conflict_summary(observations_by_gt_frame)
    precision = (
        float(totals["true_positives"] / (totals["true_positives"] + totals["false_positives"]))
        if (totals["true_positives"] + totals["false_positives"]) > 0
        else 0.0
    )
    recall = float(totals["true_positives"] / visible_count) if visible_count else 0.0
    return {
        "manifest_json": str(manifest_json),
        "benchmark_set": str(manifest.get("benchmark_set", "")),
        "candidate_id": str(manifest.get("candidate_id", manifest.get("preset", ""))),
        "prediction_id_field": str(prediction_id_field),
        "clip_count_total": int(len(clips)),
        "evaluated_clip_count": int(sum(1 for row in clip_rows if row.get("status") == "evaluated")),
        "detection_metrics": {
            "visible_gt_player_frames": visible_count,
            "true_positives": int(totals["true_positives"]),
            "false_positives": int(totals["false_positives"]),
            "false_negatives": int(totals["false_negatives"]),
            "ignored_predictions": int(totals["ignored_predictions"]),
            "precision": precision,
            "recall": recall,
        },
        "identity_metrics": identity,
        "cross_camera_consistency": conflicts,
        "clips": clip_rows,
        "promotion_gate": _promotion_gate(
            identity,
            target_idf1=float(target_idf1),
            max_id_switches_total=int(max_id_switches_total),
            max_conflict_rate=float(max_conflict_rate),
            conflict_rate=float(conflicts["conflict_rate"]),
        ),
        "notes": {
            "scope": (
                "Pack-level identity evaluation. GT IDs are treated as shared across clips/cameras, "
                "so this is intended for synchronized multi-camera packs such as game4."
            )
        },
    }


def _print_summary(summary: Dict[str, Any]) -> None:
    detection = summary["detection_metrics"]
    identity = summary["identity_metrics"]
    assignment = identity["identity_assignment_approx"]
    conflicts = summary["cross_camera_consistency"]
    print("== Player Tracking Global Identity GT Pack Eval ==")
    print(
        f"clips_total={summary['clip_count_total']} "
        f"evaluated={summary['evaluated_clip_count']} "
        f"prediction_id_field={summary['prediction_id_field']}"
    )
    print(
        f"recall={detection['recall']:.3f} precision={detection['precision']:.3f} "
        f"global_idf1={assignment['idf1']:.3f} "
        f"global_id_switches={identity['id_switches_total']}"
    )
    print(
        f"cross_camera_conflicts={conflicts['conflict_count']}/"
        f"{conflicts['shared_gt_frame_count']} rate={conflicts['conflict_rate']:.3f}"
    )
    gate = summary["promotion_gate"]
    print(f"promotion_gate={gate['status']} failures={gate.get('failures', [])}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate global player identity across a labeled multi-camera GT pack."
    )
    parser.add_argument("--manifest-json", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--score-min", type=float, default=None)
    parser.add_argument("--ignore-overlap-threshold", type=float, default=0.5)
    parser.add_argument(
        "--prediction-id-field",
        choices=sorted(SUPPORTED_PREDICTION_ID_FIELDS),
        default="global_player_id",
    )
    parser.add_argument("--target-idf1", type=float, default=0.90)
    parser.add_argument("--max-id-switches-total", type=int, default=0)
    parser.add_argument("--max-conflict-rate", type=float, default=0.0)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    summary = evaluate_global_identity_pack(
        manifest_json=args.manifest_json,
        iou_threshold=float(args.iou_threshold),
        score_min=args.score_min,
        ignore_overlap_threshold=float(args.ignore_overlap_threshold),
        prediction_id_field=str(args.prediction_id_field),
        target_idf1=float(args.target_idf1),
        max_id_switches_total=int(args.max_id_switches_total),
        max_conflict_rate=float(args.max_conflict_rate),
    )
    _print_summary(summary)
    out_json = args.out_json or args.manifest_json.with_name("player_tracking_global_identity_summary.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved summary: {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
