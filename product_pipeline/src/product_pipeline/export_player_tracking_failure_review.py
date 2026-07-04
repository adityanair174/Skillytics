from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from product_pipeline.evaluate_player_tracking_gt import (
    _filter_ignored_predictions,
    _load_detection_frames,
    _load_gt_frames,
    _match_frame,
    _safe_float,
    _safe_int,
)


def _resolve_path(raw_value: Any, *, repo_root: Path, base_dir: Path) -> Path:
    raw = str(raw_value or "").strip()
    if not raw:
        return base_dir / "__missing_path__"
    path = Path(raw)
    if path.is_absolute():
        return path
    repo_candidate = repo_root / path
    if repo_candidate.exists():
        return repo_candidate
    base_candidate = base_dir / path
    if base_candidate.exists():
        return base_candidate
    return repo_candidate


def _bbox_list(value: Any) -> List[float]:
    arr = np.asarray(value, dtype=np.float32)
    return [float(v) for v in arr.tolist()]


def _draw_box(image: np.ndarray, bbox: Sequence[float], label: str, color: Tuple[int, int, int]) -> None:
    x1, y1, x2, y2 = [int(round(float(v))) for v in bbox]
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
    if not label:
        return
    y_text = max(18, y1 - 6)
    cv2.putText(image, label, (x1, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)


def _with_banner(image: np.ndarray, lines: Sequence[str]) -> np.ndarray:
    line_height = 28
    padding = 14
    banner_h = padding * 2 + line_height * len(lines)
    canvas = cv2.copyMakeBorder(
        image,
        banner_h,
        0,
        0,
        0,
        borderType=cv2.BORDER_CONSTANT,
        value=(24, 24, 24),
    )
    y = padding + 20
    for line in lines:
        cv2.putText(canvas, line, (padding, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
        y += line_height
    return canvas


def _open_video(path: Path) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {path}")
    return cap


def _read_frame(cap: cv2.VideoCapture, frame_index: int, video_path: Path) -> np.ndarray:
    ok = cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
    if not ok:
        raise ValueError(f"Could not seek frame {frame_index} in {video_path}")
    ok, frame = cap.read()
    if not ok or frame is None:
        raise ValueError(f"Could not read frame {frame_index} in {video_path}")
    return frame


def _prediction_id(prediction: Dict[str, Any]) -> int:
    return _safe_int(prediction.get("local_track_id"), -1)


def _visible_gt_players(frame: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [
        player
        for player in frame.get("players", [])
        if str(player.get("visibility")) == "visible" and not bool(player.get("ignore", False))
    ]


def _nearest_gt_iou(prediction: Dict[str, Any], gt_players: Sequence[Dict[str, Any]]) -> float:
    if not gt_players:
        return 0.0
    pred_bbox = np.asarray(prediction["bbox_xyxy"], dtype=np.float32)
    best = 0.0
    for gt in gt_players:
        gt_bbox = np.asarray(gt["bbox_xyxy"], dtype=np.float32)
        x1 = max(float(pred_bbox[0]), float(gt_bbox[0]))
        y1 = max(float(pred_bbox[1]), float(gt_bbox[1]))
        x2 = min(float(pred_bbox[2]), float(gt_bbox[2]))
        y2 = min(float(pred_bbox[3]), float(gt_bbox[3]))
        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        pred_area = max(0.0, float(pred_bbox[2] - pred_bbox[0])) * max(0.0, float(pred_bbox[3] - pred_bbox[1]))
        gt_area = max(0.0, float(gt_bbox[2] - gt_bbox[0])) * max(0.0, float(gt_bbox[3] - gt_bbox[1]))
        union = pred_area + gt_area - inter
        best = max(best, float(inter / union) if union > 0 else 0.0)
    return best


def _frame_review_rows(
    *,
    detections_json: Path,
    gt_json: Path,
    iou_threshold: float,
    score_min: Optional[float],
    ignore_overlap_threshold: float,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    detections_by_frame, video_meta = _load_detection_frames(detections_json, score_min=score_min)
    gt_frames, gt_metadata = _load_gt_frames(gt_json)
    labeled_frames = [
        frame
        for frame in sorted(gt_frames.values(), key=lambda row: int(row["frame_index"]))
        if str(frame.get("status")) == "labeled"
    ]

    frame_rows: List[Dict[str, Any]] = []
    false_positive_rows: List[Dict[str, Any]] = []
    miss_rows: List[Dict[str, Any]] = []
    id_switch_rows: List[Dict[str, Any]] = []
    last_pred_by_gt: Dict[str, int] = {}

    for frame in labeled_frames:
        frame_index = int(frame["frame_index"])
        gt_players = _visible_gt_players(frame)
        predictions = list(detections_by_frame.get(frame_index, []))
        predictions, ignored_count = _filter_ignored_predictions(
            predictions,
            list(frame.get("ignore_regions_xyxy", [])),
            ignore_overlap_threshold=float(ignore_overlap_threshold),
        )
        matches, missed, false_positives = _match_frame(
            gt_players,
            predictions,
            iou_threshold=float(iou_threshold),
            prediction_id_field="local_track_id",
        )
        frame_switches = 0
        for match in matches:
            gt_id = str(match["gt_id"])
            pred_id = _safe_int(match.get("pred_track_id"), -1)
            if pred_id >= 0:
                previous = last_pred_by_gt.get(gt_id)
                if previous is not None and previous != pred_id:
                    frame_switches += 1
                    id_switch_rows.append(
                        {
                            "frame_index": frame_index,
                            "gt_id": gt_id,
                            "previous_pred_track_id": int(previous),
                            "new_pred_track_id": int(pred_id),
                            "iou": float(match.get("iou", 0.0)),
                            "score": float(match.get("score", 0.0)),
                        }
                    )
                last_pred_by_gt[gt_id] = pred_id

        for pred in false_positives:
            false_positive_rows.append(
                {
                    "frame_index": frame_index,
                    "pred_track_id": _prediction_id(pred),
                    "score": _safe_float(pred.get("score"), 0.0),
                    "bbox_xyxy": _bbox_list(pred["bbox_xyxy"]),
                    "nearest_gt_iou": _nearest_gt_iou(pred, gt_players),
                }
            )

        for player in missed:
            miss_rows.append(
                {
                    "frame_index": frame_index,
                    "gt_id": str(player.get("gt_id", "")),
                    "bbox_xyxy": _bbox_list(player["bbox_xyxy"]),
                }
            )

        frame_rows.append(
            {
                "frame_index": frame_index,
                "visible_gt_count": int(len(gt_players)),
                "prediction_count": int(len(predictions)),
                "true_positive_count": int(len(matches)),
                "false_positive_count": int(len(false_positives)),
                "false_negative_count": int(len(missed)),
                "id_switch_count": int(frame_switches),
                "ignored_prediction_count": int(ignored_count),
            }
        )

    metadata = {
        "video_meta": video_meta,
        "gt_metadata": gt_metadata,
        "labeled_frame_count": int(len(labeled_frames)),
    }
    return frame_rows, false_positive_rows, miss_rows, id_switch_rows, metadata


def _write_csv(path: Path, rows: Sequence[Dict[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(row.get(key)) if key == "bbox_xyxy" else row.get(key)
                    for key in fieldnames
                }
            )


def _resolve_video_path(
    *,
    clip: Dict[str, Any],
    metadata: Dict[str, Any],
    repo_root: Path,
    manifest_dir: Path,
) -> Path:
    video_meta = metadata.get("video_meta", {})
    gt_metadata = metadata.get("gt_metadata", {})
    candidates = [clip.get("video"), gt_metadata.get("video")]
    if isinstance(video_meta, dict):
        candidates.extend([video_meta.get("source_path"), video_meta.get("input_video"), video_meta.get("video_path")])
    for candidate in candidates:
        if not str(candidate or "").strip():
            continue
        path = _resolve_path(candidate, repo_root=repo_root, base_dir=manifest_dir)
        if path.is_file():
            return path
    return Path("")


def _render_review_frames(
    *,
    clip_id: str,
    video_path: Path,
    gt_json: Path,
    detections_json: Path,
    out_dir: Path,
    selected_frame_indices: Sequence[int],
    iou_threshold: float,
    score_min: Optional[float],
    ignore_overlap_threshold: float,
) -> List[Dict[str, Any]]:
    if not selected_frame_indices:
        return []
    if not video_path.is_file():
        return []

    detections_by_frame, _video_meta = _load_detection_frames(detections_json, score_min=score_min)
    gt_frames, _gt_metadata = _load_gt_frames(gt_json)
    frames_dir = out_dir / "frames" / clip_id
    frames_dir.mkdir(parents=True, exist_ok=True)
    cap = _open_video(video_path)
    exported: List[Dict[str, Any]] = []
    try:
        for frame_index in selected_frame_indices:
            frame = gt_frames.get(int(frame_index))
            if frame is None or str(frame.get("status")) != "labeled":
                continue
            gt_players = _visible_gt_players(frame)
            predictions = list(detections_by_frame.get(int(frame_index), []))
            predictions, ignored_count = _filter_ignored_predictions(
                predictions,
                list(frame.get("ignore_regions_xyxy", [])),
                ignore_overlap_threshold=float(ignore_overlap_threshold),
            )
            matches, missed, false_positives = _match_frame(
                gt_players,
                predictions,
                iou_threshold=float(iou_threshold),
                prediction_id_field="local_track_id",
            )
            image = _read_frame(cap, int(frame_index), video_path)
            for player in gt_players:
                _draw_box(image, _bbox_list(player["bbox_xyxy"]), f"GT {player['gt_id']}", (255, 170, 0))
            for match in matches:
                pred_id = _safe_int(match.get("pred_track_id"), -1)
                pred_bbox = next(
                    (
                        pred["bbox_xyxy"]
                        for pred in predictions
                        if _prediction_id(pred) == pred_id
                        and int(pred.get("frame_index", frame_index)) == int(frame_index)
                    ),
                    None,
                )
                if pred_bbox is not None:
                    label = f"TP L{pred_id}->{match['gt_id']} {float(match['iou']):.2f}"
                    _draw_box(image, _bbox_list(pred_bbox), label, (80, 220, 80))
            for pred in false_positives:
                label = f"FP L{_prediction_id(pred)} {float(pred.get('score', 0.0)):.2f}"
                _draw_box(image, _bbox_list(pred["bbox_xyxy"]), label, (60, 60, 255))
            for player in missed:
                _draw_box(image, _bbox_list(player["bbox_xyxy"]), f"MISS {player['gt_id']}", (0, 220, 255))
            banner = _with_banner(
                image,
                [
                    f"{clip_id} frame {frame_index}",
                    (
                        f"gt={len(gt_players)} pred={len(predictions)} tp={len(matches)} "
                        f"fp={len(false_positives)} fn={len(missed)} ignored={ignored_count}"
                    ),
                ],
            )
            image_path = frames_dir / f"f{int(frame_index):06d}_review.jpg"
            if not cv2.imwrite(str(image_path), banner, [int(cv2.IMWRITE_JPEG_QUALITY), 94]):
                raise IOError(f"Could not write review frame: {image_path}")
            exported.append({"frame_index": int(frame_index), "image_path": str(image_path)})
    finally:
        cap.release()
    return exported


def export_clip_failure_review(
    *,
    clip: Dict[str, Any],
    out_dir: Path,
    repo_root: Path,
    manifest_dir: Path,
    iou_threshold: float = 0.5,
    score_min: Optional[float] = None,
    ignore_overlap_threshold: float = 0.5,
    top_frames: int = 12,
) -> Dict[str, Any]:
    clip_id = str(clip.get("clip_id", "unknown"))
    detections_json = _resolve_path(clip.get("detections_json"), repo_root=repo_root, base_dir=manifest_dir)
    gt_json = _resolve_path(clip.get("gt_json"), repo_root=repo_root, base_dir=manifest_dir)
    if not detections_json.exists():
        return {"clip_id": clip_id, "status": "missing_detections_json", "detections_json": str(detections_json)}
    if not gt_json.exists():
        return {"clip_id": clip_id, "status": "missing_gt_json", "gt_json": str(gt_json)}

    frame_rows, fp_rows, miss_rows, switch_rows, metadata = _frame_review_rows(
        detections_json=detections_json,
        gt_json=gt_json,
        iou_threshold=iou_threshold,
        score_min=score_min,
        ignore_overlap_threshold=ignore_overlap_threshold,
    )
    clip_dir = out_dir / "clips" / clip_id
    clip_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(
        clip_dir / "frames.csv",
        frame_rows,
        [
            "frame_index",
            "visible_gt_count",
            "prediction_count",
            "true_positive_count",
            "false_positive_count",
            "false_negative_count",
            "id_switch_count",
            "ignored_prediction_count",
        ],
    )
    _write_csv(
        clip_dir / "false_positives.csv",
        fp_rows,
        ["frame_index", "pred_track_id", "score", "bbox_xyxy", "nearest_gt_iou"],
    )
    _write_csv(clip_dir / "misses.csv", miss_rows, ["frame_index", "gt_id", "bbox_xyxy"])
    _write_csv(
        clip_dir / "id_switches.csv",
        switch_rows,
        ["frame_index", "gt_id", "previous_pred_track_id", "new_pred_track_id", "iou", "score"],
    )

    top_fp_frames = sorted(frame_rows, key=lambda row: (-int(row["false_positive_count"]), int(row["frame_index"])))
    top_fn_frames = sorted(frame_rows, key=lambda row: (-int(row["false_negative_count"]), int(row["frame_index"])))
    top_switch_frames = sorted(frame_rows, key=lambda row: (-int(row["id_switch_count"]), int(row["frame_index"])))
    selected_frames: List[int] = []
    selected_frame_set = set()
    candidate_groups = (top_fp_frames, top_fn_frames, top_switch_frames)
    group_offsets = [0 for _ in candidate_groups]
    max_review_frames = max(0, int(top_frames))
    while len(selected_frames) < max_review_frames:
        added = False
        for group_index, rows in enumerate(candidate_groups):
            while group_offsets[group_index] < len(rows):
                row = rows[group_offsets[group_index]]
                group_offsets[group_index] += 1
                frame_index = int(row["frame_index"])
                if frame_index in selected_frame_set:
                    continue
                if (
                    int(row["false_positive_count"]) > 0
                    or int(row["false_negative_count"]) > 0
                    or int(row["id_switch_count"]) > 0
                ):
                    selected_frames.append(frame_index)
                    selected_frame_set.add(frame_index)
                    added = True
                    break
            if len(selected_frames) >= max_review_frames:
                break
        if not added:
            break

    video_path = _resolve_video_path(clip=clip, metadata=metadata, repo_root=repo_root, manifest_dir=manifest_dir)
    review_frames = _render_review_frames(
        clip_id=clip_id,
        video_path=video_path,
        gt_json=gt_json,
        detections_json=detections_json,
        out_dir=out_dir,
        selected_frame_indices=selected_frames,
        iou_threshold=iou_threshold,
        score_min=score_min,
        ignore_overlap_threshold=ignore_overlap_threshold,
    )
    summary = {
        "clip_id": clip_id,
        "status": "reviewed",
        "detections_json": str(detections_json),
        "gt_json": str(gt_json),
        "video_path": str(video_path),
        "labeled_frame_count": int(metadata["labeled_frame_count"]),
        "total_false_positives": int(len(fp_rows)),
        "total_false_negatives": int(len(miss_rows)),
        "total_id_switches": int(len(switch_rows)),
        "top_false_positive_frames": top_fp_frames[:10],
        "top_miss_frames": top_fn_frames[:10],
        "top_id_switch_frames": top_switch_frames[:10],
        "csv_paths": {
            "frames": str(clip_dir / "frames.csv"),
            "false_positives": str(clip_dir / "false_positives.csv"),
            "misses": str(clip_dir / "misses.csv"),
            "id_switches": str(clip_dir / "id_switches.csv"),
        },
        "review_frames": review_frames,
    }
    (clip_dir / "failure_review_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def export_pack_failure_review(
    *,
    manifest_json: Path,
    out_dir: Path,
    repo_root: Path,
    iou_threshold: float = 0.5,
    score_min: Optional[float] = None,
    ignore_overlap_threshold: float = 0.5,
    top_frames: int = 12,
) -> Dict[str, Any]:
    manifest = _load_manifest(manifest_json)
    manifest_dir = manifest_json.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    clip_summaries = [
        export_clip_failure_review(
            clip=clip,
            out_dir=out_dir,
            repo_root=repo_root,
            manifest_dir=manifest_dir,
            iou_threshold=iou_threshold,
            score_min=score_min,
            ignore_overlap_threshold=ignore_overlap_threshold,
            top_frames=top_frames,
        )
        for clip in manifest.get("clips", [])
        if isinstance(clip, dict)
    ]
    reviewed = [clip for clip in clip_summaries if clip.get("status") == "reviewed"]
    summary = {
        "manifest_json": str(manifest_json),
        "benchmark_set": str(manifest.get("benchmark_set", "")),
        "candidate_id": str(manifest.get("candidate_id", "")),
        "out_dir": str(out_dir),
        "clip_count_total": int(len(clip_summaries)),
        "reviewed_clip_count": int(len(reviewed)),
        "total_false_positives": int(sum(int(clip["total_false_positives"]) for clip in reviewed)),
        "total_false_negatives": int(sum(int(clip["total_false_negatives"]) for clip in reviewed)),
        "total_id_switches": int(sum(int(clip["total_id_switches"]) for clip in reviewed)),
        "clips": clip_summaries,
    }
    (out_dir / "failure_review_pack_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _load_manifest(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload.get("clips"), list):
        raise ValueError(f"Manifest must contain a clips list: {path}")
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export player-tracking failure review artifacts.")
    parser.add_argument("--manifest-json", type=Path, required=True, help="Player GT pack manifest JSON path.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Failure review output directory.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd(), help="Repo root for resolving relative paths.")
    parser.add_argument("--iou-threshold", type=float, default=0.5, help="IoU threshold for GT/pred matching.")
    parser.add_argument("--score-min", type=float, default=None, help="Optional prediction score floor.")
    parser.add_argument(
        "--ignore-overlap-threshold",
        type=float,
        default=0.5,
        help="IoU threshold for suppressing predictions inside ignore regions.",
    )
    parser.add_argument("--top-frames", type=int, default=12, help="Maximum annotated review frames per clip.")
    return parser


def _print_summary(summary: Dict[str, Any]) -> None:
    print("== Player Tracking Failure Review ==")
    print(
        f"clips={summary['reviewed_clip_count']}/{summary['clip_count_total']} "
        f"fp={summary['total_false_positives']} "
        f"fn={summary['total_false_negatives']} "
        f"id_switches={summary['total_id_switches']}"
    )
    for clip in summary["clips"]:
        if clip.get("status") != "reviewed":
            print(f"{clip.get('clip_id')}: {clip.get('status')}")
            continue
        top_fp = clip["top_false_positive_frames"][0] if clip["top_false_positive_frames"] else {}
        top_fn = clip["top_miss_frames"][0] if clip["top_miss_frames"] else {}
        print(
            f"{clip['clip_id']}: fp={clip['total_false_positives']} "
            f"fn={clip['total_false_negatives']} "
            f"id_switches={clip['total_id_switches']} "
            f"top_fp_frame={top_fp.get('frame_index')}:{top_fp.get('false_positive_count')} "
            f"top_fn_frame={top_fn.get('frame_index')}:{top_fn.get('false_negative_count')}"
        )
    print(f"Saved summary: {Path(summary['out_dir']) / 'failure_review_pack_summary.json'}")


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.manifest_json.exists():
        raise FileNotFoundError(f"Manifest JSON not found: {args.manifest_json}")
    summary = export_pack_failure_review(
        manifest_json=args.manifest_json,
        out_dir=args.out_dir,
        repo_root=args.repo_root,
        iou_threshold=float(args.iou_threshold),
        score_min=args.score_min,
        ignore_overlap_threshold=float(args.ignore_overlap_threshold),
        top_frames=int(args.top_frames),
    )
    _print_summary(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
