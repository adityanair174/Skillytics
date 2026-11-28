from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

EVALUATED_VISIBILITY_STATES = {"visible", "occluded", "out_of_frame"}
PLACEHOLDER_VISIBILITY_STATES = {"todo"}
SUPPORTED_VISIBILITY_STATES = EVALUATED_VISIBILITY_STATES | PLACEHOLDER_VISIBILITY_STATES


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


def _stats(values: Iterable[float]) -> Dict[str, float]:
    seq = sorted(float(v) for v in values)
    if not seq:
        return {
            "count": 0,
            "mean": 0.0,
            "median": 0.0,
            "min": 0.0,
            "max": 0.0,
            "p10": 0.0,
            "p90": 0.0,
        }

    n = len(seq)

    def pct(p: float) -> float:
        idx = int(round((n - 1) * p))
        idx = max(0, min(n - 1, idx))
        return float(seq[idx])

    return {
        "count": int(n),
        "mean": float(sum(seq) / n),
        "median": float(median(seq)),
        "min": float(seq[0]),
        "max": float(seq[-1]),
        "p10": pct(0.10),
        "p90": pct(0.90),
    }


def _bbox_xywh_to_xyxy(bbox_xywh: List[float]) -> np.ndarray:
    x, y, w, h = [float(v) for v in bbox_xywh]
    return np.asarray([x, y, x + max(0.0, w), y + max(0.0, h)], dtype=np.float32)


def _iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    ax1, ay1, ax2, ay2 = [float(v) for v in a]
    bx1, by1, bx2, by2 = [float(v) for v in b]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _centre_xy(box_xyxy: np.ndarray) -> np.ndarray:
    return np.asarray([(box_xyxy[0] + box_xyxy[2]) * 0.5, (box_xyxy[1] + box_xyxy[3]) * 0.5], dtype=np.float64)


def _ball_width_px(gt_box_xyxy: np.ndarray) -> float:
    """A labelled ball's size in pixels: the mean of its box's width and height."""
    return max(1e-6, 0.5 * (float(gt_box_xyxy[2] - gt_box_xyxy[0]) + float(gt_box_xyxy[3] - gt_box_xyxy[1])))


def _consecutive_run_lengths(indices: List[int]) -> List[int]:
    if not indices:
        return []
    out: List[int] = []
    run = 1
    prev = int(indices[0])
    for idx in indices[1:]:
        idx = int(idx)
        if idx == prev + 1:
            run += 1
        else:
            out.append(int(run))
            run = 1
        prev = idx
    out.append(int(run))
    return out


def _consecutive_windows(indices: List[int], fps: float) -> List[Dict[str, Any]]:
    if not indices:
        return []
    windows: List[Dict[str, Any]] = []
    run_start = int(indices[0])
    run_end = int(indices[0])
    for raw_idx in indices[1:]:
        idx = int(raw_idx)
        if idx == run_end + 1:
            run_end = idx
            continue
        length = run_end - run_start + 1
        windows.append(
            {
                "start_frame_index": int(run_start),
                "end_frame_index": int(run_end),
                "length_labeled_frames": int(length),
                "start_sec": float(run_start / fps) if fps > 0 else 0.0,
                "end_sec": float(run_end / fps) if fps > 0 else 0.0,
                "duration_sec": float(length / fps) if fps > 0 else 0.0,
            }
        )
        run_start = idx
        run_end = idx

    length = run_end - run_start + 1
    windows.append(
        {
            "start_frame_index": int(run_start),
            "end_frame_index": int(run_end),
            "length_labeled_frames": int(length),
            "start_sec": float(run_start / fps) if fps > 0 else 0.0,
            "end_sec": float(run_end / fps) if fps > 0 else 0.0,
            "duration_sec": float(length / fps) if fps > 0 else 0.0,
        }
    )
    windows.sort(
        key=lambda row: (
            -int(row["length_labeled_frames"]),
            int(row["start_frame_index"]),
        )
    )
    return windows


def _load_tracker_frames(coco_json: Path) -> Tuple[List[Dict[str, Any]], Dict[int, Dict[str, Any]]]:
    with coco_json.open("r", encoding="utf-8") as f:
        coco = json.load(f)

    images = sorted(
        coco.get("images", []),
        key=lambda im: (_safe_int(im.get("frame_index"), _safe_int(im.get("id"), 0)), _safe_int(im.get("id"), 0)),
    )
    image_id_to_frame_index = {
        _safe_int(im.get("id")): _safe_int(im.get("frame_index"), _safe_int(im.get("id"), 0) - 1) for im in images
    }

    best_by_frame: Dict[int, Dict[str, Any]] = {}
    for ann in coco.get("annotations", []):
        image_id = _safe_int(ann.get("image_id"), -1)
        if image_id not in image_id_to_frame_index:
            continue
        frame_index = image_id_to_frame_index[image_id]
        current = best_by_frame.get(frame_index)
        if current is not None and _safe_float(current.get("score")) >= _safe_float(ann.get("score")):
            continue
        best_by_frame[frame_index] = {
            "frame_index": int(frame_index),
            "score": _safe_float(ann.get("score"), 0.0),
            "source": str(ann.get("source", "unknown")),
            "mode": str(ann.get("mode", "unknown")),
            "search_mode": str(ann.get("search_mode", "unknown")),
            "search_scope": str(ann.get("search_scope", "unknown")),
            "track_id": _safe_int(ann.get("track_id"), -1),
            "bbox_xyxy": _bbox_xywh_to_xyxy(list(ann.get("bbox", [0.0, 0.0, 0.0, 0.0]))),
        }

    return images, best_by_frame


def _load_gt_frames(gt_json: Path) -> Tuple[Dict[int, Dict[str, Any]], Dict[str, Any]]:
    with gt_json.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    frames_payload = payload.get("frames")
    if not isinstance(frames_payload, list):
        raise ValueError(f"GT JSON must contain a 'frames' list: {gt_json}")

    gt_frames: Dict[int, Dict[str, Any]] = {}
    for item in frames_payload:
        if not isinstance(item, dict):
            raise ValueError(f"GT frame entry must be an object: {item!r}")
        frame_index = _safe_int(item.get("frame_index"), -1)
        if frame_index < 0:
            raise ValueError(f"GT frame entry missing valid frame_index: {item!r}")
        if frame_index in gt_frames:
            raise ValueError(f"Duplicate GT label for frame_index={frame_index}")
        visibility = str(item.get("visibility", "")).strip().lower()
        if visibility not in SUPPORTED_VISIBILITY_STATES:
            raise ValueError(
                f"Invalid visibility '{visibility}' for frame_index={frame_index}. "
                f"Expected one of: {', '.join(sorted(SUPPORTED_VISIBILITY_STATES))}"
            )
        bbox_xyxy = None
        if item.get("bbox_xyxy") is not None:
            bbox = np.asarray(item["bbox_xyxy"], dtype=np.float32)
            if bbox.shape != (4,):
                raise ValueError(f"bbox_xyxy must have 4 values for frame_index={frame_index}")
            bbox_xyxy = bbox
        gt_frames[frame_index] = {
            "frame_index": int(frame_index),
            "visibility": visibility,
            "bbox_xyxy": bbox_xyxy,
            "notes": str(item.get("notes", "")),
        }

    metadata = {key: value for key, value in payload.items() if key != "frames"}
    return gt_frames, metadata


def evaluate_run(meta_json: Path, coco_json: Path, gt_json: Path) -> Dict[str, Any]:
    with meta_json.open("r", encoding="utf-8") as f:
        meta = json.load(f)

    images, tracker_by_frame = _load_tracker_frames(coco_json)
    gt_frames, gt_metadata = _load_gt_frames(gt_json)

    ordered_gt_frames = sorted(gt_frames.values(), key=lambda row: int(row["frame_index"]))
    labeled_gt_frames = [row for row in ordered_gt_frames if str(row["visibility"]) in EVALUATED_VISIBILITY_STATES]
    ordered_frame_indices = [int(row["frame_index"]) for row in labeled_gt_frames]
    visibility_counts = Counter(str(row["visibility"]) for row in labeled_gt_frames)
    todo_count = int(sum(1 for row in ordered_gt_frames if str(row["visibility"]) in PLACEHOLDER_VISIBILITY_STATES))

    visible_hit_indices: List[int] = []
    visible_miss_indices: List[int] = []
    occluded_fp_indices: List[int] = []
    out_of_frame_fp_indices: List[int] = []
    ious: List[float] = []
    # Where the reported ball is against the labelled one, on the boxed frames: IoU punishes a box
    # one or two pixels off a 4-px ball, and "found" alone does not check the position at all.
    centre_errors_px: List[float] = []
    centre_errors_bw: List[float] = []
    visible_hit_source_counts: Counter[str] = Counter()
    visible_hit_search_scope_counts: Counter[str] = Counter()

    for row in labeled_gt_frames:
        frame_index = int(row["frame_index"])
        visibility = str(row["visibility"])
        tracker = tracker_by_frame.get(frame_index)

        if visibility == "visible":
            if tracker is None:
                visible_miss_indices.append(frame_index)
                continue
            visible_hit_indices.append(frame_index)
            visible_hit_source_counts[str(tracker.get("source", "unknown"))] += 1
            visible_hit_search_scope_counts[str(tracker.get("search_scope", "unknown"))] += 1
            if row["bbox_xyxy"] is not None:
                gt_box = np.asarray(row["bbox_xyxy"], dtype=np.float32)
                ious.append(_iou_xyxy(gt_box, tracker["bbox_xyxy"]))
                error_px = float(np.linalg.norm(_centre_xy(tracker["bbox_xyxy"]) - _centre_xy(gt_box)))
                centre_errors_px.append(error_px)
                centre_errors_bw.append(error_px / _ball_width_px(gt_box))
            continue

        if tracker is None:
            continue
        if visibility == "occluded":
            occluded_fp_indices.append(frame_index)
        else:
            out_of_frame_fp_indices.append(frame_index)

    non_visible_fp_indices = sorted(occluded_fp_indices + out_of_frame_fp_indices)
    visible_run_hits = _consecutive_run_lengths(visible_hit_indices)
    visible_run_misses = _consecutive_run_lengths(visible_miss_indices)
    visible_hit_windows = _consecutive_windows(visible_hit_indices, fps=1.0)
    visible_miss_windows = _consecutive_windows(visible_miss_indices, fps=1.0)
    non_visible_fp_windows = _consecutive_windows(non_visible_fp_indices, fps=1.0)

    labeled_frame_count = len(labeled_gt_frames)
    visible_count = int(visibility_counts.get("visible", 0))
    non_visible_count = int(visibility_counts.get("occluded", 0) + visibility_counts.get("out_of_frame", 0))
    visible_hits = len(visible_hit_indices)
    visible_misses = len(visible_miss_indices)
    non_visible_fp_count = len(non_visible_fp_indices)

    frame_count = len(images)
    fps = _safe_float(meta.get("fps"), _safe_float(gt_metadata.get("fps"), 30.0))
    for window in visible_hit_windows:
        window["start_sec"] = float(window["start_frame_index"] / fps) if fps > 0 else 0.0
        window["end_sec"] = float(window["end_frame_index"] / fps) if fps > 0 else 0.0
        window["duration_sec"] = float(window["length_labeled_frames"] / fps) if fps > 0 else 0.0
    for window in visible_miss_windows:
        window["start_sec"] = float(window["start_frame_index"] / fps) if fps > 0 else 0.0
        window["end_sec"] = float(window["end_frame_index"] / fps) if fps > 0 else 0.0
        window["duration_sec"] = float(window["length_labeled_frames"] / fps) if fps > 0 else 0.0
    for window in non_visible_fp_windows:
        window["start_sec"] = float(window["start_frame_index"] / fps) if fps > 0 else 0.0
        window["end_sec"] = float(window["end_frame_index"] / fps) if fps > 0 else 0.0
        window["duration_sec"] = float(window["length_labeled_frames"] / fps) if fps > 0 else 0.0
    report = {
        "meta_json": str(meta_json),
        "coco_json": str(coco_json),
        "gt_json": str(gt_json),
        "tracker_info": {
            "processed_frame_count": int(frame_count),
            "fps": float(fps),
        },
        "gt_info": {
            "frame_entry_count_total": int(len(ordered_gt_frames)),
            "labeled_frame_count": int(labeled_frame_count),
            "todo_frame_count": int(todo_count),
            "labeled_frame_span": {
                "start_frame_index": int(min(ordered_frame_indices) if ordered_frame_indices else 0),
                "end_frame_index": int(max(ordered_frame_indices) if ordered_frame_indices else 0),
            },
            "visibility_counts": dict(visibility_counts),
            "metadata": gt_metadata,
        },
        "visible_frame_metrics": {
            "visible_labeled_frames": int(visible_count),
            "visible_hits": int(visible_hits),
            "visible_misses": int(visible_misses),
            "visible_recall": float(visible_hits / visible_count) if visible_count else 0.0,
            "visible_hit_source_counts": dict(visible_hit_source_counts),
            "visible_hit_search_scope_counts": dict(visible_hit_search_scope_counts),
            "longest_visible_hit_streak_labeled_frames": int(max(visible_run_hits) if visible_run_hits else 0),
            "longest_visible_hit_streak_sec": float((max(visible_run_hits) / fps) if visible_run_hits else 0.0),
            "longest_visible_miss_streak_labeled_frames": int(max(visible_run_misses) if visible_run_misses else 0),
            "longest_visible_miss_streak_sec": float((max(visible_run_misses) / fps) if visible_run_misses else 0.0),
            "visible_miss_frame_indices_head": visible_miss_indices[:20],
            "visible_hit_windows_head": visible_hit_windows[:10],
            "visible_miss_windows_head": visible_miss_windows[:10],
        },
        "non_visible_frame_metrics": {
            "non_visible_labeled_frames": int(non_visible_count),
            "non_visible_false_positive_frames": int(non_visible_fp_count),
            "non_visible_false_positive_rate": float(non_visible_fp_count / non_visible_count)
            if non_visible_count
            else 0.0,
            "occluded_false_positive_frames": int(len(occluded_fp_indices)),
            "out_of_frame_false_positive_frames": int(len(out_of_frame_fp_indices)),
            "false_positive_frame_indices_head": non_visible_fp_indices[:20],
            "false_positive_windows_head": non_visible_fp_windows[:10],
        },
        "bbox_metrics": {
            "visible_frames_with_gt_bbox": int(
                sum(1 for row in labeled_gt_frames if row["visibility"] == "visible" and row["bbox_xyxy"] is not None)
            ),
            "visible_hits_with_gt_bbox": int(len(ious)),
            "iou_stats": _stats(ious),
            "iou_at_0_25_count": int(sum(1 for score in ious if score >= 0.25)),
            "iou_at_0_50_count": int(sum(1 for score in ious if score >= 0.50)),
            "centre_error_px_stats": _stats(centre_errors_px),
            "centre_error_ball_widths_stats": _stats(centre_errors_bw),
            "centre_errors_ball_widths": [round(error, 4) for error in centre_errors_bw],
            "centre_within_1_ball_width_count": int(sum(1 for error in centre_errors_bw if error <= 1.0)),
            "centre_within_2_ball_widths_count": int(sum(1 for error in centre_errors_bw if error <= 2.0)),
            "centre_beyond_5_ball_widths_count": int(sum(1 for error in centre_errors_bw if error > 5.0)),
        },
        "manager_stats": dict(meta.get("manager_stats", {})),
        "config": dict(meta.get("config", {})),
        "notes": {
            "streak_metrics_use_only_consecutive_labeled_frames": True,
        },
    }
    return report


def _print_report(report: Dict[str, Any]) -> None:
    gt_info = report["gt_info"]
    visible = report["visible_frame_metrics"]
    non_visible = report["non_visible_frame_metrics"]
    bbox = report["bbox_metrics"]

    print("== BallTrackV2 GT Eval ==")
    print(
        f"labeled_frames={gt_info['labeled_frame_count']} "
        f"visible={gt_info['visibility_counts'].get('visible', 0)} "
        f"occluded={gt_info['visibility_counts'].get('occluded', 0)} "
        f"out_of_frame={gt_info['visibility_counts'].get('out_of_frame', 0)}"
    )
    print(
        f"visible_recall={visible['visible_recall']:.3f} "
        f"visible_hits={visible['visible_hits']} "
        f"visible_misses={visible['visible_misses']}"
    )
    print(
        f"longest_visible_hit_streak={visible['longest_visible_hit_streak_labeled_frames']}f "
        f"longest_visible_miss_streak={visible['longest_visible_miss_streak_labeled_frames']}f"
    )
    print(
        f"non_visible_fp_frames={non_visible['non_visible_false_positive_frames']} "
        f"occluded_fp={non_visible['occluded_false_positive_frames']} "
        f"out_of_frame_fp={non_visible['out_of_frame_false_positive_frames']}"
    )
    if int(bbox["visible_hits_with_gt_bbox"]) > 0:
        print(
            f"bbox_iou_mean={bbox['iou_stats']['mean']:.3f} "
            f"iou@0.25={bbox['iou_at_0_25_count']} "
            f"iou@0.50={bbox['iou_at_0_50_count']}"
        )
        print(
            f"centre_error_median={bbox['centre_error_px_stats']['median']:.1f}px "
            f"({bbox['centre_error_ball_widths_stats']['median']:.2f} ball widths) "
            f"within_1bw={bbox['centre_within_1_ball_width_count']} "
            f"within_2bw={bbox['centre_within_2_ball_widths_count']} "
            f"beyond_5bw={bbox['centre_beyond_5_ball_widths_count']}"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate BallTrackV2 outputs against lightweight frame-level GT labels."
    )
    parser.add_argument("--meta-json", type=Path, required=True, help="detections_meta_*.json path.")
    parser.add_argument("--coco-json", type=Path, required=True, help="detections_coco_*.json path.")
    parser.add_argument("--gt-json", type=Path, required=True, help="Frame-level GT labels JSON path.")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional report output path.")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.meta_json.exists():
        raise FileNotFoundError(f"Meta JSON not found: {args.meta_json}")
    if not args.coco_json.exists():
        raise FileNotFoundError(f"COCO JSON not found: {args.coco_json}")
    if not args.gt_json.exists():
        raise FileNotFoundError(f"GT JSON not found: {args.gt_json}")

    report = evaluate_run(args.meta_json, args.coco_json, args.gt_json)
    _print_report(report)

    out_json = args.out_json or args.coco_json.with_suffix(".gt_eval_report.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved report: {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
