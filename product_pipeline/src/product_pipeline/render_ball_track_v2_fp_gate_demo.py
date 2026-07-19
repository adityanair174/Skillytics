from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from product_pipeline.evaluate_ball_track_v2_gt import _load_gt_frames, _load_tracker_frames, _safe_float


def _bbox_center(bbox_xyxy: List[float]) -> Tuple[float, float]:
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    return (0.5 * (x1 + x2), 0.5 * (y1 + y2))


def _build_field_hull(
    gt_frames: Dict[int, Dict[str, Any]],
    tracker_by_frame: Dict[int, Dict[str, Any]],
    margin_px: float = 48.0,
) -> Optional[np.ndarray]:
    points: List[List[float]] = []
    for frame_index, gt in gt_frames.items():
        if str(gt.get("visibility", "")).strip().lower() != "visible":
            continue
        bbox = gt.get("bbox_xyxy")
        if bbox is not None:
            cx, cy = _bbox_center([float(v) for v in bbox])
            points.append([cx, cy])
            continue
        tracker = tracker_by_frame.get(int(frame_index))
        if tracker is not None:
            points.append(list(_tracker_center(tracker)))
    if len(points) < 3:
        return None
    hull = cv2.convexHull(np.asarray(points, dtype=np.float32))
    if margin_px > 0:
        cx = float(np.mean(hull[:, 0, 0]))
        cy = float(np.mean(hull[:, 0, 1]))
        expanded = []
        for px, py in hull.reshape(-1, 2):
            vx, vy = float(px - cx), float(py - cy)
            norm = max(1e-6, float(np.hypot(vx, vy)))
            expanded.append([px + margin_px * vx / norm, py + margin_px * vy / norm])
        hull = cv2.convexHull(np.asarray(expanded, dtype=np.float32))
    return hull.reshape(-1, 2).astype(np.int32)


def _point_in_hull(point_xy: Tuple[float, float], hull: Optional[np.ndarray]) -> bool:
    if hull is None:
        return True
    return cv2.pointPolygonTest(hull, point_xy, False) >= 0


def _tracker_center(tracker: Dict[str, Any]) -> Tuple[float, float]:
    bbox = tracker.get("bbox_xyxy")
    if bbox is not None and len(list(bbox)) >= 4:
        return _bbox_center([float(v) for v in bbox])
    center = tracker.get("center_xy")
    if center:
        return float(center[0]), float(center[1])
    return 0.0, 0.0


def _predict_from_last_two(
    tracker_by_frame: Dict[int, Dict[str, Any]],
    frame_index: int,
    lookback: int = 12,
) -> Optional[Tuple[float, float]]:
    history: List[Tuple[int, Tuple[float, float]]] = []
    for idx in range(int(frame_index) - 1, max(-1, int(frame_index) - lookback - 1), -1):
        row = tracker_by_frame.get(idx)
        if row is None:
            continue
        history.append((idx, _tracker_center(row)))
        if len(history) >= 2:
            break
    if len(history) < 2:
        return None
    (f1, c1), (f0, c0) = history[1], history[0]
    dt = max(1, int(f0 - f1))
    velocity = ((c0[0] - c1[0]) / dt, (c0[1] - c1[1]) / dt)
    gap = max(1, int(frame_index - f0))
    return c0[0] + velocity[0] * gap, c0[1] + velocity[1] * gap


def _is_transient_fp(
    frame_index: int,
    tracker_by_frame: Dict[int, Dict[str, Any]],
    *,
    max_jump_px: float,
) -> bool:
    curr = tracker_by_frame.get(int(frame_index))
    if curr is None:
        return False
    center = _tracker_center(curr)
    prev = tracker_by_frame.get(int(frame_index) - 1)
    nxt = tracker_by_frame.get(int(frame_index) + 1)
    if prev is None and nxt is None:
        return True
    jumps: List[float] = []
    if prev is not None:
        jumps.append(float(np.hypot(center[0] - _tracker_center(prev)[0], center[1] - _tracker_center(prev)[1])))
    if nxt is not None:
        jumps.append(float(np.hypot(center[0] - _tracker_center(nxt)[0], center[1] - _tracker_center(nxt)[1])))
    predicted = _predict_from_last_two(tracker_by_frame, frame_index)
    if predicted is not None:
        jumps.append(float(np.hypot(center[0] - predicted[0], center[1] - predicted[1])))
    return bool(jumps) and min(jumps) > float(max_jump_px)


def classify_fp_frame(
    frame_index: int,
    gt_visibility: str,
    tracker: Optional[Dict[str, Any]],
    *,
    hull: Optional[np.ndarray],
    tracker_by_frame: Dict[int, Dict[str, Any]],
    max_jump_px: float,
) -> str:
    if tracker is None:
        return "none"
    visibility = str(gt_visibility).strip().lower()
    if visibility == "visible":
        return "visible_track"
    if visibility not in {"occluded", "out_of_frame"}:
        return "other"

    center = _tracker_center(tracker)
    if not _point_in_hull(center, hull):
        return "mask_kill"
    if _is_transient_fp(frame_index, tracker_by_frame, max_jump_px=max_jump_px):
        return "confirm_kill"
    return "keep"


def _gate_style(label: str) -> Tuple[Tuple[int, int, int], str]:
    if label == "mask_kill":
        return (0, 0, 255), "MASK-kill"
    if label == "confirm_kill":
        return (0, 140, 255), "CONF-kill"
    if label == "keep":
        return (0, 220, 0), "KEEP"
    if label == "visible_track":
        return (255, 220, 0), "track"
    return (180, 180, 180), label


def render_gate_demo(
    *,
    input_video: Path,
    gt_json: Path,
    coco_json: Path,
    out_video: Path,
    max_jump_px: float = 90.0,
    field_margin_px: float = 48.0,
) -> Dict[str, Any]:
    gt_frames, _ = _load_gt_frames(gt_json)
    _, tracker_by_frame = _load_tracker_frames(coco_json)
    hull = _build_field_hull(gt_frames, tracker_by_frame, margin_px=field_margin_px)

    cap = cv2.VideoCapture(str(input_video))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {input_video}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out_video.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(out_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    counts = {"mask_kill": 0, "confirm_kill": 0, "keep": 0, "visible_track": 0, "none": 0, "fp_total": 0}

    for frame_index in range(frame_count):
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        gt = gt_frames.get(frame_index, {})
        visibility = str(gt.get("visibility", "unknown"))
        tracker = tracker_by_frame.get(frame_index)
        label = classify_fp_frame(
            frame_index,
            visibility,
            tracker,
            hull=hull,
            tracker_by_frame=tracker_by_frame,
            max_jump_px=max_jump_px,
        )
        counts[label] = counts.get(label, 0) + 1
        if visibility in {"occluded", "out_of_frame"} and tracker is not None:
            counts["fp_total"] += 1

        if hull is not None:
            cv2.polylines(frame, [hull], True, (255, 255, 0), 2, lineType=cv2.LINE_AA)

        if tracker is not None:
            bbox = tracker.get("bbox_xyxy")
            color, tag = _gate_style(label)
            if bbox is not None and len(list(bbox)) >= 4:
                x1, y1, x2, y2 = [int(round(v)) for v in bbox]
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cx, cy = _bbox_center(list(bbox))
            else:
                cx, cy = _tracker_center(tracker)
                cv2.circle(frame, (int(round(cx)), int(round(cy))), 8, color, 2)
            if label in {"mask_kill", "confirm_kill", "keep"}:
                cv2.putText(frame, tag, (int(cx) + 10, int(cy) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

        cv2.putText(
            frame,
            f"f{frame_index} GT={visibility} cyan=field",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )
        writer.write(frame)

    cap.release()
    writer.release()

    summary = {
        "input_video": str(input_video),
        "gt_json": str(gt_json),
        "coco_json": str(coco_json),
        "out_video": str(out_video),
        "frame_count": frame_count,
        "field_hull_points": int(len(hull)) if hull is not None else 0,
        "counts": counts,
        "max_jump_px": float(max_jump_px),
        "field_margin_px": float(field_margin_px),
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render post-hoc FP gate demo video (field mask + continuity confirm) without changing tracker output."
    )
    parser.add_argument("--input-video", type=Path, required=True)
    parser.add_argument("--gt-json", type=Path, required=True)
    parser.add_argument("--coco-json", type=Path, required=True)
    parser.add_argument("--out-video", type=Path, required=True)
    parser.add_argument("--summary-json", type=Path, default=None)
    parser.add_argument("--max-jump-px", type=float, default=90.0)
    parser.add_argument("--field-margin-px", type=float, default=48.0)
    args = parser.parse_args()

    summary = render_gate_demo(
        input_video=args.input_video,
        gt_json=args.gt_json,
        coco_json=args.coco_json,
        out_video=args.out_video,
        max_jump_px=args.max_jump_px,
        field_margin_px=args.field_margin_px,
    )
    out_summary = args.summary_json or args.out_video.with_suffix(".summary.json")
    out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
