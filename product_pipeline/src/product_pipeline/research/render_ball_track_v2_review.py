from __future__ import annotations

import argparse
import json
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _load_annotations(coco_json: Path) -> dict[int, list[dict[str, Any]]]:
    payload = json.loads(coco_json.read_text(encoding="utf-8"))
    frame_by_image_id = {int(image["id"]): int(image["frame_index"]) for image in payload.get("images", [])}
    annotations_by_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ann in payload.get("annotations", []):
        frame_index = frame_by_image_id.get(int(ann["image_id"]))
        if frame_index is None:
            continue
        annotations_by_frame[frame_index].append(ann)
    return dict(annotations_by_frame)


def _load_gt_visibility(gt_json: Path | None) -> dict[int, str]:
    if gt_json is None or not gt_json.exists():
        return {}
    payload = json.loads(gt_json.read_text(encoding="utf-8"))
    frames = payload.get("frames", payload if isinstance(payload, list) else [])
    visibility: dict[int, str] = {}
    for frame in frames:
        if not isinstance(frame, dict) or "frame_index" not in frame:
            continue
        visibility[int(frame["frame_index"])] = str(frame.get("visibility", "unknown"))
    return visibility


def _xyxy_from_ann(ann: dict[str, Any]) -> tuple[int, int, int, int]:
    x, y, w, h = [float(v) for v in ann["bbox"]]
    return int(round(x)), int(round(y)), int(round(x + w)), int(round(y + h))


def _center_from_ann(ann: dict[str, Any]) -> tuple[float, float]:
    center = ann.get("center_xy")
    if center is not None:
        return float(center[0]), float(center[1])
    x, y, w, h = [float(v) for v in ann["bbox"]]
    return x + 0.5 * w, y + 0.5 * h


def _color_for_ann(ann: dict[str, Any], gt_visibility: str | None) -> tuple[int, int, int]:
    if gt_visibility in {"occluded", "out_of_frame"}:
        return (0, 0, 255)
    if ann.get("source") == "prediction":
        return (0, 165, 255)
    mode = str(ann.get("mode", ""))
    if mode == "reacquire":
        return (255, 0, 255)
    if mode == "possession_candidate":
        return (255, 180, 0)
    return (60, 220, 60)


def _draw_banner(frame: np.ndarray, text: str, color: tuple[int, int, int] = (245, 245, 245)) -> None:
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 42), (20, 20, 20), -1)
    cv2.putText(frame, text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.68, color, 2, lineType=cv2.LINE_AA)


def render_review_video(
    *,
    input_video: Path,
    coco_json: Path,
    out_video: Path,
    gt_json: Path | None = None,
    draw_trace: bool = True,
    trace_history: int = 45,
) -> dict[str, Any]:
    annotations_by_frame = _load_annotations(coco_json)
    gt_visibility = _load_gt_visibility(gt_json)

    cap = cv2.VideoCapture(str(input_video))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open input video: {input_video}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    out_video.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot open output video: {out_video}")

    trace: deque[tuple[int, int]] = deque(maxlen=max(1, int(trace_history)))
    stats = {
        "frames": 0,
        "frames_with_ball": 0,
        "frames_with_detection": 0,
        "frames_with_prediction": 0,
        "labeled_non_visible_fp_frames": 0,
        "labeled_visible_hit_frames": 0,
    }

    for frame_index in range(frame_count):
        ok, frame = cap.read()
        if not ok or frame is None:
            break

        anns = annotations_by_frame.get(frame_index, [])
        ann = anns[0] if anns else None
        visibility = gt_visibility.get(frame_index)

        stats["frames"] += 1
        if ann is not None:
            stats["frames_with_ball"] += 1
            if ann.get("source") == "prediction":
                stats["frames_with_prediction"] += 1
            else:
                stats["frames_with_detection"] += 1
            if visibility in {"occluded", "out_of_frame"}:
                stats["labeled_non_visible_fp_frames"] += 1
            if visibility == "visible":
                stats["labeled_visible_hit_frames"] += 1

            cx, cy = _center_from_ann(ann)
            trace.append((int(round(cx)), int(round(cy))))
            color = _color_for_ann(ann, visibility)
            x1, y1, x2, y2 = _xyxy_from_ann(ann)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, lineType=cv2.LINE_AA)
            cv2.circle(frame, (int(round(cx)), int(round(cy))), 4, color, -1, lineType=cv2.LINE_AA)

            if draw_trace and len(trace) >= 2:
                pts = np.asarray(list(trace), dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(frame, [pts], False, color, 2, lineType=cv2.LINE_AA)

            label = (
                f"B#{ann.get('track_id', '?')} {ann.get('mode', '')} "
                f"{ann.get('source', '')} {float(ann.get('score', 0.0)):.2f}"
            )
            cv2.putText(
                frame,
                label,
                (x1, max(62, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
                lineType=cv2.LINE_AA,
            )
        else:
            trace.clear()

        status = "NO BALL"
        banner_color = (220, 220, 220)
        if ann is not None:
            status = "TRACK"
            banner_color = (60, 220, 60)
            if visibility in {"occluded", "out_of_frame"}:
                status = "FP on labeled non-visible frame"
                banner_color = (80, 80, 255)
        gt_part = f"GT={visibility}" if visibility is not None else "GT=unlabeled"
        _draw_banner(frame, f"f{frame_index:04d} t={frame_index / fps:05.2f}s {gt_part} {status}", banner_color)
        writer.write(frame)

    cap.release()
    writer.release()

    summary = {
        "input_video": str(input_video),
        "coco_json": str(coco_json),
        "gt_json": str(gt_json) if gt_json is not None else "",
        "out_video": str(out_video),
        "fps": fps,
        "width": width,
        "height": height,
        **stats,
    }
    out_video.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Render a review MP4 from saved BallTrackV2 COCO JSON.")
    parser.add_argument("--input-video", type=Path, required=True)
    parser.add_argument("--coco-json", type=Path, required=True)
    parser.add_argument("--out-video", type=Path, required=True)
    parser.add_argument("--gt-json", type=Path, default=None)
    parser.add_argument("--no-draw-trace", action="store_true")
    parser.add_argument("--trace-history", type=int, default=45)
    args = parser.parse_args()

    summary = render_review_video(
        input_video=args.input_video,
        coco_json=args.coco_json,
        gt_json=args.gt_json,
        out_video=args.out_video,
        draw_trace=not args.no_draw_trace,
        trace_history=args.trace_history,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
