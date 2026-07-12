from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import cv2
import numpy as np

from .io_models import AlignmentPlan
from .team_detection import color_for_player_assignment


def _color_for_global_id(global_id: int, team_id: str | None = None) -> Tuple[int, int, int]:
    return color_for_player_assignment(int(global_id), team_id)


def _draw_tracks(frame: np.ndarray, tracks: list[dict], camera_name: str) -> None:
    cv2.putText(frame, camera_name, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

    for track in tracks:
        bbox = track.get("bbox_xyxy")
        if not bbox:
            continue
        x1, y1, x2, y2 = [int(v) for v in bbox]
        class_name = str(track.get("class_name", "unknown"))
        local_id = int(track.get("local_track_id", -1))
        gid = track.get("global_player_id")
        team_id = track.get("team_id")

        if class_name == "person" and str(track.get("field_role") or "") == "off_field_person":
            # Spectators/staff outside the field: boxing them is pure noise on
            # the camera views (the minimap already excludes them).
            continue
        if class_name == "person" and gid is None:
            # Unconfirmed tracker detection: show the raw evidence thinly,
            # without a label competing with real players.
            x1, y1, x2, y2 = [int(v) for v in bbox]
            cv2.rectangle(frame, (x1, y1), (x2, y2), (120, 120, 120), 1)
            continue
        if class_name == "person" and gid is not None:
            color = _color_for_global_id(int(gid), str(team_id) if team_id is not None else None)
            label = f"G:{int(gid)} L:{local_id}"
        elif class_name == "sports ball":
            color = (30, 180, 255)
            label = f"BALL L:{local_id}"
        else:
            color = (180, 180, 180)
            label = f"{class_name} L:{local_id}"

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        if class_name == "person":
            # Projection anchor: the bottom-center pixel is what gets mapped
            # onto the minimap. Marking it grounds each box on the turf and
            # makes the camera->map correspondence visible.
            anchor = (int((x1 + x2) / 2), y2)
            cv2.circle(frame, anchor, 5, (255, 255, 255), 1)
            cv2.circle(frame, anchor, 4, color, -1)
        cv2.putText(
            frame,
            label,
            (x1, max(0, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
        )


def _draw_dedicated_ball_track(
    frame: np.ndarray,
    ball_frame: dict | None,
    *,
    selected: bool,
) -> None:
    """Draw the dedicated ball tracker that actually feeds the minimap."""
    if not ball_frame or not ball_frame.get("ball_detected"):
        return
    bbox = ball_frame.get("bbox_xyxy")
    if not bbox:
        return
    x1, y1, x2, y2 = [int(round(float(v))) for v in bbox]
    color = (80, 255, 80) if selected else (30, 180, 255)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
    center = (int(round((x1 + x2) / 2.0)), int(round((y1 + y2) / 2.0)))
    cv2.circle(frame, center, 9, color, 2)
    label = (
        f"TRACKED BALL T:{ball_frame.get('track_id', '?')} "
        f"{ball_frame.get('source', '?')} {float(ball_frame.get('score', 0.0)):.2f}"
    )
    cv2.putText(
        frame,
        label,
        (x1, max(18, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2,
    )


def export_global_overlay(
    left_video: Path,
    right_video: Path,
    left_detections: Dict[str, Any],
    right_detections: Dict[str, Any],
    alignment: AlignmentPlan,
    out_path: Path,
    scale: float = 0.6,
) -> Dict[str, Any]:
    cap_left = cv2.VideoCapture(str(left_video))
    cap_right = cv2.VideoCapture(str(right_video))
    if not cap_left.isOpened() or not cap_right.isOpened():
        raise RuntimeError("Failed to open one of the source videos for overlay")

    cap_left.set(cv2.CAP_PROP_POS_FRAMES, alignment.left_start_frame)
    cap_right.set(cv2.CAP_PROP_POS_FRAMES, alignment.right_start_frame)

    ok_left, frame_left = cap_left.read()
    ok_right, frame_right = cap_right.read()
    if not ok_left or not ok_right:
        cap_left.release()
        cap_right.release()
        raise RuntimeError("Failed to read first aligned frames for overlay")

    fps = float(left_detections.get("video_meta", {}).get("fps", 30.0) or 30.0)

    h, w = frame_left.shape[:2]
    out_w = int(w * scale) * 2
    out_h = int(h * scale)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (out_w, out_h),
    )
    if not writer.isOpened():
        cap_left.release()
        cap_right.release()
        raise RuntimeError(f"Failed to open overlay writer: {out_path}")

    cap_left.set(cv2.CAP_PROP_POS_FRAMES, alignment.left_start_frame)
    cap_right.set(cv2.CAP_PROP_POS_FRAMES, alignment.right_start_frame)

    for i in range(alignment.aligned_frames):
        ok_left, frame_left = cap_left.read()
        ok_right, frame_right = cap_right.read()
        if not ok_left or not ok_right:
            break

        left_idx = alignment.left_start_frame + i
        right_idx = alignment.right_start_frame + i

        left_tracks = left_detections["frames"][left_idx].get("tracks", [])
        right_tracks = right_detections["frames"][right_idx].get("tracks", [])

        _draw_tracks(frame_left, left_tracks, f"LEFT frame={left_idx}")
        _draw_tracks(frame_right, right_tracks, f"RIGHT frame={right_idx}")

        left_small = cv2.resize(frame_left, (int(w * scale), int(h * scale)))
        right_small = cv2.resize(frame_right, (int(w * scale), int(h * scale)))
        combined = np.hstack([left_small, right_small])
        writer.write(combined)

    cap_left.release()
    cap_right.release()
    writer.release()

    return {
        "path": str(out_path),
        "fps": fps,
        "frames": alignment.aligned_frames,
    }


def _fit_into_canvas(frame: np.ndarray, width: int, height: int, fill: Tuple[int, int, int] = (18, 20, 19)) -> np.ndarray:
    canvas = np.full((height, width, 3), fill, dtype=np.uint8)
    h, w = frame.shape[:2]
    if h <= 0 or w <= 0:
        return canvas
    scale = min(width / float(w), height / float(h))
    out_w = max(1, int(round(w * scale)))
    out_h = max(1, int(round(h * scale)))
    resized = cv2.resize(frame, (out_w, out_h))
    x0 = (width - out_w) // 2
    y0 = (height - out_h) // 2
    canvas[y0 : y0 + out_h, x0 : x0 + out_w] = resized
    return canvas


def export_review_combo_overlay(
    left_video: Path,
    right_video: Path,
    field_map_video: Path,
    left_detections: Dict[str, Any],
    right_detections: Dict[str, Any],
    alignment: AlignmentPlan,
    out_path: Path,
    *,
    left_ball_tracks: Dict[str, Any] | None = None,
    right_ball_tracks: Dict[str, Any] | None = None,
    ball_timeline: list[dict] | None = None,
    output_width: int = 1280,
    top_row_height: int = 360,
    minimap_height: int = 540,
) -> Dict[str, Any]:
    """Export the standard review layout: left/right detections above minimap.

    This is the human audit artifact. It intentionally keeps raw camera evidence
    visible while the minimap plays underneath, so calibration/association issues
    can be judged frame-by-frame.
    """

    cap_left = cv2.VideoCapture(str(left_video))
    cap_right = cv2.VideoCapture(str(right_video))
    cap_map = cv2.VideoCapture(str(field_map_video))
    if not cap_left.isOpened() or not cap_right.isOpened() or not cap_map.isOpened():
        cap_left.release()
        cap_right.release()
        cap_map.release()
        raise RuntimeError("Failed to open source videos for review combo overlay")

    cap_left.set(cv2.CAP_PROP_POS_FRAMES, alignment.left_start_frame)
    cap_right.set(cv2.CAP_PROP_POS_FRAMES, alignment.right_start_frame)
    cap_map.set(cv2.CAP_PROP_POS_FRAMES, 0)

    fps = float(left_detections.get("video_meta", {}).get("fps", 30.0) or 30.0)
    out_w = int(output_width)
    top_h = int(top_row_height)
    map_h = int(minimap_height)
    out_h = top_h + map_h
    camera_w = out_w // 2

    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (out_w, out_h),
    )
    if not writer.isOpened():
        cap_left.release()
        cap_right.release()
        cap_map.release()
        raise RuntimeError(f"Failed to open review combo writer: {out_path}")

    frames_written = 0
    left_ball_by_frame = {
        int(row.get("frame_index", -1)): row for row in (left_ball_tracks or {}).get("frames", [])
    }
    right_ball_by_frame = {
        int(row.get("frame_index", -1)): row for row in (right_ball_tracks or {}).get("frames", [])
    }
    fused_ball_by_frame = {
        int(row.get("aligned_frame_index", -1)): row for row in (ball_timeline or [])
    }
    for i in range(alignment.aligned_frames):
        ok_left, frame_left = cap_left.read()
        ok_right, frame_right = cap_right.read()
        ok_map, frame_map = cap_map.read()
        if not ok_left or not ok_right or not ok_map:
            break

        left_idx = alignment.left_start_frame + i
        right_idx = alignment.right_start_frame + i
        left_tracks = left_detections["frames"][left_idx].get("tracks", [])
        right_tracks = right_detections["frames"][right_idx].get("tracks", [])

        _draw_tracks(frame_left, left_tracks, f"LEFT detections frame={left_idx}")
        _draw_tracks(frame_right, right_tracks, f"RIGHT detections frame={right_idx}")
        fused_ball = fused_ball_by_frame.get(i)
        selected_camera = str((fused_ball or {}).get("camera_id") or "")
        _draw_dedicated_ball_track(
            frame_left,
            left_ball_by_frame.get(left_idx),
            selected=selected_camera == "left",
        )
        _draw_dedicated_ball_track(
            frame_right,
            right_ball_by_frame.get(right_idx),
            selected=selected_camera == "right",
        )

        left_panel = _fit_into_canvas(frame_left, camera_w, top_h)
        right_panel = _fit_into_canvas(frame_right, out_w - camera_w, top_h)
        top = np.hstack([left_panel, right_panel])
        minimap = _fit_into_canvas(frame_map, out_w, map_h)

        cv2.line(minimap, (0, 0), (out_w, 0), (55, 65, 58), 2)
        combined = np.vstack([top, minimap])
        writer.write(combined)
        frames_written += 1

    cap_left.release()
    cap_right.release()
    cap_map.release()
    writer.release()

    return {
        "path": str(out_path),
        "fps": fps,
        "frames": int(frames_written),
        "layout": "left_detections_right_detections_minimap_below",
        "width": out_w,
        "height": out_h,
    }
