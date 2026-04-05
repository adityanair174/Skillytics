from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

from .io_models import FieldSpec


def _color_for_global_id(global_id: int) -> Tuple[int, int, int]:
    rng = np.random.default_rng(int(global_id))
    bgr = rng.integers(70, 255, size=3)
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def _camera_weight(camera_id: str, camera_rmse_m: Dict[str, float] | None) -> float:
    if not camera_rmse_m:
        return 1.0
    rmse = float(camera_rmse_m.get(camera_id, 0.25))
    return 1.0 / max(rmse, 0.05)


def _fuse_frame_tracks(
    tracks: List[Dict[str, Any]],
    camera_rmse_m: Dict[str, float] | None = None,
) -> List[Dict[str, Any]]:
    grouped: Dict[int, List[Dict[str, Any]]] = {}
    for track in tracks:
        gid = track.get("global_player_id")
        xy = track.get("field_xy_m")
        if gid is None or not xy:
            continue
        if int(gid) < 0:
            continue
        grouped.setdefault(int(gid), []).append(track)

    players: List[Dict[str, Any]] = []
    for gid in sorted(grouped.keys()):
        obs = grouped[gid]
        weights: List[float] = []
        xs: List[float] = []
        ys: List[float] = []
        cameras: List[str] = []
        for row in obs:
            cam = str(row.get("camera_id", "unknown"))
            score = max(float(row.get("score", 0.0)), 0.05)
            w = _camera_weight(cam, camera_rmse_m) * score
            x_m = float(row["field_xy_m"][0])
            y_m = float(row["field_xy_m"][1])
            weights.append(w)
            xs.append(x_m)
            ys.append(y_m)
            cameras.append(cam)

        total_w = float(sum(weights))
        if total_w <= 0.0:
            continue
        x_fused = float(sum(w * x for w, x in zip(weights, xs)) / total_w)
        y_fused = float(sum(w * y for w, y in zip(weights, ys)) / total_w)
        camera_ids = sorted(set(cameras))
        camera_support = "both" if len(camera_ids) > 1 else camera_ids[0]

        players.append(
            {
                "global_player_id": int(gid),
                "x_m": x_fused,
                "y_m": y_fused,
                "camera_ids": camera_ids,
                "camera_support": camera_support,
                "observation_count": len(obs),
            }
        )

    return players


def build_field_map_timeline(
    global_timeline: Dict[str, Any],
    camera_rmse_m: Dict[str, float] | None = None,
) -> Dict[str, Any]:
    frames_out: List[Dict[str, Any]] = []
    for frame in global_timeline.get("frames", []):
        players = _fuse_frame_tracks(
            tracks=list(frame.get("tracks", [])),
            camera_rmse_m=camera_rmse_m,
        )
        frames_out.append(
            {
                "aligned_frame_index": int(frame.get("aligned_frame_index", -1)),
                "left_frame_index": int(frame.get("left_frame_index", -1)),
                "right_frame_index": int(frame.get("right_frame_index", -1)),
                "players": players,
            }
        )

    return {
        "alignment": global_timeline.get("alignment", {}),
        "frames": frames_out,
        "fusion": {
            "mode": "confidence_weighted",
            "camera_rmse_m": dict(camera_rmse_m or {}),
        },
    }


def _field_to_pixel(
    x_m: float,
    y_m: float,
    field_spec: FieldSpec,
    margin_px: int,
    pixels_per_meter: float,
) -> Tuple[int, int]:
    x_clamped = min(max(float(x_m), 0.0), field_spec.length_m)
    y_clamped = min(max(float(y_m), 0.0), field_spec.width_m)
    px = int(round(margin_px + x_clamped * pixels_per_meter))
    py = int(round(margin_px + y_clamped * pixels_per_meter))
    return px, py


def _build_field_canvas(
    field_spec: FieldSpec,
    pixels_per_meter: float,
    margin_px: int,
) -> np.ndarray:
    width_px = int(round(field_spec.length_m * pixels_per_meter)) + 2 * margin_px
    height_px = int(round(field_spec.width_m * pixels_per_meter)) + 2 * margin_px

    canvas = np.full((height_px, width_px, 3), (20, 80, 35), dtype=np.uint8)

    # Subtle horizontal striping to improve motion readability.
    stripe_h = max(14, int(round(1.5 * pixels_per_meter)))
    for y in range(0, height_px, stripe_h * 2):
        y2 = min(y + stripe_h, height_px)
        canvas[y:y2, :] = (24, 94, 42)

    field_tl = (margin_px, margin_px)
    field_br = (
        margin_px + int(round(field_spec.length_m * pixels_per_meter)),
        margin_px + int(round(field_spec.width_m * pixels_per_meter)),
    )
    cv2.rectangle(canvas, field_tl, field_br, (235, 235, 235), 2)

    # Center line and center spot.
    center_x = margin_px + int(round((field_spec.length_m / 2.0) * pixels_per_meter))
    cv2.line(canvas, (center_x, field_tl[1]), (center_x, field_br[1]), (220, 220, 220), 1)
    center_y = margin_px + int(round((field_spec.width_m / 2.0) * pixels_per_meter))
    cv2.circle(canvas, (center_x, center_y), 3, (235, 235, 235), -1)

    return canvas


def export_field_map_overlay(
    field_map_timeline: Dict[str, Any],
    field_spec: FieldSpec,
    out_path: Path,
    fps: float = 30.0,
    trail_frames: int = 30,
    pixels_per_meter: float = 28.0,
    margin_px: int = 42,
    ball_timeline: List[Dict[str, Any]] | None = None,
) -> Dict[str, Any]:
    frames = list(field_map_timeline.get("frames", []))
    out_path.parent.mkdir(parents=True, exist_ok=True)

    base = _build_field_canvas(
        field_spec=field_spec,
        pixels_per_meter=float(pixels_per_meter),
        margin_px=int(margin_px),
    )
    h, w = base.shape[:2]

    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(fps),
        (w, h),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open field-map video writer: {out_path}")

    # Index ball timeline by aligned frame for quick lookup
    ball_by_frame: Dict[int, Dict[str, Any]] = {}
    if ball_timeline:
        for bf in ball_timeline:
            if bf.get("ball_detected"):
                ball_by_frame[int(bf.get("aligned_frame_index", -1))] = bf

    track_histories: Dict[int, Dict[str, Any]] = {}
    ball_trail: List[Tuple[int, int]] = []
    trail_frames = max(1, int(trail_frames))

    for frame_i, frame in enumerate(frames):
        canvas = base.copy()
        players = list(frame.get("players", []))

        for player in players:
            gid = int(player["global_player_id"])
            px, py = _field_to_pixel(
                x_m=float(player["x_m"]),
                y_m=float(player["y_m"]),
                field_spec=field_spec,
                margin_px=margin_px,
                pixels_per_meter=pixels_per_meter,
            )
            state = track_histories.setdefault(gid, {"pts": [], "last_seen": -1})
            pts = list(state["pts"])
            pts.append((px, py))
            if len(pts) > trail_frames:
                pts = pts[-trail_frames:]
            state["pts"] = pts
            state["last_seen"] = frame_i

        for gid, hist in track_histories.items():
            if int(frame_i - int(hist["last_seen"])) > trail_frames:
                continue
            pts = list(hist["pts"])
            if len(pts) >= 2:
                color = _color_for_global_id(gid)
                cv2.polylines(canvas, [np.asarray(pts, dtype=np.int32)], False, color, 2)

        for player in players:
            gid = int(player["global_player_id"])
            px, py = _field_to_pixel(
                x_m=float(player["x_m"]),
                y_m=float(player["y_m"]),
                field_spec=field_spec,
                margin_px=margin_px,
                pixels_per_meter=pixels_per_meter,
            )
            color = _color_for_global_id(gid)
            cv2.circle(canvas, (px, py), 6, color, -1)
            cv2.putText(
                canvas,
                f"G:{gid}",
                (px + 8, py - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
            )

        # Draw ball
        aligned_idx = int(frame.get("aligned_frame_index", -1))
        ball_frame = ball_by_frame.get(aligned_idx)
        if ball_frame:
            bx_m, by_m = ball_frame["ball_xy_m"]
            bpx, bpy = _field_to_pixel(bx_m, by_m, field_spec, margin_px, pixels_per_meter)
            ball_trail.append((bpx, bpy))
            if len(ball_trail) > trail_frames:
                ball_trail = ball_trail[-trail_frames:]
            # Draw ball trail in white
            if len(ball_trail) >= 2:
                cv2.polylines(canvas, [np.asarray(ball_trail, dtype=np.int32)], False, (255, 255, 255), 1)
            # Draw ball as white filled circle
            cv2.circle(canvas, (bpx, bpy), 4, (255, 255, 255), -1)
            cv2.circle(canvas, (bpx, bpy), 5, (30, 180, 255), 2)

        cv2.putText(
            canvas,
            f"Aligned frame: {aligned_idx}",
            (12, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (245, 245, 245),
            2,
        )
        writer.write(canvas)

    writer.release()

    return {
        "path": str(out_path),
        "frames": len(frames),
        "fps": float(fps),
        "trail_frames": trail_frames,
        "pixels_per_meter": float(pixels_per_meter),
    }
