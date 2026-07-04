"""Create an L7-focused old-pose spacing audit artifact.

The output is visual proof for whether the current old-pose homography places
track L7 correctly in field depth. It keeps everything in the fisheye-
undistorted coordinate space used by the candidate calibration.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "product_pipeline" / "src"))

from product_pipeline.metric_projection import (  # noqa: E402
    make_image_point_transform,
    project_point_to_field,
    transform_point,
)

FIELD_LENGTH_M = 37.25
FIELD_WIDTH_M = 27.75
FRAME_INDEX = 1222
TRACK_ID = 7
PPM = 30

RUN_DIR = REPO / "output" / "game4_prokick_90s"
AUDIT_DIR = REPO / "output" / "oldpose_rebuilt_calibration"
LEFT_VIDEO = REPO / "data" / "test_clips" / "game4_cam0_53s_to_223s.mp4"
INTRINSICS_PATH = REPO / "product_pipeline" / "calibration" / "camera_intrinsics_fisheye_checkerboard_runtime.json"
SOLUTION_PATH = AUDIT_DIR / "calibration_oldpose_rebuilt_cam0.json"
TRACKS_PATH = RUN_DIR / "detections_left_tracks.json"
TIMELINE_PATH = AUDIT_DIR / "field_map_timeline_left_oldpose_rebuilt_local_only.json"


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_frame(video_path: Path, frame_index: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"could not open {video_path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError(f"could not read frame {frame_index} from {video_path}")
    return frame


def undistort_frame(frame: np.ndarray, camera_intrinsics: dict[str, Any]) -> np.ndarray:
    h, w = frame.shape[:2]
    k = np.asarray(camera_intrinsics["fisheye_K"], dtype=np.float64)
    d = np.asarray(camera_intrinsics["fisheye_D"], dtype=np.float64).reshape(-1, 1)
    p = np.asarray(camera_intrinsics["newK_P"], dtype=np.float64)
    map1, map2 = cv2.fisheye.initUndistortRectifyMap(
        k,
        d,
        np.eye(3, dtype=np.float64),
        p,
        (w, h),
        cv2.CV_16SC2,
    )
    return cv2.remap(frame, map1, map2, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def field_to_image_points(points_m: np.ndarray, h_img_to_field: np.ndarray) -> np.ndarray:
    h_field_to_img = np.linalg.inv(h_img_to_field)
    src = points_m.astype(np.float32).reshape(-1, 1, 2)
    out = cv2.perspectiveTransform(src, h_field_to_img.astype(np.float32)).reshape(-1, 2)
    return out


def draw_polyline(
    image: np.ndarray,
    points_px: np.ndarray,
    color: tuple[int, int, int],
    thickness: int,
) -> None:
    h, w = image.shape[:2]
    valid = np.isfinite(points_px).all(axis=1)
    if not np.any(valid):
        return
    pts = points_px[valid]
    # Keep lines that are close enough to the canvas; OpenCV clipping handles the rest.
    near = (
        (pts[:, 0] > -w)
        & (pts[:, 0] < 2 * w)
        & (pts[:, 1] > -h)
        & (pts[:, 1] < 2 * h)
    )
    pts = pts[near]
    if len(pts) < 2:
        return
    cv2.polylines(image, [np.round(pts).astype(np.int32)], False, color, thickness, cv2.LINE_AA)


def draw_projected_grid(image: np.ndarray, h_img_to_field: np.ndarray) -> None:
    # Width/depth lines. W=0 is far touchline; W=27.75 is near touchline.
    for w_m in [0.0, 5.0, 10.0, 15.0, 20.0, 25.0, FIELD_WIDTH_M]:
        xs = np.linspace(0.0, FIELD_LENGTH_M, 300)
        pts_m = np.column_stack([xs, np.full_like(xs, w_m)])
        pts_px = field_to_image_points(pts_m, h_img_to_field)
        color = (0, 255, 255) if w_m in (0.0, FIELD_WIDTH_M) else (255, 120, 0)
        draw_polyline(image, pts_px, color, 3 if w_m in (0.0, FIELD_WIDTH_M) else 2)
        label_pt = pts_px[min(180, len(pts_px) - 1)]
        if np.isfinite(label_pt).all():
            cv2.putText(
                image,
                f"W={w_m:g}",
                tuple(np.round(label_pt).astype(int)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2,
                cv2.LINE_AA,
            )

    for l_m in [0.0, 5.0, 10.0, 15.0, FIELD_LENGTH_M / 2.0, 25.0, 30.0, 35.0, FIELD_LENGTH_M]:
        ys = np.linspace(0.0, FIELD_WIDTH_M, 220)
        pts_m = np.column_stack([np.full_like(ys, l_m), ys])
        pts_px = field_to_image_points(pts_m, h_img_to_field)
        color = (0, 0, 255) if abs(l_m - FIELD_LENGTH_M / 2.0) < 0.01 else (230, 230, 230)
        draw_polyline(image, pts_px, color, 2)


def draw_anchor_points(image: np.ndarray, solution: dict[str, Any]) -> None:
    for row in solution["anchors"]:
        if not row.get("is_inlier"):
            continue
        px = int(round(float(row["undistorted_u"])))
        py = int(round(float(row["undistorted_v"])))
        source = str(row.get("source"))
        color = (0, 255, 0) if source == "grid_clicks_raw" else (0, 165, 255)
        cv2.circle(image, (px, py), 5, color, -1, cv2.LINE_AA)


def draw_minimap(players: list[dict[str, Any]], l7_xy: tuple[float, float]) -> np.ndarray:
    margin = 34
    scale = 22
    width = int(FIELD_LENGTH_M * scale) + 2 * margin
    height = int(FIELD_WIDTH_M * scale) + 2 * margin
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    canvas[:] = (36, 86, 32)
    for i in range(int(FIELD_WIDTH_M) + 1):
        if i % 5 == 0:
            y = margin + int(round(i * scale))
            cv2.line(canvas, (margin, y), (width - margin, y), (50, 115, 44), 2)
    for stripe in range(0, int(FIELD_LENGTH_M) + 5, 5):
        x0 = margin + int(stripe * scale)
        x1 = min(width - margin, margin + int((stripe + 2.5) * scale))
        cv2.rectangle(canvas, (x0, margin), (x1, height - margin), (42, 100, 37), -1)
    cv2.rectangle(canvas, (margin, margin), (width - margin, height - margin), (235, 235, 235), 2)
    mid_x = margin + int(round((FIELD_LENGTH_M / 2.0) * scale))
    cv2.line(canvas, (mid_x, margin), (mid_x, height - margin), (190, 190, 190), 1)

    for player in players:
        x_m = float(player["x_m"])
        y_m = float(player["y_m"])
        x = margin + int(round(x_m * scale))
        y = margin + int(round(y_m * scale))
        gid = int(player["global_player_id"])
        color = (210, 210, 210)
        radius = 5
        if gid == TRACK_ID:
            color = (255, 0, 255)
            radius = 8
        cv2.circle(canvas, (x, y), radius, color, -1, cv2.LINE_AA)
        cv2.putText(canvas, f"L{gid}", (x + 7, y - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)

    x = margin + int(round(l7_xy[0] * scale))
    y = margin + int(round(l7_xy[1] * scale))
    cv2.circle(canvas, (x, y), 16, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, "W=0 far/top", (margin, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.putText(canvas, "W=27.75 near/bottom", (margin, height - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
    return canvas


def render_topdown(undistorted: np.ndarray, h_img_to_field: np.ndarray, players: list[dict[str, Any]]) -> np.ndarray:
    out_w = int(round(FIELD_LENGTH_M * PPM))
    out_h = int(round(FIELD_WIDTH_M * PPM))
    scale_h = np.asarray([[PPM, 0, 0], [0, PPM, 0], [0, 0, 1]], dtype=np.float64)
    topdown = cv2.warpPerspective(undistorted, scale_h @ h_img_to_field, (out_w, out_h))
    overlay = topdown.copy()
    for w_m in [0.0, 5.0, 10.0, 15.0, 20.0, 25.0, FIELD_WIDTH_M]:
        y = int(round(w_m * PPM))
        cv2.line(overlay, (0, y), (out_w - 1, y), (255, 120, 0), 1)
        cv2.putText(overlay, f"W={w_m:g}", (8, max(18, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 120, 0), 1)
    for l_m in [0.0, 5.0, 10.0, 15.0, FIELD_LENGTH_M / 2.0, 25.0, 30.0, 35.0, FIELD_LENGTH_M]:
        x = int(round(l_m * PPM))
        cv2.line(overlay, (x, 0), (x, out_h - 1), (230, 230, 230), 1)
    for player in players:
        x = int(round(float(player["x_m"]) * PPM))
        y = int(round(float(player["y_m"]) * PPM))
        gid = int(player["global_player_id"])
        color = (255, 0, 255) if gid == TRACK_ID else (0, 255, 255)
        cv2.circle(overlay, (x, y), 7 if gid == TRACK_ID else 4, color, -1, cv2.LINE_AA)
        if gid == TRACK_ID:
            cv2.putText(overlay, "L7", (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
    return cv2.addWeighted(overlay, 0.72, topdown, 0.28, 0)


def put_header(image: np.ndarray, text: str) -> np.ndarray:
    out = image.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 44), (0, 0, 0), -1)
    cv2.putText(out, text, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def main() -> None:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    intrinsics = load_json(INTRINSICS_PATH)["cameras"]["left_camera"]
    solution = load_json(SOLUTION_PATH)
    h_img_to_field = np.asarray(solution["homography_img_to_field"], dtype=np.float64)
    transform = make_image_point_transform("fisheye", intrinsics, fisheye_balance=0.0)

    raw_frame = read_frame(LEFT_VIDEO, FRAME_INDEX)
    undistorted = undistort_frame(raw_frame, intrinsics)
    tracks_frame = load_json(TRACKS_PATH)["frames"][FRAME_INDEX]
    l7_track = next(t for t in tracks_frame["tracks"] if int(t["local_track_id"]) == TRACK_ID)
    raw_foot = tuple(float(v) for v in l7_track["bottom_center_px"])
    und_foot = transform_point(raw_foot, transform)
    l7_xy = project_point_to_field(und_foot, h_img_to_field)

    players = load_json(TIMELINE_PATH)["frames"][FRAME_INDEX]["players"]

    left_panel = undistorted.copy()
    draw_projected_grid(left_panel, h_img_to_field)
    draw_anchor_points(left_panel, solution)
    cv2.circle(left_panel, tuple(np.round(und_foot).astype(int)), 10, (255, 0, 255), -1, cv2.LINE_AA)
    cv2.circle(left_panel, tuple(np.round(und_foot).astype(int)), 18, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(
        left_panel,
        f"L7 foot -> L={l7_xy[0]:.2f}m W={l7_xy[1]:.2f}m",
        (int(round(und_foot[0])) + 16, int(round(und_foot[1])) - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 0, 255),
        2,
        cv2.LINE_AA,
    )
    left_panel = put_header(left_panel, "Frame 1222, LEFT undistorted: projected field grid + L7 foot")

    minimap = put_header(draw_minimap(players, l7_xy), "Current minimap coordinates from rebuilt old-pose calibration")
    topdown = put_header(render_topdown(undistorted, h_img_to_field, players), "Top-down warp using same homography")

    target_h = 720
    left_resized = cv2.resize(left_panel, (int(left_panel.shape[1] * target_h / left_panel.shape[0]), target_h))
    mini_resized = cv2.resize(minimap, (int(minimap.shape[1] * target_h / minimap.shape[0]), target_h))
    top_resized = cv2.resize(topdown, (int(topdown.shape[1] * target_h / topdown.shape[0]), target_h))
    composite = np.hstack([left_resized, mini_resized, top_resized])

    out_image = AUDIT_DIR / "l7_frame1222_spacing_audit.jpg"
    cv2.imwrite(str(out_image), composite, [cv2.IMWRITE_JPEG_QUALITY, 92])

    payload = {
        "frame_index": FRAME_INDEX,
        "track_id": TRACK_ID,
        "raw_bottom_center_px": [raw_foot[0], raw_foot[1]],
        "undistorted_bottom_center_px": [und_foot[0], und_foot[1]],
        "projected_field_xy_m": [l7_xy[0], l7_xy[1]],
        "field_width_m": FIELD_WIDTH_M,
        "field_length_m": FIELD_LENGTH_M,
        "interpretation": {
            "top_half_if_w_less_than_m": FIELD_WIDTH_M / 2.0,
            "l7_is_in_top_half": bool(l7_xy[1] < FIELD_WIDTH_M / 2.0),
            "l7_depth_percent_from_far_touchline": float(100.0 * l7_xy[1] / FIELD_WIDTH_M),
        },
        "artifact": str(out_image.relative_to(REPO)),
        "notes": [
            "Grid and L7 foot are rendered in fisheye-undistorted calibration space.",
            "If the projected W=5/W=10/W=15 lines do not sit on real turf spacing, the minimap spacing is not trustworthy.",
        ],
    }
    out_json = AUDIT_DIR / "l7_frame1222_spacing_audit.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
