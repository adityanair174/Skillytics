"""Build a left-camera old-pose depth-corrected calibration candidate.

This is a diagnostic candidate, not a promoted runtime profile. It tests the
new finding that the old far-side dense grid rows were over-labeled in depth:
raw rows originally marked W=0/5/10 are treated as W=0/2.5/5.0. That makes the
L7 frame-1222 example land in the W=0..5 band as expected by field knowledge.
"""
from __future__ import annotations

import copy
import json
import math
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "product_pipeline" / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import rebuild_oldpose_calibration as oldpose  # noqa: E402
from product_pipeline.field_map_export import export_field_map_overlay  # noqa: E402
from product_pipeline.io_models import FieldSpec  # noqa: E402
from product_pipeline.metric_projection import (  # noqa: E402
    classify_projection_support,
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
OUT_DIR = REPO / "output" / "oldpose_depth_corrected_calibration"
LEFT_VIDEO = REPO / "data" / "test_clips" / "game4_cam0_53s_to_223s.mp4"
INTRINSICS_PATH = REPO / "product_pipeline" / "calibration" / "camera_intrinsics_fisheye_checkerboard_runtime.json"
FIELD_SPEC = FieldSpec(length_m=FIELD_LENGTH_M, width_m=FIELD_WIDTH_M)

DEPTH_ROW_REMAP_M = {0.0: 0.0, 5.0: 2.5, 10.0: 5.0}
RANSAC_THRESHOLD_M = 0.75


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")


def remapped_left_anchors() -> list[dict[str, Any]]:
    anchors: list[dict[str, Any]] = []
    for row in oldpose.raw_grid_anchors("left_camera"):
        w_raw = float(row["W"])
        if w_raw not in DEPTH_ROW_REMAP_M:
            continue
        mapped = {**row}
        mapped["raw_W_label_m"] = w_raw
        mapped["W"] = DEPTH_ROW_REMAP_M[w_raw]
        mapped["id"] = f"{row['id']}_rawW{w_raw:g}_asW{mapped['W']:g}"
        mapped["source"] = "grid_clicks_raw_depth_remapped"
        anchors.append(mapped)

    # Keep the old touchline clicks as diagnostics, but do not include them in
    # the solve: after the far-depth correction they are inconsistent enough to
    # be rejected by RANSAC and would distort the far band if forced in.
    return anchors


def transform_anchors(anchors: list[dict[str, Any]], intrinsics: dict[str, Any]) -> list[dict[str, Any]]:
    transform = make_image_point_transform("fisheye", intrinsics, fisheye_balance=0.0)
    out: list[dict[str, Any]] = []
    for row in anchors:
        und_u, und_v = transform_point((float(row["u"]), float(row["v"])), transform)
        out.append({**row, "undistorted_u": und_u, "undistorted_v": und_v})
    return out


def solve_left(anchors: list[dict[str, Any]]) -> dict[str, Any]:
    image_points = np.asarray([[row["undistorted_u"], row["undistorted_v"]] for row in anchors], dtype=np.float32)
    field_points = np.asarray([[row["L"], row["W"]] for row in anchors], dtype=np.float32)
    H, mask = cv2.findHomography(image_points, field_points, cv2.RANSAC, RANSAC_THRESHOLD_M)
    if H is None:
        raise RuntimeError("failed to solve depth-corrected left homography")
    projected = cv2.perspectiveTransform(image_points.reshape(-1, 1, 2), H).reshape(-1, 2)
    errors = np.linalg.norm(projected - field_points, axis=1)
    inlier_mask = mask.reshape(-1).astype(bool) if mask is not None else np.ones(len(anchors), dtype=bool)
    rows: list[dict[str, Any]] = []
    for idx, row in enumerate(anchors):
        rows.append(
            {
                **row,
                "projected_L": float(projected[idx, 0]),
                "projected_W": float(projected[idx, 1]),
                "error_m": float(errors[idx]),
                "is_inlier": bool(inlier_mask[idx]),
            }
        )
    inlier_errors = errors[inlier_mask]
    return {
        "camera_key": "left_camera",
        "homography_img_to_field": H.tolist(),
        "metrics": {
            "point_count": int(len(rows)),
            "inlier_count": int(np.sum(inlier_mask)),
            "outlier_count": int(len(rows) - np.sum(inlier_mask)),
            "mean_error_m": float(np.mean(inlier_errors)),
            "rmse_m": float(np.sqrt(np.mean(np.square(inlier_errors)))),
            "median_error_m": float(np.median(inlier_errors)),
            "max_error_m": float(np.max(inlier_errors)),
            "ransac_threshold_m": RANSAC_THRESHOLD_M,
            "solved_band_note": "far/top half only; rows raw W=0/5/10 remapped to W=0/2.5/5.0",
        },
        "anchors": rows,
    }


def support_reference(solution: dict[str, Any]) -> dict[str, Any]:
    inlier_points = np.asarray(
        [[row["undistorted_u"], row["undistorted_v"]] for row in solution["anchors"] if row["is_inlier"]],
        dtype=np.float32,
    )
    return {
        "hull_px": cv2.convexHull(inlier_points.reshape(-1, 1, 2)),
        "max_anchor_y_px": float(np.max(inlier_points[:, 1])),
        "min_anchor_y_px": float(np.min(inlier_points[:, 1])),
        "coordinate_space": "fisheye_undistorted_balance_0.000",
    }


def point_in_field(xy: tuple[float, float]) -> bool:
    x, y = xy
    return 0.0 <= x <= FIELD_LENGTH_M and 0.0 <= y <= FIELD_WIDTH_M


def clamp_xy(xy: tuple[float, float]) -> tuple[float, float]:
    x, y = xy
    return min(max(x, 0.0), FIELD_LENGTH_M), min(max(y, 0.0), FIELD_WIDTH_M)


def project_left_detections(solution: dict[str, Any], intrinsics: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    detections = copy.deepcopy(load_json(RUN_DIR / "detections_left_tracks.json"))
    transform = make_image_point_transform("fisheye", intrinsics, fisheye_balance=0.0)
    H = np.asarray(solution["homography_img_to_field"], dtype=np.float64)
    support_ref = support_reference(solution)
    support_counts: Counter[str] = Counter()
    out_of_field = 0
    clamped = 0
    total = 0
    by_track: dict[int, list[tuple[int, tuple[float, float]]]] = defaultdict(list)

    for frame in detections["frames"]:
        idx = int(frame["frame_index"])
        for track in frame.get("tracks", []):
            if track.get("class_name") != "person" or int(track.get("local_track_id", -1)) < 0:
                continue
            bc = track.get("bottom_center_px")
            if not bc:
                continue
            total += 1
            px, py = transform_point((float(bc[0]), float(bc[1])), transform)
            field_unclamped = project_point_to_field((px, py), H)
            field_clamped = clamp_xy(field_unclamped)
            support = classify_projection_support((px, py), support_ref)
            quality = str(support["projection_quality"])
            support_counts[quality] += 1
            if not point_in_field(field_unclamped):
                out_of_field += 1
            if math.hypot(field_unclamped[0] - field_clamped[0], field_unclamped[1] - field_clamped[1]) > 0.05:
                clamped += 1
            track["field_xy_m_unclamped"] = [float(field_unclamped[0]), float(field_unclamped[1])]
            track["field_xy_m"] = [float(field_clamped[0]), float(field_clamped[1])]
            track["projection_quality"] = quality
            track["projection_support_score"] = float(support["projection_support_score"])
            track["inside_anchor_hull"] = support["inside_anchor_hull"]
            track["distance_to_anchor_hull_px"] = support["distance_to_anchor_hull_px"]
            track["below_anchor_band_px"] = support["below_anchor_band_px"]
            track["global_player_id"] = int(track["local_track_id"])
            track["camera_id"] = "left"
            by_track[int(track["local_track_id"])].append((idx, field_clamped))

    steps: list[float] = []
    jumps_ge_0_6 = 0
    jumps_ge_5 = 0
    for seq in by_track.values():
        seq.sort(key=lambda item: item[0])
        for (f0, p0), (f1, p1) in zip(seq, seq[1:]):
            if f1 - f0 != 1:
                continue
            step = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
            steps.append(step)
            if step >= 0.6:
                jumps_ge_0_6 += 1
            if step >= 5.0:
                jumps_ge_5 += 1

    arr = np.asarray(steps, dtype=np.float64)
    audit = {
        "tracked_person_observations": int(total),
        "out_of_field_count": int(out_of_field),
        "out_of_field_pct": float(100.0 * out_of_field / total) if total else None,
        "clamped_count": int(clamped),
        "clamped_pct": float(100.0 * clamped / total) if total else None,
        "support_counts": dict(support_counts),
        "median_step_m": float(np.median(arr)) if len(arr) else None,
        "p90_step_m": float(np.percentile(arr, 90)) if len(arr) else None,
        "p99_step_m": float(np.percentile(arr, 99)) if len(arr) else None,
        "jump_ge_0_6m": int(jumps_ge_0_6),
        "jump_ge_5m": int(jumps_ge_5),
    }
    return detections, audit


def build_left_timeline(detections: dict[str, Any]) -> dict[str, Any]:
    frames: list[dict[str, Any]] = []
    for frame in detections["frames"]:
        players: list[dict[str, Any]] = []
        for track in frame.get("tracks", []):
            if track.get("class_name") != "person":
                continue
            if int(track.get("local_track_id", -1)) < 0:
                continue
            xy = track.get("field_xy_m")
            if not xy:
                continue
            tid = int(track["local_track_id"])
            players.append(
                {
                    "global_player_id": tid,
                    "x_m": float(xy[0]),
                    "y_m": float(xy[1]),
                    "projection_quality": str(track.get("projection_quality") or "exact"),
                    "support_score": float(track.get("projection_support_score", 1.0)),
                    "camera_ids": ["left"],
                    "camera_support": "left",
                    "observation_count": 1,
                    "fusion_decision": "left_only",
                    "agreement_distance_m": None,
                    "trust_state": "single_camera_exact",
                }
            )
        frames.append(
            {
                "aligned_frame_index": int(frame["frame_index"]),
                "left_frame_index": int(frame["frame_index"]),
                "right_frame_index": -1,
                "players": players,
                "player_counts": {"total_groups": len(players)},
            }
        )
    return {
        "alignment": {
            "left_start_frame": 0,
            "right_start_frame": 0,
            "aligned_frames": len(frames),
            "right_offset_frames": 0,
        },
        "frames": frames,
        "fusion": {"mode": "left_local_only_depth_corrected"},
    }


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
    map1, map2 = cv2.fisheye.initUndistortRectifyMap(k, d, np.eye(3), p, (w, h), cv2.CV_16SC2)
    return cv2.remap(frame, map1, map2, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def field_to_image_points(points_m: np.ndarray, h_img_to_field: np.ndarray) -> np.ndarray:
    h_field_to_img = np.linalg.inv(h_img_to_field)
    return cv2.perspectiveTransform(points_m.astype(np.float32).reshape(-1, 1, 2), h_field_to_img.astype(np.float32)).reshape(-1, 2)


def draw_polyline(image: np.ndarray, points_px: np.ndarray, color: tuple[int, int, int], thickness: int) -> None:
    h, w = image.shape[:2]
    valid = np.isfinite(points_px).all(axis=1)
    pts = points_px[valid]
    if len(pts) < 2:
        return
    near = (pts[:, 0] > -w) & (pts[:, 0] < 2 * w) & (pts[:, 1] > -h) & (pts[:, 1] < 2 * h)
    pts = pts[near]
    if len(pts) >= 2:
        cv2.polylines(image, [np.round(pts).astype(np.int32)], False, color, thickness, cv2.LINE_AA)


def draw_projected_grid(image: np.ndarray, h_img_to_field: np.ndarray) -> None:
    for w_m in [0.0, 2.5, 5.0, 10.0, 15.0, 20.0, 25.0, FIELD_WIDTH_M]:
        xs = np.linspace(0.0, FIELD_LENGTH_M, 300)
        pts_m = np.column_stack([xs, np.full_like(xs, w_m)])
        color = (0, 255, 255) if w_m in (0.0, FIELD_WIDTH_M) else (255, 120, 0)
        draw_polyline(image, field_to_image_points(pts_m, h_img_to_field), color, 3 if w_m in (0.0, FIELD_WIDTH_M, 5.0) else 2)
    for l_m in [0.0, 5.0, 10.0, 15.0, FIELD_LENGTH_M / 2.0, 25.0, 30.0, 35.0, FIELD_LENGTH_M]:
        ys = np.linspace(0.0, FIELD_WIDTH_M, 220)
        pts_m = np.column_stack([np.full_like(ys, l_m), ys])
        color = (0, 0, 255) if abs(l_m - FIELD_LENGTH_M / 2.0) < 0.01 else (230, 230, 230)
        draw_polyline(image, field_to_image_points(pts_m, h_img_to_field), color, 2)


def put_header(image: np.ndarray, text: str) -> np.ndarray:
    out = image.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 44), (0, 0, 0), -1)
    cv2.putText(out, text, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def draw_minimap(players: list[dict[str, Any]], l7_xy: tuple[float, float]) -> np.ndarray:
    margin = 34
    scale = 22
    width = int(FIELD_LENGTH_M * scale) + 2 * margin
    height = int(FIELD_WIDTH_M * scale) + 2 * margin
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    canvas[:] = (36, 86, 32)
    for w_m in [0.0, 2.5, 5.0, 10.0, 15.0, 20.0, 25.0, FIELD_WIDTH_M]:
        y = margin + int(round(w_m * scale))
        color = (230, 230, 230) if w_m in (0.0, 5.0, FIELD_WIDTH_M) else (65, 125, 55)
        cv2.line(canvas, (margin, y), (width - margin, y), color, 1 if w_m not in (0.0, 5.0, FIELD_WIDTH_M) else 2)
        cv2.putText(canvas, f"W={w_m:g}", (margin + 4, max(18, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)
    for stripe in range(0, int(FIELD_LENGTH_M) + 5, 5):
        x0 = margin + int(stripe * scale)
        x1 = min(width - margin, margin + int((stripe + 2.5) * scale))
        cv2.rectangle(canvas, (x0, margin), (x1, height - margin), (42, 100, 37), -1)
    cv2.rectangle(canvas, (margin, margin), (width - margin, height - margin), (235, 235, 235), 2)
    mid_x = margin + int(round((FIELD_LENGTH_M / 2.0) * scale))
    cv2.line(canvas, (mid_x, margin), (mid_x, height - margin), (190, 190, 190), 1)
    for player in players:
        x = margin + int(round(float(player["x_m"]) * scale))
        y = margin + int(round(float(player["y_m"]) * scale))
        gid = int(player["global_player_id"])
        color = (255, 0, 255) if gid == TRACK_ID else (215, 215, 215)
        cv2.circle(canvas, (x, y), 8 if gid == TRACK_ID else 5, color, -1, cv2.LINE_AA)
        cv2.putText(canvas, f"L{gid}", (x + 7, y - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)
    x = margin + int(round(l7_xy[0] * scale))
    y = margin + int(round(l7_xy[1] * scale))
    cv2.circle(canvas, (x, y), 16, (255, 255, 255), 2, cv2.LINE_AA)
    return canvas


def render_l7_audit(solution: dict[str, Any], detections: dict[str, Any], timeline: dict[str, Any], intrinsics: dict[str, Any]) -> dict[str, Any]:
    H = np.asarray(solution["homography_img_to_field"], dtype=np.float64)
    raw_frame = read_frame(LEFT_VIDEO, FRAME_INDEX)
    undistorted = undistort_frame(raw_frame, intrinsics)
    l7_track = next(t for t in detections["frames"][FRAME_INDEX]["tracks"] if int(t["local_track_id"]) == TRACK_ID)
    l7_xy = tuple(float(v) for v in l7_track["field_xy_m"])
    und_foot = transform_point(tuple(float(v) for v in l7_track["bottom_center_px"]), make_image_point_transform("fisheye", intrinsics, fisheye_balance=0.0))

    left_panel = undistorted.copy()
    draw_projected_grid(left_panel, H)
    cv2.circle(left_panel, tuple(np.round(und_foot).astype(int)), 10, (255, 0, 255), -1, cv2.LINE_AA)
    cv2.circle(left_panel, tuple(np.round(und_foot).astype(int)), 18, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(left_panel, f"L7 -> L={l7_xy[0]:.2f}m W={l7_xy[1]:.2f}m", (int(und_foot[0]) + 16, int(und_foot[1]) - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2, cv2.LINE_AA)
    left_panel = put_header(left_panel, "Depth-corrected candidate: field grid + L7 foot")
    minimap = put_header(draw_minimap(timeline["frames"][FRAME_INDEX]["players"], l7_xy), "Depth-corrected minimap: L7 should be in W=0..5 band")
    target_h = 720
    left_resized = cv2.resize(left_panel, (int(left_panel.shape[1] * target_h / left_panel.shape[0]), target_h))
    mini_resized = cv2.resize(minimap, (int(minimap.shape[1] * target_h / minimap.shape[0]), target_h))
    composite = np.hstack([left_resized, mini_resized])
    out_image = OUT_DIR / "l7_frame1222_depth_corrected_spacing_audit.jpg"
    cv2.imwrite(str(out_image), composite, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return {
        "frame_index": FRAME_INDEX,
        "track_id": TRACK_ID,
        "projected_field_xy_m": [float(l7_xy[0]), float(l7_xy[1])],
        "depth_percent_from_far_touchline": float(100.0 * l7_xy[1] / FIELD_WIDTH_M),
        "in_expected_W_0_to_5_band": bool(0.0 <= l7_xy[1] <= 5.0),
        "artifact": str(out_image.relative_to(REPO)),
    }


def _color(track_id: int) -> tuple[int, int, int]:
    return ((37 * (track_id + 1)) % 255, (91 * (track_id + 1)) % 255, (151 * (track_id + 1)) % 255)


def draw_frame_minimap(players: list[dict[str, Any]], size: tuple[int, int]) -> np.ndarray:
    w_px, h_px = size
    canvas = np.zeros((h_px, w_px, 3), dtype=np.uint8)
    canvas[:] = (37, 87, 33)
    margin = 26
    sx = (w_px - 2 * margin) / FIELD_LENGTH_M
    sy = (h_px - 2 * margin) / FIELD_WIDTH_M
    for i in range(0, int(FIELD_WIDTH_M) + 3, 5):
        y = margin + int(round(i * sy))
        cv2.line(canvas, (margin, y), (w_px - margin, y), (55, 115, 45), 1)
    cv2.rectangle(canvas, (margin, margin), (w_px - margin, h_px - margin), (230, 230, 230), 2)
    cv2.line(canvas, (margin + int(round((FIELD_LENGTH_M / 2) * sx)), margin), (margin + int(round((FIELD_LENGTH_M / 2) * sx)), h_px - margin), (190, 190, 190), 1)
    for p in players:
        gid = int(p["global_player_id"])
        x = margin + int(round(float(p["x_m"]) * sx))
        y = margin + int(round(float(p["y_m"]) * sy))
        color = (255, 0, 255) if gid == TRACK_ID else (220, 220, 220)
        cv2.circle(canvas, (x, y), 7 if gid == TRACK_ID else 5, color, -1, cv2.LINE_AA)
        cv2.putText(canvas, f"L{gid}", (x + 7, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.44, color, 1, cv2.LINE_AA)
    cv2.putText(canvas, "depth-corrected LEFT local minimap", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def render_side_by_side(detections: dict[str, Any], timeline: dict[str, Any]) -> Path:
    start_frame = max(0, FRAME_INDEX - 150)
    end_frame = min(len(detections["frames"]), FRAME_INDEX + 151)
    cap = cv2.VideoCapture(str(LEFT_VIDEO))
    if not cap.isOpened():
        raise RuntimeError(f"could not open {LEFT_VIDEO}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_h = 720
    left_w = int(round(src_w * out_h / src_h))
    mini_w = 900
    out_path = OUT_DIR / f"game4_left_detection_tracks_plus_depth_corrected_minimap_frames_{start_frame}_{end_frame - 1}.mp4"
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (left_w + mini_w, out_h))
    trails: dict[int, deque[tuple[int, int]]] = defaultdict(lambda: deque(maxlen=30))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    idx = start_frame
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx >= end_frame or idx >= len(detections["frames"]) or idx >= len(timeline["frames"]):
            break
        for tr in detections["frames"][idx].get("tracks", []):
            if tr.get("class_name") != "person":
                continue
            if int(tr.get("local_track_id", -1)) < 0:
                continue
            x1, y1, x2, y2 = [int(round(v)) for v in tr["bbox_xyxy"]]
            tid = int(tr["local_track_id"])
            color = _color(tid)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.circle(frame, tuple(int(round(v)) for v in tr["bottom_center_px"]), 4, (0, 255, 255), -1)
            cv2.putText(frame, f"L{tid} {float(tr.get('score', 0.0)):.2f}", (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2, cv2.LINE_AA)
        cv2.rectangle(frame, (0, 0), (600, 36), (0, 0, 0), -1)
        cv2.putText(frame, f"LEFT detections + local tracks | frame {idx}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
        left = cv2.resize(frame, (left_w, out_h))
        minimap = draw_frame_minimap(timeline["frames"][idx]["players"], (mini_w, out_h))
        # Add lightweight trails on the minimap.
        margin = 26
        sx = (mini_w - 2 * margin) / FIELD_LENGTH_M
        sy = (out_h - 2 * margin) / FIELD_WIDTH_M
        for p in timeline["frames"][idx]["players"]:
            gid = int(p["global_player_id"])
            trails[gid].append((margin + int(round(float(p["x_m"]) * sx)), margin + int(round(float(p["y_m"]) * sy))))
        for gid, pts in trails.items():
            if len(pts) < 2:
                continue
            color = (255, 0, 255) if gid == TRACK_ID else (180, 180, 180)
            cv2.polylines(minimap, [np.asarray(list(pts), dtype=np.int32)], False, color, 1, cv2.LINE_AA)
        writer.write(np.hstack([left, minimap]))
        idx += 1
    cap.release()
    writer.release()
    return out_path


def write_candidate_yaml(solution: dict[str, Any]) -> None:
    inliers = [row for row in solution["anchors"] if row["is_inlier"]]
    payload = {
        "field": {"length_m": FIELD_LENGTH_M, "width_m": FIELD_WIDTH_M},
        "coordinate_space": "fisheye_undistorted_balance_0.000",
        "image_points_space": "fisheye_undistorted_balance_0.000",
        "runtime_input_space": "raw_image_space",
        "detection_transform_before_homography": "fisheye",
        "intrinsics_reference": "product_pipeline/calibration/camera_intrinsics_fisheye_checkerboard_runtime.json",
        "undistort_mode": "fisheye",
        "fisheye_balance": 0.0,
        "source_note": "DIAGNOSTIC left-camera old-pose candidate. Far-depth rows remapped W=0/5/10 -> W=0/2.5/5.0. Not a promoted full-field calibration.",
        "left_camera": {
            "image_size_px": {"width_px": 1920, "height_px": 1080},
            "coordinate_space": "fisheye_undistorted_balance_0.000",
            "cone_ids": [str(row["id"]) for row in inliers],
            "image_points": [[float(row["undistorted_u"]), float(row["undistorted_v"])] for row in inliers],
            "field_points_m": [[float(row["L"]), float(row["W"])] for row in inliers],
            "audit_metrics": solution["metrics"],
            "homography_img_to_field": solution["homography_img_to_field"],
        },
    }
    with (OUT_DIR / "calibration_oldpose_depth_corrected_left.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    intrinsics = load_json(INTRINSICS_PATH)["cameras"]["left_camera"]
    anchors = transform_anchors(remapped_left_anchors(), intrinsics)
    solution = solve_left(anchors)
    detections, projection_audit = project_left_detections(solution, intrinsics)
    timeline = build_left_timeline(detections)
    l7_audit = render_l7_audit(solution, detections, timeline, intrinsics)
    write_json(OUT_DIR / "calibration_oldpose_depth_corrected_cam0.json", solution)
    write_candidate_yaml(solution)
    write_json(OUT_DIR / "detections_left_tracks_depth_corrected.json", detections)
    write_json(OUT_DIR / "field_map_timeline_left_depth_corrected_local_only.json", timeline)
    write_json(OUT_DIR / "projection_audit_depth_corrected.json", {"solution_metrics": solution["metrics"], "projection_audit": projection_audit, "l7_audit": l7_audit})
    export_field_map_overlay(
        timeline,
        FIELD_SPEC,
        OUT_DIR / "field_map_overlay_left_depth_corrected_local_only.mp4",
        fps=30.0,
        trail_frames=30,
        pixels_per_meter=28.0,
    )
    side_by_side = render_side_by_side(detections, timeline)
    print(json.dumps({"solution_metrics": solution["metrics"], "projection_audit": projection_audit, "l7_audit": l7_audit, "side_by_side": str(side_by_side.relative_to(REPO))}, indent=2))


if __name__ == "__main__":
    main()
