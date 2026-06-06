#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]

CAMERA_ALIASES = {
    "cam0": "cam0",
    "left": "cam0",
    "left_camera": "cam0",
    "cam1": "cam1",
    "right": "cam1",
    "right_camera": "cam1",
}


@dataclass(frozen=True)
class WorldPoint:
    cone_id: str
    world_x_m: float
    world_y_m: float


@dataclass(frozen=True)
class ClickPoint:
    cone_id: str
    world_x_m: float
    world_y_m: float
    pixel_x: float
    pixel_y: float


@dataclass(frozen=True)
class CalibrationTransform:
    mode: str
    image_size_px: tuple[int, int] | None
    K: np.ndarray | None = None
    dist: np.ndarray | None = None
    P: np.ndarray | None = None
    balance: float | None = None
    source: str | None = None

    @property
    def coordinate_space(self) -> str:
        if self.mode == "none":
            return "raw_image_space"
        if self.mode == "fisheye":
            bal = 0.0 if self.balance is None else float(self.balance)
            return f"fisheye_undistorted_balance_{bal:.3f}"
        return "pinhole_undistorted_space"


def _canonical_camera(camera: str) -> str:
    key = str(camera).strip().lower()
    if key not in CAMERA_ALIASES:
        raise ValueError(f"Unsupported camera '{camera}'. Use cam0/cam1.")
    return CAMERA_ALIASES[key]


def _camera_section_name(camera: str) -> str:
    return "left_camera" if _canonical_camera(camera) == "cam0" else "right_camera"


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def _write_json(path: Path, payload: Any) -> None:
    _ensure_parent(path)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Iterable[dict[str, Any]]) -> None:
    _ensure_parent(path)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _write_image(path: Path, image: np.ndarray) -> None:
    _ensure_parent(path)
    ok = cv2.imwrite(str(path), image)
    if not ok:
        raise RuntimeError(f"Failed to write image: {path}")


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return payload


def _pick_first_present(row: dict[str, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        value = row.get(key)
        if value not in (None, ""):
            return value
    return None


def _pick_first_non_none(*values: Any) -> Any:
    for value in values:
        if value is not None:
            return value
    return None


def load_world_points_csv(path: Path) -> list[WorldPoint]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows: list[WorldPoint] = []
        for idx, row in enumerate(reader, start=2):
            cone_id = str(row.get("ConeID") or row.get("cone_id") or row.get("marker_id") or "").strip()
            if not cone_id:
                raise ValueError(f"Missing ConeID at {path}:{idx}")
            x_raw = row.get("WorldX_m") or row.get("world_x_m") or row.get("x_m")
            y_raw = row.get("WorldY_m") or row.get("world_y_m") or row.get("y_m")
            if x_raw in (None, "") or y_raw in (None, ""):
                raise ValueError(f"Missing world coordinates at {path}:{idx}")
            rows.append(WorldPoint(cone_id=cone_id, world_x_m=float(x_raw), world_y_m=float(y_raw)))
    if not rows:
        raise ValueError(f"World points CSV is empty: {path}")
    ids = [row.cone_id for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate ConeID values in {path}")
    return rows


def load_click_points_csv(path: Path) -> list[ClickPoint]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows: list[ClickPoint] = []
        for idx, row in enumerate(reader, start=2):
            cone_id = str(row.get("ConeID") or row.get("cone_id") or "").strip()
            if not cone_id:
                raise ValueError(f"Missing ConeID at {path}:{idx}")
            world_x = _pick_first_present(row, ["WorldX_m", "world_x_m"])
            world_y = _pick_first_present(row, ["WorldY_m", "world_y_m"])
            pixel_x = _pick_first_present(row, ["PixelX", "pixel_x", "u"])
            pixel_y = _pick_first_present(row, ["PixelY", "pixel_y", "v"])
            if any(value in (None, "") for value in (world_x, world_y, pixel_x, pixel_y)):
                raise ValueError(f"Missing required click columns at {path}:{idx}")
            rows.append(
                ClickPoint(
                    cone_id=cone_id,
                    world_x_m=float(world_x),
                    world_y_m=float(world_y),
                    pixel_x=float(pixel_x),
                    pixel_y=float(pixel_y),
                )
            )
    if len(rows) < 4:
        raise ValueError(f"Need at least 4 clicked points in {path}, got {len(rows)}")
    ids = [row.cone_id for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate ConeID values in {path}")
    return rows


def load_click_points_json(path: Path, camera: str) -> list[ClickPoint]:
    payload = _read_json(path)
    section = _camera_section_name(camera)
    world_index: dict[str, tuple[float, float]] = {}
    rows: list[ClickPoint] = []

    if section in payload and isinstance(payload[section], list):
        for row in payload[section]:
            cone_id = str(row.get("cone_id") or row.get("ConeID") or "").strip()
            if not cone_id:
                continue
            if "field_xy_m" in row and isinstance(row["field_xy_m"], (list, tuple)) and len(row["field_xy_m"]) == 2:
                world_index[cone_id] = (float(row["field_xy_m"][0]), float(row["field_xy_m"][1]))
            if "world_x_m" in row and "world_y_m" in row:
                world_index[cone_id] = (float(row["world_x_m"]), float(row["world_y_m"]))
        for row in payload[section]:
            cone_id = str(row.get("cone_id") or row.get("ConeID") or "").strip()
            if not cone_id:
                continue
            u = row.get("u") if row.get("u") is not None else row.get("pixel_x")
            v = row.get("v") if row.get("v") is not None else row.get("pixel_y")
            if u is None or v is None:
                continue
            if cone_id not in world_index:
                continue
            wx, wy = world_index[cone_id]
            rows.append(ClickPoint(cone_id=cone_id, world_x_m=wx, world_y_m=wy, pixel_x=float(u), pixel_y=float(v)))

    if not rows and "rows" in payload and isinstance(payload["rows"], list):
        for row in payload["rows"]:
            camera_raw = str(row.get("camera") or row.get("camera_id") or "").strip()
            if not camera_raw:
                continue
            camera_value = _canonical_camera(camera_raw)
            if camera_value != _canonical_camera(camera):
                continue
            status = str(row.get("status") or "").strip().lower()
            if status and status not in {"manually_clicked", "user_approved", "clicked"}:
                continue
            pixel_x = _pick_first_present(row, ["pixel_x", "pixel_u"])
            pixel_y = _pick_first_present(row, ["pixel_y", "pixel_v"])
            world_x = _pick_first_present(row, ["world_x_m"])
            world_y = _pick_first_present(row, ["world_y_m"])
            cone_id = str(row.get("cone_id") or row.get("point_id") or "").strip()
            if pixel_x is None or pixel_y is None or world_x is None or world_y is None or not cone_id:
                continue
            rows.append(
                ClickPoint(
                    cone_id=cone_id,
                    world_x_m=float(world_x),
                    world_y_m=float(world_y),
                    pixel_x=float(pixel_x),
                    pixel_y=float(pixel_y),
                )
            )
    if len(rows) < 4:
        raise ValueError(f"Need at least 4 valid points in JSON click payload for {camera}: {path}")
    return rows


def _load_npz_payload(path: Path) -> dict[str, Any]:
    data = np.load(path)
    return {key: data[key] for key in data.files}


def load_transform(camera: str, camera_calib: Path | None, undistort_mode: str, fisheye_balance: float) -> CalibrationTransform:
    mode = str(undistort_mode).strip().lower()
    if mode == "none" or camera_calib is None:
        return CalibrationTransform(mode="none", image_size_px=None, source=str(camera_calib) if camera_calib else None)

    if camera_calib.suffix.lower() == ".npz":
        payload = _load_npz_payload(camera_calib)
        if "K" in payload and "D" in payload:
            image_size = _pick_first_non_none(payload.get("image_size"), payload.get("DIM"), payload.get("dim"))
            width = int(image_size[0]) if image_size is not None else 0
            height = int(image_size[1]) if image_size is not None else 0
            K = np.asarray(payload["K"], dtype=np.float64)
            D = np.asarray(payload["D"], dtype=np.float64).reshape(-1, 1)
            P = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
                K,
                D,
                (width, height),
                np.eye(3, dtype=np.float64),
                balance=float(fisheye_balance),
            )
            return CalibrationTransform(
                mode="fisheye",
                image_size_px=(width, height),
                K=K,
                dist=D,
                P=P,
                balance=float(fisheye_balance),
                source=str(camera_calib),
            )
        if "camera_matrix" in payload and "dist_coeffs" in payload:
            image_size = payload.get("image_size")
            width = int(image_size[0]) if image_size is not None else 0
            height = int(image_size[1]) if image_size is not None else 0
            K = np.asarray(payload["camera_matrix"], dtype=np.float64)
            dist = np.asarray(payload["dist_coeffs"], dtype=np.float64)
            return CalibrationTransform(
                mode="pinhole",
                image_size_px=(width, height),
                K=K,
                dist=dist,
                P=K,
                source=str(camera_calib),
            )
        raise ValueError(f"Unsupported NPZ calibration schema: {camera_calib}")

    payload = _read_json(camera_calib)
    section_name = _camera_section_name(camera)
    section = payload.get(section_name)
    if isinstance(section, dict):
        payload = section
    if mode == "pinhole":
        K = np.asarray(payload["K"], dtype=np.float64)
        dist = np.asarray(payload["dist"], dtype=np.float64)
        size = payload.get("image_size_px") or {}
        image_size = None
        if size:
            image_size = (int(size.get("width_px", 0)), int(size.get("height_px", 0)))
        return CalibrationTransform(mode="pinhole", image_size_px=image_size, K=K, dist=dist, P=K, source=str(camera_calib))
    if mode == "fisheye":
        K = np.asarray(payload.get("fisheye_K") or payload.get("K"), dtype=np.float64)
        dist = np.asarray(payload.get("fisheye_D") or payload.get("D"), dtype=np.float64).reshape(-1, 1)
        size = payload.get("image_size_px") or _read_json(camera_calib).get("image_size_px") or {}
        width = int(size.get("width_px", 0))
        height = int(size.get("height_px", 0))
        balance_key = f"{float(fisheye_balance):.1f}"
        if "newK_by_balance" in payload and balance_key in payload["newK_by_balance"]:
            P = np.asarray(payload["newK_by_balance"][balance_key], dtype=np.float64)
        elif "newK_P" in payload:
            P = np.asarray(payload["newK_P"], dtype=np.float64)
        else:
            P = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
                K,
                dist,
                (width, height),
                np.eye(3, dtype=np.float64),
                balance=float(fisheye_balance),
            )
        return CalibrationTransform(
            mode="fisheye",
            image_size_px=(width, height) if width > 0 and height > 0 else None,
            K=K,
            dist=dist,
            P=P,
            balance=float(fisheye_balance),
            source=str(camera_calib),
        )
    raise ValueError(f"Unsupported undistort mode: {mode}")


def transform_image(frame_bgr: np.ndarray, transform: CalibrationTransform) -> np.ndarray:
    if transform.mode == "none":
        return frame_bgr.copy()
    height, width = frame_bgr.shape[:2]
    if transform.mode == "fisheye":
        return cv2.fisheye.undistortImage(frame_bgr, transform.K, transform.dist, Knew=transform.P, new_size=(width, height))
    return cv2.undistort(frame_bgr, transform.K, transform.dist, None, transform.P)


def transform_points(points_xy: np.ndarray, transform: CalibrationTransform) -> np.ndarray:
    points = np.asarray(points_xy, dtype=np.float64).reshape(-1, 1, 2)
    if transform.mode == "none":
        return points.reshape(-1, 2).astype(np.float32)
    if transform.mode == "fisheye":
        out = cv2.fisheye.undistortPoints(points, transform.K, transform.dist, P=transform.P)
    else:
        out = cv2.undistortPoints(points, transform.K, transform.dist, P=transform.P)
    return out.reshape(-1, 2).astype(np.float32)


def _laplacian_score(frame_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _frame_count(video_path: Path) -> int:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return count


def extract_best_frame(
    *,
    video_path: Path,
    transform: CalibrationTransform,
    out_dir: Path,
    camera: str,
    anchor_frame: int | None,
    search_radius: int,
    step: int,
    max_samples: int,
) -> dict[str, Any]:
    camera_name = _canonical_camera(camera)
    total_frames = _frame_count(video_path)
    if total_frames <= 0:
        raise RuntimeError(f"Video has no frames: {video_path}")
    if anchor_frame is None:
        anchor_frame = min(total_frames // 2, max(0, total_frames - 1))
    anchor_frame = max(0, min(int(anchor_frame), total_frames - 1))
    search_radius = max(0, int(search_radius))
    step = max(1, int(step))
    frame_indices = list(range(max(0, anchor_frame - search_radius), min(total_frames - 1, anchor_frame + search_radius) + 1, step))
    if anchor_frame not in frame_indices:
        frame_indices.append(anchor_frame)
        frame_indices = sorted(set(frame_indices))
    if len(frame_indices) > max_samples:
        stride = max(1, math.ceil(len(frame_indices) / max_samples))
        frame_indices = frame_indices[::stride]
        if anchor_frame not in frame_indices:
            frame_indices.append(anchor_frame)
            frame_indices = sorted(set(frame_indices))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    best: dict[str, Any] | None = None
    samples: list[dict[str, Any]] = []
    for frame_index in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
        ok, raw_frame = cap.read()
        if not ok or raw_frame is None:
            continue
        working_frame = transform_image(raw_frame, transform)
        sharpness = _laplacian_score(working_frame)
        sample = {"frame_index": int(frame_index), "sharpness": sharpness}
        samples.append(sample)
        if best is None or sharpness > float(best["sharpness"]):
            best = {
                "frame_index": int(frame_index),
                "sharpness": sharpness,
                "raw_frame": raw_frame,
                "working_frame": working_frame,
            }
    cap.release()
    if best is None:
        raise RuntimeError(f"Failed to read candidate frames from {video_path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / f"representative_{camera_name}_raw.png"
    working_path = out_dir / f"representative_{camera_name}.png"
    _write_image(raw_path, best["raw_frame"])
    _write_image(working_path, best["working_frame"])

    manifest = {
        "camera": camera_name,
        "video_path": str(video_path),
        "coordinate_space": transform.coordinate_space,
        "anchor_frame_index": int(anchor_frame),
        "search_radius_frames": int(search_radius),
        "step_frames": int(step),
        "samples_evaluated": samples,
        "selected_frame_index": int(best["frame_index"]),
        "selected_sharpness": float(best["sharpness"]),
        "raw_image_path": str(raw_path),
        "working_image_path": str(working_path),
    }
    manifest_path = out_dir / f"representative_{camera_name}_manifest.json"
    _write_json(manifest_path, manifest)
    manifest["manifest_path"] = str(manifest_path)
    return manifest


def _fit_text(image: np.ndarray, text: str, org: tuple[int, int], color: tuple[int, int, int], scale: float = 0.6, thickness: int = 2) -> None:
    cv2.putText(image, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def run_click_session(
    *,
    camera: str,
    image_path: Path,
    world_points_path: Path,
    out_csv: Path,
    display_scale: float,
    overwrite: bool,
) -> dict[str, Any]:
    if out_csv.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {out_csv}. Use --overwrite to replace it.")
    world_points = load_world_points_csv(world_points_path)
    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"Failed to read image: {image_path}")
    height, width = image.shape[:2]
    print(f"[{_canonical_camera(camera)}] image_shape(h,w)=({height},{width}); display_scale={display_scale}; saved_coords_space=source_image_pixels")

    selected: tuple[int, int] | None = None
    rows: list[dict[str, Any]] = []
    saved_points: list[tuple[str, int, int]] = []
    window_name = f"calibration-click:{_canonical_camera(camera)}"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    def on_mouse(event: int, x: int, y: int, flags: int, param: Any) -> None:
        nonlocal selected
        if event == cv2.EVENT_LBUTTONDOWN:
            src_x = int(round(x / display_scale))
            src_y = int(round(y / display_scale))
            src_x = max(0, min(src_x, width - 1))
            src_y = max(0, min(src_y, height - 1))
            selected = (src_x, src_y)

    cv2.setMouseCallback(window_name, on_mouse)

    try:
        for idx, point in enumerate(world_points, start=1):
            selected = None
            while True:
                frame = image.copy()
                for cone_id, px, py in saved_points:
                    cv2.circle(frame, (px, py), 5, (0, 255, 0), -1)
                    _fit_text(frame, cone_id, (px + 8, py - 8), (0, 255, 0), 0.5, 2)
                _fit_text(frame, f"{_canonical_camera(camera)} [{idx}/{len(world_points)}] {point.cone_id} world=({point.world_x_m:.3f}, {point.world_y_m:.3f})m", (20, 35), (0, 0, 0), 0.7, 2)
                _fit_text(frame, "Left-click=select  Enter=save  S=skip  Q=abort", (20, 68), (0, 0, 0), 0.6, 2)
                if selected is not None:
                    cv2.drawMarker(frame, selected, (0, 200, 255), cv2.MARKER_CROSS, 24, 2)
                    _fit_text(frame, f"selected=({selected[0]}, {selected[1]})", (20, 100), (0, 200, 255), 0.6, 2)
                display_frame = frame if display_scale == 1.0 else cv2.resize(frame, None, fx=display_scale, fy=display_scale, interpolation=cv2.INTER_LINEAR)
                cv2.imshow(window_name, display_frame)
                key = cv2.waitKey(20) & 0xFF
                if key in (13, 10) and selected is not None:
                    rows.append({
                        "ConeID": point.cone_id,
                        "WorldX_m": f"{point.world_x_m:.6f}",
                        "WorldY_m": f"{point.world_y_m:.6f}",
                        "PixelX": f"{float(selected[0]):.3f}",
                        "PixelY": f"{float(selected[1]):.3f}",
                    })
                    saved_points.append((point.cone_id, selected[0], selected[1]))
                    break
                if key in (ord("s"), ord("S")):
                    break
                if key in (ord("q"), ord("Q"), 27):
                    raise KeyboardInterrupt("User aborted click session")
    finally:
        cv2.destroyWindow(window_name)

    _write_csv(out_csv, ["ConeID", "WorldX_m", "WorldY_m", "PixelX", "PixelY"], rows)
    return {
        "camera": _canonical_camera(camera),
        "image_path": str(image_path),
        "world_points_path": str(world_points_path),
        "clicked_points_path": str(out_csv),
        "saved_points": len(rows),
        "skipped_points": len(world_points) - len(rows),
        "display_scale": float(display_scale),
    }


def _field_bounds(world_points: Sequence[ClickPoint]) -> tuple[float, float]:
    max_x = max(point.world_x_m for point in world_points)
    max_y = max(point.world_y_m for point in world_points)
    return float(max_x), float(max_y)


def _project_image_points(image_points: np.ndarray, homography: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(image_points.reshape(-1, 1, 2).astype(np.float32), homography.astype(np.float32)).reshape(-1, 2)


def _inverse_project_world_points(world_points_xy: np.ndarray, homography: np.ndarray) -> np.ndarray:
    inv_h = np.linalg.inv(homography)
    return cv2.perspectiveTransform(world_points_xy.reshape(-1, 1, 2).astype(np.float32), inv_h.astype(np.float32)).reshape(-1, 2)


def _audit_rows(click_points: Sequence[ClickPoint], homography: np.ndarray, inlier_mask: Sequence[bool]) -> list[dict[str, Any]]:
    image_xy = np.asarray([[row.pixel_x, row.pixel_y] for row in click_points], dtype=np.float32)
    world_xy = np.asarray([[row.world_x_m, row.world_y_m] for row in click_points], dtype=np.float32)
    projected = _project_image_points(image_xy, homography)
    lower_threshold = np.percentile(world_xy[:, 1], 66.0)
    rows: list[dict[str, Any]] = []
    for idx, row in enumerate(click_points):
        px, py = projected[idx]
        ax, ay = world_xy[idx]
        err = float(np.linalg.norm(projected[idx] - world_xy[idx]))
        rows.append({
            "ConeID": row.cone_id,
            "ActualWorldX": float(ax),
            "ActualWorldY": float(ay),
            "ProjectedWorldX": float(px),
            "ProjectedWorldY": float(py),
            "ErrorMeters": err,
            "Inlier/Outlier": "Inlier" if bool(inlier_mask[idx]) else "Outlier",
            "LowerBand": bool(float(row.world_y_m) >= float(lower_threshold)),
            "PixelX": float(row.pixel_x),
            "PixelY": float(row.pixel_y),
        })
    return rows


def _render_grid_overlay(image: np.ndarray, homography: np.ndarray, world_points: Sequence[ClickPoint], title: str, audit_rows: Sequence[dict[str, Any]] | None = None) -> np.ndarray:
    canvas = image.copy()
    xs = sorted({float(row.world_x_m) for row in world_points})
    ys = sorted({float(row.world_y_m) for row in world_points})
    max_x, max_y = _field_bounds(world_points)

    def draw_world_polyline(world_xy_list: list[tuple[float, float]], color: tuple[int, int, int], thickness: int) -> None:
        if len(world_xy_list) < 2:
            return
        pts = np.asarray(world_xy_list, dtype=np.float32)
        img_pts = _inverse_project_world_points(pts, homography)
        finite = np.isfinite(img_pts).all(axis=1)
        if np.count_nonzero(finite) < 2:
            return
        valid = img_pts[finite].astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(canvas, [valid], False, color, thickness, cv2.LINE_AA)

    for x in xs:
        draw_world_polyline([(x, y) for y in np.linspace(0.0, max_y, num=150)], (255, 80, 80), 1)
    for y in ys:
        draw_world_polyline([(x, y) for x in np.linspace(0.0, max_x, num=200)], (80, 220, 255), 1)
    border = [(0.0, 0.0), (max_x, 0.0), (max_x, max_y), (0.0, max_y), (0.0, 0.0)]
    draw_world_polyline(border, (240, 240, 240), 2)

    if audit_rows:
        for row in audit_rows:
            px = int(round(float(row["PixelX"])))
            py = int(round(float(row["PixelY"])))
            color = (0, 220, 0) if row["Inlier/Outlier"] == "Inlier" else (0, 0, 255)
            cv2.circle(canvas, (px, py), 5, color, -1)
            cv2.circle(canvas, (px, py), 12, color, 2)
            _fit_text(canvas, f"{row['ConeID']} {row['ErrorMeters']:.2f}m", (px + 8, py - 8), color, 0.45, 2)
    _fit_text(canvas, title, (20, 30), (255, 255, 255), 0.8, 2)
    return canvas


def _compose_side_by_side(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    target_height = max(left.shape[0], right.shape[0])

    def resize_keep_h(image: np.ndarray, height: int) -> np.ndarray:
        if image.shape[0] == height:
            return image
        scale = height / float(image.shape[0])
        width = int(round(image.shape[1] * scale))
        return cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)

    left_r = resize_keep_h(left, target_height)
    right_r = resize_keep_h(right, target_height)
    spacer = np.full((target_height, 16, 3), 18, dtype=np.uint8)
    return np.concatenate([left_r, spacer, right_r], axis=1)


def compute_calibration_audit(
    *,
    camera: str,
    world_points_path: Path,
    clicked_points_path: Path,
    calibration_frame_path: Path,
    validation_frame_path: Path | None,
    out_dir: Path,
    ransac_threshold_m: float,
    fail_mean_error_m: float,
    fail_lower_error_m: float,
) -> dict[str, Any]:
    camera_name = _canonical_camera(camera)
    calibration_frame = cv2.imread(str(calibration_frame_path))
    if calibration_frame is None:
        raise RuntimeError(f"Failed to read calibration frame: {calibration_frame_path}")
    validation_frame = None
    if validation_frame_path is not None:
        validation_frame = cv2.imread(str(validation_frame_path))
        if validation_frame is None:
            raise RuntimeError(f"Failed to read validation frame: {validation_frame_path}")

    _ = load_world_points_csv(world_points_path)
    click_points = load_click_points_csv(clicked_points_path) if clicked_points_path.suffix.lower() == ".csv" else load_click_points_json(clicked_points_path, camera)

    image_xy = np.asarray([[row.pixel_x, row.pixel_y] for row in click_points], dtype=np.float32)
    world_xy = np.asarray([[row.world_x_m, row.world_y_m] for row in click_points], dtype=np.float32)

    homography, inliers = cv2.findHomography(image_xy, world_xy, cv2.RANSAC, ransacReprojThreshold=float(ransac_threshold_m))
    if homography is None:
        homography, inliers = cv2.findHomography(image_xy, world_xy, 0)
    if homography is None:
        raise RuntimeError(f"Failed to solve homography for {camera_name}")
    if inliers is None:
        inlier_mask = [True] * len(click_points)
    else:
        inlier_mask = [bool(value) for value in inliers.reshape(-1).tolist()]

    audit_rows = _audit_rows(click_points, homography, inlier_mask)
    errors = np.asarray([row["ErrorMeters"] for row in audit_rows], dtype=np.float64)
    lower_rows = [row for row in audit_rows if bool(row["LowerBand"])]
    lower_errors = np.asarray([row["ErrorMeters"] for row in lower_rows], dtype=np.float64) if lower_rows else np.asarray([], dtype=np.float64)
    mean_error = float(np.mean(errors))
    rmse = float(np.sqrt(np.mean(np.square(errors))))
    median_error = float(np.median(errors))
    max_error = float(np.max(errors))
    lower_mean_error = float(np.mean(lower_errors)) if lower_rows else None
    lower_max_error = float(np.max(lower_errors)) if lower_rows else None

    outliers = [row for row in audit_rows if row["Inlier/Outlier"] == "Outlier"]
    high_errors = [row for row in audit_rows if float(row["ErrorMeters"]) > float(fail_mean_error_m)]
    likely_bad = [row["ConeID"] for row in sorted(high_errors, key=lambda item: float(item["ErrorMeters"]), reverse=True)[:2]]
    if not likely_bad:
        likely_bad = [row["ConeID"] for row in sorted(outliers, key=lambda item: float(item["ErrorMeters"]), reverse=True)[:2]]

    verdict_fail_reasons: list[str] = []
    if mean_error > float(fail_mean_error_m):
        verdict_fail_reasons.append(f"mean_error_gt_{fail_mean_error_m:.2f}m")
    if lower_mean_error is not None and lower_mean_error > float(fail_lower_error_m):
        verdict_fail_reasons.append(f"lower_band_mean_error_gt_{fail_lower_error_m:.2f}m")
    passed = not verdict_fail_reasons

    overlay_cal = _render_grid_overlay(calibration_frame, homography, click_points, f"{camera_name} calibration frame", audit_rows)
    if validation_frame is not None:
        overlay_val = _render_grid_overlay(validation_frame, homography, click_points, f"{camera_name} validation frame")
        visual_overlay = _compose_side_by_side(overlay_cal, overlay_val)
    else:
        visual_overlay = overlay_cal

    out_dir.mkdir(parents=True, exist_ok=True)
    audit_path = out_dir / f"reprojection_audit_{camera_name}.csv"
    overlay_path = out_dir / f"visual_overlay_{camera_name}.png"
    calibration_path = out_dir / f"calibration_{camera_name}.json"

    _write_csv(
        audit_path,
        ["ConeID", "ActualWorldX", "ActualWorldY", "ProjectedWorldX", "ProjectedWorldY", "ErrorMeters", "Inlier/Outlier"],
        [{key: row[key] for key in ["ConeID", "ActualWorldX", "ActualWorldY", "ProjectedWorldX", "ProjectedWorldY", "ErrorMeters", "Inlier/Outlier"]} for row in audit_rows],
    )
    _write_image(overlay_path, visual_overlay)

    payload = {
        "camera": camera_name,
        "world_points_path": str(world_points_path),
        "clicked_points_path": str(clicked_points_path),
        "calibration_frame_path": str(calibration_frame_path),
        "validation_frame_path": str(validation_frame_path) if validation_frame_path else None,
        "homography_image_to_field": homography.tolist(),
        "inlier_count": int(sum(inlier_mask)),
        "point_count": int(len(click_points)),
        "mean_error_m": mean_error,
        "rmse_m": rmse,
        "median_error_m": median_error,
        "max_error_m": max_error,
        "lower_band_mean_error_m": lower_mean_error,
        "lower_band_max_error_m": lower_max_error,
        "ransac_threshold_m": float(ransac_threshold_m),
        "passed": bool(passed),
        "fail_reasons": verdict_fail_reasons,
        "likely_bad_click_or_id_cones": likely_bad,
        "outlier_cones": [row["ConeID"] for row in outliers],
        "outputs": {
            "calibration_json": str(calibration_path),
            "reprojection_audit_csv": str(audit_path),
            "visual_overlay_png": str(overlay_path),
        },
    }
    _write_json(calibration_path, payload)
    return payload


def convert_click_json_to_csv(*, camera: str, click_json: Path, out_csv: Path) -> dict[str, Any]:
    rows = load_click_points_json(click_json, camera)
    _write_csv(
        out_csv,
        ["ConeID", "WorldX_m", "WorldY_m", "PixelX", "PixelY"],
        [
            {
                "ConeID": row.cone_id,
                "WorldX_m": f"{row.world_x_m:.6f}",
                "WorldY_m": f"{row.world_y_m:.6f}",
                "PixelX": f"{row.pixel_x:.3f}",
                "PixelY": f"{row.pixel_y:.3f}",
            }
            for row in rows
        ],
    )
    return {"camera": _canonical_camera(camera), "click_json": str(click_json), "click_csv": str(out_csv), "point_count": len(rows)}


def _parse_common_transform_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--camera", required=True, help="cam0 or cam1")
    parser.add_argument("--camera-calib", type=Path, default=None, help="Optional .npz or .json intrinsics file")
    parser.add_argument("--undistort-mode", choices=["none", "pinhole", "fisheye"], default="none")
    parser.add_argument("--fisheye-balance", type=float, default=0.0)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Calibration audit workflow for per-camera field homography.")
    sub = parser.add_subparsers(dest="command", required=True)

    extract = sub.add_parser("extract-frame", help="Extract a sharp representative frame in the chosen calibration coordinate space.")
    _parse_common_transform_args(extract)
    extract.add_argument("--video", type=Path, required=True)
    extract.add_argument("--out-dir", type=Path, required=True)
    extract.add_argument("--anchor-frame", type=int, default=None)
    extract.add_argument("--search-radius", type=int, default=120)
    extract.add_argument("--step", type=int, default=10)
    extract.add_argument("--max-samples", type=int, default=50)

    click = sub.add_parser("click", help="Interactive click collector that saves ConeID, world meters, and pixel coordinates.")
    click.add_argument("--camera", required=True)
    click.add_argument("--image", type=Path, required=True)
    click.add_argument("--world-points", type=Path, required=True)
    click.add_argument("--out-csv", type=Path, required=True)
    click.add_argument("--display-scale", type=float, default=1.0)
    click.add_argument("--overwrite", action="store_true")

    convert = sub.add_parser("convert-click-json", help="Convert an existing click JSON payload into the required CSV format.")
    convert.add_argument("--camera", required=True)
    convert.add_argument("--click-json", type=Path, required=True)
    convert.add_argument("--out-csv", type=Path, required=True)

    audit = sub.add_parser("audit", help="Solve robust homography, export calibration JSON, audit CSV, and visual overlays.")
    audit.add_argument("--camera", required=True)
    audit.add_argument("--world-points", type=Path, required=True)
    audit.add_argument("--clicked-points", type=Path, required=True)
    audit.add_argument("--calibration-frame", type=Path, required=True)
    audit.add_argument("--validation-frame", type=Path, default=None)
    audit.add_argument("--out-dir", type=Path, required=True)
    audit.add_argument("--ransac-threshold-m", type=float, default=0.75)
    audit.add_argument("--fail-mean-error-m", type=float, default=1.0)
    audit.add_argument("--fail-lower-error-m", type=float, default=1.0)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "extract-frame":
        transform = load_transform(args.camera, args.camera_calib, args.undistort_mode, args.fisheye_balance)
        manifest = extract_best_frame(
            video_path=args.video,
            transform=transform,
            out_dir=args.out_dir,
            camera=args.camera,
            anchor_frame=args.anchor_frame,
            search_radius=args.search_radius,
            step=args.step,
            max_samples=args.max_samples,
        )
        print(json.dumps(manifest, indent=2))
        return 0

    if args.command == "click":
        result = run_click_session(
            camera=args.camera,
            image_path=args.image,
            world_points_path=args.world_points,
            out_csv=args.out_csv,
            display_scale=float(args.display_scale),
            overwrite=bool(args.overwrite),
        )
        print(json.dumps(result, indent=2))
        return 0

    if args.command == "convert-click-json":
        result = convert_click_json_to_csv(camera=args.camera, click_json=args.click_json, out_csv=args.out_csv)
        print(json.dumps(result, indent=2))
        return 0

    if args.command == "audit":
        result = compute_calibration_audit(
            camera=args.camera,
            world_points_path=args.world_points,
            clicked_points_path=args.clicked_points,
            calibration_frame_path=args.calibration_frame,
            validation_frame_path=args.validation_frame,
            out_dir=args.out_dir,
            ransac_threshold_m=float(args.ransac_threshold_m),
            fail_mean_error_m=float(args.fail_mean_error_m),
            fail_lower_error_m=float(args.fail_lower_error_m),
        )
        print(json.dumps(result, indent=2))
        return 0

    raise AssertionError(f"Unhandled command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
