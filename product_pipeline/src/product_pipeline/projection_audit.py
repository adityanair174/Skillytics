from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import yaml

from .calibrate_field import load_calibration_points_payload, load_field_spec, solve_field_calibration
from .calibration_builder import load_click_points, load_cone_layout, save_calibration_points
from .io_models import FieldSpec, now_utc_iso
from .metric_projection import (
    build_projection_support_reference,
    clamp_to_field,
    classify_projection_support,
    parse_camera_intrinsics,
    project_point_to_field,
    undistort_point,
)


def _load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        payload = yaml.safe_load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"YAML root must be a mapping: {path}")
    return payload


def _load_json(path: Path) -> Dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON root must be a mapping: {path}")
    return payload


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _write_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(path), image)
    if not ok:
        raise RuntimeError(f"Failed to write image: {path}")


def _parse_xy(value: Any, field_name: str) -> List[float]:
    if isinstance(value, dict):
        return [float(value["x"]), float(value["y"])]
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return [float(value[0]), float(value[1])]
    raise ValueError(f"{field_name} must be [x, y] or {{x, y}}")


def load_marker_payload(path: Path) -> Dict[str, Any]:
    payload = _load_yaml(path)
    marker_rows = payload.get("markers")
    if not isinstance(marker_rows, list) or not marker_rows:
        raise ValueError("markers must be a non-empty list")

    markers: List[Dict[str, Any]] = []
    for idx, row in enumerate(marker_rows):
        if not isinstance(row, dict):
            raise ValueError(f"markers[{idx}] must be a mapping")
        marker_id = str(row.get("marker_id") or row.get("cone_id") or row.get("id") or "").strip()
        if not marker_id:
            raise ValueError(f"markers[{idx}].marker_id is required")
        markers.append(
            {
                "marker_id": marker_id,
                "field_xy_m": _parse_xy(row.get("field_xy_m"), f"markers[{idx}].field_xy_m"),
                "left_uv": _parse_xy(row.get("left_uv"), f"markers[{idx}].left_uv"),
                "right_uv": _parse_xy(row.get("right_uv"), f"markers[{idx}].right_uv"),
            }
        )
    return {
        "field": payload.get("field") or {},
        "markers": markers,
        "notes": list(payload.get("notes") or []),
    }


def build_marker_payload_from_clicks(
    *,
    cone_layout_path: Path,
    click_points_path: Path,
) -> Dict[str, Any]:
    cone_layout = load_cone_layout(cone_layout_path)
    click_points = load_click_points(click_points_path)
    left_points = dict(click_points.get("left_camera") or {})
    right_points = dict(click_points.get("right_camera") or {})

    common_ids = [
        cone_id for cone_id in cone_layout["cone_order"] if cone_id in left_points and cone_id in right_points
    ]
    if not common_ids:
        raise ValueError("No matched marker IDs found between cone layout and click payload")

    markers: List[Dict[str, Any]] = []
    for marker_id in common_ids:
        field_xy = cone_layout["cone_to_xy"][marker_id]
        left_uv = left_points[marker_id]
        right_uv = right_points[marker_id]
        markers.append(
            {
                "marker_id": str(marker_id),
                "field_xy_m": [float(field_xy[0]), float(field_xy[1])],
                "left_uv": [float(left_uv[0]), float(left_uv[1])],
                "right_uv": [float(right_uv[0]), float(right_uv[1])],
            }
        )
    return {
        "field": dict(cone_layout["field"]),
        "markers": markers,
        "notes": [
            f"Derived from cone layout {cone_layout_path}",
            f"Derived from click payload {click_points_path}",
        ],
    }


def _load_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise RuntimeError(f"Failed to load image: {path}")
    return image


def _load_frame(video_path: Path, frame_index: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
    ok, frame_bgr = cap.read()
    cap.release()
    if not ok or frame_bgr is None:
        raise RuntimeError(f"Failed to read frame {frame_index} from {video_path}")
    return frame_bgr


def _undistort_image(image_bgr: np.ndarray, camera_intrinsics: Dict[str, Any] | None) -> np.ndarray:
    K, dist = parse_camera_intrinsics(camera_intrinsics)
    if K is None or dist is None:
        return image_bgr
    return cv2.undistort(image_bgr, K, dist)


def _resolve_images(args: argparse.Namespace) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    if args.left_image and args.right_image:
        left = _load_image(args.left_image)
        right = _load_image(args.right_image)
        return (
            left,
            right,
            {
                "source": "images",
                "left_image": str(args.left_image),
                "right_image": str(args.right_image),
            },
        )
    if args.left_video and args.right_video:
        left = _load_frame(args.left_video, int(args.frame_index))
        right = _load_frame(args.right_video, int(args.frame_index))
        return (
            left,
            right,
            {
                "source": "videos",
                "left_video": str(args.left_video),
                "right_video": str(args.right_video),
                "frame_index": int(args.frame_index),
            },
        )
    raise ValueError("Provide either both --left-image/--right-image or both --left-video/--right-video")


def _project_field_xy_to_image(field_xy_m: List[float], homography_img_to_field: np.ndarray) -> List[float] | None:
    try:
        inv_h = np.linalg.inv(homography_img_to_field)
    except np.linalg.LinAlgError:
        return None
    field_np = np.asarray(field_xy_m, dtype=np.float32).reshape(1, 1, 2)
    projected = cv2.perspectiveTransform(field_np, inv_h).reshape(-1)
    if projected.size != 2:
        return None
    u = float(projected[0])
    v = float(projected[1])
    if not np.isfinite(u) or not np.isfinite(v):
        return None
    return [u, v]


def _infer_projection_mode(
    *,
    calibration_points_path: Path,
    explicit_mode: str,
    has_camera_intrinsics: bool,
) -> str:
    if explicit_mode != "auto":
        return explicit_mode
    if has_camera_intrinsics and "undistort" in calibration_points_path.stem.lower():
        return "undistorted_runtime_space"
    return "raw_image_space"


def _depth_band(y_m: float, field_spec: FieldSpec) -> str:
    if y_m <= (field_spec.width_m / 3.0):
        return "near"
    if y_m <= (2.0 * field_spec.width_m / 3.0):
        return "mid"
    return "far_lower_band"


def _field_to_pixel(
    x_m: float,
    y_m: float,
    field_spec: FieldSpec,
    *,
    pixels_per_meter: float = 28.0,
    margin_px: int = 42,
) -> Tuple[int, int]:
    x_clamped = min(max(float(x_m), 0.0), field_spec.length_m)
    y_clamped = min(max(float(y_m), 0.0), field_spec.width_m)
    px = int(round(margin_px + x_clamped * pixels_per_meter))
    py = int(round(margin_px + y_clamped * pixels_per_meter))
    return px, py


def _build_field_canvas(field_spec: FieldSpec, *, pixels_per_meter: float = 28.0, margin_px: int = 42) -> np.ndarray:
    width_px = int(round(field_spec.length_m * pixels_per_meter)) + 2 * margin_px
    height_px = int(round(field_spec.width_m * pixels_per_meter)) + 2 * margin_px
    canvas = np.full((height_px, width_px, 3), (20, 80, 35), dtype=np.uint8)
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
    center_x = margin_px + int(round((field_spec.length_m / 2.0) * pixels_per_meter))
    center_y = margin_px + int(round((field_spec.width_m / 2.0) * pixels_per_meter))
    cv2.line(canvas, (center_x, field_tl[1]), (center_x, field_br[1]), (220, 220, 220), 1)
    cv2.circle(canvas, (center_x, center_y), 3, (235, 235, 235), -1)
    return canvas


def _unexpected_edge_saturated(
    projected_unclamped_xy_m: List[float],
    projected_xy_m: List[float],
) -> bool:
    return bool(
        abs(float(projected_unclamped_xy_m[0]) - float(projected_xy_m[0])) > 0.05
        or abs(float(projected_unclamped_xy_m[1]) - float(projected_xy_m[1])) > 0.05
    )


def _percentile(values: List[float], pct: float) -> float | None:
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=np.float64), pct))


def _mean(values: List[float]) -> float | None:
    if not values:
        return None
    return float(np.mean(np.asarray(values, dtype=np.float64)))


def _summarize_marker_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    errors = [float(row["field_error_m"]) for row in rows]
    signed_x = [float(row["signed_x_error_m"]) for row in rows]
    signed_y = [float(row["signed_y_error_m"]) for row in rows]
    exact_rows = [row for row in rows if str(row["projection_quality"]) == "exact"]
    supported_rows = [row for row in rows if str(row["projection_quality"]) != "unsupported"]

    band_summary: Dict[str, Any] = {}
    for band_name in ("near", "mid", "far_lower_band"):
        band_rows = [row for row in rows if str(row["depth_band"]) == band_name]
        band_summary[band_name] = {
            "marker_count": int(len(band_rows)),
            "median_field_error_m": _percentile([float(row["field_error_m"]) for row in band_rows], 50.0),
            "p90_field_error_m": _percentile([float(row["field_error_m"]) for row in band_rows], 90.0),
            "signed_x_bias_m": _mean([float(row["signed_x_error_m"]) for row in band_rows]),
            "signed_y_bias_m": _mean([float(row["signed_y_error_m"]) for row in band_rows]),
        }

    return {
        "marker_count": int(len(rows)),
        "supported_marker_count": int(len(supported_rows)),
        "exact_marker_count": int(sum(1 for row in rows if str(row["projection_quality"]) == "exact")),
        "degraded_marker_count": int(sum(1 for row in rows if str(row["projection_quality"]) == "degraded")),
        "unsupported_marker_count": int(sum(1 for row in rows if str(row["projection_quality"]) == "unsupported")),
        "inside_anchor_hull_count": int(sum(1 for row in rows if row["inside_anchor_hull"] is True)),
        "outside_anchor_hull_count": int(sum(1 for row in rows if row["inside_anchor_hull"] is False)),
        "median_field_error_m": _percentile(errors, 50.0),
        "p90_field_error_m": _percentile(errors, 90.0),
        "signed_x_bias_m": _mean(signed_x),
        "signed_y_bias_m": _mean(signed_y),
        "exact_edge_saturated_count": int(sum(1 for row in exact_rows if bool(row["exact_edge_saturated"]))),
        "exact_edge_saturated_pct": (
            float(sum(1 for row in exact_rows if bool(row["exact_edge_saturated"])) * 100.0 / len(exact_rows))
            if exact_rows
            else None
        ),
        "supported_region": {
            "marker_count": int(len(supported_rows)),
            "median_field_error_m": _percentile([float(row["field_error_m"]) for row in supported_rows], 50.0),
            "p90_field_error_m": _percentile([float(row["field_error_m"]) for row in supported_rows], 90.0),
            "signed_x_bias_m": _mean([float(row["signed_x_error_m"]) for row in supported_rows]),
            "signed_y_bias_m": _mean([float(row["signed_y_error_m"]) for row in supported_rows]),
        },
        "by_depth_band": band_summary,
    }


def _audit_camera_markers(
    *,
    camera_id: str,
    markers: List[Dict[str, Any]],
    homography_img_to_field: np.ndarray,
    field_spec: FieldSpec,
    support_reference: Dict[str, Any] | None,
    camera_intrinsics: Dict[str, Any] | None,
    projection_mode: str,
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    uv_key = "left_uv" if camera_id == "left" else "right_uv"
    K, dist = parse_camera_intrinsics(camera_intrinsics)

    for marker in markers:
        field_xy = [float(marker["field_xy_m"][0]), float(marker["field_xy_m"][1])]
        image_uv_raw = [float(marker[uv_key][0]), float(marker[uv_key][1])]
        if projection_mode == "undistorted_runtime_space":
            if K is None or dist is None:
                raise ValueError(f"Missing camera intrinsics for {camera_id} undistorted audit mode")
            image_uv_audit = list(undistort_point(tuple(image_uv_raw), K, dist))
        else:
            image_uv_audit = list(image_uv_raw)
        projected_unclamped = list(project_point_to_field(tuple(image_uv_audit), homography_img_to_field))
        projected_clamped = list(clamp_to_field(tuple(projected_unclamped), field_spec))
        support_point = (
            tuple(image_uv_audit)
            if str((support_reference or {}).get("coordinate_space") or "raw_image_space")
            == "undistorted_runtime_space"
            else tuple(image_uv_raw)
        )
        support = (
            classify_projection_support(support_point, support_reference)
            if support_reference is not None
            else {
                "inside_anchor_hull": None,
                "distance_to_anchor_hull_px": None,
                "below_anchor_band_px": None,
                "projection_quality": "exact",
                "projection_support_score": 1.0,
            }
        )
        reprojected_image_uv = _project_field_xy_to_image(field_xy, homography_img_to_field)
        image_reprojection_error_px = (
            float(
                np.linalg.norm(
                    np.asarray(image_uv_audit, dtype=np.float32) - np.asarray(reprojected_image_uv, dtype=np.float32)
                )
            )
            if reprojected_image_uv is not None
            else None
        )

        row = {
            "marker_id": str(marker["marker_id"]),
            "field_xy_m": field_xy,
            "image_uv_raw": image_uv_raw,
            "image_uv_audit_space": image_uv_audit,
            "image_uv": image_uv_audit,
            "reprojected_image_uv": reprojected_image_uv,
            "image_reprojection_error_px": image_reprojection_error_px,
            "projected_field_xy_m_unclamped": [float(projected_unclamped[0]), float(projected_unclamped[1])],
            "projected_field_xy_m": [float(projected_clamped[0]), float(projected_clamped[1])],
            "signed_x_error_m": float(projected_unclamped[0] - field_xy[0]),
            "signed_y_error_m": float(projected_unclamped[1] - field_xy[1]),
            "field_error_m": float(np.linalg.norm(np.asarray(projected_unclamped) - np.asarray(field_xy))),
            "depth_band": _depth_band(field_xy[1], field_spec),
            "projection_mode": projection_mode,
            "exact_edge_saturated": bool(
                str(support["projection_quality"]) == "exact"
                and _unexpected_edge_saturated(projected_unclamped, projected_clamped)
            ),
            **support,
        }
        rows.append(row)

    return {
        "markers": rows,
        "summary": _summarize_marker_rows(rows),
    }


def _evaluate_promotion_gate(report: Dict[str, Any]) -> Dict[str, Any]:
    left_summary = report["left_camera"]["summary"]
    left_supported = left_summary["supported_region"]
    lower_band = left_summary["by_depth_band"]["far_lower_band"]
    runtime = report["runtime_alignment"]

    runtime_left_ok = bool(runtime.get("left_image_size_matches_calibration"))
    runtime_right_ok = bool(runtime.get("right_image_size_matches_calibration"))
    supported_median_ok = (
        left_supported["median_field_error_m"] is not None and float(left_supported["median_field_error_m"]) <= 0.75
    )
    supported_p90_ok = (
        left_supported["p90_field_error_m"] is not None and float(left_supported["p90_field_error_m"]) <= 1.5
    )
    signed_x_bias_ok = (
        left_supported["signed_x_bias_m"] is not None and abs(float(left_supported["signed_x_bias_m"])) <= 0.5
    )
    exact_edge_ok = (
        left_summary["exact_edge_saturated_pct"] is not None and float(left_summary["exact_edge_saturated_pct"]) <= 2.0
    )
    lower_band_present = int(lower_band["marker_count"]) >= 2
    lower_band_bias_ok = lower_band["signed_x_bias_m"] is not None and abs(float(lower_band["signed_x_bias_m"])) <= 0.5
    lower_band_error_ok = (
        lower_band["median_field_error_m"] is not None and float(lower_band["median_field_error_m"]) <= 1.5
    )

    accepted = all(
        [
            runtime_left_ok,
            runtime_right_ok,
            supported_median_ok,
            supported_p90_ok,
            signed_x_bias_ok,
            exact_edge_ok,
            lower_band_present,
            lower_band_bias_ok,
            lower_band_error_ok,
        ]
    )
    return {
        "accepted": bool(accepted),
        "status": "accepted" if accepted else "rejected",
        "gates": {
            "runtime_left_image_size_matches": runtime_left_ok,
            "runtime_right_image_size_matches": runtime_right_ok,
            "left_supported_median_error_le_0_75m": supported_median_ok,
            "left_supported_p90_error_le_1_5m": supported_p90_ok,
            "left_supported_abs_signed_x_bias_le_0_5m": signed_x_bias_ok,
            "left_exact_edge_saturated_pct_le_2pct": exact_edge_ok,
            "far_lower_band_marker_count_ge_2": lower_band_present,
            "far_lower_band_abs_signed_x_bias_le_0_5m": lower_band_bias_ok,
            "far_lower_band_median_error_le_1_5m": lower_band_error_ok,
        },
        "notes": [
            "Promotion is intentionally left-camera-first. Right-camera player fill is phase 2 only.",
            "A candidate without at least two far-lower-band audit markers is not promotable for full-pitch POC truth.",
        ],
    }


def _draw_camera_overlay(
    image_bgr: np.ndarray,
    rows: List[Dict[str, Any]],
    title: str,
    *,
    show_reprojection: bool = True,
) -> np.ndarray:
    canvas = image_bgr.copy()
    for row in rows:
        clicked = row.get("image_uv_audit_space") or row["image_uv"]
        u = int(round(float(clicked[0])))
        v = int(round(float(clicked[1])))
        if row["projection_quality"] == "exact":
            color = (0, 255, 0)
        elif row["projection_quality"] == "degraded":
            color = (0, 200, 255)
        else:
            color = (0, 80, 255)
        cv2.circle(canvas, (u, v), 7, color, -1)
        reproj = row.get("reprojected_image_uv")
        if show_reprojection and reproj is not None:
            ru = int(round(float(reproj[0])))
            rv = int(round(float(reproj[1])))
            cv2.drawMarker(canvas, (ru, rv), (255, 0, 255), cv2.MARKER_CROSS, 18, 2)
            cv2.line(canvas, (u, v), (ru, rv), (255, 255, 255), 1)
        cv2.putText(
            canvas,
            f"{row['marker_id']} {row['field_error_m']:.2f}m {row['projection_quality']}",
            (u + 8, max(22, v - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )

    cv2.putText(canvas, title, (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(
        canvas,
        (
            "circle=clicked marker  magenta cross=calibration reprojection  white line=reprojection error"
            if show_reprojection
            else "circle=clicked marker only"
        ),
        (20, 64),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )
    return canvas


def _build_marker_ransac_candidate(
    *,
    markers: List[Dict[str, Any]],
    left_input_size_px: Dict[str, int],
    right_input_size_px: Dict[str, int],
    out_dir: Path,
    field_spec_path: Path,
    camera_intrinsics_by_camera: Dict[str, Dict[str, Any]] | None,
    projection_mode: str,
) -> Dict[str, Any]:
    def _camera_ransac(camera_key: str, uv_key: str) -> Dict[str, Any]:
        image_points = np.asarray([marker[uv_key] for marker in markers], dtype=np.float32)
        if projection_mode == "undistorted_runtime_space":
            intrinsics_payload = (camera_intrinsics_by_camera or {}).get(camera_key)
            K, dist = parse_camera_intrinsics(intrinsics_payload)
            if K is None or dist is None:
                return {
                    "status": "missing_camera_intrinsics",
                    "inlier_marker_ids": [],
                    "outlier_marker_ids": [str(marker["marker_id"]) for marker in markers],
                }
            image_points = np.asarray(
                [undistort_point(tuple(point), K, dist) for point in image_points.tolist()],
                dtype=np.float32,
            )
        field_points = np.asarray([marker["field_xy_m"] for marker in markers], dtype=np.float32)
        if image_points.shape[0] < 4:
            return {
                "status": "insufficient_points",
                "inlier_marker_ids": [],
                "outlier_marker_ids": [str(marker["marker_id"]) for marker in markers],
            }
        homography, mask = cv2.findHomography(
            image_points,
            field_points,
            method=cv2.RANSAC,
            ransacReprojThreshold=1.5,
        )
        if homography is None or mask is None:
            return {
                "status": "homography_failed",
                "inlier_marker_ids": [],
                "outlier_marker_ids": [str(marker["marker_id"]) for marker in markers],
            }
        projected = cv2.perspectiveTransform(image_points.reshape(-1, 1, 2), homography).reshape(-1, 2)
        errors = np.linalg.norm(projected - field_points, axis=1)
        inlier_marker_ids = [
            str(marker["marker_id"]) for marker, keep in zip(markers, mask.ravel().tolist()) if bool(keep)
        ]
        outlier_marker_ids = [
            str(marker["marker_id"]) for marker, keep in zip(markers, mask.ravel().tolist()) if not bool(keep)
        ]
        return {
            "status": "ok",
            "inlier_marker_ids": inlier_marker_ids,
            "outlier_marker_ids": outlier_marker_ids,
            "median_field_error_m": _percentile([float(v) for v in errors.tolist()], 50.0),
            "p90_field_error_m": _percentile([float(v) for v in errors.tolist()], 90.0),
        }

    left_summary = _camera_ransac("left_camera", "left_uv")
    right_summary = _camera_ransac("right_camera", "right_uv")
    consistent_inlier_ids = sorted(
        set(left_summary.get("inlier_marker_ids") or []).intersection(right_summary.get("inlier_marker_ids") or [])
    )
    result: Dict[str, Any] = {
        "left_camera": left_summary,
        "right_camera": right_summary,
        "consistent_inlier_marker_ids": consistent_inlier_ids,
        "candidate_exported": False,
    }
    if len(consistent_inlier_ids) < 4:
        result["status"] = "insufficient_consistent_inliers"
        return result

    marker_map = {str(marker["marker_id"]): marker for marker in markers}
    ordered_ids = [str(marker["marker_id"]) for marker in markers if str(marker["marker_id"]) in consistent_inlier_ids]
    candidate_field_spec = load_field_spec(field_spec_path)
    candidate_payload = {
        "field": {
            "length_m": float(candidate_field_spec.length_m),
            "width_m": float(candidate_field_spec.width_m),
        },
        "left_camera": {
            "cone_ids": ordered_ids,
            "image_points": [
                marker_map[cid]["left_uv"]
                if projection_mode == "raw_image_space"
                else list(
                    undistort_point(
                        tuple(marker_map[cid]["left_uv"]),
                        *parse_camera_intrinsics((camera_intrinsics_by_camera or {}).get("left_camera")),
                    )
                )
                for cid in ordered_ids
            ],
            "field_points_m": [marker_map[cid]["field_xy_m"] for cid in ordered_ids],
            "image_size_px": {
                "width_px": int(left_input_size_px["width_px"]),
                "height_px": int(left_input_size_px["height_px"]),
            },
        },
        "right_camera": {
            "cone_ids": ordered_ids,
            "image_points": [
                marker_map[cid]["right_uv"]
                if projection_mode == "raw_image_space"
                else list(
                    undistort_point(
                        tuple(marker_map[cid]["right_uv"]),
                        *parse_camera_intrinsics((camera_intrinsics_by_camera or {}).get("right_camera")),
                    )
                )
                for cid in ordered_ids
            ],
            "field_points_m": [marker_map[cid]["field_xy_m"] for cid in ordered_ids],
            "image_size_px": {
                "width_px": int(right_input_size_px["width_px"]),
                "height_px": int(right_input_size_px["height_px"]),
            },
        },
    }
    if projection_mode == "undistorted_runtime_space":
        candidate_payload["audit_geometry"] = {
            "projection_mode": projection_mode,
            "notes": ["Image points are exported in undistorted runtime space."],
        }
    candidate_path = out_dir / "projection_audit_inlier_calibration_points.yaml"
    save_calibration_points(candidate_payload, candidate_path)
    candidate_solution = solve_field_calibration(candidate_path, field_spec_path)
    candidate_solution_path = out_dir / "projection_audit_inlier_calibration_solution.json"
    _write_json(candidate_solution_path, candidate_solution)

    result.update(
        {
            "status": "ok",
            "candidate_exported": True,
            "candidate_calibration_points": str(candidate_path),
            "candidate_calibration_solution": str(candidate_solution_path),
            "candidate_solve_summary": candidate_solution,
        }
    )
    return result


def _draw_field_projection_audit(
    field_spec: FieldSpec,
    left_rows: List[Dict[str, Any]],
    right_rows: List[Dict[str, Any]],
) -> np.ndarray:
    canvas = _build_field_canvas(field_spec)
    row_map: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for camera_id, rows in (("left", left_rows), ("right", right_rows)):
        for row in rows:
            row_map.setdefault(str(row["marker_id"]), {})[camera_id] = row

    for marker_id in sorted(row_map.keys()):
        left_row = row_map[marker_id].get("left")
        right_row = row_map[marker_id].get("right")
        anchor = left_row or right_row
        if anchor is None:
            continue
        truth_px = _field_to_pixel(anchor["field_xy_m"][0], anchor["field_xy_m"][1], field_spec)
        cv2.circle(canvas, truth_px, 7, (240, 240, 240), 2)
        cv2.putText(
            canvas,
            str(marker_id),
            (truth_px[0] + 8, max(24, truth_px[1] - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )
        if left_row is not None:
            left_px = _field_to_pixel(
                left_row["projected_field_xy_m"][0], left_row["projected_field_xy_m"][1], field_spec
            )
            cv2.circle(canvas, left_px, 5, (255, 255, 0), -1)
            cv2.line(canvas, truth_px, left_px, (255, 255, 0), 1)
        if right_row is not None:
            right_px = _field_to_pixel(
                right_row["projected_field_xy_m"][0], right_row["projected_field_xy_m"][1], field_spec
            )
            cv2.drawMarker(canvas, right_px, (0, 140, 255), cv2.MARKER_CROSS, 14, 2)
            cv2.line(canvas, truth_px, right_px, (0, 140, 255), 1)

    cv2.putText(canvas, "Projection Audit", (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(
        canvas,
        "white=field truth  cyan=left projection  orange=right projection",
        (20, 64),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )
    return canvas


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Audit left/right projection truth against known field markers.")
    parser.add_argument("--calibration-points", type=Path, required=True)
    parser.add_argument("--field-spec", type=Path, required=True)
    parser.add_argument("--marker-payload", type=Path, default=None)
    parser.add_argument("--cone-layout", type=Path, default=None)
    parser.add_argument("--click-points", type=Path, default=None)
    parser.add_argument("--camera-intrinsics", type=Path, default=None)
    parser.add_argument(
        "--projection-mode",
        type=str,
        choices=["auto", "raw_image_space", "undistorted_runtime_space"],
        default="auto",
    )
    parser.add_argument("--out-dir", type=Path, required=True)

    parser.add_argument("--left-image", type=Path, default=None)
    parser.add_argument("--right-image", type=Path, default=None)
    parser.add_argument("--left-video", type=Path, default=None)
    parser.add_argument("--right-video", type=Path, default=None)
    parser.add_argument("--frame-index", type=int, default=0)
    return parser


def main(argv: List[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    left_image, right_image, input_source = _resolve_images(args)
    calibration_payload = load_calibration_points_payload(args.calibration_points)
    intrinsics_path = args.camera_intrinsics
    if intrinsics_path is None:
        candidate_intrinsics_path = args.calibration_points.parent / "camera_intrinsics.json"
        if candidate_intrinsics_path.exists():
            intrinsics_path = candidate_intrinsics_path
    camera_intrinsics = _load_json(intrinsics_path) if intrinsics_path is not None and intrinsics_path.exists() else {}
    projection_mode = _infer_projection_mode(
        calibration_points_path=args.calibration_points,
        explicit_mode=str(args.projection_mode),
        has_camera_intrinsics=bool(camera_intrinsics),
    )
    if projection_mode == "undistorted_runtime_space" and not camera_intrinsics:
        raise ValueError("Undistorted runtime audit mode requires camera intrinsics")
    if args.marker_payload is not None:
        marker_payload = load_marker_payload(args.marker_payload)
        marker_payload_source = {"marker_payload": str(args.marker_payload)}
    else:
        if args.cone_layout is None or args.click_points is None:
            raise ValueError("Provide either --marker-payload or both --cone-layout and --click-points")
        marker_payload = build_marker_payload_from_clicks(
            cone_layout_path=args.cone_layout,
            click_points_path=args.click_points,
        )
        marker_payload_source = {
            "cone_layout": str(args.cone_layout),
            "click_points": str(args.click_points),
        }
    field_spec = load_field_spec(args.field_spec)
    calibration = solve_field_calibration(args.calibration_points, args.field_spec)
    support_reference = build_projection_support_reference(
        calibration_payload,
        camera_intrinsics_by_camera=camera_intrinsics,
        undistort=(projection_mode == "undistorted_runtime_space"),
    )

    marker_field = marker_payload.get("field") or {}
    if marker_field:
        marker_length = float(marker_field.get("length_m", field_spec.length_m))
        marker_width = float(marker_field.get("width_m", field_spec.width_m))
        if abs(marker_length - field_spec.length_m) > 1e-6 or abs(marker_width - field_spec.width_m) > 1e-6:
            raise ValueError("Field dimensions mismatch between marker payload and field spec")

    left_h = np.asarray(calibration["left_camera"]["homography_img_to_field"], dtype=np.float64)
    right_h = np.asarray(calibration["right_camera"]["homography_img_to_field"], dtype=np.float64)
    left_audit = _audit_camera_markers(
        camera_id="left",
        markers=marker_payload["markers"],
        homography_img_to_field=left_h,
        field_spec=field_spec,
        support_reference=support_reference.get("left_camera"),
        camera_intrinsics=camera_intrinsics.get("left_camera"),
        projection_mode=projection_mode,
    )
    right_audit = _audit_camera_markers(
        camera_id="right",
        markers=marker_payload["markers"],
        homography_img_to_field=right_h,
        field_spec=field_spec,
        support_reference=support_reference.get("right_camera"),
        camera_intrinsics=camera_intrinsics.get("right_camera"),
        projection_mode=projection_mode,
    )

    runtime_alignment = {
        "left_input_size_px": {"width_px": int(left_image.shape[1]), "height_px": int(left_image.shape[0])},
        "right_input_size_px": {"width_px": int(right_image.shape[1]), "height_px": int(right_image.shape[0])},
        "left_calibration_image_size_px": (calibration_payload.get("left_camera") or {}).get("image_size_px"),
        "right_calibration_image_size_px": (calibration_payload.get("right_camera") or {}).get("image_size_px"),
    }
    runtime_alignment["left_image_size_matches_calibration"] = bool(
        runtime_alignment["left_calibration_image_size_px"] == runtime_alignment["left_input_size_px"]
    )
    runtime_alignment["right_image_size_matches_calibration"] = bool(
        runtime_alignment["right_calibration_image_size_px"] == runtime_alignment["right_input_size_px"]
    )

    ransac_candidate = _build_marker_ransac_candidate(
        markers=marker_payload["markers"],
        left_input_size_px=runtime_alignment["left_input_size_px"],
        right_input_size_px=runtime_alignment["right_input_size_px"],
        out_dir=args.out_dir,
        field_spec_path=args.field_spec,
        camera_intrinsics_by_camera=camera_intrinsics,
        projection_mode=projection_mode,
    )

    left_overlay_source = (
        _undistort_image(left_image, camera_intrinsics.get("left_camera"))
        if projection_mode == "undistorted_runtime_space"
        else left_image
    )
    right_overlay_source = (
        _undistort_image(right_image, camera_intrinsics.get("right_camera"))
        if projection_mode == "undistorted_runtime_space"
        else right_image
    )

    left_clicks_only = _draw_camera_overlay(
        left_overlay_source,
        left_audit["markers"],
        "Left Clicked Markers",
        show_reprojection=False,
    )
    right_clicks_only = _draw_camera_overlay(
        right_overlay_source,
        right_audit["markers"],
        "Right Clicked Markers",
        show_reprojection=False,
    )
    left_overlay = _draw_camera_overlay(
        left_overlay_source,
        left_audit["markers"],
        "Left Projection Audit",
        show_reprojection=True,
    )
    right_overlay = _draw_camera_overlay(
        right_overlay_source,
        right_audit["markers"],
        "Right Projection Audit",
        show_reprojection=True,
    )
    field_overlay = _draw_field_projection_audit(field_spec, left_audit["markers"], right_audit["markers"])

    left_clicks_only_path = args.out_dir / "left_clicked_markers.png"
    right_clicks_only_path = args.out_dir / "right_clicked_markers.png"
    left_overlay_path = args.out_dir / "left_projection_audit.png"
    right_overlay_path = args.out_dir / "right_projection_audit.png"
    field_overlay_path = args.out_dir / "field_projection_audit.png"
    report_path = args.out_dir / "projection_audit.json"
    _write_image(left_clicks_only_path, left_clicks_only)
    _write_image(right_clicks_only_path, right_clicks_only)
    _write_image(left_overlay_path, left_overlay)
    _write_image(right_overlay_path, right_overlay)
    _write_image(field_overlay_path, field_overlay)

    report = {
        "created_at_utc": now_utc_iso(),
        "inputs": {
            **input_source,
            "calibration_points": str(args.calibration_points),
            "field_spec": str(args.field_spec),
            "projection_mode": projection_mode,
            "camera_intrinsics": str(intrinsics_path)
            if intrinsics_path is not None and intrinsics_path.exists()
            else None,
            **marker_payload_source,
        },
        "solve_summary": calibration,
        "marker_count": int(len(marker_payload["markers"])),
        "left_camera": left_audit,
        "right_camera": right_audit,
        "runtime_alignment": runtime_alignment,
        "audit_geometry": {
            "projection_mode": projection_mode,
            "undistortion_applied": bool(projection_mode == "undistorted_runtime_space"),
            "support_reference_coordinate_space": {
                "left_camera": (support_reference.get("left_camera") or {}).get("coordinate_space"),
                "right_camera": (support_reference.get("right_camera") or {}).get("coordinate_space"),
            },
        },
        "marker_ransac_candidate": ransac_candidate,
        "promotion_gate": {},
        "outputs": {
            "left_clicked_markers": str(left_clicks_only_path),
            "right_clicked_markers": str(right_clicks_only_path),
            "left_projection_audit": str(left_overlay_path),
            "right_projection_audit": str(right_overlay_path),
            "field_projection_audit": str(field_overlay_path),
            "projection_audit_json": str(report_path),
        },
    }
    report["promotion_gate"] = _evaluate_promotion_gate(report)
    _write_json(report_path, report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
