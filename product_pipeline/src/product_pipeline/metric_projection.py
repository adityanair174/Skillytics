from __future__ import annotations

from typing import Any, Dict, Tuple

import cv2
import numpy as np

from .io_models import FieldSpec
from .pipeline_constants import (
    PROJECTION_QUALITY_DEGRADED,
    PROJECTION_QUALITY_EXACT,
    PROJECTION_QUALITY_UNSUPPORTED,
)


def undistort_point(
    point_xy: Tuple[float, float],
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
) -> Tuple[float, float]:
    """Remove lens distortion from a single pixel coordinate."""
    pts = np.asarray([[[float(point_xy[0]), float(point_xy[1])]]], dtype=np.float64)
    undist = cv2.undistortPoints(pts, camera_matrix, dist_coeffs, P=camera_matrix)
    return float(undist[0, 0, 0]), float(undist[0, 0, 1])


def parse_camera_intrinsics(
    camera_intrinsics: Dict[str, Any] | None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    if not camera_intrinsics:
        return None, None
    return (
        np.asarray(camera_intrinsics["K"], dtype=np.float64),
        np.asarray(camera_intrinsics["dist"], dtype=np.float64),
    )


def project_point_to_field(point_xy: Tuple[float, float], homography: np.ndarray) -> Tuple[float, float]:
    src = np.asarray([[[float(point_xy[0]), float(point_xy[1])]]], dtype=np.float32)
    dst = cv2.perspectiveTransform(src, homography.astype(np.float32))
    xy = dst[0, 0]
    return float(xy[0]), float(xy[1])


def clamp_to_field(xy_m: Tuple[float, float], field_spec: FieldSpec) -> Tuple[float, float]:
    x = min(max(float(xy_m[0]), 0.0), field_spec.length_m)
    y = min(max(float(xy_m[1]), 0.0), field_spec.width_m)
    return x, y


def build_projection_support_reference(calibration_points_payload: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for camera_key in ("left_camera", "right_camera"):
        camera_payload = calibration_points_payload.get(camera_key) or {}
        image_points = np.asarray(camera_payload.get("image_points") or [], dtype=np.float32)
        if image_points.shape[0] < 3:
            continue
        hull = cv2.convexHull(image_points.reshape(-1, 1, 2))
        out[camera_key] = {
            "hull_px": hull,
            "max_anchor_y_px": float(np.max(image_points[:, 1])),
            "min_anchor_y_px": float(np.min(image_points[:, 1])),
        }
    return out


def classify_projection_support(
    point_xy: Tuple[float, float],
    support_reference: Dict[str, Any],
    *,
    exact_below_anchor_px: float = 40.0,
    degraded_below_anchor_px: float = 120.0,
    degraded_hull_distance_px: float = 120.0,
) -> Dict[str, Any]:
    hull = support_reference.get("hull_px")
    if hull is None:
        return {
            "inside_anchor_hull": None,
            "distance_to_anchor_hull_px": None,
            "below_anchor_band_px": None,
            "projection_quality": PROJECTION_QUALITY_EXACT,
            "projection_support_score": 1.0,
        }

    point = (float(point_xy[0]), float(point_xy[1]))
    signed_distance_px = float(cv2.pointPolygonTest(hull, point, True))
    inside_anchor_hull = bool(signed_distance_px >= 0.0)
    below_anchor_band_px = float(point[1] - float(support_reference.get("max_anchor_y_px", point[1])))

    if inside_anchor_hull and below_anchor_band_px <= float(exact_below_anchor_px):
        quality = PROJECTION_QUALITY_EXACT
        support_score = 1.0
    elif (
        inside_anchor_hull
        and below_anchor_band_px <= float(degraded_below_anchor_px)
    ) or (
        (not inside_anchor_hull)
        and signed_distance_px >= -float(degraded_hull_distance_px)
    ):
        quality = PROJECTION_QUALITY_DEGRADED
        if inside_anchor_hull:
            overflow_px = max(0.0, below_anchor_band_px - float(exact_below_anchor_px))
            support_score = max(0.5, 1.0 - (overflow_px / max(float(degraded_below_anchor_px) - float(exact_below_anchor_px), 1.0)) * 0.5)
        else:
            outside_px = max(0.0, -signed_distance_px)
            support_score = max(0.25, 0.75 - (outside_px / max(float(degraded_hull_distance_px), 1.0)) * 0.5)
    else:
        quality = PROJECTION_QUALITY_UNSUPPORTED
        support_score = 0.0

    return {
        "inside_anchor_hull": inside_anchor_hull,
        "distance_to_anchor_hull_px": signed_distance_px,
        "below_anchor_band_px": below_anchor_band_px,
        "projection_quality": quality,
        "projection_support_score": float(support_score),
    }


def project_detections_to_field(
    detections: Dict[str, Any],
    homography_img_to_field: np.ndarray,
    field_spec: FieldSpec,
    clamp: bool = True,
    support_reference: Dict[str, Any] | None = None,
    camera_intrinsics: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Project pixel detections to field coordinates.

    If *camera_intrinsics* is provided (with keys ``K`` and ``dist``),
    each ``bottom_center_px`` is undistorted before projection through
    the homography.  This removes barrel/pincushion distortion and
    dramatically improves accuracy at the frame edges.
    """
    K, dist = parse_camera_intrinsics(camera_intrinsics)

    frames = detections.get("frames", [])
    for frame in frames:
        tracks = frame.get("tracks", [])
        for track in tracks:
            bc = track.get("bottom_center_px")
            if not bc:
                track["field_xy_m"] = None
                track["field_xy_m_unclamped"] = None
                track["inside_anchor_hull"] = None
                track["distance_to_anchor_hull_px"] = None
                track["below_anchor_band_px"] = None
                track["projection_quality"] = None
                track["projection_support_score"] = None
                continue
            # Undistort pixel position if intrinsics are available
            px, py = float(bc[0]), float(bc[1])
            if K is not None and dist is not None:
                px, py = undistort_point((px, py), K, dist)
            projected = project_point_to_field((px, py), homography_img_to_field)
            track["field_xy_m_unclamped"] = [float(projected[0]), float(projected[1])]
            if clamp:
                projected = clamp_to_field(projected, field_spec)
            track["field_xy_m"] = [float(projected[0]), float(projected[1])]
            if support_reference is not None:
                # Support classification uses the original (distorted) pixel
                # coordinates because the anchor hull is in distorted space.
                support = classify_projection_support(
                    (float(bc[0]), float(bc[1])),
                    support_reference,
                )
                track.update(support)
    return detections


def summarize_projection_support(
    detections_by_camera: Dict[str, Dict[str, Any]],
    field_spec: FieldSpec,
) -> Dict[str, Any]:
    per_camera: Dict[str, Dict[str, int]] = {}
    total_person_tracks = 0
    exact_count = 0
    degraded_count = 0
    unsupported_count = 0
    edge_saturated_count = 0

    for camera_id, detections in detections_by_camera.items():
        stats = {
            "person_tracks": 0,
            "outside_hull_count": 0,
        }
        for frame in detections.get("frames", []):
            for track in frame.get("tracks", []):
                if track.get("class_name") != "person":
                    continue
                field_xy = track.get("field_xy_m")
                if not field_xy:
                    continue
                stats["person_tracks"] += 1
                total_person_tracks += 1
                if track.get("inside_anchor_hull") is False:
                    stats["outside_hull_count"] += 1

                quality = str(track.get("projection_quality") or "exact")
                if quality == "exact":
                    exact_count += 1
                elif quality == "degraded":
                    degraded_count += 1
                else:
                    unsupported_count += 1

                x_m = float(field_xy[0])
                y_m = float(field_xy[1])
                if (
                    abs(x_m - 0.0) <= 1e-6
                    or abs(x_m - float(field_spec.length_m)) <= 1e-6
                    or abs(y_m - 0.0) <= 1e-6
                    or abs(y_m - float(field_spec.width_m)) <= 1e-6
                ):
                    edge_saturated_count += 1

        per_camera[camera_id] = stats

    def _pct(count: int, total: int) -> float | None:
        if total <= 0:
            return None
        return float(count * 100.0 / total)

    left_total = int(per_camera.get("left", {}).get("person_tracks", 0))
    right_total = int(per_camera.get("right", {}).get("person_tracks", 0))
    return {
        "left_outside_hull_pct": _pct(int(per_camera.get("left", {}).get("outside_hull_count", 0)), left_total),
        "right_outside_hull_pct": _pct(int(per_camera.get("right", {}).get("outside_hull_count", 0)), right_total),
        "edge_saturated_pct": _pct(edge_saturated_count, total_person_tracks),
        "exact_pct": _pct(exact_count, total_person_tracks),
        "degraded_pct": _pct(degraded_count, total_person_tracks),
        "unsupported_pct": _pct(unsupported_count, total_person_tracks),
        "left_person_tracks": left_total,
        "right_person_tracks": right_total,
        "total_person_tracks": int(total_person_tracks),
        "notes": [
            "Exact metric mapping is only trusted inside the calibrated upper/mid support region.",
            "Degraded and unsupported projections are kept for display diagnostics, not exact field truth.",
        ],
    }
