from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Tuple

import cv2
import numpy as np

from .io_models import FieldSpec
from .pipeline_constants import (
    PROJECTION_QUALITY_DEGRADED,
    PROJECTION_QUALITY_EXACT,
    PROJECTION_QUALITY_UNSUPPORTED,
)

_LOW_SUPPORT_SCORE_THRESHOLD = 0.6
_CLAMP_DELTA_THRESHOLD_M = 0.05
# Sidelines, substitutes and a keeper behind the line stay in; the next ground over does not.
_OFF_PITCH_MARGIN_M = 3.0


def _metres_outside_field(xy: Any, field_spec: FieldSpec) -> float:
    if not xy:
        return 0.0
    x, y = float(xy[0]), float(xy[1])
    dx = max(0.0 - x, 0.0, x - float(field_spec.length_m))
    dy = max(0.0 - y, 0.0, y - float(field_spec.width_m))
    return float(np.hypot(dx, dy))


@dataclass(frozen=True)
class ImagePointTransform:
    mode: str
    K: np.ndarray | None = None
    dist: np.ndarray | None = None
    P: np.ndarray | None = None

    @property
    def coordinate_space(self) -> str:
        if self.mode == "none":
            return "raw_image_space"
        if self.mode == "fisheye":
            return "fisheye_undistorted_candidate_space"
        return "undistorted_runtime_space"


def calibration_anchor_coordinate_space(
    calibration_points_payload: Dict[str, Any],
    camera_key: str | None = None,
) -> str | None:
    sources: list[Dict[str, Any]] = []
    if camera_key:
        camera_payload = calibration_points_payload.get(camera_key)
        if isinstance(camera_payload, dict):
            sources.append(camera_payload)
    if isinstance(calibration_points_payload, dict):
        sources.append(calibration_points_payload)

    for source in sources:
        for key in ("image_points_space", "coordinate_space"):
            value = source.get(key)
            if value:
                return str(value)
    return None


def expected_detection_transform_mode_for_anchor_space(coordinate_space: str | None) -> str | None:
    if not coordinate_space:
        return None
    normalized = str(coordinate_space).strip().lower()
    if normalized == "raw_image_space":
        return "none"
    if normalized == "undistorted_runtime_space":
        return "pinhole"
    if normalized.startswith("fisheye_undistorted"):
        return "fisheye"
    return None


def parse_image_size_px(payload: Dict[str, Any] | None) -> tuple[int, int] | None:
    """Extract positive ``(width_px, height_px)`` from a camera or calibration block, if declared."""
    if not isinstance(payload, dict):
        return None
    raw = payload.get("image_size_px")
    if not isinstance(raw, dict):
        return None
    try:
        width = int(raw.get("width_px", 0) or 0)
        height = int(raw.get("height_px", 0) or 0)
    except (TypeError, ValueError):
        return None
    if width <= 0 or height <= 0:
        return None
    return (width, height)


def expected_camera_image_size_px(
    calibration_payload: Dict[str, Any] | None,
    camera_key: str,
    camera_intrinsics: Dict[str, Any] | None = None,
) -> tuple[int, int] | None:
    """Resolve the declared calibration/intrinsics image size for one camera.

    Raises ``ValueError`` if both calibration and intrinsics declare an image size and they disagree.
    """
    cam_payload = calibration_payload.get(camera_key) if isinstance(calibration_payload, dict) else None
    calib_size = parse_image_size_px(cam_payload)
    intr_size = parse_image_size_px(camera_intrinsics)
    if calib_size is not None and intr_size is not None and calib_size != intr_size:
        raise ValueError(
            f"Calibration/intrinsics resolution mismatch for {camera_key}: "
            f"calibration expects {calib_size[0]}x{calib_size[1]}, "
            f"camera intrinsics expect {intr_size[0]}x{intr_size[1]}."
        )
    return calib_size or intr_size


def validate_video_resolution_matches_calibration(
    video_path: Path,
    camera_key: str,
    calibration_payload: Dict[str, Any] | None,
    camera_intrinsics: Dict[str, Any] | None = None,
) -> tuple[int, int] | None:
    """Fail fast when a real input video's resolution does not match its calibration's image_size_px."""
    expected = expected_camera_image_size_px(calibration_payload, camera_key, camera_intrinsics)
    if expected is None:
        return None
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            return None
        actual_w = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
        actual_h = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    finally:
        cap.release()
    if actual_w <= 0 or actual_h <= 0:
        return None
    if (actual_w, actual_h) != expected:
        raise ValueError(
            f"Video resolution mismatch for {camera_key} ({video_path.name}): "
            f"video is {actual_w}x{actual_h}, but calibration expects {expected[0]}x{expected[1]}. "
            f"Re-record at {expected[0]}x{expected[1]} or use a calibration built for {actual_w}x{actual_h}."
        )
    return expected


def _require_intrinsic_array(payload: Dict[str, Any] | None, key: str) -> np.ndarray:
    if not payload or key not in payload:
        raise ValueError(f"Missing {key} for image point transform")
    return np.asarray(payload[key], dtype=np.float64)


def make_image_point_transform(
    mode: str,
    camera_intrinsics: Dict[str, Any] | None = None,
    *,
    fisheye_balance: float | None = None,
) -> ImagePointTransform:
    mode = str(mode or "none").lower()
    if mode == "none":
        return ImagePointTransform(mode="none")
    if mode == "pinhole":
        K = _require_intrinsic_array(camera_intrinsics, "K")
        dist = _require_intrinsic_array(camera_intrinsics, "dist")
        return ImagePointTransform(mode="pinhole", K=K, dist=dist, P=K)
    if mode == "fisheye":
        K = _require_intrinsic_array(camera_intrinsics, "fisheye_K")
        dist = _require_intrinsic_array(camera_intrinsics, "fisheye_D")
        if camera_intrinsics and "newK_P" in camera_intrinsics:
            P = np.asarray(camera_intrinsics["newK_P"], dtype=np.float64)
        else:
            image_size = (camera_intrinsics or {}).get("image_size_px") or {}
            width = int(image_size.get("width_px", 0) or 0)
            height = int(image_size.get("height_px", 0) or 0)
            if width <= 0 or height <= 0:
                raise ValueError("Missing newK_P or image_size_px for fisheye image point transform")
            P = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
                K,
                dist.reshape(-1, 1),
                (width, height),
                np.eye(3, dtype=np.float64),
                balance=float(
                    fisheye_balance if fisheye_balance is not None else (camera_intrinsics or {}).get("balance", 0.0)
                ),
            )
        return ImagePointTransform(mode="fisheye", K=K, dist=dist, P=P)
    raise ValueError(f"Unsupported undistort mode: {mode}")


def transform_points(points_xy: np.ndarray, transform: ImagePointTransform | None) -> np.ndarray:
    points = np.asarray(points_xy, dtype=np.float64).reshape(-1, 1, 2)
    if transform is None or transform.mode == "none":
        return points.reshape(-1, 2).astype(np.float32)
    if transform.mode == "pinhole":
        undist = cv2.undistortPoints(points, transform.K, transform.dist, P=transform.P)
        return undist.reshape(-1, 2).astype(np.float32)
    if transform.mode == "fisheye":
        undist = cv2.fisheye.undistortPoints(points, transform.K, transform.dist.reshape(-1, 1), P=transform.P)
        return undist.reshape(-1, 2).astype(np.float32)
    raise ValueError(f"Unsupported image point transform mode: {transform.mode}")


def transform_point(point_xy: Tuple[float, float], transform: ImagePointTransform | None) -> Tuple[float, float]:
    out = transform_points(np.asarray([point_xy], dtype=np.float32), transform)
    return float(out[0, 0]), float(out[0, 1])


def undistort_point(
    point_xy: Tuple[float, float],
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
) -> Tuple[float, float]:
    """Remove lens distortion from a single pixel coordinate."""
    pts = np.asarray([[[float(point_xy[0]), float(point_xy[1])]]], dtype=np.float64)
    undist = cv2.undistortPoints(pts, camera_matrix, dist_coeffs, P=camera_matrix)
    return float(undist[0, 0, 0]), float(undist[0, 0, 1])


def undistort_points(
    points_xy: np.ndarray,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
) -> np.ndarray:
    """Remove lens distortion from an ``Nx2`` array of pixel coordinates."""
    pts = np.asarray(points_xy, dtype=np.float64).reshape(-1, 1, 2)
    undist = cv2.undistortPoints(pts, camera_matrix, dist_coeffs, P=camera_matrix)
    return undist.reshape(-1, 2).astype(np.float32)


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


def _projection_clamp_distance_m(track: Dict[str, Any]) -> float | None:
    unclamped = track.get("field_xy_m_unclamped")
    clamped = track.get("field_xy_m")
    if not unclamped or not clamped:
        return None
    dx = float(clamped[0]) - float(unclamped[0])
    dy = float(clamped[1]) - float(unclamped[1])
    return float((dx * dx + dy * dy) ** 0.5)


def annotate_on_field_player_candidates(
    detections: Dict[str, Any],
    field_spec: FieldSpec,
    *,
    max_clamp_distance_m: float = 0.75,
    max_track_off_field_pct: float = 25.0,
    min_track_frames: int = 15,
) -> Dict[str, Any]:
    """Annotate person tracks for active on-field rendering/analytics.

    Raw detections are left intact. The filter adds per-detection metadata and a
    boolean ``on_field_player_candidate`` consumed by the field-map renderer.
    This prevents clamped spectators/subs/edge false positives from being drawn
    as active players while keeping the original projection available for audit.
    """

    track_stats: Dict[int, Dict[str, Any]] = {}
    max_clamp = float(max_clamp_distance_m)

    for frame in detections.get("frames", []):
        for track in frame.get("tracks", []):
            if track.get("class_name") != "person":
                continue
            local_id = int(track.get("local_track_id", -1))
            if local_id < 0:
                continue
            stats = track_stats.setdefault(local_id, {"frames": 0, "off_field": 0})
            stats["frames"] += 1

            unclamped = track.get("field_xy_m_unclamped")
            clamped = track.get("field_xy_m")
            if not unclamped or not clamped:
                track["projection_clamp_distance_m"] = None
                track["projection_in_field_unclamped"] = None
                track["_field_role_detection_off_field"] = True
                stats["off_field"] += 1
                continue

            clamp_distance = _projection_clamp_distance_m(track)
            x_u, y_u = float(unclamped[0]), float(unclamped[1])
            in_field_unclamped = 0.0 <= x_u <= float(field_spec.length_m) and 0.0 <= y_u <= float(field_spec.width_m)
            detection_off_field = bool(
                clamp_distance is None
                or clamp_distance > max_clamp
                or x_u < -max_clamp
                or x_u > float(field_spec.length_m) + max_clamp
                or y_u < -max_clamp
                or y_u > float(field_spec.width_m) + max_clamp
            )

            track["projection_clamp_distance_m"] = float(clamp_distance or 0.0)
            track["projection_in_field_unclamped"] = bool(in_field_unclamped)
            track["_field_role_detection_off_field"] = detection_off_field
            if detection_off_field:
                stats["off_field"] += 1

    track_roles: Dict[int, Dict[str, Any]] = {}
    for local_id, stats in track_stats.items():
        frames = int(stats["frames"])
        off_field = int(stats["off_field"])
        off_pct = (100.0 * off_field / frames) if frames else 100.0
        eligible = frames >= int(min_track_frames) and off_pct <= float(max_track_off_field_pct)
        if frames < int(min_track_frames):
            reason = "short_track"
        elif off_pct > float(max_track_off_field_pct):
            reason = "track_often_off_field"
        else:
            reason = "on_field_projection"
        track_roles[local_id] = {
            "eligible": eligible,
            "frames": frames,
            "off_field_frames": off_field,
            "off_field_pct": off_pct,
            "reason": reason,
        }

    for frame in detections.get("frames", []):
        for track in frame.get("tracks", []):
            if track.get("class_name") != "person":
                continue
            local_id = int(track.get("local_track_id", -1))
            role = track_roles.get(local_id)
            if role is None:
                continue
            detection_off_field = bool(track.pop("_field_role_detection_off_field", False))
            on_field = bool(role["eligible"] and not detection_off_field)
            if on_field:
                reason = "on_field_projection"
            elif detection_off_field:
                reason = "detection_projection_off_field"
            else:
                reason = str(role["reason"])
            track["on_field_player_candidate"] = on_field
            track["field_role"] = "on_field_player" if on_field else "off_field_person"
            track["field_role_reason"] = reason
            track["field_role_track_frames"] = int(role["frames"])
            track["field_role_track_off_field_pct"] = float(role["off_field_pct"])

    return detections


def summarize_on_field_player_candidates(detections_by_camera: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {}
    total_person = 0
    total_on_field = 0
    reason_counts_total: Dict[str, int] = {}
    for camera_id, detections in detections_by_camera.items():
        person_count = 0
        on_field_count = 0
        reason_counts: Dict[str, int] = {}
        track_ids: set[int] = set()
        on_field_track_ids: set[int] = set()
        for frame in detections.get("frames", []):
            for track in frame.get("tracks", []):
                if track.get("class_name") != "person":
                    continue
                local_id = int(track.get("local_track_id", -1))
                if local_id < 0:
                    continue
                track_ids.add(local_id)
                person_count += 1
                reason = str(track.get("field_role_reason") or "unclassified")
                reason_counts[reason] = reason_counts.get(reason, 0) + 1
                reason_counts_total[reason] = reason_counts_total.get(reason, 0) + 1
                if track.get("on_field_player_candidate") is True:
                    on_field_count += 1
                    if local_id >= 0:
                        on_field_track_ids.add(local_id)
        total_person += person_count
        total_on_field += on_field_count
        summary[camera_id] = {
            "person_detections": int(person_count),
            "on_field_player_detections": int(on_field_count),
            "filtered_person_detections": int(person_count - on_field_count),
            "on_field_pct": round(100.0 * on_field_count / max(person_count, 1), 4),
            "local_tracks": int(len(track_ids)),
            "local_tracks_with_on_field_frames": int(len(on_field_track_ids)),
            "reason_counts": dict(sorted(reason_counts.items())),
        }
    summary["combined"] = {
        "person_detections": int(total_person),
        "on_field_player_detections": int(total_on_field),
        "filtered_person_detections": int(total_person - total_on_field),
        "on_field_pct": round(100.0 * total_on_field / max(total_person, 1), 4),
        "reason_counts": dict(sorted(reason_counts_total.items())),
    }
    return summary


def build_projection_support_reference(
    calibration_points_payload: Dict[str, Any],
    *,
    camera_intrinsics_by_camera: Dict[str, Dict[str, Any]] | None = None,
    undistort: bool = False,
    undistort_mode: str | None = None,
    image_point_transforms_by_camera: Dict[str, ImagePointTransform] | None = None,
) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    if undistort_mode is None:
        undistort_mode = "pinhole" if undistort else "none"
    for camera_key in ("left_camera", "right_camera"):
        camera_payload = calibration_points_payload.get(camera_key) or {}
        support_points = camera_payload.get("support_image_points")
        try:
            has_support_points = support_points is not None and len(support_points) > 0
        except TypeError as exc:
            raise ValueError(f"{camera_key}.support_image_points must be a list of [x, y] points.") from exc
        point_source = "support_image_points" if has_support_points else "image_points"
        try:
            image_points = np.asarray(camera_payload.get(point_source) or [], dtype=np.float32)
        except (TypeError, ValueError) as exc:
            if point_source == "support_image_points":
                raise ValueError(
                    f"{camera_key}.support_image_points must be a rectangular list of [x, y] points."
                ) from exc
            raise
        if point_source == "support_image_points":
            valid_shape = image_points.ndim == 2 and image_points.shape[0] >= 3 and image_points.shape[1] == 2
            if not valid_shape or not np.all(np.isfinite(image_points)):
                raise ValueError(f"{camera_key}.support_image_points must contain at least three finite [x, y] points.")
            support_hull = cv2.convexHull(image_points.reshape(-1, 1, 2))
            if support_hull.shape[0] < 3 or abs(cv2.contourArea(support_hull)) <= 1e-6:
                raise ValueError(f"{camera_key}.support_image_points must contain at least three non-collinear points.")
        if image_points.shape[0] < 3:
            continue
        transform = (image_point_transforms_by_camera or {}).get(camera_key)
        if transform is None:
            intrinsics_payload = (camera_intrinsics_by_camera or {}).get(camera_key)
            transform = make_image_point_transform(undistort_mode, intrinsics_payload)
        coordinate_space = calibration_anchor_coordinate_space(calibration_points_payload, camera_key)
        if coordinate_space is None:
            coordinate_space = transform.coordinate_space
        expected_transform_mode = expected_detection_transform_mode_for_anchor_space(coordinate_space)
        if expected_transform_mode is not None and transform.mode != expected_transform_mode:
            raise ValueError(
                "Calibration anchor space requires detection transform mode "
                f"{expected_transform_mode!r} for {camera_key}, got {transform.mode!r}."
            )
        hull = cv2.convexHull(image_points.reshape(-1, 1, 2))
        out[camera_key] = {
            "hull_px": hull,
            "max_anchor_y_px": float(np.max(image_points[:, 1])),
            "min_anchor_y_px": float(np.min(image_points[:, 1])),
            "point_source": point_source,
            "point_count": int(image_points.shape[0]),
            "coordinate_space": coordinate_space,
            "undistortion_applied": False,
            "undistort_mode": "none",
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
    elif (inside_anchor_hull and below_anchor_band_px <= float(degraded_below_anchor_px)) or (
        (not inside_anchor_hull) and signed_distance_px >= -float(degraded_hull_distance_px)
    ):
        quality = PROJECTION_QUALITY_DEGRADED
        if inside_anchor_hull:
            overflow_px = max(0.0, below_anchor_band_px - float(exact_below_anchor_px))
            support_score = max(
                0.5,
                1.0 - (overflow_px / max(float(degraded_below_anchor_px) - float(exact_below_anchor_px), 1.0)) * 0.5,
            )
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
    image_point_transform: ImagePointTransform | None = None,
    homography_for_frame: Callable[[int], np.ndarray] | None = None,
) -> Dict[str, Any]:
    """Project pixel detections to field coordinates.

    If *image_point_transform* is provided, each ``bottom_center_px`` is
    transformed into the same image coordinate space as the calibration YAML
    before projection through the homography.  The legacy *camera_intrinsics*
    argument is retained as pinhole undistortion compatibility.

    *homography_for_frame* (per-window pose, ``pose_schedule``) gives each
    frame its own homography by ``frame_index``; without it every frame uses
    *homography_img_to_field*.
    """
    if image_point_transform is None:
        K, dist = parse_camera_intrinsics(camera_intrinsics)
        if K is not None and dist is not None:
            image_point_transform = ImagePointTransform(mode="pinhole", K=K, dist=dist, P=K)
        else:
            image_point_transform = ImagePointTransform(mode="none")

    frames = detections.get("frames", [])
    for frame in frames:
        tracks = frame.get("tracks", [])
        homography = homography_img_to_field
        if homography_for_frame is not None and tracks:
            homography = homography_for_frame(int(frame["frame_index"]))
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
            # Transform pixel position if a projection-space transform is configured.
            px, py = float(bc[0]), float(bc[1])
            if image_point_transform.mode != "none":
                px, py = transform_point((px, py), image_point_transform)
            track["projection_input_px"] = [float(px), float(py)]
            track["projection_undistort_mode"] = image_point_transform.mode
            projected = project_point_to_field((px, py), homography)
            track["field_xy_m_unclamped"] = [float(projected[0]), float(projected[1])]
            if clamp:
                projected = clamp_to_field(projected, field_spec)
            track["field_xy_m"] = [float(projected[0]), float(projected[1])]
            if support_reference is not None:
                # Support classification must happen in the same coordinate
                # space as the calibration anchor hull.
                support_coordinate_space = str(support_reference.get("coordinate_space") or "raw_image_space")
                support_point = (
                    (float(bc[0]), float(bc[1]))
                    if support_coordinate_space == "raw_image_space"
                    else (float(px), float(py))
                )
                support = classify_projection_support(
                    support_point,
                    support_reference,
                )
                track.update(support)
                track["projection_support_coordinate_space"] = str(
                    support_reference.get("coordinate_space") or "raw_image_space"
                )
    return detections


def summarize_projection_support(
    detections_by_camera: Dict[str, Dict[str, Any]],
    field_spec: FieldSpec,
    identity_filter: Iterable[int] | None = None,
) -> Dict[str, Any]:
    allowed_ids = {int(gid) for gid in identity_filter} if identity_filter is not None else None

    def _depth_band(y_m: float) -> str:
        if y_m <= (field_spec.width_m / 3.0):
            return "near"
        if y_m <= (2.0 * field_spec.width_m / 3.0):
            return "mid"
        return "far_lower_band"

    def _new_band_stats() -> Dict[str, Any]:
        return {
            "person_tracks": 0,
            "exact_count": 0,
            "degraded_count": 0,
            "unsupported_count": 0,
            "clamped_count": 0,
            "low_support_count": 0,
        }

    def _finalize_band_stats(stats: Dict[str, Any]) -> Dict[str, Any]:
        total = int(stats["person_tracks"])
        stats["exact_pct"] = _pct(int(stats["exact_count"]), total)
        stats["degraded_pct"] = _pct(int(stats["degraded_count"]), total)
        stats["unsupported_pct"] = _pct(int(stats["unsupported_count"]), total)
        stats["clamped_pct"] = _pct(int(stats["clamped_count"]), total)
        stats["low_support_pct"] = _pct(int(stats["low_support_count"]), total)
        return stats

    def _pct(count: int, total: int) -> float | None:
        if total <= 0:
            return None
        return float(count * 100.0 / total)

    per_camera: Dict[str, Dict[str, Any]] = {}
    total_person_tracks = 0
    exact_count = 0
    degraded_count = 0
    unsupported_count = 0
    edge_saturated_count = 0
    clamped_count = 0
    low_support_count = 0
    off_pitch_excluded_count = 0
    global_depth_bands = {name: _new_band_stats() for name in ("near", "mid", "far_lower_band")}

    for camera_id, detections in detections_by_camera.items():
        stats: Dict[str, Any] = {
            "person_tracks": 0,
            "off_pitch_excluded_count": 0,
            "outside_hull_count": 0,
            "exact_count": 0,
            "degraded_count": 0,
            "unsupported_count": 0,
            "edge_saturated_count": 0,
            "clamped_count": 0,
            "low_support_count": 0,
            "support_score_sum": 0.0,
            "support_score_samples": 0,
            "by_depth_band": {name: _new_band_stats() for name in ("near", "mid", "far_lower_band")},
        }
        for frame in detections.get("frames", []):
            for track in frame.get("tracks", []):
                if track.get("class_name") != "person":
                    continue
                field_xy = track.get("field_xy_m")
                if not field_xy:
                    continue
                if allowed_ids is not None and track.get("global_player_id") not in allowed_ids:
                    continue
                if _metres_outside_field(track.get("field_xy_m_unclamped"), field_spec) > _OFF_PITCH_MARGIN_M:
                    # Someone on the next ground or far beyond the lines is not a player on this pitch;
                    # counting them would grade the calibration on people it was never meant to map.
                    stats["off_pitch_excluded_count"] += 1
                    off_pitch_excluded_count += 1
                    continue
                stats["person_tracks"] += 1
                total_person_tracks += 1
                y_m = float(field_xy[1])
                depth_band = _depth_band(y_m)
                band_stats = stats["by_depth_band"][depth_band]
                global_band_stats = global_depth_bands[depth_band]
                band_stats["person_tracks"] += 1
                global_band_stats["person_tracks"] += 1
                if track.get("inside_anchor_hull") is False:
                    stats["outside_hull_count"] += 1

                quality = str(track.get("projection_quality") or "exact")
                if quality == "exact":
                    exact_count += 1
                    stats["exact_count"] += 1
                    band_stats["exact_count"] += 1
                    global_band_stats["exact_count"] += 1
                elif quality == "degraded":
                    degraded_count += 1
                    stats["degraded_count"] += 1
                    band_stats["degraded_count"] += 1
                    global_band_stats["degraded_count"] += 1
                else:
                    unsupported_count += 1
                    stats["unsupported_count"] += 1
                    band_stats["unsupported_count"] += 1
                    global_band_stats["unsupported_count"] += 1

                support_score = track.get("projection_support_score")
                if support_score is not None:
                    score = float(support_score)
                    stats["support_score_sum"] += score
                    stats["support_score_samples"] += 1
                    if score < _LOW_SUPPORT_SCORE_THRESHOLD:
                        low_support_count += 1
                        stats["low_support_count"] += 1
                        band_stats["low_support_count"] += 1
                        global_band_stats["low_support_count"] += 1

                x_m = float(field_xy[0])
                if (
                    abs(x_m - 0.0) <= 1e-6
                    or abs(x_m - float(field_spec.length_m)) <= 1e-6
                    or abs(y_m - 0.0) <= 1e-6
                    or abs(y_m - float(field_spec.width_m)) <= 1e-6
                ):
                    edge_saturated_count += 1
                    stats["edge_saturated_count"] += 1

                unclamped_xy = track.get("field_xy_m_unclamped")
                if unclamped_xy:
                    clamp_delta_m = float(
                        np.linalg.norm(
                            np.asarray(unclamped_xy, dtype=np.float64) - np.asarray(field_xy, dtype=np.float64)
                        )
                    )
                    if clamp_delta_m > _CLAMP_DELTA_THRESHOLD_M:
                        clamped_count += 1
                        stats["clamped_count"] += 1
                        band_stats["clamped_count"] += 1
                        global_band_stats["clamped_count"] += 1

        camera_total = int(stats["person_tracks"])
        stats["outside_hull_pct"] = _pct(int(stats["outside_hull_count"]), camera_total)
        stats["exact_pct"] = _pct(int(stats["exact_count"]), camera_total)
        stats["degraded_pct"] = _pct(int(stats["degraded_count"]), camera_total)
        stats["unsupported_pct"] = _pct(int(stats["unsupported_count"]), camera_total)
        stats["edge_saturated_pct"] = _pct(int(stats["edge_saturated_count"]), camera_total)
        stats["clamped_pct"] = _pct(int(stats["clamped_count"]), camera_total)
        stats["low_support_pct"] = _pct(int(stats["low_support_count"]), camera_total)
        stats["mean_support_score"] = (
            float(stats["support_score_sum"]) / max(int(stats["support_score_samples"]), 1)
            if int(stats["support_score_samples"]) > 0
            else None
        )
        stats.pop("support_score_sum", None)
        stats["by_depth_band"] = {
            band_name: _finalize_band_stats(band_stats) for band_name, band_stats in stats["by_depth_band"].items()
        }
        per_camera[camera_id] = stats

    left_total = int(per_camera.get("left", {}).get("person_tracks", 0))
    right_total = int(per_camera.get("right", {}).get("person_tracks", 0))
    left_exact_pct = per_camera.get("left", {}).get("exact_pct")
    right_exact_pct = per_camera.get("right", {}).get("exact_pct")
    weaker_camera = None
    comparable_cameras = [
        camera_id
        for camera_id, stats in per_camera.items()
        if int(stats.get("person_tracks", 0)) > 0 and stats.get("exact_pct") is not None
    ]
    if comparable_cameras:
        weaker_camera = min(
            comparable_cameras,
            key=lambda camera_id: (
                float(per_camera[camera_id].get("exact_pct") or 0.0),
                -float(per_camera[camera_id].get("unsupported_pct") or 0.0),
            ),
        )

    risk_flags: list[str] = []
    for camera_id, stats in per_camera.items():
        unsupported_pct = float(stats.get("unsupported_pct") or 0.0)
        exact_pct = float(stats.get("exact_pct") or 0.0)
        low_support_pct = float(stats.get("low_support_pct") or 0.0)
        clamped_pct = float(stats.get("clamped_pct") or 0.0)
        if unsupported_pct >= 35.0:
            risk_flags.append(f"{camera_id}_high_unsupported_rate")
        if exact_pct <= 50.0:
            risk_flags.append(f"{camera_id}_low_exact_rate")
        if low_support_pct >= 20.0:
            risk_flags.append(f"{camera_id}_high_low_support_rate")
        if clamped_pct >= 5.0:
            risk_flags.append(f"{camera_id}_high_clamp_rate")
        far_lower_band = (stats.get("by_depth_band") or {}).get("far_lower_band") or {}
        if float(far_lower_band.get("unsupported_pct") or 0.0) >= 35.0:
            risk_flags.append(f"{camera_id}_far_lower_band_high_unsupported_rate")
    if left_exact_pct is not None and right_exact_pct is not None:
        if float(left_exact_pct) - float(right_exact_pct) >= 10.0:
            risk_flags.append("right_camera_exact_rate_gap")
        elif float(right_exact_pct) - float(left_exact_pct) >= 10.0:
            risk_flags.append("left_camera_exact_rate_gap")

    global_depth_bands = {
        band_name: _finalize_band_stats(band_stats) for band_name, band_stats in global_depth_bands.items()
    }
    weaker_camera_gap_pct = None
    if left_exact_pct is not None and right_exact_pct is not None:
        weaker_camera_gap_pct = float(abs(float(left_exact_pct) - float(right_exact_pct)))

    return {
        "left_outside_hull_pct": _pct(int(per_camera.get("left", {}).get("outside_hull_count", 0)), left_total),
        "right_outside_hull_pct": _pct(int(per_camera.get("right", {}).get("outside_hull_count", 0)), right_total),
        "edge_saturated_pct": _pct(edge_saturated_count, total_person_tracks),
        "clamped_projection_pct": _pct(clamped_count, total_person_tracks),
        "low_support_pct": _pct(low_support_count, total_person_tracks),
        "exact_pct": _pct(exact_count, total_person_tracks),
        "degraded_pct": _pct(degraded_count, total_person_tracks),
        "unsupported_pct": _pct(unsupported_count, total_person_tracks),
        "left_exact_pct": per_camera.get("left", {}).get("exact_pct"),
        "right_exact_pct": per_camera.get("right", {}).get("exact_pct"),
        "left_degraded_pct": per_camera.get("left", {}).get("degraded_pct"),
        "right_degraded_pct": per_camera.get("right", {}).get("degraded_pct"),
        "left_unsupported_pct": per_camera.get("left", {}).get("unsupported_pct"),
        "right_unsupported_pct": per_camera.get("right", {}).get("unsupported_pct"),
        "left_clamped_pct": per_camera.get("left", {}).get("clamped_pct"),
        "right_clamped_pct": per_camera.get("right", {}).get("clamped_pct"),
        "left_person_tracks": left_total,
        "right_person_tracks": right_total,
        "total_person_tracks": int(total_person_tracks),
        "off_pitch_excluded_count": int(off_pitch_excluded_count),
        "off_pitch_margin_m": _OFF_PITCH_MARGIN_M,
        "per_camera": per_camera,
        "by_depth_band": global_depth_bands,
        "weaker_camera": weaker_camera,
        "weaker_camera_exact_rate_gap_pct": weaker_camera_gap_pct,
        "risk_flags": list(dict.fromkeys(risk_flags)),
        "notes": [
            "Exact metric mapping is only trusted inside the calibrated upper/mid support region.",
            "Degraded and unsupported projections are kept for display diagnostics, not exact field truth.",
            "Depth-band summaries expose whether the lower field remains the dominant trust bottleneck.",
            f"Detections projecting more than {_OFF_PITCH_MARGIN_M:g} m outside the pitch are counted in "
            "off_pitch_excluded_count, not in the support percentages.",
        ],
    }
