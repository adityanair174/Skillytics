"""Research-only camera-pose recovery from a trusted reference frame.

This module deliberately lives below ``product_pipeline.research``.  It is an
experiment for relocatable cameras, not a replacement for the production
calibration gate.  The intended flow is:

1. undistort a trusted marking/cone frame and a new frame into the same
   fisheye coordinate space;
2. match static image features between the two frames;
3. estimate ``current_image -> reference_image`` with RANSAC; and
4. compose that transform with the trusted ``reference_image -> field``
   homography.

The code fails closed when the feature geometry is weak.  It also produces
diagnostic overlays and field-coordinate evaluation reports so an experiment
can be judged without changing the shipped runtime path.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import cv2
import numpy as np
import yaml

from ..metric_projection import make_image_point_transform, transform_points

CAMERA_TO_PAYLOAD_KEY = {"cam0": "left_camera", "cam1": "right_camera"}
FISHEYE_COORDINATE_SPACE = "fisheye_undistorted_balance_0.000"
DEFAULT_FIELD_LENGTH_M = 37.25
DEFAULT_FIELD_WIDTH_M = 27.75


@dataclass(frozen=True)
class RegistrationThresholds:
    """Acceptance thresholds for a candidate image registration."""

    min_good_matches: int = 12
    min_inliers: int = 8
    min_inlier_ratio: float = 0.35
    min_grid_occupancy: int = 4
    min_bbox_area_fraction: float = 0.02
    min_convex_hull_area_fraction: float = 0.01
    max_median_reprojection_px: float = 5.0


def _normalise_homography(homography: np.ndarray) -> np.ndarray:
    matrix = np.asarray(homography, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("Homography must be a finite 3x3 matrix")
    scale = float(matrix[2, 2])
    if abs(scale) < 1e-12:
        raise ValueError("Homography has an unusable bottom-right scale")
    return matrix / scale


def _read_structured(path: str | Path) -> Any:
    source = Path(path)
    text = source.read_text(encoding="utf-8")
    if source.suffix.lower() == ".json":
        return json.loads(text)
    return yaml.safe_load(text)


def _camera_payload_candidates(payload: Mapping[str, Any], camera_id: str) -> Iterable[Mapping[str, Any]]:
    camera_key = CAMERA_TO_PAYLOAD_KEY.get(camera_id)
    aliases = [camera_id]
    if camera_key:
        aliases.append(camera_key)
        aliases.append(camera_key.removesuffix("_camera"))

    for alias in aliases:
        candidate = payload.get(alias)
        if isinstance(candidate, Mapping):
            yield candidate

    cameras = payload.get("cameras")
    if isinstance(cameras, Mapping):
        for alias in aliases:
            candidate = cameras.get(alias)
            if isinstance(candidate, Mapping):
                yield candidate

    yield payload


def _first_matrix(payloads: Iterable[Mapping[str, Any]], keys: Sequence[str]) -> Any:
    for payload in payloads:
        for key in keys:
            value = payload.get(key)
            if value is not None:
                return value
    return None


def load_homography(path: str | Path, camera_id: str) -> np.ndarray:
    """Load a camera's image-to-field homography from JSON or YAML."""

    payload = _read_structured(path)
    if not isinstance(payload, Mapping):
        raise ValueError(f"Calibration file is not a mapping: {path}")
    matrix = _first_matrix(
        _camera_payload_candidates(payload, camera_id),
        ("homography_img_to_field", "homography_image_to_field", "homography"),
    )
    if matrix is None:
        raise ValueError(f"No image-to-field homography for {camera_id} in {path}")
    return _normalise_homography(np.asarray(matrix, dtype=np.float64))


def load_camera_intrinsics(path: str | Path, camera_id: str) -> dict[str, Any]:
    """Load the camera-specific fisheye intrinsics payload."""

    payload = _read_structured(path)
    if not isinstance(payload, Mapping):
        raise ValueError(f"Intrinsics file is not a mapping: {path}")
    for candidate in _camera_payload_candidates(payload, camera_id):
        if "fisheye_K" in candidate and "fisheye_D" in candidate:
            result = dict(candidate)
            if "image_size_px" not in result and isinstance(payload.get("image_size_px"), Mapping):
                result["image_size_px"] = payload["image_size_px"]
            return result
    raise ValueError(f"No fisheye intrinsics for {camera_id} in {path}")


def load_field_dimensions(path: str | Path) -> tuple[float, float]:
    payload = _read_structured(path)
    if not isinstance(payload, Mapping):
        return DEFAULT_FIELD_LENGTH_M, DEFAULT_FIELD_WIDTH_M
    field = payload.get("field")
    if isinstance(field, Mapping):
        length = field.get("length_m", DEFAULT_FIELD_LENGTH_M)
        width = field.get("width_m", DEFAULT_FIELD_WIDTH_M)
    else:
        length = payload.get("field_length_m", DEFAULT_FIELD_LENGTH_M)
        width = payload.get("field_width_m", DEFAULT_FIELD_WIDTH_M)
    return float(length), float(width)


def compose_current_homography(reference_to_field: np.ndarray, current_to_reference: np.ndarray) -> np.ndarray:
    """Compose ``current image -> reference image -> field``."""

    return _normalise_homography(
        _normalise_homography(reference_to_field) @ _normalise_homography(current_to_reference)
    )


def estimate_homography_from_points(
    source_points: np.ndarray,
    destination_points: np.ndarray,
    *,
    ransac_threshold_px: float = 4.0,
    max_iterations: int = 5000,
    confidence: float = 0.999,
) -> dict[str, Any]:
    """Estimate a source-to-destination homography and detailed residuals."""

    source = np.asarray(source_points, dtype=np.float64).reshape(-1, 2)
    destination = np.asarray(destination_points, dtype=np.float64).reshape(-1, 2)
    if source.shape != destination.shape:
        raise ValueError("Source and destination point arrays must have the same shape")
    if len(source) < 4:
        raise ValueError("At least four point correspondences are required")
    if not np.isfinite(source).all() or not np.isfinite(destination).all():
        raise ValueError("Point correspondences must be finite")

    homography, mask = cv2.findHomography(
        source.astype(np.float32),
        destination.astype(np.float32),
        cv2.RANSAC,
        float(ransac_threshold_px),
        maxIters=int(max_iterations),
        confidence=float(confidence),
    )
    if homography is None or mask is None:
        raise ValueError("RANSAC could not estimate a homography")

    homography = _normalise_homography(homography)
    inlier_mask = np.asarray(mask, dtype=bool).reshape(-1)
    predicted = cv2.perspectiveTransform(source.reshape(-1, 1, 2).astype(np.float32), homography.astype(np.float32))
    residuals = np.linalg.norm(predicted.reshape(-1, 2).astype(np.float64) - destination, axis=1)
    inlier_residuals = residuals[inlier_mask]
    return {
        "homography": homography,
        "inlier_mask": inlier_mask,
        "inlier_count": int(inlier_mask.sum()),
        "outlier_count": int((~inlier_mask).sum()),
        "reprojection_errors_px": [float(value) for value in residuals],
        "median_reprojection_px": float(np.median(inlier_residuals)) if len(inlier_residuals) else None,
        "p90_reprojection_px": float(np.percentile(inlier_residuals, 90)) if len(inlier_residuals) else None,
        "max_reprojection_px": float(np.max(inlier_residuals)) if len(inlier_residuals) else None,
    }


def assess_registration_geometry(
    points: np.ndarray,
    inlier_mask: np.ndarray,
    *,
    image_size: tuple[int, int],
    grid_size: int = 4,
) -> dict[str, Any]:
    """Measure whether inliers cover a useful 2-D part of the image."""

    all_points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    mask = np.asarray(inlier_mask, dtype=bool).reshape(-1)
    if len(all_points) != len(mask):
        raise ValueError("Point and inlier-mask lengths differ")
    height, width = (int(image_size[0]), int(image_size[1]))
    if height <= 0 or width <= 0:
        raise ValueError("Image dimensions must be positive")
    inliers = all_points[mask]
    if len(inliers):
        min_xy = np.min(inliers, axis=0)
        max_xy = np.max(inliers, axis=0)
        bbox_area = max(0.0, float(max_xy[0] - min_xy[0])) * max(0.0, float(max_xy[1] - min_xy[1]))
        hull = cv2.convexHull(inliers.astype(np.float32).reshape(-1, 1, 2))
        hull_area = float(cv2.contourArea(hull)) if len(hull) >= 3 else 0.0
        centred = inliers - np.mean(inliers, axis=0)
        rank = int(np.linalg.matrix_rank(centred, tol=1e-6)) if len(inliers) >= 2 else 0
        bounds = [float(min_xy[0]), float(min_xy[1]), float(max_xy[0]), float(max_xy[1])]
    else:
        bbox_area = 0.0
        hull_area = 0.0
        rank = 0
        bounds = None

    cells = max(1, int(grid_size))
    occupied: set[tuple[int, int]] = set()
    if len(inliers):
        grid_x = np.floor(np.clip(inliers[:, 0] / width, 0.0, 0.999999) * cells).astype(int)
        grid_y = np.floor(np.clip(inliers[:, 1] / height, 0.0, 0.999999) * cells).astype(int)
        occupied = {(int(x), int(y)) for x, y in zip(grid_x, grid_y)}

    image_area = float(width * height)
    bbox_fraction = bbox_area / image_area
    hull_fraction = hull_area / image_area
    return {
        "inlier_count": int(len(inliers)),
        "non_degenerate": bool(rank >= 2 and hull_fraction > 1e-5),
        "rank": rank,
        "bbox_area_fraction": float(bbox_fraction),
        "convex_hull_area_fraction": float(hull_fraction),
        "grid_size": cells,
        "grid_occupancy": int(len(occupied)),
        "grid_cells": [[int(x), int(y)] for x, y in sorted(occupied)],
        "inlier_bounds_px": bounds,
    }


def _summary(values: Sequence[float], *, unit: str = "m") -> dict[str, Any]:
    if not values:
        return {
            "n": 0,
            f"mean_{unit}": None,
            f"median_{unit}": None,
            f"p90_{unit}": None,
            f"max_{unit}": None,
            f"rmse_{unit}": None,
        }
    array = np.asarray(values, dtype=np.float64)
    return {
        "n": int(len(array)),
        f"mean_{unit}": float(np.mean(array)),
        f"median_{unit}": float(np.median(array)),
        f"p90_{unit}": float(np.percentile(array, 90)),
        f"max_{unit}": float(np.max(array)),
        f"rmse_{unit}": float(np.sqrt(np.mean(array * array))),
    }


def _project_points(points: np.ndarray, homography: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(
        np.asarray(points, dtype=np.float64).reshape(-1, 1, 2).astype(np.float32),
        _normalise_homography(homography).astype(np.float32),
    ).reshape(-1, 2)


def _rectangular_grid(width: float, height: float, grid_size: int) -> np.ndarray:
    cells = max(2, int(grid_size))
    x_values = np.linspace(0.0, float(width), cells, dtype=np.float64)
    y_values = np.linspace(0.0, float(height), cells, dtype=np.float64)
    return np.asarray([(x, y) for y in y_values for x in x_values], dtype=np.float64)


def homography_identity_deviation(
    current_to_reference: np.ndarray,
    *,
    image_size: tuple[int, int],
    grid_size: int = 5,
) -> dict[str, Any]:
    """Measure how far a recovered image transform is from identity."""

    height, width = (int(image_size[0]), int(image_size[1]))
    if height <= 0 or width <= 0:
        raise ValueError("Image dimensions must be positive")
    homography = _normalise_homography(current_to_reference)
    identity = np.eye(3, dtype=np.float64)
    grid = _rectangular_grid(width - 1.0, height - 1.0, grid_size)
    projected = _project_points(grid, homography)
    displacements = np.linalg.norm(projected - grid, axis=1)
    corners = np.asarray(
        [
            [0.0, 0.0],
            [float(width - 1), 0.0],
            [0.0, float(height - 1)],
            [float(width - 1), float(height - 1)],
        ],
        dtype=np.float64,
    )
    corner_displacements = np.linalg.norm(_project_points(corners, homography) - corners, axis=1)
    linear = homography[:2, :2]
    left, _, right = np.linalg.svd(linear)
    rotation = left @ right
    if np.linalg.det(rotation) < 0.0:
        left[:, -1] *= -1.0
        rotation = left @ right
    rotation_degrees = float(np.degrees(np.arctan2(rotation[1, 0], rotation[0, 0])))
    centre = np.asarray([[width / 2.0, height / 2.0]], dtype=np.float64)
    centre_displacement = float(np.linalg.norm(_project_points(centre, homography)[0] - centre[0]))
    return {
        "homography": homography,
        "translation_px": float(np.linalg.norm(homography[:2, 2])),
        "center_displacement_px": centre_displacement,
        "rotation_degrees": rotation_degrees,
        "projective_coefficients": [float(homography[2, 0]), float(homography[2, 1])],
        "matrix_frobenius_delta": float(np.linalg.norm(homography - identity)),
        "grid_displacement_px": _summary(displacements.tolist(), unit="px"),
        "corner_displacement_px": _summary(corner_displacements.tolist(), unit="px"),
        "grid_size": max(2, int(grid_size)),
    }


def field_grid_projection_displacement(
    reference_to_field: np.ndarray,
    recovered_to_field: np.ndarray,
    *,
    field_length_m: float = DEFAULT_FIELD_LENGTH_M,
    field_width_m: float = DEFAULT_FIELD_WIDTH_M,
    grid_size: int = 5,
) -> dict[str, Any]:
    """Compare two image-to-field maps on a fixed field-point grid.

    The fixed field points are mapped through the inverse of the reference map
    to obtain a common image-domain probe. Both maps then project those same
    image points into field space, making the displacement a metric comparison
    rather than a pixel-space comparison.
    """

    length = float(field_length_m)
    width = float(field_width_m)
    if length <= 0.0 or width <= 0.0:
        raise ValueError("Field dimensions must be positive")
    field_grid = _rectangular_grid(length, width, grid_size)
    reference = _normalise_homography(reference_to_field)
    recovered = _normalise_homography(recovered_to_field)
    reference_image_points = _project_points(field_grid, np.linalg.inv(reference))
    reference_projection = _project_points(reference_image_points, reference)
    recovered_projection = _project_points(reference_image_points, recovered)
    displacements = np.linalg.norm(recovered_projection - reference_projection, axis=1)
    return {
        "field_grid_size": max(2, int(grid_size)),
        "requested_points": int(len(field_grid)),
        "used_points": int(len(displacements)),
        "field_points_m": field_grid.tolist(),
        "displacement_m": _summary(displacements.tolist()),
    }


def evaluate_clicks(
    clicks: Sequence[Mapping[str, Any]],
    homography: np.ndarray,
    camera_intrinsics: Mapping[str, Any],
) -> dict[str, Any]:
    """Evaluate raw-image click observations in the homography's field space."""

    valid_rows: list[Mapping[str, Any]] = []
    raw_points: list[tuple[float, float]] = []
    for row in clicks:
        if row.get("u") is None or row.get("v") is None:
            continue
        valid_rows.append(row)
        raw_points.append((float(row["u"]), float(row["v"])))
    if not raw_points:
        return {"full_points": _summary([]), "line_observations": _summary([]), "skipped_rows": len(clicks)}

    transform = make_image_point_transform("fisheye", dict(camera_intrinsics))
    undistorted = transform_points(np.asarray(raw_points, dtype=np.float64), transform)
    field_points = _project_points(undistorted, homography)

    full_errors: list[float] = []
    line_errors: list[float] = []
    samples: list[dict[str, Any]] = []
    for row, predicted in zip(valid_rows, field_points):
        observed_l = row.get("L")
        observed_w = row.get("W")
        if observed_l is not None and observed_w is not None:
            error = float(np.hypot(float(predicted[0]) - float(observed_l), float(predicted[1]) - float(observed_w)))
            full_errors.append(error)
            kind = "full_point"
        elif observed_l is not None:
            error = abs(float(predicted[0]) - float(observed_l))
            line_errors.append(error)
            kind = "L_line"
        elif observed_w is not None:
            error = abs(float(predicted[1]) - float(observed_w))
            line_errors.append(error)
            kind = "W_line"
        else:
            continue
        samples.append(
            {
                "kind": kind,
                "observed": {"L": observed_l, "W": observed_w},
                "predicted": [float(predicted[0]), float(predicted[1])],
                "error_m": float(error),
            }
        )
    return {
        "full_points": _summary(full_errors),
        "line_observations": _summary(line_errors),
        "skipped_rows": int(len(clicks) - len(valid_rows)),
        "samples": samples,
    }


def _make_detector(name: str) -> tuple[Any, int]:
    normalized = str(name).lower()
    if normalized == "sift":
        return cv2.SIFT_create(nfeatures=6000), cv2.NORM_L2
    if normalized == "akaze":
        return cv2.AKAZE_create(), cv2.NORM_HAMMING
    if normalized == "orb":
        return cv2.ORB_create(nfeatures=6000, fastThreshold=7), cv2.NORM_HAMMING
    raise ValueError(f"Unsupported feature detector: {name}")


def _mutual_ratio_matches(
    source_descriptors: np.ndarray,
    destination_descriptors: np.ndarray,
    norm_type: int,
    ratio: float,
) -> list[cv2.DMatch]:
    matcher = cv2.BFMatcher(normType=norm_type, crossCheck=False)
    forward_knn = matcher.knnMatch(source_descriptors, destination_descriptors, k=2)
    reverse_knn = matcher.knnMatch(destination_descriptors, source_descriptors, k=2)

    forward: dict[tuple[int, int], cv2.DMatch] = {}
    for candidates in forward_knn:
        if len(candidates) < 2:
            continue
        first, second = candidates
        if first.distance < float(ratio) * second.distance:
            forward[(int(first.queryIdx), int(first.trainIdx))] = first

    reverse: set[tuple[int, int]] = set()
    for candidates in reverse_knn:
        if len(candidates) < 2:
            continue
        first, second = candidates
        if first.distance < float(ratio) * second.distance:
            reverse.add((int(first.trainIdx), int(first.queryIdx)))

    matches = [match for key, match in forward.items() if key in reverse]
    matches.sort(key=lambda match: float(match.distance))
    return matches


def undistort_image(image: np.ndarray, camera_intrinsics: Mapping[str, Any]) -> np.ndarray:
    """Undistort a raw frame using the same candidate-space P matrix as clicks."""

    if image is None or image.size == 0:
        raise ValueError("Cannot undistort an empty image")
    transform = make_image_point_transform("fisheye", dict(camera_intrinsics))
    height, width = image.shape[:2]
    map_x, map_y = cv2.fisheye.initUndistortRectifyMap(
        transform.K,
        transform.dist.reshape(-1, 1),
        np.eye(3, dtype=np.float64),
        transform.P,
        (width, height),
        cv2.CV_32FC1,
    )
    return cv2.remap(image, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def _feature_mask(image: np.ndarray, ground_y_min: int | None) -> np.ndarray | None:
    if ground_y_min is None:
        return None
    height, width = image.shape[:2]
    y_min = max(0, min(int(ground_y_min), height))
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[y_min:, :] = 255
    return mask


def _detect_features(
    image: np.ndarray,
    detector: Any,
    ground_y_min: int | None,
) -> tuple[list[Any], np.ndarray | None]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return detector.detectAndCompute(gray, _feature_mask(image, ground_y_min))


def register_undistorted_images(
    reference_image: np.ndarray,
    target_image: np.ndarray,
    *,
    detector: str = "sift",
    ratio: float = 0.75,
    ransac_threshold_px: float = 4.0,
    ground_y_min: int | None = None,
    thresholds: RegistrationThresholds | None = None,
    reference_features: tuple[list[Any], np.ndarray | None] | None = None,
) -> dict[str, Any]:
    """Register two images already in the same image coordinate space."""

    limits = thresholds or RegistrationThresholds()
    detector_instance, norm_type = _make_detector(detector)
    if reference_features is None:
        reference_keypoints, reference_descriptors = _detect_features(reference_image, detector_instance, ground_y_min)
    else:
        reference_keypoints, reference_descriptors = reference_features
    target_keypoints, target_descriptors = _detect_features(target_image, detector_instance, ground_y_min)
    report = {
        "accepted": False,
        "reasons": [],
        "thresholds": asdict(limits),
        "detector": detector,
        "ratio": float(ratio),
        "ransac_threshold_px": float(ransac_threshold_px),
        "keypoint_count_reference": int(len(reference_keypoints)),
        "keypoint_count_target": int(len(target_keypoints)),
        "good_match_count": 0,
        "inlier_count": 0,
        "inlier_ratio": 0.0,
        "geometry": None,
    }
    empty_result = {
        "reference_image": reference_image,
        "target_image": target_image,
        "reference_keypoints": reference_keypoints,
        "target_keypoints": target_keypoints,
        "good_matches": [],
        "inlier_mask": np.zeros(0, dtype=bool),
        "reference_to_target": None,
        "current_to_reference": None,
        "report": report,
    }
    if reference_descriptors is None or target_descriptors is None:
        report["reasons"].append("missing_descriptors")
        return empty_result

    good_matches = _mutual_ratio_matches(reference_descriptors, target_descriptors, norm_type, ratio)
    report["good_match_count"] = int(len(good_matches))
    if len(good_matches) < 4:
        report["reasons"].append("fewer_than_four_matches")
        empty_result["good_matches"] = good_matches
        return empty_result

    reference_points = np.asarray([reference_keypoints[m.queryIdx].pt for m in good_matches], dtype=np.float64)
    target_points = np.asarray([target_keypoints[m.trainIdx].pt for m in good_matches], dtype=np.float64)
    try:
        estimation = estimate_homography_from_points(
            reference_points,
            target_points,
            ransac_threshold_px=ransac_threshold_px,
        )
    except ValueError as exc:
        report["reasons"].append(f"homography_estimation_failed:{exc}")
        empty_result["good_matches"] = good_matches
        return empty_result

    reference_to_target = estimation["homography"]
    current_to_reference = _normalise_homography(np.linalg.inv(reference_to_target))
    inlier_mask = estimation["inlier_mask"]
    inlier_count = int(estimation["inlier_count"])
    inlier_ratio = float(inlier_count / len(good_matches)) if good_matches else 0.0
    geometry = assess_registration_geometry(
        target_points,
        inlier_mask,
        image_size=target_image.shape[:2],
        grid_size=4,
    )
    report.update(
        {
            "inlier_count": inlier_count,
            "outlier_count": int(estimation["outlier_count"]),
            "inlier_ratio": inlier_ratio,
            "median_reprojection_px": estimation["median_reprojection_px"],
            "p90_reprojection_px": estimation["p90_reprojection_px"],
            "max_reprojection_px": estimation["max_reprojection_px"],
            "geometry": geometry,
        }
    )
    reasons: list[str] = []
    if len(good_matches) < limits.min_good_matches:
        reasons.append("too_few_good_matches")
    if inlier_count < limits.min_inliers:
        reasons.append("too_few_inliers")
    if inlier_ratio < limits.min_inlier_ratio:
        reasons.append("low_inlier_ratio")
    if not geometry["non_degenerate"]:
        reasons.append("degenerate_inlier_geometry")
    if geometry["grid_occupancy"] < limits.min_grid_occupancy:
        reasons.append("insufficient_grid_coverage")
    if geometry["bbox_area_fraction"] < limits.min_bbox_area_fraction:
        reasons.append("insufficient_bbox_coverage")
    if geometry["convex_hull_area_fraction"] < limits.min_convex_hull_area_fraction:
        reasons.append("insufficient_hull_coverage")
    median_error = estimation["median_reprojection_px"]
    if median_error is None or median_error > limits.max_median_reprojection_px:
        reasons.append("high_reprojection_error")
    report["reasons"] = reasons
    report["accepted"] = not reasons

    return {
        "reference_image": reference_image,
        "target_image": target_image,
        "reference_keypoints": reference_keypoints,
        "target_keypoints": target_keypoints,
        "good_matches": good_matches,
        "inlier_mask": inlier_mask,
        "reference_to_target": reference_to_target,
        "current_to_reference": current_to_reference,
        "reference_points": reference_points,
        "target_points": target_points,
        "report": report,
    }


def register_image_pair(
    reference_image: np.ndarray,
    target_image: np.ndarray,
    camera_intrinsics: Mapping[str, Any],
    *,
    detector: str = "sift",
    ratio: float = 0.75,
    ransac_threshold_px: float = 4.0,
    ground_y_min: int | None = None,
    thresholds: RegistrationThresholds | None = None,
) -> dict[str, Any]:
    """Undistort and register two raw camera frames."""

    reference_undistorted = undistort_image(reference_image, camera_intrinsics)
    target_undistorted = undistort_image(target_image, camera_intrinsics)
    result = register_undistorted_images(
        reference_undistorted,
        target_undistorted,
        detector=detector,
        ratio=ratio,
        ransac_threshold_px=ransac_threshold_px,
        ground_y_min=ground_y_min,
        thresholds=thresholds,
    )
    result["coordinate_space"] = FISHEYE_COORDINATE_SPACE
    return result


def draw_registration_matches(result: Mapping[str, Any]) -> np.ndarray:
    reference_image = result["reference_image"]
    target_image = result["target_image"]
    keypoints_reference = result["reference_keypoints"]
    keypoints_target = result["target_keypoints"]
    matches = result.get("good_matches", [])
    mask = result.get("inlier_mask")
    if mask is not None and len(mask) == len(matches):
        match_mask = [int(value) for value in np.asarray(mask, dtype=bool)]
    else:
        match_mask = None
    return cv2.drawMatches(
        reference_image,
        keypoints_reference,
        target_image,
        keypoints_target,
        matches,
        None,
        matchColor=(0, 255, 0),
        singlePointColor=(0, 0, 255),
        matchesMask=match_mask,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )


def draw_field_grid(
    image: np.ndarray,
    homography_image_to_field: np.ndarray,
    *,
    field_length_m: float = DEFAULT_FIELD_LENGTH_M,
    field_width_m: float = DEFAULT_FIELD_WIDTH_M,
    step_m: float = 5.0,
    color: tuple[int, int, int] = (0, 220, 255),
) -> np.ndarray:
    """Overlay a field-coordinate grid on an image using an image-to-field H."""

    output = image.copy()
    inverse = _normalise_homography(np.linalg.inv(_normalise_homography(homography_image_to_field)))

    def draw_polyline(field_points: np.ndarray) -> None:
        pixels = cv2.perspectiveTransform(
            field_points.reshape(-1, 1, 2).astype(np.float32), inverse.astype(np.float32)
        ).reshape(-1, 2)
        if not np.isfinite(pixels).all():
            return
        cv2.polylines(output, [np.round(pixels).astype(np.int32)], False, color, 2, cv2.LINE_AA)

    x_values = list(np.arange(0.0, field_length_m, max(0.1, step_m))) + [float(field_length_m)]
    y_values = list(np.arange(0.0, field_width_m, max(0.1, step_m))) + [float(field_width_m)]
    for x_value in x_values:
        draw_polyline(np.asarray([[x_value, 0.0], [x_value, field_width_m]], dtype=np.float64))
    for y_value in y_values:
        draw_polyline(np.asarray([[0.0, y_value], [field_length_m, y_value]], dtype=np.float64))
    return output


def _load_click_rows(path: str | Path, camera_id: str) -> list[dict[str, Any]]:
    payload = _read_structured(path)
    rows: Any = payload.get("clicks", payload) if isinstance(payload, Mapping) else payload
    if not isinstance(rows, list):
        raise ValueError(f"Expected a list of click rows in {path}")
    return [dict(row) for row in rows if isinstance(row, Mapping) and row.get("cam", camera_id) == camera_id]


def _read_video_frames(
    path: str | Path, *, frame_index: int | None, sample_count: int
) -> tuple[list[np.ndarray], list[int]]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count <= 0:
        capture.release()
        raise RuntimeError(f"Video has no readable frame count: {path}")
    if frame_index is not None:
        indices = [max(0, min(int(frame_index), frame_count - 1))]
    else:
        count = max(1, min(int(sample_count), frame_count))
        indices = [int(value) for value in np.linspace(0, frame_count - 1, count)]

    frames: list[np.ndarray] = []
    actual_indices: list[int] = []
    for index in indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = capture.read()
        if ok and frame is not None:
            frames.append(frame)
            actual_indices.append(index)
    capture.release()
    if not frames:
        raise RuntimeError(f"Could not read requested frames from {path}")
    return frames, actual_indices


def _median_frame(frames: Sequence[np.ndarray]) -> np.ndarray:
    if not frames:
        raise ValueError("Cannot construct a median frame from no frames")
    if len(frames) == 1:
        return frames[0].copy()
    stack = np.stack([frame.astype(np.float32) for frame in frames], axis=0)
    return np.median(stack, axis=0).astype(np.uint8)


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", choices=sorted(CAMERA_TO_PAYLOAD_KEY), required=True)
    parser.add_argument(
        "--reference-camera",
        choices=sorted(CAMERA_TO_PAYLOAD_KEY),
        help="Camera identity used for the reference image and reference field map; defaults to --camera.",
    )
    parser.add_argument(
        "--target-intrinsics-camera",
        choices=sorted(CAMERA_TO_PAYLOAD_KEY),
        help="Intrinsic profile used for the target frame; defaults to --camera.",
    )
    parser.add_argument("--reference-image", required=True)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--target-image")
    target.add_argument("--target-video")
    parser.add_argument("--frame-index", type=int)
    parser.add_argument("--sample-count", type=int, default=1)
    parser.add_argument("--background-count", type=int, default=0)
    parser.add_argument("--camera-intrinsics", required=True)
    parser.add_argument("--reference-calibration", required=True)
    parser.add_argument("--evaluation-clicks")
    parser.add_argument("--target-manual-calibration")
    parser.add_argument("--detector", choices=("sift", "akaze", "orb"), default="sift")
    parser.add_argument("--ratio", type=float, default=0.75)
    parser.add_argument("--ransac-threshold-px", type=float, default=4.0)
    parser.add_argument("--ground-y-min", type=int)
    parser.add_argument("--min-good-matches", type=int, default=RegistrationThresholds.min_good_matches)
    parser.add_argument("--min-inliers", type=int, default=RegistrationThresholds.min_inliers)
    parser.add_argument("--min-inlier-ratio", type=float, default=RegistrationThresholds.min_inlier_ratio)
    parser.add_argument("--min-grid-occupancy", type=int, default=RegistrationThresholds.min_grid_occupancy)
    parser.add_argument("--output-dir", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    reference_camera = args.reference_camera or args.camera
    target_intrinsics_camera = args.target_intrinsics_camera or args.camera
    reference_intrinsics = load_camera_intrinsics(args.camera_intrinsics, reference_camera)
    target_intrinsics = load_camera_intrinsics(args.camera_intrinsics, target_intrinsics_camera)
    reference_to_field = load_homography(args.reference_calibration, reference_camera)
    field_length, field_width = load_field_dimensions(args.reference_calibration)
    reference_raw = cv2.imread(str(args.reference_image), cv2.IMREAD_COLOR)
    if reference_raw is None:
        raise RuntimeError(f"Could not read reference image: {args.reference_image}")

    if args.target_image:
        target_raw_frames = [cv2.imread(str(args.target_image), cv2.IMREAD_COLOR)]
        frame_indices = [None]
        if target_raw_frames[0] is None:
            raise RuntimeError(f"Could not read target image: {args.target_image}")
    else:
        target_raw_frames, frame_indices = _read_video_frames(
            args.target_video,
            frame_index=args.frame_index,
            sample_count=args.sample_count,
        )

    thresholds = RegistrationThresholds(
        min_good_matches=args.min_good_matches,
        min_inliers=args.min_inliers,
        min_inlier_ratio=args.min_inlier_ratio,
        min_grid_occupancy=args.min_grid_occupancy,
    )
    reference_undistorted = undistort_image(reference_raw, reference_intrinsics)
    reference_detector, _ = _make_detector(args.detector)
    reference_features = _detect_features(reference_undistorted, reference_detector, args.ground_y_min)
    candidate_frames: list[tuple[str, np.ndarray, int | None]] = []
    if args.background_count > 1 and len(target_raw_frames) > 1:
        count = min(int(args.background_count), len(target_raw_frames))
        candidate_frames.append(("median_background", _median_frame(target_raw_frames[:count]), None))
    for index, frame in zip(frame_indices, target_raw_frames):
        candidate_frames.append(("frame", frame, index))

    candidates: list[dict[str, Any]] = []
    for label, target_raw, frame_index in candidate_frames:
        target_undistorted = undistort_image(target_raw, target_intrinsics)
        result = register_undistorted_images(
            reference_undistorted,
            target_undistorted,
            detector=args.detector,
            ratio=args.ratio,
            ransac_threshold_px=args.ransac_threshold_px,
            ground_y_min=args.ground_y_min,
            thresholds=thresholds,
            reference_features=reference_features,
        )
        result["coordinate_space"] = FISHEYE_COORDINATE_SPACE
        result["label"] = label
        result["frame_index"] = frame_index
        candidates.append(result)

    def score(result: Mapping[str, Any]) -> tuple[int, float, float]:
        report = result["report"]
        return (
            int(bool(report.get("accepted"))),
            int(report.get("inlier_count", 0)),
            -float(report.get("median_reprojection_px") or 1e9),
        )

    best = max(candidates, key=score)
    best_report = dict(best["report"])
    best_report["label"] = best["label"]
    best_report["frame_index"] = best["frame_index"]
    report: dict[str, Any] = {
        "camera": args.camera,
        "reference_camera": reference_camera,
        "target_intrinsics_camera": target_intrinsics_camera,
        "coordinate_space": FISHEYE_COORDINATE_SPACE,
        "reference_image": str(Path(args.reference_image)),
        "target_image": str(Path(args.target_image)) if args.target_image else None,
        "target_video": str(Path(args.target_video)) if args.target_video else None,
        "camera_intrinsics": str(Path(args.camera_intrinsics)),
        "reference_calibration": str(Path(args.reference_calibration)),
        "detector": args.detector,
        "candidate_count": len(candidates),
        "candidates": [
            {"label": result["label"], "frame_index": result["frame_index"], **result["report"]}
            for result in candidates
        ],
        "registration": best_report,
        "reference_homography_image_to_field": reference_to_field,
        "current_homography_image_to_field": None,
        "evaluations": {},
    }

    target_undistorted = best["target_image"]
    cv2.imwrite(str(output_dir / "reference_undistorted.png"), reference_undistorted)
    cv2.imwrite(str(output_dir / "target_undistorted.png"), target_undistorted)
    cv2.imwrite(str(output_dir / "registration_matches.png"), draw_registration_matches(best))
    cv2.imwrite(
        str(output_dir / "target_grid_reference_reused.png"),
        draw_field_grid(
            target_undistorted,
            reference_to_field,
            field_length_m=field_length,
            field_width_m=field_width,
        ),
    )
    cv2.imwrite(
        str(output_dir / "reference_grid.png"),
        draw_field_grid(
            reference_undistorted,
            reference_to_field,
            field_length_m=field_length,
            field_width_m=field_width,
        ),
    )

    current_homography = None
    if best["report"].get("accepted") and best.get("current_to_reference") is not None:
        current_homography = compose_current_homography(reference_to_field, best["current_to_reference"])
        report["current_homography_image_to_field"] = current_homography
        cv2.imwrite(
            str(output_dir / "target_grid_recovered.png"),
            draw_field_grid(
                target_undistorted,
                current_homography,
                field_length_m=field_length,
                field_width_m=field_width,
                color=(0, 255, 0),
            ),
        )

    if args.evaluation_clicks:
        clicks = _load_click_rows(args.evaluation_clicks, args.camera)
        homographies: dict[str, np.ndarray | None] = {"reference_reused": reference_to_field}
        if current_homography is not None:
            homographies["pose_recovered"] = current_homography
        if args.target_manual_calibration:
            homographies["target_manual"] = load_homography(args.target_manual_calibration, args.camera)
        report["evaluations"] = {
            name: evaluate_clicks(clicks, homography, target_intrinsics)
            for name, homography in homographies.items()
            if homography is not None
        }

    report_path = output_dir / "pose_recovery_report.json"
    report_path.write_text(json.dumps(_jsonable(report), indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            _jsonable(
                {"accepted": best_report["accepted"], "reasons": best_report["reasons"], "report": str(report_path)}
            )
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
