from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import yaml

from .calibration_evidence import (
    PROVENANCE_SYNTHETIC_BRIDGE,
    build_accuracy_validation,
    build_evidence_warnings,
    parse_calibration_evidence,
    residual_semantics,
)
from .io_models import FieldSpec


def _load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"YAML root must be a mapping: {path}")
    return data


def load_calibration_points_payload(path: Path) -> Dict[str, Any]:
    return _load_yaml(path)


def _parse_image_size_px(camera_key: str, camera_data: Dict[str, Any]) -> Dict[str, int] | None:
    raw = camera_data.get("image_size_px")
    if raw is None:
        return None
    if isinstance(raw, dict):
        width = int(raw.get("width_px"))
        height = int(raw.get("height_px"))
    elif isinstance(raw, (list, tuple)) and len(raw) == 2:
        width = int(raw[0])
        height = int(raw[1])
    else:
        raise ValueError(f"{camera_key}.image_size_px must be a mapping or [width, height]")
    if width <= 0 or height <= 0:
        raise ValueError(f"{camera_key}.image_size_px must be positive")
    return {"width_px": width, "height_px": height}


def _validate_points(camera_key: str, payload: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    if camera_key not in payload:
        raise ValueError(f"Missing camera section: {camera_key}")

    camera_data = payload[camera_key]
    image_points = camera_data.get("image_points")
    field_points = camera_data.get("field_points_m")

    if not image_points or not field_points:
        raise ValueError(f"{camera_key} must contain image_points and field_points_m")
    if len(image_points) != len(field_points):
        raise ValueError(f"{camera_key} image_points and field_points_m must have same length")
    if len(image_points) < 4:
        raise ValueError(f"{camera_key} requires at least 4 point pairs")

    image_np = np.asarray(image_points, dtype=np.float32)
    field_np = np.asarray(field_points, dtype=np.float32)

    if image_np.shape[1] != 2 or field_np.shape[1] != 2:
        raise ValueError(f"{camera_key} points must be Nx2 arrays")

    cone_ids_raw = camera_data.get("cone_ids")
    cone_ids: List[str] | None = None
    if cone_ids_raw is not None:
        if not isinstance(cone_ids_raw, list):
            raise ValueError(f"{camera_key}.cone_ids must be a list when provided")
        if len(cone_ids_raw) != len(image_points):
            raise ValueError(f"{camera_key}.cone_ids must match image_points length")
        cone_ids = [str(value).strip() for value in cone_ids_raw]
        if any(not value for value in cone_ids):
            raise ValueError(f"{camera_key}.cone_ids must not contain empty values")

    metadata = {
        "cone_ids": cone_ids,
        "image_size_px": _parse_image_size_px(camera_key, camera_data),
        "matched_point_count": int(len(image_points)),
    }

    return image_np, field_np, metadata


def _project_image_points(image_points: np.ndarray, homography_img_to_field: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(image_points.reshape(-1, 1, 2), homography_img_to_field).reshape(-1, 2)


def analyze_homography_fit(
    image_points: np.ndarray,
    field_points: np.ndarray,
    point_labels: List[str] | None = None,
) -> Dict[str, Any]:
    H, inliers = cv2.findHomography(image_points, field_points, cv2.RANSAC, 3.0)
    if H is None:
        H, inliers = cv2.findHomography(image_points, field_points, 0)
    if H is None:
        raise RuntimeError("Failed to solve homography")

    projected = _project_image_points(image_points, H)
    errors = np.linalg.norm(projected - field_points, axis=1)
    rmse = float(np.sqrt(np.mean(np.square(errors))))
    if point_labels is None:
        point_labels = [f"P{idx + 1:02d}" for idx in range(len(image_points))]
    if len(point_labels) != len(image_points):
        raise ValueError("point_labels must match image_points length")

    inlier_mask = (
        [bool(value) for value in inliers.reshape(-1).tolist()] if inliers is not None else [True] * len(image_points)
    )
    per_point_fit: List[Dict[str, Any]] = []
    for idx, label in enumerate(point_labels):
        per_point_fit.append(
            {
                "cone_id": str(label),
                "image_xy": [float(image_points[idx][0]), float(image_points[idx][1])],
                "field_xy_m": [float(field_points[idx][0]), float(field_points[idx][1])],
                "projected_field_xy_m": [float(projected[idx][0]), float(projected[idx][1])],
                "reprojection_error_m": float(errors[idx]),
                "is_inlier": bool(inlier_mask[idx]),
            }
        )

    inlier_labels = [row["cone_id"] for row in per_point_fit if row["is_inlier"]]
    outlier_labels = [row["cone_id"] for row in per_point_fit if not row["is_inlier"]]
    inlier_count = int(sum(inlier_mask))
    return {
        "homography_img_to_field": H.tolist(),
        "reprojection_rmse_m": rmse,
        "inliers": inlier_count,
        "inlier_ratio": float(inlier_count / len(image_points)),
        "inlier_mask": inlier_mask,
        "inlier_cone_ids": inlier_labels,
        "outlier_cone_ids": outlier_labels,
        "per_point_fit": per_point_fit,
    }


def _solve_homography(image_points: np.ndarray, field_points: np.ndarray) -> Tuple[np.ndarray, float, int]:
    details = analyze_homography_fit(image_points, field_points)
    return (
        np.asarray(details["homography_img_to_field"], dtype=np.float64),
        float(details["reprojection_rmse_m"]),
        int(details["inliers"]),
    )


def summarize_field_point_spread(field_points: np.ndarray, field_spec: FieldSpec) -> Dict[str, Any]:
    points = np.asarray(field_points, dtype=np.float32).reshape(-1, 2)
    xs = sorted({round(float(value), 3) for value in points[:, 0].tolist()})
    ys = sorted({round(float(value), 3) for value in points[:, 1].tolist()})
    x_min = float(np.min(points[:, 0]))
    x_max = float(np.max(points[:, 0]))
    y_min = float(np.min(points[:, 1]))
    y_max = float(np.max(points[:, 1]))
    x_span = float(x_max - x_min)
    y_span = float(y_max - y_min)
    return {
        "matched_point_count": int(points.shape[0]),
        "unique_x_values_m": xs,
        "unique_y_values_m": ys,
        "column_count": int(len(xs)),
        "row_count": int(len(ys)),
        "x_min_m": x_min,
        "x_max_m": x_max,
        "y_min_m": y_min,
        "y_max_m": y_max,
        "x_span_m": x_span,
        "y_span_m": y_span,
        "x_span_ratio": float(x_span / field_spec.length_m) if field_spec.length_m > 0 else 0.0,
        "y_span_ratio": float(y_span / field_spec.width_m) if field_spec.width_m > 0 else 0.0,
    }


def build_calibration_quality_warnings(
    *,
    matched_point_count: int,
    left_rmse_m: float,
    right_rmse_m: float,
    left_inlier_ratio: float,
    right_inlier_ratio: float,
    field_point_spread: Dict[str, Any],
) -> List[str]:
    warnings: List[str] = []
    if int(matched_point_count) < 8:
        warnings.append("sparse_matched_points")
    if float(left_inlier_ratio) < 0.8:
        warnings.append("left_low_inlier_ratio")
    if float(right_inlier_ratio) < 0.8:
        warnings.append("right_low_inlier_ratio")
    if float(field_point_spread.get("column_count", 0)) < 4:
        warnings.append("limited_length_anchor_variety")
    if float(field_point_spread.get("row_count", 0)) < 3:
        warnings.append("limited_width_anchor_variety")
    if float(field_point_spread.get("x_span_ratio", 0.0)) < 0.8:
        warnings.append("limited_length_coverage")
    if float(field_point_spread.get("y_span_ratio", 0.0)) < 0.6:
        warnings.append("limited_width_coverage")
    if max(float(left_rmse_m), float(right_rmse_m)) > 0.4:
        warnings.append("rmse_near_gate_threshold")
    return warnings


def _field_points_by_cone_id(field_points: np.ndarray, cone_ids: List[str] | None) -> Dict[str, np.ndarray]:
    if not cone_ids:
        return {}
    return {str(cone_id): np.asarray(field_points[idx], dtype=np.float32) for idx, cone_id in enumerate(cone_ids)}


def _shared_field_points_summary(
    left_field: np.ndarray,
    left_meta: Dict[str, Any],
    right_field: np.ndarray,
    right_meta: Dict[str, Any],
    field_spec: FieldSpec,
) -> tuple[int, List[str], Dict[str, Any]]:
    left_cone_ids = left_meta.get("cone_ids") or []
    right_cone_ids = right_meta.get("cone_ids") or []
    if left_cone_ids and right_cone_ids:
        left_by_id = _field_points_by_cone_id(left_field, left_cone_ids)
        right_by_id = _field_points_by_cone_id(right_field, right_cone_ids)
        shared_cone_ids = [cone_id for cone_id in left_cone_ids if cone_id in right_by_id]
        shared_points: List[np.ndarray] = []
        for cone_id in shared_cone_ids:
            left_point = left_by_id[cone_id]
            right_point = right_by_id[cone_id]
            if not np.allclose(left_point, right_point):
                raise ValueError(f"Shared cone_id {cone_id} maps to different field_points_m across cameras")
            shared_points.append(left_point)
        if len(shared_points) < 4:
            raise ValueError("Need at least 4 shared cone_ids across cameras when using camera-specific field_points_m")
        spread_points = np.asarray(shared_points, dtype=np.float32).reshape(-1, 2)
        return len(shared_cone_ids), shared_cone_ids, summarize_field_point_spread(spread_points, field_spec)

    if left_field.shape != right_field.shape or not np.allclose(left_field, right_field):
        raise ValueError(
            "left_camera and right_camera field_points_m must match exactly when per-camera cone_ids are absent"
        )
    matched_cone_ids = left_meta.get("cone_ids") or right_meta.get("cone_ids") or []
    return int(len(left_field)), list(matched_cone_ids), summarize_field_point_spread(left_field, field_spec)


def load_field_spec(field_spec_path: Path) -> FieldSpec:
    payload = _load_yaml(field_spec_path)
    field_data = payload.get("field", payload)
    length = float(field_data.get("length_m"))
    width = float(field_data.get("width_m"))
    if length <= 0 or width <= 0:
        raise ValueError("Field dimensions must be positive")
    return FieldSpec(length_m=length, width_m=width)


def solve_field_calibration_payload(points_payload: Dict[str, Any], field_spec: FieldSpec) -> Dict[str, Any]:
    field_from_points = points_payload.get("field", {})
    if field_from_points:
        p_length = float(field_from_points.get("length_m", field_spec.length_m))
        p_width = float(field_from_points.get("width_m", field_spec.width_m))
        if abs(p_length - field_spec.length_m) > 1e-6 or abs(p_width - field_spec.width_m) > 1e-6:
            raise ValueError("Field dimensions mismatch between calibration points and field spec")

    # Evidence provenance decides what the solve-time residual is allowed to
    # claim. It must be resolved before the fit so that a bridged calibration
    # can never be reported as if its residual measured accuracy.
    evidence = parse_calibration_evidence(points_payload)
    # Physical plausibility is bounded by the real pitch, not a generic
    # fallback: an error cannot exceed the diagonal of the field being solved.
    field_diagonal_m = float(math.hypot(field_spec.length_m, field_spec.width_m))
    accuracy_validation = build_accuracy_validation(evidence, field_diagonal_m=field_diagonal_m)
    # Provenance for the plausibility bound: which pitch it was derived from
    # and what that derivation produced, so the number is auditable rather
    # than an unexplained constant in the verdict.
    field_geometry = {
        "length_m": float(field_spec.length_m),
        "width_m": float(field_spec.width_m),
        "diagonal_m": field_diagonal_m,
        "diagonal_derivation": "hypot(length_m, width_m)",
    }
    is_bridged = evidence["correspondence_provenance"] == PROVENANCE_SYNTHETIC_BRIDGE

    left_img, left_field, left_meta = _validate_points("left_camera", points_payload)
    right_img, right_field, right_meta = _validate_points("right_camera", points_payload)

    left_point_labels = list(left_meta["cone_ids"] or [f"P{idx + 1:02d}" for idx in range(len(left_field))])
    right_point_labels = list(right_meta["cone_ids"] or [f"P{idx + 1:02d}" for idx in range(len(right_field))])
    left_fit = analyze_homography_fit(left_img, left_field, point_labels=left_point_labels)
    right_fit = analyze_homography_fit(right_img, right_field, point_labels=right_point_labels)
    left_h = np.asarray(left_fit["homography_img_to_field"], dtype=np.float64)
    right_h = np.asarray(right_fit["homography_img_to_field"], dtype=np.float64)
    left_rmse = float(left_fit["reprojection_rmse_m"])
    right_rmse = float(right_fit["reprojection_rmse_m"])
    left_inliers = int(left_fit["inliers"])
    right_inliers = int(right_fit["inliers"])
    matched_point_count, matched_cone_ids, field_point_spread = _shared_field_points_summary(
        left_field,
        left_meta,
        right_field,
        right_meta,
        field_spec,
    )
    left_inlier_ratio = float(left_inliers / len(left_field))
    right_inlier_ratio = float(right_inliers / len(right_field))
    warnings = build_calibration_quality_warnings(
        matched_point_count=matched_point_count,
        left_rmse_m=left_rmse,
        right_rmse_m=right_rmse,
        left_inlier_ratio=left_inlier_ratio,
        right_inlier_ratio=right_inlier_ratio,
        field_point_spread=field_point_spread,
    )
    warnings = warnings + [w for w in build_evidence_warnings(accuracy_validation) if w not in warnings]

    semantics = residual_semantics(evidence["correspondence_provenance"])

    def _camera_result(
        homography: np.ndarray,
        rmse: float,
        inliers: int,
        inlier_ratio: float,
        field_points: np.ndarray,
        meta: Dict[str, Any],
        fit: Dict[str, Any],
    ) -> Dict[str, Any]:
        result: Dict[str, Any] = {
            "homography_img_to_field": homography.tolist(),
            "reprojection_rmse_m": rmse,
            # Names what the residual above actually measures. For bridged
            # calibrations the stored image_points are H-projections of the
            # field points, so the residual is serialization consistency.
            "residual_semantics": semantics,
            "inliers": inliers,
            "inlier_ratio": inlier_ratio,
            "matched_point_count": int(len(field_points)),
            "cone_ids": meta["cone_ids"],
            "image_size_px": meta["image_size_px"],
            "inlier_mask": fit["inlier_mask"],
            "inlier_cone_ids": fit["inlier_cone_ids"],
            "outlier_cone_ids": fit["outlier_cone_ids"],
            "per_point_fit": fit["per_point_fit"],
        }
        if is_bridged:
            result["bridge_consistency_rmse_m"] = rmse
        return result

    return {
        "field": field_spec.to_dict(),
        "quality": {
            "matched_point_count": matched_point_count,
            "matched_cone_ids": matched_cone_ids,
            "field_point_spread": field_point_spread,
            "warnings": warnings,
            "residual_semantics": semantics,
            "accuracy_validation": accuracy_validation,
            "evidence": evidence,
            "field_geometry": field_geometry,
        },
        "left_camera": _camera_result(
            left_h, left_rmse, left_inliers, left_inlier_ratio, left_field, left_meta, left_fit
        ),
        "right_camera": _camera_result(
            right_h, right_rmse, right_inliers, right_inlier_ratio, right_field, right_meta, right_fit
        ),
    }


def build_calibration_trust_block(quality: Dict[str, Any]) -> Dict[str, Any]:
    """The canonical calibration trust fields for a run manifest.

    Every writer of ``distance_quality`` -- fresh runs and reruns alike -- must
    build these four fields from one solve. Updating the verdict while leaving
    the evidence or field geometry behind would let a manifest contradict
    itself after a calibration source changed.
    """
    accuracy_validation = dict(quality.get("accuracy_validation") or {})
    return {
        "calibration_gate_semantics": str(quality.get("residual_semantics") or "unknown"),
        "calibration_accuracy_validation": accuracy_validation,
        "calibration_evidence": dict(quality.get("evidence") or {}),
        "calibration_field_geometry": dict(quality.get("field_geometry") or {}),
    }


def solve_field_calibration(calibration_points_path: Path, field_spec_path: Path) -> Dict[str, Any]:
    points_payload = load_calibration_points_payload(calibration_points_path)
    field_spec = load_field_spec(field_spec_path)
    return solve_field_calibration_payload(points_payload, field_spec)


def save_calibration_result(result: Dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Solve per-camera field-plane homographies")
    parser.add_argument("--calibration-points", type=Path, required=True)
    parser.add_argument("--field-spec", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    result = solve_field_calibration(args.calibration_points, args.field_spec)
    save_calibration_result(result, args.out)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
