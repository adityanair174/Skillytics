from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Tuple

import cv2
import numpy as np
import yaml

from .io_models import FieldSpec


def _load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"YAML root must be a mapping: {path}")
    return data


def _validate_points(camera_key: str, payload: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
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

    return image_np, field_np


def _solve_homography(image_points: np.ndarray, field_points: np.ndarray) -> Tuple[np.ndarray, float, int]:
    H, inliers = cv2.findHomography(image_points, field_points, cv2.RANSAC, 3.0)
    if H is None:
        H, inliers = cv2.findHomography(image_points, field_points, 0)
    if H is None:
        raise RuntimeError("Failed to solve homography")

    projected = cv2.perspectiveTransform(image_points.reshape(-1, 1, 2), H).reshape(-1, 2)
    errors = np.linalg.norm(projected - field_points, axis=1)
    rmse = float(np.sqrt(np.mean(np.square(errors))))
    inlier_count = int(inliers.sum()) if inliers is not None else len(image_points)
    return H, rmse, inlier_count


def load_field_spec(field_spec_path: Path) -> FieldSpec:
    payload = _load_yaml(field_spec_path)
    field_data = payload.get("field", payload)
    length = float(field_data.get("length_m"))
    width = float(field_data.get("width_m"))
    if length <= 0 or width <= 0:
        raise ValueError("Field dimensions must be positive")
    return FieldSpec(length_m=length, width_m=width)


def solve_field_calibration(calibration_points_path: Path, field_spec_path: Path) -> Dict[str, Any]:
    points_payload = _load_yaml(calibration_points_path)
    field_spec = load_field_spec(field_spec_path)

    field_from_points = points_payload.get("field", {})
    if field_from_points:
        p_length = float(field_from_points.get("length_m", field_spec.length_m))
        p_width = float(field_from_points.get("width_m", field_spec.width_m))
        if abs(p_length - field_spec.length_m) > 1e-6 or abs(p_width - field_spec.width_m) > 1e-6:
            raise ValueError(
                "Field dimensions mismatch between calibration points and field spec"
            )

    left_img, left_field = _validate_points("left_camera", points_payload)
    right_img, right_field = _validate_points("right_camera", points_payload)

    left_h, left_rmse, left_inliers = _solve_homography(left_img, left_field)
    right_h, right_rmse, right_inliers = _solve_homography(right_img, right_field)

    return {
        "field": field_spec.to_dict(),
        "left_camera": {
            "homography_img_to_field": left_h.tolist(),
            "reprojection_rmse_m": left_rmse,
            "inliers": left_inliers,
        },
        "right_camera": {
            "homography_img_to_field": right_h.tolist(),
            "reprojection_rmse_m": right_rmse,
            "inliers": right_inliers,
        },
    }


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
