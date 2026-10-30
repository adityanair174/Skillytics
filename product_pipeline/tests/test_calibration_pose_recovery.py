from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from product_pipeline.metric_projection import make_image_point_transform, transform_points
from product_pipeline.research.calibration_pose_recovery import (
    _build_parser,
    assess_registration_geometry,
    compose_current_homography,
    estimate_homography_from_points,
    evaluate_clicks,
    field_grid_projection_displacement,
    homography_identity_deviation,
    load_homography,
)


def _project(points: np.ndarray, homography: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(points.reshape(-1, 1, 2).astype(np.float32), homography).reshape(-1, 2)


def test_composition_uses_current_to_reference_direction() -> None:
    reference_to_field = np.asarray(
        [[2.0, 0.0, 10.0], [0.0, 3.0, 20.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    current_to_reference = np.asarray(
        [[1.0, 0.0, -5.0], [0.0, 1.0, -7.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )

    current_to_field = compose_current_homography(reference_to_field, current_to_reference)

    assert np.allclose(
        current_to_field,
        reference_to_field @ current_to_reference,
        atol=1e-9,
    )


def test_identity_deviation_is_zero_for_identity() -> None:
    report = homography_identity_deviation(np.eye(3), image_size=(100, 200))

    assert report["translation_px"] == pytest.approx(0.0)
    assert report["rotation_degrees"] == pytest.approx(0.0)
    assert report["grid_displacement_px"]["max_px"] == pytest.approx(0.0)
    assert report["corner_displacement_px"]["max_px"] == pytest.approx(0.0)


def test_field_grid_displacement_is_measured_in_metres() -> None:
    reference = np.eye(3)
    recovered = np.asarray([[1.0, 0.0, 0.25], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])

    report = field_grid_projection_displacement(
        reference,
        recovered,
        field_length_m=10.0,
        field_width_m=8.0,
    )

    assert report["requested_points"] == 25
    assert report["used_points"] == 25
    assert report["displacement_m"]["mean_m"] == pytest.approx(0.25, abs=1e-6)
    assert report["displacement_m"]["max_m"] == pytest.approx(0.25, abs=1e-6)


def test_ransac_estimation_rejects_an_outlier() -> None:
    source = np.asarray(
        [[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0], [50.0, 50.0], [20.0, 80.0]],
        dtype=np.float64,
    )
    expected = np.asarray(
        [[1.2, 0.1, 15.0], [0.02, 0.9, 8.0], [0.0005, 0.0002, 1.0]],
        dtype=np.float64,
    )
    destination = _project(source, expected)
    destination[-1] = [900.0, -400.0]

    result = estimate_homography_from_points(source, destination, ransac_threshold_px=1.0)

    assert result["inlier_count"] == 5
    assert result["outlier_count"] == 1
    assert np.allclose(result["homography"], expected / expected[2, 2], atol=1e-3)


def test_registration_geometry_reports_narrow_support() -> None:
    points = np.asarray(
        [[10.0, 20.0], [20.0, 20.0], [30.0, 20.0], [40.0, 20.0], [50.0, 20.0], [60.0, 20.0]],
        dtype=np.float64,
    )
    geometry = assess_registration_geometry(
        points,
        np.ones(len(points), dtype=bool),
        image_size=(100, 100),
        grid_size=4,
    )

    assert geometry["non_degenerate"] is False
    assert geometry["grid_occupancy"] < 4


def test_evaluate_clicks_reports_full_and_line_errors() -> None:
    raw_points = np.asarray([[10.0, 20.0], [11.0, 21.0], [12.0, 19.0]], dtype=np.float64)
    clicks = [
        {"cam": "cam0", "L": None, "W": None, "u": 10.0, "v": 20.0},
        {"cam": "cam0", "L": None, "W": None, "u": 11.0, "v": 21.0},
        {"cam": "cam0", "L": None, "W": None, "u": 12.0, "v": 19.0},
    ]
    intrinsics = {
        "fisheye_K": [[100.0, 0.0, 50.0], [0.0, 100.0, 50.0], [0.0, 0.0, 1.0]],
        "fisheye_D": [0.0, 0.0, 0.0, 0.0],
        "newK_P": [[100.0, 0.0, 50.0], [0.0, 100.0, 50.0], [0.0, 0.0, 1.0]],
    }
    homography = np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    undistorted = transform_points(raw_points, make_image_point_transform("fisheye", intrinsics))
    clicks[0]["L"], clicks[0]["W"] = map(float, undistorted[0])
    clicks[1]["L"] = float(undistorted[1, 0])
    clicks[2]["W"] = float(undistorted[2, 1])

    report = evaluate_clicks(clicks, homography, intrinsics)

    assert report["full_points"]["n"] == 1
    assert report["full_points"]["mean_m"] == pytest.approx(0.0)
    assert report["line_observations"]["n"] == 2
    assert report["line_observations"]["mean_m"] == pytest.approx(0.0)


def test_load_homography_accepts_nested_yaml(tmp_path: Path) -> None:
    path = tmp_path / "calibration.yaml"
    path.write_text(
        """
left_camera:
  homography_img_to_field:
    - [1.0, 0.0, 2.0]
    - [0.0, 1.0, 3.0]
    - [0.0, 0.0, 1.0]
""".strip()
        + "\n",
        encoding="utf-8",
    )

    result = load_homography(path, "cam0")

    assert result[0, 2] == pytest.approx(2.0)
    assert result[1, 2] == pytest.approx(3.0)


def test_cli_can_separate_target_intrinsics_from_reference_camera() -> None:
    args = _build_parser().parse_args(
        [
            "--camera",
            "cam0",
            "--reference-camera",
            "cam1",
            "--target-intrinsics-camera",
            "cam1",
            "--reference-image",
            "reference.png",
            "--target-image",
            "target.png",
            "--camera-intrinsics",
            "intrinsics.json",
            "--reference-calibration",
            "calibration.yaml",
            "--output-dir",
            "/tmp/pose-recovery",
        ]
    )

    assert args.camera == "cam0"
    assert args.reference_camera == "cam1"
    assert args.target_intrinsics_camera == "cam1"
