import cv2
import numpy as np
import pytest

from product_pipeline.io_models import FieldSpec
from product_pipeline.metric_projection import (
    build_projection_support_reference,
    classify_projection_support,
    make_image_point_transform,
    project_detections_to_field,
    summarize_projection_support,
    transform_points,
)


def _calibration_payload():
    return {
        "left_camera": {
            "image_points": [[0.0, 0.0], [100.0, 0.0], [100.0, 50.0], [0.0, 50.0]],
        },
        "right_camera": {
            "image_points": [[0.0, 0.0], [100.0, 0.0], [100.0, 50.0], [0.0, 50.0]],
        },
    }


def test_classify_projection_support_exact_degraded_unsupported() -> None:
    support = build_projection_support_reference(_calibration_payload())

    exact = classify_projection_support((50.0, 40.0), support["left_camera"])
    assert exact["projection_quality"] == "exact"
    assert exact["inside_anchor_hull"] is True

    degraded = classify_projection_support((50.0, 95.0), support["left_camera"])
    assert degraded["projection_quality"] == "degraded"
    assert degraded["inside_anchor_hull"] is False

    unsupported = classify_projection_support((50.0, 220.0), support["left_camera"])
    assert unsupported["projection_quality"] == "unsupported"
    assert unsupported["projection_support_score"] == 0.0


def test_summarize_projection_support_reports_percentages() -> None:
    detections = {
        "left": {
            "frames": [
                {
                    "tracks": [
                        {
                            "class_name": "person",
                            "field_xy_m": [0.0, 4.0],
                            "field_xy_m_unclamped": [-0.4, 4.0],
                            "projection_quality": "unsupported",
                            "inside_anchor_hull": False,
                            "projection_support_score": 0.0,
                        },
                        {
                            "class_name": "person",
                            "field_xy_m": [5.0, 4.0],
                            "field_xy_m_unclamped": [5.0, 4.0],
                            "projection_quality": "exact",
                            "inside_anchor_hull": True,
                            "projection_support_score": 1.0,
                        },
                    ]
                }
            ]
        },
        "right": {
            "frames": [
                {
                    "tracks": [
                        {
                            "class_name": "person",
                            "field_xy_m": [10.0, 4.0],
                            "field_xy_m_unclamped": [12.0, 4.0],
                            "projection_quality": "degraded",
                            "inside_anchor_hull": False,
                            "projection_support_score": 0.5,
                        }
                    ]
                }
            ]
        },
    }

    summary = summarize_projection_support(
        detections_by_camera=detections,
        field_spec=FieldSpec(length_m=10.0, width_m=5.0),
    )

    assert summary["left_outside_hull_pct"] == 50.0
    assert summary["right_outside_hull_pct"] == 100.0
    assert abs(summary["exact_pct"] - 33.333333333333336) < 1e-9
    assert abs(summary["degraded_pct"] - 33.333333333333336) < 1e-9
    assert abs(summary["unsupported_pct"] - 33.333333333333336) < 1e-9
    assert abs(summary["edge_saturated_pct"] - 66.66666666666667) < 1e-9
    assert abs(summary["clamped_projection_pct"] - 66.66666666666667) < 1e-9
    assert abs(summary["low_support_pct"] - 66.66666666666667) < 1e-9
    assert summary["weaker_camera"] == "right"
    assert summary["weaker_camera_exact_rate_gap_pct"] == 50.0
    assert "left_high_clamp_rate" in summary["risk_flags"]
    assert "right_low_exact_rate" in summary["risk_flags"]
    assert summary["per_camera"]["left"]["exact_count"] == 1
    assert summary["per_camera"]["left"]["unsupported_count"] == 1
    assert summary["per_camera"]["right"]["degraded_count"] == 1
    assert summary["per_camera"]["right"]["mean_support_score"] == 0.5
    assert summary["by_depth_band"]["far_lower_band"]["person_tracks"] == 3
    assert abs(summary["by_depth_band"]["far_lower_band"]["unsupported_pct"] - 33.333333333333336) < 1e-9


def test_fisheye_transform_uses_candidate_new_camera_matrix() -> None:
    intrinsics = {
        "fisheye_K": [[120.0, 0.0, 50.0], [0.0, 120.0, 40.0], [0.0, 0.0, 1.0]],
        "fisheye_D": [0.05, -0.01, 0.001, 0.0],
        "newK_P": [[100.0, 0.0, 55.0], [0.0, 100.0, 45.0], [0.0, 0.0, 1.0]],
    }
    points = np.asarray([[60.0, 45.0], [90.0, 70.0]], dtype=np.float32)

    transform = make_image_point_transform("fisheye", intrinsics)
    actual = transform_points(points, transform)

    expected = cv2.fisheye.undistortPoints(
        points.astype(np.float64).reshape(-1, 1, 2),
        np.asarray(intrinsics["fisheye_K"], dtype=np.float64),
        np.asarray(intrinsics["fisheye_D"], dtype=np.float64),
        P=np.asarray(intrinsics["newK_P"], dtype=np.float64),
    ).reshape(-1, 2)
    assert np.allclose(actual, expected.astype(np.float32), atol=1e-5)


def test_project_detections_transforms_footpoints_before_homography() -> None:
    intrinsics = {
        "fisheye_K": [[120.0, 0.0, 50.0], [0.0, 120.0, 40.0], [0.0, 0.0, 1.0]],
        "fisheye_D": [0.05, -0.01, 0.001, 0.0],
        "newK_P": [[100.0, 0.0, 55.0], [0.0, 100.0, 45.0], [0.0, 0.0, 1.0]],
    }
    detections = {"frames": [{"tracks": [{"class_name": "person", "bottom_center_px": [90.0, 70.0]}]}]}
    transform = make_image_point_transform("fisheye", intrinsics)
    expected_px = transform_points(np.asarray([[90.0, 70.0]], dtype=np.float32), transform)[0]

    project_detections_to_field(
        detections,
        np.eye(3, dtype=np.float64),
        FieldSpec(length_m=200.0, width_m=200.0),
        clamp=False,
        image_point_transform=transform,
    )

    track = detections["frames"][0]["tracks"][0]
    assert np.allclose(track["field_xy_m_unclamped"], expected_px, atol=1e-5)
    assert track["projection_input_px"] == pytest.approx(expected_px.tolist())


def test_fisheye_mode_requires_fisheye_candidate_intrinsics() -> None:
    with pytest.raises(ValueError, match="fisheye_K"):
        make_image_point_transform("fisheye", {"K": np.eye(3).tolist(), "dist": [0.0, 0.0, 0.0, 0.0]})
