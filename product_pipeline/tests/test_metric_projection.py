import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml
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


def _manual_support_reference(image_points: np.ndarray, coordinate_space: str) -> dict:
    hull = cv2.convexHull(image_points.astype(np.float32).reshape(-1, 1, 2))
    return {
        "hull_px": hull,
        "max_anchor_y_px": float(np.max(image_points[:, 1])),
        "min_anchor_y_px": float(np.min(image_points[:, 1])),
        "coordinate_space": coordinate_space,
        "undistortion_applied": False,
        "undistort_mode": "none",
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


def test_manual_line_constraints_expand_projection_support_hull() -> None:
    payload = _calibration_payload()
    payload["left_camera"]["support_image_points"] = [
        [0.0, 0.0],
        [100.0, 0.0],
        [100.0, 200.0],
        [0.0, 200.0],
    ]

    support = build_projection_support_reference(payload)["left_camera"]
    result = classify_projection_support((50.0, 150.0), support)

    assert support["point_source"] == "support_image_points"
    assert support["max_anchor_y_px"] == 200.0
    assert result["projection_quality"] == "exact"
    assert result["inside_anchor_hull"] is True


@pytest.mark.parametrize(
    "support_points",
    [
        [[0.0, 0.0], [100.0, 0.0]],
        [[0.0, 0.0], [50.0, 0.0], [100.0, 0.0]],
        [[0.0, 0.0], [100.0, 0.0], [float("nan"), 100.0]],
        [[0.0, 0.0, 1.0], [100.0, 0.0, 1.0], [0.0, 100.0, 1.0]],
    ],
)
def test_manual_support_points_reject_invalid_complete_sets(support_points) -> None:
    payload = _calibration_payload()
    payload["left_camera"]["support_image_points"] = support_points

    with pytest.raises(ValueError, match="support_image_points"):
        build_projection_support_reference(payload)


def test_qf1_calibration_preserves_all_manual_support_clicks() -> None:
    calibration_path = Path(__file__).resolve().parents[1] / "calibration" / "calibration_qf1_fisheye.yaml"
    payload = yaml.safe_load(calibration_path.read_text(encoding="utf-8"))
    intrinsics_path = calibration_path.parent / "camera_intrinsics_fisheye_checkerboard_runtime.json"
    intrinsics = json.loads(intrinsics_path.read_text(encoding="utf-8"))
    image_point_transforms = {
        camera_key: make_image_point_transform(
            "fisheye",
            intrinsics["cameras"][camera_key],
        )
        for camera_key in ("left_camera", "right_camera")
    }

    support = build_projection_support_reference(
        payload,
        image_point_transforms_by_camera=image_point_transforms,
    )

    assert support["left_camera"]["point_source"] == "support_image_points"
    assert support["left_camera"]["point_count"] == 39
    assert support["right_camera"]["point_source"] == "support_image_points"
    assert support["right_camera"]["point_count"] == 36


def test_projection_support_ignores_people_far_beyond_the_pitch() -> None:
    def person(unclamped, quality):
        clamped = [min(max(unclamped[0], 0.0), 37.25), min(max(unclamped[1], 0.0), 27.75)]
        return {
            "class_name": "person",
            "field_xy_m": clamped,
            "field_xy_m_unclamped": unclamped,
            "projection_quality": quality,
            "projection_support_score": 1.0 if quality == "exact" else 0.0,
        }

    tracks = [
        person([12.0, 10.0], "exact"),  # on the pitch
        person([20.0, -2.5], "exact"),  # substitute on the far sideline: still counted
        person([35.0, -30.0], "unsupported"),  # the next ground over, ~30 m beyond the far touchline
    ]
    summary = summarize_projection_support(
        detections_by_camera={"left": {"frames": [{"tracks": tracks}]}},
        field_spec=FieldSpec(length_m=37.25, width_m=27.75),
    )

    assert summary["total_person_tracks"] == 2
    assert summary["off_pitch_excluded_count"] == 1
    assert summary["exact_pct"] == 100.0
    assert summary["per_camera"]["left"]["off_pitch_excluded_count"] == 1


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


def test_support_hull_keeps_already_undistorted_yaml_anchors_as_is() -> None:
    intrinsics = {
        "K": [[300.0, 0.0, 160.0], [0.0, 300.0, 120.0], [0.0, 0.0, 1.0]],
        "dist": [-0.15, 0.0, 0.0, 0.0, 0.0],
    }
    calibration_payload = {
        "coordinate_space": "undistorted_runtime_space",
        "image_points_space": "undistorted_runtime_space",
        "runtime_input_space": "raw_image_space",
        "detection_transform_before_homography": "pinhole",
        "left_camera": {
            "image_points": [[20.0, 20.0], [300.0, 20.0], [300.0, 220.0], [20.0, 220.0]],
        },
    }
    transform = make_image_point_transform("pinhole", intrinsics)
    transformed_anchors = transform_points(
        np.asarray(calibration_payload["left_camera"]["image_points"], dtype=np.float32),
        transform,
    )

    support = build_projection_support_reference(
        calibration_payload,
        image_point_transforms_by_camera={"left_camera": transform},
    )

    left_support = support["left_camera"]
    assert left_support["coordinate_space"] == "undistorted_runtime_space"
    assert left_support["max_anchor_y_px"] == pytest.approx(220.0)
    assert left_support["min_anchor_y_px"] == pytest.approx(20.0)
    assert left_support["max_anchor_y_px"] != pytest.approx(float(np.max(transformed_anchors[:, 1])), abs=1e-4)
    assert left_support["undistortion_applied"] is False
    assert left_support["undistort_mode"] == "none"


def test_project_detections_transforms_footpoints_once_before_homography_and_support() -> None:
    intrinsics = {
        "fisheye_K": [[120.0, 0.0, 50.0], [0.0, 120.0, 40.0], [0.0, 0.0, 1.0]],
        "fisheye_D": [0.05, -0.01, 0.001, 0.0],
        "newK_P": [[100.0, 0.0, 55.0], [0.0, 100.0, 45.0], [0.0, 0.0, 1.0]],
    }
    detections = {"frames": [{"tracks": [{"class_name": "person", "bottom_center_px": [90.0, 70.0]}]}]}
    transform = make_image_point_transform("fisheye", intrinsics)
    expected_px = transform_points(np.asarray([[90.0, 70.0]], dtype=np.float32), transform)[0]
    support_reference = _manual_support_reference(
        np.asarray(
            [
                expected_px + np.asarray([-10.0, -10.0], dtype=np.float32),
                expected_px + np.asarray([10.0, -10.0], dtype=np.float32),
                expected_px + np.asarray([10.0, 10.0], dtype=np.float32),
                expected_px + np.asarray([-10.0, 10.0], dtype=np.float32),
            ],
            dtype=np.float32,
        ),
        "fisheye_undistorted_balance_0.000",
    )

    project_detections_to_field(
        detections,
        np.eye(3, dtype=np.float64),
        FieldSpec(length_m=200.0, width_m=200.0),
        clamp=False,
        support_reference=support_reference,
        image_point_transform=transform,
    )

    track = detections["frames"][0]["tracks"][0]
    assert np.allclose(track["field_xy_m_unclamped"], expected_px, atol=1e-5)
    assert track["projection_input_px"] == pytest.approx(expected_px.tolist())
    assert track["projection_support_coordinate_space"] == "fisheye_undistorted_balance_0.000"
    assert track["inside_anchor_hull"] is True
    assert track["projection_quality"] == "exact"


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


def test_projection_support_can_be_limited_to_confirmed_players() -> None:
    tracks = [
        {"class_name": "person", "global_player_id": 1, "field_xy_m": [10.0, 10.0], "projection_quality": "exact"},
        {"class_name": "person", "global_player_id": 9, "field_xy_m": [0.5, 1.0], "projection_quality": "degraded"},
    ]
    detections = {"left": {"frames": [{"tracks": tracks}]}}
    field = FieldSpec(length_m=37.25, width_m=27.75)
    assert summarize_projection_support(detections, field)["exact_pct"] == 50.0
    assert summarize_projection_support(detections, field, identity_filter=[1])["exact_pct"] == 100.0
