from pathlib import Path

import pytest
import yaml

from product_pipeline.run_game import _resolve_projection_config, main


def test_calibration_gate_hard_fail(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    bad_points = tmp_path / "bad_points.yaml"
    bad_points.write_text(
        """
field:
  length_m: 50.0
  width_m: 30.0
left_camera:
  image_points:
    - [0.0, 0.0]
    - [100.0, 0.0]
    - [100.0, 60.0]
    - [0.0, 60.0]
    - [50.0, 30.0]
  field_points_m:
    - [0.0, 0.0]
    - [50.0, 0.0]
    - [50.0, 30.0]
    - [0.0, 30.0]
    - [45.0, 28.0]
right_camera:
  image_points:
    - [10.0, 0.0]
    - [110.0, 0.0]
    - [110.0, 60.0]
    - [10.0, 60.0]
    - [60.0, 30.0]
  field_points_m:
    - [0.0, 0.0]
    - [50.0, 0.0]
    - [50.0, 30.0]
    - [0.0, 30.0]
    - [45.0, 28.0]
""".strip()
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Calibration quality gate failed"):
        main(
            [
                "--left-video",
                str(root / "samples" / "tiny_left.mp4"),
                "--right-video",
                str(root / "samples" / "tiny_right.mp4"),
                "--calibration-points",
                str(bad_points),
                "--field-spec",
                str(root / "calibration" / "field_template.yaml"),
                "--right-offset-frames",
                "0",
                "--detection-mode",
                "mock",
                "--calibration-rmse-hard-fail-m",
                "0.5",
                "--output-dir",
                str(tmp_path / "out"),
            ]
        )


def test_resolve_projection_config_errors_on_fisheye_calibration_without_fisheye_mode(tmp_path: Path) -> None:
    calibration_path = tmp_path / "shared9_candidate.yaml"
    calibration_path.write_text(
        yaml.safe_dump(
            {
                "audit_geometry": {"projection_mode": "fisheye_undistorted_candidate_space"},
                "field": {"length_m": 37.25, "width_m": 27.75},
                "left_camera": {},
                "right_camera": {},
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="requires --undistort-mode fisheye"):
        _resolve_projection_config(
            calibration_path,
            undistort_mode="none",
            intrinsics_json=None,
            fisheye_balance=None,
        )


def test_resolve_projection_config_validates_anchor_space_metadata(tmp_path: Path) -> None:
    calibration_path = tmp_path / "calibration_undistorted_8pt.yaml"
    calibration_path.write_text(
        yaml.safe_dump(
            {
                "coordinate_space": "undistorted_runtime_space",
                "image_points_space": "undistorted_runtime_space",
                "runtime_input_space": "raw_image_space",
                "detection_transform_before_homography": "pinhole",
                "field": {"length_m": 37.25, "width_m": 27.75},
                "left_camera": {},
                "right_camera": {},
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="requires detection transform mode 'pinhole'"):
        _resolve_projection_config(
            calibration_path,
            undistort_mode="none",
            intrinsics_json=None,
            fisheye_balance=None,
        )
