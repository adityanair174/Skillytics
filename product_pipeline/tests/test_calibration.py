from pathlib import Path

from product_pipeline.calibrate_field import solve_field_calibration


def test_calibration_homography_reprojection_small_error(tmp_path: Path) -> None:
    field_spec = tmp_path / "field.yaml"
    points = tmp_path / "points.yaml"

    field_spec.write_text(
        "field:\n  length_m: 50.0\n  width_m: 30.0\n",
        encoding="utf-8",
    )

    points.write_text(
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
  field_points_m:
    - [0.0, 0.0]
    - [50.0, 0.0]
    - [50.0, 30.0]
    - [0.0, 30.0]
right_camera:
  image_points:
    - [10.0, 0.0]
    - [110.0, 0.0]
    - [110.0, 60.0]
    - [10.0, 60.0]
  field_points_m:
    - [0.0, 0.0]
    - [50.0, 0.0]
    - [50.0, 30.0]
    - [0.0, 30.0]
""".strip()
        + "\n",
        encoding="utf-8",
    )

    result = solve_field_calibration(points, field_spec)

    assert result["left_camera"]["reprojection_rmse_m"] < 1e-3
    assert result["right_camera"]["reprojection_rmse_m"] < 1e-3
