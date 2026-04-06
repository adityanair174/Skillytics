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
  image_size_px:
    width_px: 100
    height_px: 60
  cone_ids:
    - C01
    - C02
    - C03
    - C04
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
  image_size_px:
    width_px: 120
    height_px: 60
  cone_ids:
    - C01
    - C02
    - C03
    - C04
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
    assert result["quality"]["matched_point_count"] == 4
    assert result["quality"]["matched_cone_ids"] == ["C01", "C02", "C03", "C04"]
    assert result["quality"]["field_point_spread"]["column_count"] == 2
    assert result["quality"]["field_point_spread"]["row_count"] == 2
    assert "sparse_matched_points" in result["quality"]["warnings"]
    assert result["left_camera"]["matched_point_count"] == 4
    assert result["left_camera"]["cone_ids"] == ["C01", "C02", "C03", "C04"]
    assert result["left_camera"]["image_size_px"] == {"width_px": 100, "height_px": 60}
    assert result["right_camera"]["image_size_px"] == {"width_px": 120, "height_px": 60}
    assert result["left_camera"]["inlier_cone_ids"] == ["C01", "C02", "C03", "C04"]
    assert result["left_camera"]["outlier_cone_ids"] == []
    assert len(result["left_camera"]["per_point_fit"]) == 4
    assert result["left_camera"]["per_point_fit"][0]["cone_id"] == "C01"
    assert result["left_camera"]["per_point_fit"][0]["is_inlier"] is True
