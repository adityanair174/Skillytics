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


def test_calibration_supports_camera_specific_anchor_sets_with_shared_overlap(tmp_path: Path) -> None:
    field_spec = tmp_path / "field.yaml"
    points = tmp_path / "points.yaml"

    field_spec.write_text(
        "field:\n  length_m: 37.25\n  width_m: 27.75\n",
        encoding="utf-8",
    )
    points.write_text(
        """
field:
  length_m: 37.25
  width_m: 27.75
left_camera:
  cone_ids:
    - M_y00_x00
    - M_y00_x15
    - M_y00_x30
    - M_y00_x37_25
    - M_y10_x05
    - M_y10_x15
    - M_y10_x25
    - M_y20_x05
    - M_y20_x15
    - M_y20_x25
  image_points:
    - [730.0, 332.0]
    - [1095.0, 302.0]
    - [1563.0, 268.0]
    - [1829.0, 254.0]
    - [695.0, 426.0]
    - [1050.0, 404.0]
    - [1497.0, 381.0]
    - [338.0, 675.0]
    - [935.0, 679.0]
    - [1826.0, 708.0]
  field_points_m:
    - [0.0, 0.0]
    - [15.0, 0.0]
    - [30.0, 0.0]
    - [37.25, 0.0]
    - [5.0, 10.0]
    - [15.0, 10.0]
    - [25.0, 10.0]
    - [5.0, 20.0]
    - [15.0, 20.0]
    - [25.0, 20.0]
right_camera:
  cone_ids:
    - M_y00_x00
    - M_y00_x15
    - M_y00_x30
    - M_y00_x37_25
    - M_y10_x15
    - M_y10_x25
    - M_y10_x35
    - M_y20_x15
    - M_y20_x25
    - M_y20_x35
  image_points:
    - [1.0, 244.0]
    - [609.0, 281.0]
    - [1042.0, 309.0]
    - [1205.0, 316.0]
    - [553.0, 391.0]
    - [988.0, 399.0]
    - [1319.0, 406.0]
    - [379.0, 725.0]
    - [1195.0, 647.0]
    - [1702.0, 615.0]
  field_points_m:
    - [0.0, 0.0]
    - [15.0, 0.0]
    - [30.0, 0.0]
    - [37.25, 0.0]
    - [15.0, 10.0]
    - [25.0, 10.0]
    - [35.0, 10.0]
    - [15.0, 20.0]
    - [25.0, 20.0]
    - [35.0, 20.0]
""".strip()
        + "\n",
        encoding="utf-8",
    )

    result = solve_field_calibration(points, field_spec)

    assert result["left_camera"]["matched_point_count"] == 10
    assert result["right_camera"]["matched_point_count"] == 10
    assert result["quality"]["matched_point_count"] == 8
    assert result["quality"]["matched_cone_ids"] == [
        "M_y00_x00",
        "M_y00_x15",
        "M_y00_x30",
        "M_y00_x37_25",
        "M_y10_x15",
        "M_y10_x25",
        "M_y20_x15",
        "M_y20_x25",
    ]
    assert result["quality"]["field_point_spread"]["column_count"] == 5
    assert result["quality"]["field_point_spread"]["row_count"] == 3
    assert result["left_camera"]["reprojection_rmse_m"] < 0.5
    assert result["right_camera"]["reprojection_rmse_m"] < 0.5
