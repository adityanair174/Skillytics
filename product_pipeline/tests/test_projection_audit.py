import json
from pathlib import Path

import yaml
from product_pipeline.projection_audit import main


def test_projection_audit_exports_report_and_overlays(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    out_dir = tmp_path / "projection_audit"

    rc = main(
        [
            "--left-video",
            str(root / "samples" / "tiny_left.mp4"),
            "--right-video",
            str(root / "samples" / "tiny_right.mp4"),
            "--frame-index",
            "0",
            "--calibration-points",
            str(root / "samples" / "tiny_calibration_points.yaml"),
            "--field-spec",
            str(root / "calibration" / "field_template.yaml"),
            "--marker-payload",
            str(root / "samples" / "tiny_projection_markers.yaml"),
            "--out-dir",
            str(out_dir),
        ]
    )

    assert rc == 0
    assert (out_dir / "left_clicked_markers.png").exists()
    assert (out_dir / "right_clicked_markers.png").exists()
    assert (out_dir / "left_projection_audit.png").exists()
    assert (out_dir / "right_projection_audit.png").exists()
    assert (out_dir / "field_projection_audit.png").exists()
    assert (out_dir / "projection_audit_inlier_calibration_points.yaml").exists()
    assert (out_dir / "projection_audit_inlier_calibration_solution.json").exists()

    report = json.loads((out_dir / "projection_audit.json").read_text(encoding="utf-8"))
    assert report["marker_count"] == 4
    assert report["runtime_alignment"]["left_image_size_matches_calibration"] is True
    assert report["inputs"]["projection_mode"] == "raw_image_space"
    assert report["audit_geometry"]["undistortion_applied"] is False
    assert report["left_camera"]["summary"]["supported_region"]["median_field_error_m"] < 1e-4
    assert report["left_camera"]["summary"]["by_depth_band"]["far_lower_band"]["marker_count"] == 2
    assert report["promotion_gate"]["accepted"] is True
    assert report["marker_ransac_candidate"]["candidate_exported"] is True
    assert len(report["marker_ransac_candidate"]["consistent_inlier_marker_ids"]) == 4


def test_projection_audit_rejects_missing_lower_band_markers(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    out_dir = tmp_path / "projection_audit_near_only"
    payload_path = tmp_path / "near_only_markers.yaml"
    payload = {
        "field": {"length_m": 50.0, "width_m": 30.0},
        "markers": [
            {
                "marker_id": "C01",
                "field_xy_m": [0.0, 0.0],
                "left_uv": [20.0, 20.0],
                "right_uv": [38.0, 20.0],
            },
            {
                "marker_id": "C02",
                "field_xy_m": [50.0, 0.0],
                "left_uv": [300.0, 20.0],
                "right_uv": [318.0, 20.0],
            },
        ],
    }
    payload_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    rc = main(
        [
            "--left-video",
            str(root / "samples" / "tiny_left.mp4"),
            "--right-video",
            str(root / "samples" / "tiny_right.mp4"),
            "--frame-index",
            "0",
            "--calibration-points",
            str(root / "samples" / "tiny_calibration_points.yaml"),
            "--field-spec",
            str(root / "calibration" / "field_template.yaml"),
            "--marker-payload",
            str(payload_path),
            "--out-dir",
            str(out_dir),
        ]
    )

    assert rc == 0
    report = json.loads((out_dir / "projection_audit.json").read_text(encoding="utf-8"))
    assert report["left_camera"]["summary"]["by_depth_band"]["far_lower_band"]["marker_count"] == 0
    assert report["promotion_gate"]["accepted"] is False
    assert report["promotion_gate"]["gates"]["far_lower_band_marker_count_ge_2"] is False


def test_projection_audit_accepts_ui_click_payload_with_cone_layout(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    out_dir = tmp_path / "projection_audit_clicks"
    cone_layout_path = tmp_path / "tiny_layout.yaml"
    click_points_path = tmp_path / "tiny_click_points.json"

    cone_layout = {
        "field": {"length_m": 50.0, "width_m": 30.0},
        "cones": [
            {"cone_id": "M00", "x_m": 0.0, "y_m": 0.0},
            {"cone_id": "M01", "x_m": 50.0, "y_m": 0.0},
            {"cone_id": "M02", "x_m": 0.0, "y_m": 30.0},
            {"cone_id": "M03", "x_m": 50.0, "y_m": 30.0},
        ],
    }
    click_points = {
        "left_camera": [
            {"cone_id": "M00", "u": 20.0, "v": 20.0},
            {"cone_id": "M01", "u": 300.0, "v": 20.0},
            {"cone_id": "M02", "u": 20.0, "v": 220.0},
            {"cone_id": "M03", "u": 300.0, "v": 220.0},
        ],
        "right_camera": [
            {"cone_id": "M00", "u": 38.0, "v": 20.0},
            {"cone_id": "M01", "u": 318.0, "v": 20.0},
            {"cone_id": "M02", "u": 38.0, "v": 220.0},
            {"cone_id": "M03", "u": 318.0, "v": 220.0},
        ],
        "image_sizes": {
            "left_camera": {"width_px": 320, "height_px": 240},
            "right_camera": {"width_px": 320, "height_px": 240},
        },
    }
    cone_layout_path.write_text(yaml.safe_dump(cone_layout, sort_keys=False), encoding="utf-8")
    click_points_path.write_text(yaml.safe_dump(click_points, sort_keys=False), encoding="utf-8")

    rc = main(
        [
            "--left-video",
            str(root / "samples" / "tiny_left.mp4"),
            "--right-video",
            str(root / "samples" / "tiny_right.mp4"),
            "--frame-index",
            "0",
            "--calibration-points",
            str(root / "samples" / "tiny_calibration_points.yaml"),
            "--field-spec",
            str(root / "calibration" / "field_template.yaml"),
            "--cone-layout",
            str(cone_layout_path),
            "--click-points",
            str(click_points_path),
            "--out-dir",
            str(out_dir),
        ]
    )

    assert rc == 0
    report = json.loads((out_dir / "projection_audit.json").read_text(encoding="utf-8"))
    assert report["marker_count"] == 4
    assert report["inputs"]["cone_layout"] == str(cone_layout_path)
    assert report["inputs"]["click_points"] == str(click_points_path)
    assert report["left_camera"]["summary"]["supported_region"]["median_field_error_m"] < 1e-4
    assert report["marker_ransac_candidate"]["candidate_exported"] is True


def test_projection_audit_supports_undistorted_runtime_space(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    out_dir = tmp_path / "projection_audit_undistorted"
    intrinsics_path = tmp_path / "camera_intrinsics.json"
    intrinsics = {
        "left_camera": {
            "K": [[300.0, 0.0, 160.0], [0.0, 300.0, 120.0], [0.0, 0.0, 1.0]],
            "dist": [-0.15, 0.0, 0.0, 0.0, 0.0],
        },
        "right_camera": {
            "K": [[300.0, 0.0, 160.0], [0.0, 300.0, 120.0], [0.0, 0.0, 1.0]],
            "dist": [-0.15, 0.0, 0.0, 0.0, 0.0],
        },
    }
    intrinsics_path.write_text(json.dumps(intrinsics), encoding="utf-8")

    rc = main(
        [
            "--left-video",
            str(root / "samples" / "tiny_left.mp4"),
            "--right-video",
            str(root / "samples" / "tiny_right.mp4"),
            "--frame-index",
            "0",
            "--calibration-points",
            str(root / "samples" / "tiny_calibration_points.yaml"),
            "--field-spec",
            str(root / "calibration" / "field_template.yaml"),
            "--marker-payload",
            str(root / "samples" / "tiny_projection_markers.yaml"),
            "--camera-intrinsics",
            str(intrinsics_path),
            "--projection-mode",
            "undistorted_runtime_space",
            "--out-dir",
            str(out_dir),
        ]
    )

    assert rc == 0
    report = json.loads((out_dir / "projection_audit.json").read_text(encoding="utf-8"))
    assert report["inputs"]["projection_mode"] == "undistorted_runtime_space"
    assert report["audit_geometry"]["undistortion_applied"] is True
    assert report["audit_geometry"]["support_reference_coordinate_space"]["left_camera"] == "undistorted_runtime_space"
    assert (
        report["left_camera"]["markers"][0]["image_uv_raw"]
        != report["left_camera"]["markers"][0]["image_uv_audit_space"]
    )
