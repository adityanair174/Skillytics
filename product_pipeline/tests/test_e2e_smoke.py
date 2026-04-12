import json
from pathlib import Path

import product_pipeline.run_game as run_game_module
from product_pipeline.run_game import main


def test_e2e_smoke(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]

    out_dir = tmp_path / "smoke_out"
    rc = main(
        [
            "--left-video",
            str(root / "samples" / "tiny_left.mp4"),
            "--right-video",
            str(root / "samples" / "tiny_right.mp4"),
            "--calibration-points",
            str(root / "samples" / "tiny_calibration_points.yaml"),
            "--field-spec",
            str(root / "calibration" / "field_template.yaml"),
            "--right-offset-frames",
            "0",
            "--detection-mode",
            "mock",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc == 0

    expected = json.loads((root / "samples" / "expected_outputs_manifest.json").read_text(encoding="utf-8"))
    for name in expected["required_outputs"]:
        assert (out_dir / name).exists(), f"missing output: {name}"

    metrics = json.loads((out_dir / "player_metrics.json").read_text(encoding="utf-8"))
    assert metrics
    assert all(row["distance_m"] >= 0.0 for row in metrics)

    manifest = json.loads((out_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["distance_quality"]["calibration_gate_passed"] is True
    assert manifest["distance_quality"]["gap_fill_max_frames"] == 45
    assert manifest["distance_quality"]["matched_point_count"] == 4
    assert manifest["distance_quality"]["left_inlier_ratio"] == 1.0
    assert manifest["distance_quality"]["right_inlier_ratio"] == 1.0
    assert manifest["distance_quality"]["player_projection_point_px"] == "bottom_center_px"
    assert "field_point_spread" in manifest["distance_quality"]
    assert "quality_warnings" in manifest["distance_quality"]
    assert manifest["distance_quality"]["calibration_image_sizes_px"]["left_camera"] == {"width_px": 320, "height_px": 240}
    assert manifest["distance_quality"]["runtime_video_sizes_px"]["left_camera"] == {"width_px": 320, "height_px": 240}
    assert manifest["distance_quality"]["calibration_image_size_matches_runtime"]["left_camera"] is True
    assert manifest["distance_quality"]["calibration_image_size_matches_runtime"]["right_camera"] is True
    assert manifest["distance_quality"]["analytics_projection_quality"] == "exact_only"
    assert "projection_support" in manifest
    assert "exact_pct" in manifest["projection_support"]
    assert "degraded_pct" in manifest["projection_support"]
    assert "unsupported_pct" in manifest["projection_support"]
    assert manifest["field_map"]["fusion_mode"] == "dual_camera_confidence_weighted"
    assert manifest["field_map"]["render_projection_qualities"] == ["exact"]
    assert "fusion_stats" in manifest
    assert manifest["fusion_stats"]["total_player_frames"] >= 0

    field_positions = json.loads((out_dir / "field_positions_timeline.json").read_text(encoding="utf-8"))
    assert "frames" in field_positions
    assert field_positions["frames"]
    assert "players" in field_positions["frames"][0]
    if field_positions["frames"][0]["players"]:
        player = field_positions["frames"][0]["players"][0]
        assert player["camera_id"] in {"left", "right", "both"}
        assert "projection_quality" in player
        assert "projection_support_score" in player

    field_map_timeline = json.loads((out_dir / "field_map_timeline.json").read_text(encoding="utf-8"))
    assert "frames" in field_map_timeline
    assert field_map_timeline["frames"]
    assert "players" in field_map_timeline["frames"][0]
    assert "player_counts" in field_map_timeline["frames"][0]
    if field_map_timeline["frames"][0]["players"]:
        assert "projection_quality" in field_map_timeline["frames"][0]["players"][0]

    assert (out_dir / "global_overlay.mp4").stat().st_size > 0
    assert (out_dir / "field_map_overlay.mp4").stat().st_size > 0
    assert manifest["outputs"]["field_map_timeline_json"].endswith("field_map_timeline.json")
    assert manifest["outputs"]["field_map_overlay_mp4"].endswith("field_map_overlay.mp4")


def test_e2e_manifest_records_ball_tracking_provenance(tmp_path: Path, monkeypatch) -> None:
    root = Path(__file__).resolve().parents[1]
    weights_path = tmp_path / "dummy_ball_weights.pth"
    weights_path.write_text("stub weights", encoding="utf-8")

    def fake_run_ball_tracking_single_camera(
        video_path: Path,
        camera_id: str,
        weights_path: Path,
        model_name: str,
        homography_img_to_field,
        field_spec,
        config=None,
        camera_intrinsics=None,
    ):
        del video_path, weights_path, model_name, homography_img_to_field, field_spec, config, camera_intrinsics
        return {
            "camera_id": camera_id,
            "fps": 30.0,
            "total_frames": 2,
            "frames": [
                {
                    "frame_index": 0,
                    "camera_id": camera_id,
                    "ball_detected": True,
                    "ball_xy_m": [10.0, 10.0],
                    "score": 0.9,
                    "source": "detection",
                    "mode": "visible",
                },
                {
                    "frame_index": 1,
                    "camera_id": camera_id,
                    "ball_detected": False,
                },
            ],
            "stats": {},
        }

    monkeypatch.setattr(run_game_module, "run_ball_tracking_single_camera", fake_run_ball_tracking_single_camera)

    out_dir = tmp_path / "smoke_out_ball"
    rc = main(
        [
            "--left-video",
            str(root / "samples" / "tiny_left.mp4"),
            "--right-video",
            str(root / "samples" / "tiny_right.mp4"),
            "--calibration-points",
            str(root / "samples" / "tiny_calibration_points.yaml"),
            "--field-spec",
            str(root / "calibration" / "field_template.yaml"),
            "--right-offset-frames",
            "0",
            "--detection-mode",
            "mock",
            "--skip-team-detection",
            "--ball-weights",
            str(weights_path),
            "--ball-model-name",
            "rfdetr-ball-provenance-test",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc == 0

    manifest = json.loads((out_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["ball_tracking"]["weights_path"] == str(weights_path)
    assert manifest["ball_tracking"]["model_name"] == "rfdetr-ball-provenance-test"
    assert manifest["ball_tracking"]["config_path"].endswith("ball_track_v2.hybrid_moderate.json")
    assert manifest["outputs"]["ball_timeline_json"].endswith("ball_timeline.json")
