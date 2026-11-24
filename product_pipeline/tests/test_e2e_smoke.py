import json
from pathlib import Path

import product_pipeline.run_game as run_game_module
import pytest
from product_pipeline.run_game import build_parser, main


def _minimal_run_args(tmp_path: Path):
    root = Path(__file__).resolve().parents[1]
    return build_parser().parse_args(
        [
            "--left-video",
            str(root / "samples" / "tiny_left.mp4"),
            "--right-video",
            str(root / "samples" / "tiny_right.mp4"),
            "--calibration-points",
            str(root / "samples" / "tiny_calibration_points.yaml"),
            "--field-spec",
            str(root / "calibration" / "field_template.yaml"),
            "--output-dir",
            str(tmp_path / "out"),
        ]
    )


def test_explicit_missing_ball_weights_fail_before_pipeline(tmp_path: Path) -> None:
    args = _minimal_run_args(tmp_path)
    args.ball_weights = tmp_path / "missing-phase2i.pth"

    with pytest.raises(FileNotFoundError) as excinfo:
        run_game_module._validate_inputs(args)

    message = str(excinfo.value)
    assert "explicitly enabled with --ball-weights" in message
    assert "missing-phase2i.pth" in message
    assert "player-only" in message


def test_explicit_missing_ball_config_fails_before_pipeline(tmp_path: Path) -> None:
    args = _minimal_run_args(tmp_path)
    args.ball_config = tmp_path / "missing-ball-config.json"

    with pytest.raises(FileNotFoundError) as excinfo:
        run_game_module._validate_inputs(args)

    message = str(excinfo.value)
    assert "explicit --ball-config" in message
    assert "missing-ball-config.json" in message
    assert "4x8 exit-gate" in message


def test_reid_missing_osnet_checkpoint_fails_before_output_creation(tmp_path: Path, monkeypatch) -> None:
    args = _minimal_run_args(tmp_path)
    args.identity_mode = "reid"

    def missing_checkpoint(*, allow_download: bool):
        assert allow_download is False
        raise FileNotFoundError("OSNet checkpoint is not provisioned")

    monkeypatch.setattr(run_game_module, "resolve_osnet_checkpoint", missing_checkpoint)

    with pytest.raises(FileNotFoundError, match="not provisioned"):
        run_game_module.run_pipeline(args)

    assert not args.output_dir.exists()


def test_e2e_without_videos_writes_everything_else_identically(tmp_path: Path) -> None:
    """--videos none draws none of the four review videos; every other output matches a full run."""
    root = Path(__file__).resolve().parents[1]
    common = [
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
    ]
    full, lean = tmp_path / "full", tmp_path / "lean"
    assert main([*common, "--output-dir", str(full)]) == 0
    assert main([*common, "--videos", "none", "--output-dir", str(lean)]) == 0

    assert {p.name for p in full.glob("*.mp4")} >= {"global_overlay.mp4", "field_map_overlay.mp4"}
    assert not list(lean.rglob("*.mp4"))
    manifest = json.loads((lean / "run_manifest.json").read_text(encoding="utf-8"))
    assert "global_overlay.mp4" not in manifest["required_outputs"]
    for name in manifest["required_outputs"]:
        assert (lean / name).exists(), f"missing output: {name}"
    assert not [key for key in manifest["outputs"] if key.endswith("_mp4")]
    assert manifest["overlay"]["skipped"] == "--videos none"
    assert manifest["field_map"]["skipped"] == "--videos none"
    for name in (
        "player_metrics.json",
        "global_tracks_timeline.json",
        "field_positions_timeline.json",
        "field_map_timeline.json",
        "field_map_timeline_polished.json",
        "detections_left_tracks.json",
    ):
        assert (lean / name).read_bytes() == (full / name).read_bytes(), name
    full_manifest = json.loads((full / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["production_readiness"] == full_manifest["production_readiness"]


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
    assert manifest["distance_quality"]["calibration_image_sizes_px"]["left_camera"] == {
        "width_px": 320,
        "height_px": 240,
    }
    assert manifest["distance_quality"]["runtime_video_sizes_px"]["left_camera"] == {"width_px": 320, "height_px": 240}
    assert manifest["distance_quality"]["calibration_image_size_matches_runtime"]["left_camera"] is True
    assert manifest["distance_quality"]["calibration_image_size_matches_runtime"]["right_camera"] is True
    assert manifest["distance_quality"]["analytics_projection_quality"] == "exact_only"
    assert manifest["distance_quality"]["analytics_trust_states"] == ["fused_agree", "single_camera_exact"]
    assert "projection_support" in manifest
    assert "exact_pct" in manifest["projection_support"]
    assert "degraded_pct" in manifest["projection_support"]
    assert "unsupported_pct" in manifest["projection_support"]
    assert "per_camera" in manifest["projection_support"]
    assert "left" in manifest["projection_support"]["per_camera"]
    assert "risk_flags" in manifest["projection_support"]
    assert "runtime" in manifest
    assert manifest["runtime"]["args"]["output_dir"] == str(out_dir)
    assert manifest["field_map"]["fusion_mode"] == "dual_camera_confidence_weighted"
    assert manifest["field_map"]["render_projection_qualities"] == ["exact", "degraded"]
    assert manifest["field_map"]["render_trust_states"] == [
        "fused_agree",
        "single_camera_exact",
        "best_by_weight_disagreement",
        "degraded",
    ]
    assert manifest["field_map"]["render_position_smoothing"]["enabled"] is True
    assert manifest["field_map"]["render_position_smoothing"]["mode"] == "velocity_limited_ema"
    assert manifest["field_map"]["debug_overlay_projection_qualities"] == ["exact", "degraded"]
    assert manifest["field_map"]["debug_overlay_trust_states"] == [
        "fused_agree",
        "single_camera_exact",
        "best_by_weight_disagreement",
        "degraded",
    ]
    assert manifest["field_map"]["display_smoothing"]["enabled"] is True
    assert manifest["field_map"]["display_smoothing"]["hold_frames"] == 3
    assert manifest["field_map"]["display_smoothing"]["fade_frames"] == 5
    assert manifest["field_map"]["debug_overlay"]["display_smoothing"]["enabled"] is False
    assert "fusion_stats" in manifest
    assert manifest["fusion_stats"]["total_player_frames"] >= 0
    assert "bundle_quality" in manifest
    assert "mean_trusted_render_fraction" in manifest["bundle_quality"]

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
    assert (out_dir / "field_map_overlay_debug.mp4").stat().st_size > 0

    # The consumer report is part of every run, and its trust contract holds:
    # operator-preview visibility, availability vocabulary, capped values
    # withheld, and every withheld player metric explained in plain language.
    report_path = out_dir / "post_game_report.json"
    assert report_path.exists()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert manifest["post_game_report"]["path"] == "post_game_report.json"
    assert manifest["post_game_report"]["schema_version"] == report["schema_version"]
    assert report["report_scope"]["visibility"] == "operator_preview"
    assert report["report_scope"]["sharing_allowed"] is False
    for entry in report["metric_eligibility"].values():
        assert entry["status"] in {"available", "directional", "withheld"}
    for player in report["players"]:
        speed = player["metrics"]["sustained_top_speed"]
        if player["quality"]["top_speed_capped"]:
            assert speed["value"] is None
        for key in ("distance", "work_rate", "sustained_top_speed"):
            payload = player["metrics"][key]
            if payload["status"] == "withheld":
                assert payload["value"] is None
                assert payload["reason_codes"]
    assert manifest["outputs"]["field_map_timeline_json"].endswith("field_map_timeline.json")
    assert manifest["outputs"]["field_map_timeline_polished_json"].endswith("field_map_timeline_polished.json")
    assert manifest["outputs"]["field_map_overlay_mp4"].endswith("field_map_overlay.mp4")
    assert manifest["outputs"]["field_map_overlay_debug_mp4"].endswith("field_map_overlay_debug.mp4")


def test_e2e_manifest_records_ball_tracking_provenance(tmp_path: Path, monkeypatch) -> None:
    root = Path(__file__).resolve().parents[1]
    weights_path = tmp_path / "dummy_ball_weights.pth"
    weights_path.write_text("stub weights", encoding="utf-8")
    ball_tracker_calls = []

    def fake_run_ball_tracking_single_camera(
        video_path: Path,
        camera_id: str,
        weights_path: Path,
        model_name: str,
        homography_img_to_field,
        field_spec,
        config=None,
        image_point_transform=None,
        compute_profile=None,
        detector=None,
    ):
        del video_path, weights_path, model_name, homography_img_to_field, field_spec, config, image_point_transform
        assert compute_profile is not None and compute_profile.name == "standard"
        assert detector is None, "one camera after the other, each loads its own ball detector"
        ball_tracker_calls.append(camera_id)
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
                    "center_px": [100.0, 100.0],
                    "raw_center_px": [100.0, 100.0],
                    "bbox_xyxy": [95.0, 95.0, 105.0, 105.0],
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
    assert manifest["ball_tracking"]["config_path"].endswith(
        "ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.static_spots.field_of_play.json"
    )
    assert manifest["outputs"]["ball_timeline_json"].endswith("ball_timeline.json")
    assert manifest["ball_tracking"]["post_filter"]["input_source"] == "fresh_tracker"
    assert manifest["ball_tracking"]["post_filter"]["applied_before_fusion"] is True
    assert manifest["ball_tracking"]["post_filter"]["confirmed_location_filter_applied"] is False
    assert manifest["ball_tracking"]["post_filter"]["totals"]["input_detected_frames"] == 2
    assert manifest["ball_tracking"]["post_filter"]["totals"]["removed_total_frames"] == 0
    assert manifest["outputs"]["ball_tracks_left_raw_json"].endswith("ball_tracks_left_raw.json")
    assert (out_dir / "ball_tracks_left_raw.json").exists()
    assert ball_tracker_calls == ["left", "right"]

    reused_out_dir = tmp_path / "smoke_out_ball_reused"
    reused_rc = main(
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
            "--reuse-detections-from",
            str(out_dir),
            "--output-dir",
            str(reused_out_dir),
        ]
    )
    assert reused_rc == 0
    assert ball_tracker_calls == ["left", "right"], "reuse must not rerun the detector"
    reused_manifest = json.loads((reused_out_dir / "run_manifest.json").read_text(encoding="utf-8"))
    reused_post_filter = reused_manifest["ball_tracking"]["post_filter"]
    assert reused_post_filter["input_source"] == "reused_raw_audit"
    assert reused_post_filter["input_artifacts"]["left"].endswith("ball_tracks_left_raw.json")
    assert reused_manifest["ball_tracking"]["reused_from"] == str(out_dir)
    assert (reused_out_dir / "ball_tracks_left_raw.json").exists()


def test_e2e_gpu_profile_tracks_both_cameras_at_once_with_the_same_results(tmp_path: Path, monkeypatch) -> None:
    import torch

    root = Path(__file__).resolve().parents[1]
    weights_path = tmp_path / "dummy_ball_weights.pth"
    weights_path.write_text("stub weights", encoding="utf-8")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 2.5e9)
    shared_detector = object()
    monkeypatch.setattr(run_game_module, "make_ball_detector", lambda model_name, weights, profile: shared_detector)
    ball_calls = []

    def fake_run_ball_tracking_single_camera(video_path, camera_id, *args, compute_profile=None, detector=None, **kw):
        ball_calls.append((camera_id, compute_profile.parallel_cameras, detector))
        x = 10.0 if camera_id == "left" else 12.0
        return {
            "camera_id": camera_id,
            "fps": 30.0,
            "total_frames": 2,
            "frames": [
                {
                    "frame_index": 0,
                    "camera_id": camera_id,
                    "ball_detected": True,
                    "ball_xy_m": [x, 10.0],
                    "center_px": [100.0, 100.0],
                    "raw_center_px": [100.0, 100.0],
                    "bbox_xyxy": [95.0, 95.0, 105.0, 105.0],
                    "score": 0.9,
                    "source": "detection",
                    "mode": "visible",
                },
                {"frame_index": 1, "camera_id": camera_id, "ball_detected": False},
            ],
            "stats": {},
        }

    monkeypatch.setattr(run_game_module, "run_ball_tracking_single_camera", fake_run_ball_tracking_single_camera)

    out_dirs = {}
    for mode, extra in (("at_once", []), ("one_after_the_other", ["--sequential-cameras"])):
        out_dirs[mode] = tmp_path / mode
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
                "--compute-profile",
                "gpu",
                *extra,
                "--output-dir",
                str(out_dirs[mode]),
            ]
        )
        assert rc == 0

    assert len(ball_calls) == 4
    assert set(ball_calls) == {
        ("left", True, shared_detector),
        ("right", True, shared_detector),
        ("left", False, None),
        ("right", False, None),
    }
    for name in (
        "detections_left_tracks.json",
        "detections_right_tracks.json",
        "ball_tracks_left_raw.json",
        "ball_tracks_right_raw.json",
        "ball_timeline.json",
        "global_tracks_timeline.json",
        "player_metrics.json",
    ):
        at_once, one_after_the_other = (out_dirs[mode] / name for mode in ("at_once", "one_after_the_other"))
        assert at_once.read_bytes() == one_after_the_other.read_bytes(), name
    for mode, parallel in (("at_once", True), ("one_after_the_other", False)):
        runtime = json.loads((out_dirs[mode] / "run_manifest.json").read_text(encoding="utf-8"))["runtime"]
        assert runtime["compute_profile"]["name"] == "gpu"
        assert runtime["compute_profile"]["parallel_cameras"] is parallel
        assert runtime["cuda_peak_memory_gb"] == 2.5


def test_e2e_smoke_writes_team_identification_artifacts(tmp_path: Path, monkeypatch) -> None:
    root = Path(__file__).resolve().parents[1]
    team_seeds_path = tmp_path / "team_seeds.json"
    team_seeds_path.write_text(
        json.dumps(
            {
                "team_a_global_ids": [0],
                "team_b_global_ids": [1],
            }
        ),
        encoding="utf-8",
    )

    def fake_detect_teams(**kwargs):
        global_track_map = kwargs["global_track_map"]
        gids = [int(row["global_player_id"]) for row in global_track_map]
        primary_gid = gids[0]
        return {
            "status": "ok",
            "method": "seeded_team_prototypes_v1",
            "team_map": {primary_gid: "team_a"},
            "analytics_team_map": {primary_gid: "team_a"},
            "player_reports": {
                primary_gid: {
                    "global_player_id": primary_gid,
                    "team_id": "team_a",
                    "assignment_source": "seed",
                    "margin": 0.5,
                    "is_core_player": True,
                }
            },
            "summary": {
                "seed_counts": {"team_a": 1, "team_b": 1, "goalkeeper": 0, "non_player": 0},
                "core_player_count": 1,
                "filtered_extra_count": 0,
                "assigned_team_a_count": 1,
                "assigned_team_b_count": 0,
                "goalkeeper_count": 0,
                "non_player_count": 0,
                "low_confidence_assignment_count": 0,
                "mean_margin": 0.5,
                "median_margin": 0.5,
            },
            "warning_flags": [],
            "team_seeds_path": str(team_seeds_path),
        }

    monkeypatch.setattr(run_game_module, "detect_teams", fake_detect_teams)

    out_dir = tmp_path / "smoke_out_team"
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
            "--team-seeds",
            str(team_seeds_path),
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc == 0

    manifest = json.loads((out_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["team_identification"]["status"] == "ok"
    assert manifest["team_identification"]["seed_path"] == str(team_seeds_path)
    assert manifest["outputs"]["team_identification_json"].endswith("team_identification.json")

    team_identification = json.loads((out_dir / "team_identification.json").read_text(encoding="utf-8"))
    assert team_identification["status"] == "ok"
    assert team_identification["team_map"]

    metrics = json.loads((out_dir / "player_metrics.json").read_text(encoding="utf-8"))
    assert any(row.get("team_id") == "team_a" for row in metrics)
    assert any(row.get("team_assignment_source") == "seed" for row in metrics if row.get("team_id") == "team_a")


def test_video_vs_calibration_resolution_mismatch_fails_fast(tmp_path: Path) -> None:
    """A video whose pixel size disagrees with calibration image_size_px fails before creating outputs."""
    import yaml

    args = _minimal_run_args(tmp_path)
    calib = yaml.safe_load(args.calibration_points.read_text(encoding="utf-8"))
    calib["left_camera"]["image_size_px"] = {"width_px": 1920, "height_px": 1080}
    calib["right_camera"]["image_size_px"] = {"width_px": 1920, "height_px": 1080}
    mismatched_calib = tmp_path / "calib_1080p.yaml"
    mismatched_calib.write_text(yaml.safe_dump(calib), encoding="utf-8")
    args.calibration_points = mismatched_calib

    with pytest.raises(ValueError, match=r"Video resolution mismatch.*320x240.*1920x1080"):
        run_game_module.run_pipeline(args)

    assert not args.output_dir.exists()


def test_calibration_and_intrinsics_resolution_mismatch_fails_fast(tmp_path: Path) -> None:
    args = _minimal_run_args(tmp_path)
    intrinsics = tmp_path / "intrinsics.json"
    intrinsics.write_text(
        json.dumps(
            {
                "cameras": {
                    "left_camera": {"image_size_px": {"width_px": 1920, "height_px": 1080}},
                    "right_camera": {"image_size_px": {"width_px": 320, "height_px": 240}},
                }
            }
        ),
        encoding="utf-8",
    )
    args.camera_intrinsics = intrinsics

    with pytest.raises(ValueError, match=r"Calibration/intrinsics resolution mismatch.*320x240.*1920x1080"):
        run_game_module._validate_inputs(args)
