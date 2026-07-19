from __future__ import annotations

import json
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from product_pipeline import launch_local


def _write_yaml(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _build_launch_repo(tmp_path: Path, *, include_local: bool = True) -> Path:
    repo_root = tmp_path / "repo"
    repo_root.mkdir(parents=True, exist_ok=True)

    _write_yaml(
        repo_root / "product_pipeline" / "configs" / "launch.default.yaml",
        """left_video:
right_video:
calibration_points: product_pipeline/calibration/calibration_undistorted_8pt.yaml
field_spec: product_pipeline/calibration/field_37_25x27_75.yaml
right_offset_frames: 0
ball_weights: models/ball-rfdetr-base-phase2i.pth
ball_config: product_pipeline/configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.json
camera_intrinsics:
undistort_mode:
fisheye_balance:
skip_team_detection: false
run_name_prefix: launch_smoke
output_root: output
post_run_brain: true
""",
    )
    _write_yaml(
        repo_root / "product_pipeline" / "configs" / "local" / "launch.local.example.yaml",
        "left_video: /abs/path/to/left.mp4\nright_video: /abs/path/to/right.mp4\n",
    )
    if include_local:
        _write_yaml(
            repo_root / "product_pipeline" / "configs" / "local" / "launch.local.yaml",
            """left_video: data/test_clips/left.mp4
right_video: data/test_clips/right.mp4
ball_weights: models/ball-small.pth
skip_team_detection: true
run_name_prefix: local_match
""",
        )

    for path in (
        repo_root / "data" / "test_clips" / "left.mp4",
        repo_root / "data" / "test_clips" / "right.mp4",
        repo_root / "product_pipeline" / "calibration" / "calibration_undistorted_8pt.yaml",
        repo_root / "product_pipeline" / "calibration" / "field_37_25x27_75.yaml",
        repo_root
        / "product_pipeline"
        / "configs"
        / "ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.json",
        repo_root / "models" / "ball-rfdetr-base-phase2i.pth",
        repo_root / "models" / "ball-small.pth",
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture", encoding="utf-8")

    return repo_root


def test_load_launch_config_merges_defaults_and_local_overrides(tmp_path: Path) -> None:
    repo_root = _build_launch_repo(tmp_path)

    config = launch_local.load_launch_config(repo_root)

    assert config.left_video == (repo_root / "data" / "test_clips" / "left.mp4").resolve()
    assert config.right_video == (repo_root / "data" / "test_clips" / "right.mp4").resolve()
    assert config.calibration_points == (
        repo_root / "product_pipeline" / "calibration" / "calibration_undistorted_8pt.yaml"
    ).resolve()
    assert config.ball_config == (
        repo_root
        / "product_pipeline"
        / "configs"
        / "ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.json"
    ).resolve()
    assert config.ball_weights == (repo_root / "models" / "ball-small.pth").resolve()
    assert config.camera_intrinsics is None
    assert config.undistort_mode is None
    assert config.fisheye_balance is None
    assert config.skip_team_detection is True
    assert config.output_root == (repo_root / "output").resolve()


def test_load_launch_config_defaults_to_portable_phase2i_alias(tmp_path: Path) -> None:
    repo_root = _build_launch_repo(tmp_path)
    _write_yaml(
        repo_root / "product_pipeline" / "configs" / "local" / "launch.local.yaml",
        """left_video: data/test_clips/left.mp4
right_video: data/test_clips/right.mp4
""",
    )

    config = launch_local.load_launch_config(repo_root)

    assert config.ball_weights == (
        repo_root / "models" / "ball-rfdetr-base-phase2i.pth"
    ).resolve()
    assert config.ball_config == (
        repo_root
        / "product_pipeline"
        / "configs"
        / "ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.json"
    ).resolve()


def test_validate_launch_inputs_fails_explicitly_for_missing_phase2i_alias(
    tmp_path: Path,
) -> None:
    repo_root = _build_launch_repo(tmp_path)
    config = replace(
        launch_local.load_launch_config(repo_root),
        ball_weights=(repo_root / "models" / "missing-phase2i.pth").resolve(),
    )

    with pytest.raises(SystemExit) as excinfo:
        launch_local.validate_launch_inputs(config)

    message = str(excinfo.value)
    assert "promoted Phase2i ball tracking" in message
    assert "missing-phase2i.pth" in message
    assert "copy or symlink" in message.lower()


def test_load_launch_config_requires_local_override_by_default(tmp_path: Path) -> None:
    repo_root = _build_launch_repo(tmp_path, include_local=False)

    with pytest.raises(SystemExit) as excinfo:
        launch_local.load_launch_config(repo_root)

    assert "launch.local.yaml" in str(excinfo.value)
    assert "launch.local.example.yaml" in str(excinfo.value)


def test_load_launch_config_profile_overlay_is_opt_in(tmp_path: Path) -> None:
    repo_root = _build_launch_repo(tmp_path)
    profile_path = repo_root / "product_pipeline" / "configs" / "profiles" / "calibration-b.yaml"
    _write_yaml(
        profile_path,
        """calibration_points: product_pipeline/calibration/calibration_b_fisheye_10pt.yaml
camera_intrinsics: product_pipeline/calibration/camera_intrinsics_fisheye_runtime_b.json
undistort_mode: fisheye
fisheye_balance: 0.0
run_name_prefix: calibration_b
""",
    )
    for path in (
        repo_root / "product_pipeline" / "calibration" / "calibration_b_fisheye_10pt.yaml",
        repo_root / "product_pipeline" / "calibration" / "camera_intrinsics_fisheye_runtime_b.json",
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture", encoding="utf-8")

    default_config = launch_local.load_launch_config(repo_root)
    profile_config = launch_local.load_launch_config(repo_root, profile="calibration-b")

    assert default_config.calibration_points == (
        repo_root / "product_pipeline" / "calibration" / "calibration_undistorted_8pt.yaml"
    ).resolve()
    assert default_config.camera_intrinsics is None
    assert default_config.undistort_mode is None
    assert default_config.fisheye_balance is None

    assert profile_config.calibration_points == (
        repo_root / "product_pipeline" / "calibration" / "calibration_b_fisheye_10pt.yaml"
    ).resolve()
    assert profile_config.camera_intrinsics == (
        repo_root / "product_pipeline" / "calibration" / "camera_intrinsics_fisheye_runtime_b.json"
    ).resolve()
    assert profile_config.undistort_mode == "fisheye"
    assert profile_config.fisheye_balance == 0.0
    assert profile_config.run_name_prefix == "calibration_b"


def test_build_output_dir_uses_prefix_and_explicit_run_name(tmp_path: Path) -> None:
    repo_root = _build_launch_repo(tmp_path)
    config = launch_local.load_launch_config(repo_root)

    generated = launch_local.build_output_dir(
        config,
        now=datetime(2026, 4, 12, 20, 15, 30),
    )
    explicit = launch_local.build_output_dir(
        config,
        run_name="smoke_local",
        now=datetime(2026, 4, 12, 20, 15, 30),
    )

    assert generated.name == "local_match__20260412_201530"
    assert explicit.name == "smoke_local"


def test_build_run_game_argv_adds_team_seeds_when_configured(tmp_path: Path) -> None:
    repo_root = _build_launch_repo(tmp_path)
    team_seeds = repo_root / "configs" / "team_seeds.json"
    team_seeds.parent.mkdir(parents=True, exist_ok=True)
    team_seeds.write_text("{}", encoding="utf-8")
    camera_intrinsics = repo_root / "product_pipeline" / "calibration" / "camera_intrinsics_fisheye_runtime_b.json"
    camera_intrinsics.parent.mkdir(parents=True, exist_ok=True)
    camera_intrinsics.write_text("{}", encoding="utf-8")

    config = launch_local.LaunchConfig(
        left_video=(repo_root / "data" / "test_clips" / "left.mp4").resolve(),
        right_video=(repo_root / "data" / "test_clips" / "right.mp4").resolve(),
        calibration_points=(repo_root / "product_pipeline" / "calibration" / "calibration_undistorted_8pt.yaml").resolve(),
        field_spec=(repo_root / "product_pipeline" / "calibration" / "field_37_25x27_75.yaml").resolve(),
        right_offset_frames=0,
        team_seeds=team_seeds.resolve(),
        ball_weights=None,
        ball_config=None,
        camera_intrinsics=camera_intrinsics.resolve(),
        undistort_mode="fisheye",
        fisheye_balance=0.0,
        skip_team_detection=False,
        run_name_prefix="seeded_match",
        output_root=(repo_root / "output").resolve(),
        post_run_brain=False,
    )

    argv = launch_local.build_run_game_argv(config, (repo_root / "output" / "seeded_match").resolve())

    assert "--team-seeds" in argv
    assert str(team_seeds.resolve()) in argv
    assert "--camera-intrinsics" in argv
    assert str(camera_intrinsics.resolve()) in argv
    assert "--undistort-mode" in argv
    assert "fisheye" in argv
    assert "--fisheye-balance" in argv
    assert "0.0" in argv


def test_canonical_launcher_inherits_promoted_ball_minimap_defaults(tmp_path: Path) -> None:
    repo_root = _build_launch_repo(tmp_path)
    config = launch_local.load_launch_config(repo_root)
    argv = launch_local.build_run_game_argv(
        config,
        (repo_root / "output" / "default_ball_display").resolve(),
    )

    # The human-facing launcher intentionally needs no experiment/profile flag.
    assert "--config" not in argv
    args = launch_local.run_game.build_parser().parse_args(argv)
    assert args.config == launch_local.run_game._default_config_path()
    assert args.ball_weights == (repo_root / "models" / "ball-small.pth").resolve()
    assert args.ball_config == (
        repo_root
        / "product_pipeline"
        / "configs"
        / "ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.json"
    ).resolve()

    settings = launch_local.run_game._resolve_settings(
        args,
        launch_local.run_game._load_yaml(args.config),
    )
    assert settings["ball_fusion"] == {
        "interpolate_max_gap_frames": 0,
        "fuse_agreeing_detections": True,
        "agreement_tolerance_m": 1.5,
        "max_speed_mps": 35.0,
        "max_projection_clamp_distance_m": 0.75,
    }
    assert settings["ball_display"] == {
        "trail_frames": 15,
        "smoothing_passes": 2,
        "max_speed_mps": 35.0,
        "camera_switch_reset_speed_mps": 20.0,
        "camera_disagreement_max_m": 1.5,
        "max_projection_clamp_distance_m": 0.75,
        "edge_score_min": 0.5,
    }


def test_launch_local_run_happy_path_refreshes_brain(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo_root = _build_launch_repo(tmp_path)
    calls: dict[str, Path] = {}

    def fake_run_pipeline(config: launch_local.LaunchConfig, output_dir: Path) -> dict[str, object]:
        del config
        calls["output_dir"] = output_dir
        output_dir.mkdir(parents=True, exist_ok=False)
        (output_dir / "run_manifest.json").write_text(json.dumps({"counts": {"global_player_ids": 3}}), encoding="utf-8")
        return {"counts": {"global_player_ids": 3}}

    def fake_refresh_brain(repo_root_arg: Path, output_dir: Path) -> list[str]:
        calls["brain_repo_root"] = repo_root_arg
        calls["brain_output_dir"] = output_dir
        return []

    monkeypatch.setattr(launch_local, "run_pipeline_for_launch", fake_run_pipeline)
    monkeypatch.setattr(launch_local, "refresh_brain_for_run", fake_refresh_brain)

    result = launch_local.launch_local_run(repo_root=repo_root, run_name="smoke_local")

    assert result["status"] == "ok"
    assert result["brain_refresh"] == "ok"
    assert Path(result["output_dir"]).name == "smoke_local"
    assert calls["brain_repo_root"] == repo_root.resolve()
    assert calls["brain_output_dir"] == calls["output_dir"]


def test_launch_local_run_supports_no_brain(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo_root = _build_launch_repo(tmp_path)
    brain_called = False

    def fake_run_pipeline(config: launch_local.LaunchConfig, output_dir: Path) -> dict[str, object]:
        del config
        output_dir.mkdir(parents=True, exist_ok=False)
        (output_dir / "run_manifest.json").write_text("{}", encoding="utf-8")
        return {"counts": {"global_player_ids": 1}}

    def fake_refresh_brain(repo_root_arg: Path, output_dir: Path) -> list[str]:
        del repo_root_arg, output_dir
        nonlocal brain_called
        brain_called = True
        return []

    monkeypatch.setattr(launch_local, "run_pipeline_for_launch", fake_run_pipeline)
    monkeypatch.setattr(launch_local, "refresh_brain_for_run", fake_refresh_brain)

    result = launch_local.launch_local_run(repo_root=repo_root, run_name="skip_brain", no_brain=True)

    assert result["brain_refresh"] == "skipped"
    assert brain_called is False


def test_launch_local_run_keeps_pipeline_success_when_brain_refresh_warns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = _build_launch_repo(tmp_path)

    def fake_run_pipeline(config: launch_local.LaunchConfig, output_dir: Path) -> dict[str, object]:
        del config
        output_dir.mkdir(parents=True, exist_ok=False)
        (output_dir / "run_manifest.json").write_text("{}", encoding="utf-8")
        return {"counts": {"global_player_ids": 2}}

    def fake_refresh_brain(repo_root_arg: Path, output_dir: Path) -> list[str]:
        del repo_root_arg, output_dir
        raise RuntimeError("gbrain unavailable")

    monkeypatch.setattr(launch_local, "run_pipeline_for_launch", fake_run_pipeline)
    monkeypatch.setattr(launch_local, "refresh_brain_for_run", fake_refresh_brain)

    result = launch_local.launch_local_run(repo_root=repo_root, run_name="brain_warning")

    assert result["status"] == "ok"
    assert result["brain_refresh"] == "warning"
    assert result["warnings"] == ["post-run brain refresh failed: gbrain unavailable"]
