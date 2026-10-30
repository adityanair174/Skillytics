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
camera_intrinsics: product_pipeline/calibration/camera_intrinsics.json
undistort_mode: pinhole
fisheye_balance:
ball_weights: models/ball-rfdetr-base-phase2i.pth
ball_config: product_pipeline/configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.static_spots.field_of_play.json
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
        repo_root / "product_pipeline" / "calibration" / "camera_intrinsics.json",
        repo_root / "product_pipeline" / "calibration" / "field_37_25x27_75.yaml",
        repo_root
        / "product_pipeline"
        / "configs"
        / "ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.static_spots.field_of_play.json",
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
    assert (
        config.calibration_points
        == (repo_root / "product_pipeline" / "calibration" / "calibration_undistorted_8pt.yaml").resolve()
    )
    assert (
        config.ball_config
        == (
            repo_root
            / "product_pipeline"
            / "configs"
            / "ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.static_spots.field_of_play.json"
        ).resolve()
    )
    assert config.ball_weights == (repo_root / "models" / "ball-small.pth").resolve()
    assert (
        config.camera_intrinsics
        == (repo_root / "product_pipeline" / "calibration" / "camera_intrinsics.json").resolve()
    )
    assert config.undistort_mode == "pinhole"
    assert config.fisheye_balance is None
    assert config.identity_mode == "geometry"
    assert config.reuse_detections_from is None
    assert config.skip_team_detection is True
    assert config.output_root == (repo_root / "output").resolve()


def test_load_launch_config_rejects_partial_calibration_profile_override(tmp_path: Path) -> None:
    repo_root = _build_launch_repo(tmp_path)
    _write_yaml(
        repo_root / "product_pipeline" / "configs" / "local" / "launch.local.yaml",
        """left_video: data/test_clips/left.mp4
right_video: data/test_clips/right.mp4
calibration_points: product_pipeline/calibration/calibration_raw.yaml
""",
    )

    with pytest.raises(SystemExit, match="Calibration overrides are an atomic profile") as excinfo:
        launch_local.load_launch_config(repo_root)

    message = str(excinfo.value)
    assert "camera_intrinsics" in message
    assert "undistort_mode" in message
    assert "fisheye_balance" in message


def test_load_launch_config_accepts_complete_raw_calibration_profile(tmp_path: Path) -> None:
    repo_root = _build_launch_repo(tmp_path)
    raw_calibration = repo_root / "product_pipeline" / "calibration" / "calibration_raw.yaml"
    raw_calibration.write_text("fixture", encoding="utf-8")
    _write_yaml(
        repo_root / "product_pipeline" / "configs" / "local" / "launch.local.yaml",
        """left_video: data/test_clips/left.mp4
right_video: data/test_clips/right.mp4
calibration_points: product_pipeline/calibration/calibration_raw.yaml
camera_intrinsics:
undistort_mode: none
fisheye_balance:
""",
    )

    config = launch_local.load_launch_config(repo_root)

    assert config.calibration_points == raw_calibration.resolve()
    assert config.camera_intrinsics is None
    assert config.undistort_mode == "none"
    assert config.fisheye_balance is None


def test_load_launch_config_defaults_to_portable_phase2i_alias(tmp_path: Path) -> None:
    repo_root = _build_launch_repo(tmp_path)
    _write_yaml(
        repo_root / "product_pipeline" / "configs" / "local" / "launch.local.yaml",
        """left_video: data/test_clips/left.mp4
right_video: data/test_clips/right.mp4
""",
    )

    config = launch_local.load_launch_config(repo_root)

    assert config.ball_weights == (repo_root / "models" / "ball-rfdetr-base-phase2i.pth").resolve()
    assert (
        config.ball_config
        == (
            repo_root
            / "product_pipeline"
            / "configs"
            / "ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.static_spots.field_of_play.json"
        ).resolve()
    )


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


def test_validate_launch_inputs_preflights_osnet_for_reid(tmp_path: Path, monkeypatch) -> None:
    repo_root = _build_launch_repo(tmp_path)
    config = replace(
        launch_local.load_launch_config(repo_root),
        identity_mode="reid",
    )

    def missing_checkpoint(*, allow_download: bool):
        assert allow_download is False
        raise FileNotFoundError("OSNet ReID checkpoint is not provisioned")

    monkeypatch.setattr(launch_local.run_game, "resolve_osnet_checkpoint", missing_checkpoint)

    with pytest.raises(SystemExit, match="OSNet ReID checkpoint is not provisioned"):
        launch_local.validate_launch_inputs(config)


def test_validate_launch_inputs_requires_team_seeds_unless_explicitly_skipped(
    tmp_path: Path,
) -> None:
    repo_root = _build_launch_repo(tmp_path)
    config = replace(
        launch_local.load_launch_config(repo_root),
        team_seeds=None,
        skip_team_detection=False,
    )

    with pytest.raises(SystemExit) as excinfo:
        launch_local.validate_launch_inputs(config)

    message = str(excinfo.value)
    assert "requires match-local team_seeds" in message
    assert "skip_team_detection: true" in message


def test_validate_launch_inputs_rejects_team_seeds_plus_skip_flag(tmp_path: Path) -> None:
    repo_root = _build_launch_repo(tmp_path)
    seed_path = repo_root / "team_seeds.json"
    seed_path.write_text(
        json.dumps({"team_a_global_ids": [1], "team_b_global_ids": [2]}),
        encoding="utf-8",
    )
    config = replace(
        launch_local.load_launch_config(repo_root),
        team_seeds=seed_path,
        skip_team_detection=True,
    )

    with pytest.raises(SystemExit, match="Conflicting team settings"):
        launch_local.validate_launch_inputs(config)


def test_validate_launch_inputs_rejects_reuse_for_discovery_pass(tmp_path: Path) -> None:
    repo_root = _build_launch_repo(tmp_path)
    config = replace(
        launch_local.load_launch_config(repo_root),
        reuse_detections_from=repo_root / "output" / "old-run",
        skip_team_detection=True,
    )

    with pytest.raises(SystemExit, match="identity-discovery pass must produce fresh"):
        launch_local.validate_launch_inputs(config)


def test_validate_launch_inputs_preflights_team_seed_shape(tmp_path: Path) -> None:
    repo_root = _build_launch_repo(tmp_path)
    seed_path = repo_root / "team_seeds.json"
    seed_path.write_text(json.dumps({"team_a_global_ids": [1]}), encoding="utf-8")
    config = replace(
        launch_local.load_launch_config(repo_root),
        team_seeds=seed_path,
        skip_team_detection=False,
    )

    with pytest.raises(SystemExit, match="non-empty team_b_global_ids"):
        launch_local.validate_launch_inputs(config)


def test_validate_launch_inputs_rejects_seed_role_conflicts(tmp_path: Path) -> None:
    repo_root = _build_launch_repo(tmp_path)
    seed_path = repo_root / "team_seeds.json"
    seed_path.write_text(
        json.dumps(
            {
                "team_a_global_ids": [1],
                "team_b_global_ids": [2],
                "goalkeeper_global_ids": [1],
            }
        ),
        encoding="utf-8",
    )
    config = replace(
        launch_local.load_launch_config(repo_root),
        team_seeds=seed_path,
        skip_team_detection=False,
    )

    with pytest.raises(SystemExit, match="both team_a and goalkeeper"):
        launch_local.validate_launch_inputs(config)


def test_validate_launch_inputs_rejects_seed_identity_mode_mismatch(tmp_path: Path) -> None:
    repo_root = _build_launch_repo(tmp_path)
    seed_path = repo_root / "team_seeds.json"
    seed_path.write_text(
        json.dumps(
            {
                "source_identity_mode": "reid",
                "team_a_global_ids": [1],
                "team_b_global_ids": [2],
            }
        ),
        encoding="utf-8",
    )
    config = replace(
        launch_local.load_launch_config(repo_root),
        identity_mode="geometry",
        team_seeds=seed_path,
        skip_team_detection=False,
    )

    with pytest.raises(SystemExit, match="authored for identity_mode"):
        launch_local.validate_launch_inputs(config)


def test_validate_launch_inputs_requires_cached_discovery_for_seeded_pass(
    tmp_path: Path,
) -> None:
    repo_root = _build_launch_repo(tmp_path)
    seed_path = repo_root / "team_seeds.json"
    seed_path.write_text(
        json.dumps(
            {
                "source_run": str(repo_root / "output" / "discovery"),
                "source_identity_mode": "geometry",
                "source_global_track_map_sha256": "0" * 64,
                "team_a_global_ids": [1],
                "team_b_global_ids": [2],
            }
        ),
        encoding="utf-8",
    )
    config = replace(
        launch_local.load_launch_config(repo_root),
        team_seeds=seed_path,
        reuse_detections_from=None,
        skip_team_detection=False,
    )

    with pytest.raises(SystemExit, match="must configure reuse_detections_from"):
        launch_local.validate_launch_inputs(config)


def test_seeded_launch_reuses_and_verifies_discovery_run(tmp_path: Path) -> None:
    repo_root = _build_launch_repo(tmp_path)
    reuse_dir = repo_root / "output" / "discovery"
    reuse_dir.mkdir(parents=True)
    (reuse_dir / "detections_left_tracks.json").write_text("{}", encoding="utf-8")
    (reuse_dir / "detections_right_tracks.json").write_text("{}", encoding="utf-8")
    (reuse_dir / "global_track_map.csv").write_text(
        "global_player_id,left_track_id,right_track_id\n1,10,20\n2,11,21\n",
        encoding="utf-8",
    )
    (reuse_dir / "run_manifest.json").write_text(
        json.dumps(
            {
                "identity": {"mode": "reid"},
                "inputs": {
                    "left_video": str((repo_root / "data" / "test_clips" / "left.mp4").resolve()),
                    "right_video": str((repo_root / "data" / "test_clips" / "right.mp4").resolve()),
                },
            }
        ),
        encoding="utf-8",
    )
    seed_path = repo_root / "team_seeds.json"
    seed_path.write_text(
        json.dumps(
            {
                "source_run": str(reuse_dir),
                "source_identity_mode": "reid",
                "source_global_track_map_sha256": launch_local._sha256(reuse_dir / "global_track_map.csv"),
                "team_a_global_ids": [1],
                "team_b_global_ids": [2],
            }
        ),
        encoding="utf-8",
    )
    config = replace(
        launch_local.load_launch_config(repo_root),
        identity_mode="reid",
        team_seeds=seed_path,
        reuse_detections_from=reuse_dir,
        skip_team_detection=False,
    )

    launch_local.validate_launch_inputs(config)
    argv = launch_local.build_run_game_argv(config, repo_root / "output" / "seeded")

    assert argv[argv.index("--reuse-detections-from") + 1] == str(reuse_dir)


def test_seeded_launch_rejects_stale_discovery_track_map(tmp_path: Path) -> None:
    repo_root = _build_launch_repo(tmp_path)
    reuse_dir = repo_root / "output" / "discovery"
    reuse_dir.mkdir(parents=True)
    for name in ("detections_left_tracks.json", "detections_right_tracks.json"):
        (reuse_dir / name).write_text("{}", encoding="utf-8")
    (reuse_dir / "global_track_map.csv").write_text("global_player_id\n1\n2\n", encoding="utf-8")
    (reuse_dir / "run_manifest.json").write_text(
        json.dumps(
            {
                "identity": {"mode": "reid"},
                "inputs": {
                    "left_video": str((repo_root / "data" / "test_clips" / "left.mp4").resolve()),
                    "right_video": str((repo_root / "data" / "test_clips" / "right.mp4").resolve()),
                },
            }
        ),
        encoding="utf-8",
    )
    seed_path = repo_root / "team_seeds.json"
    seed_path.write_text(
        json.dumps(
            {
                "source_run": str(reuse_dir),
                "source_identity_mode": "reid",
                "source_global_track_map_sha256": "0" * 64,
                "team_a_global_ids": [1],
                "team_b_global_ids": [2],
            }
        ),
        encoding="utf-8",
    )
    config = replace(
        launch_local.load_launch_config(repo_root),
        identity_mode="reid",
        team_seeds=seed_path,
        reuse_detections_from=reuse_dir,
        skip_team_detection=False,
    )

    with pytest.raises(SystemExit, match="does not match source_global_track_map"):
        launch_local.validate_launch_inputs(config)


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

    assert (
        default_config.calibration_points
        == (repo_root / "product_pipeline" / "calibration" / "calibration_undistorted_8pt.yaml").resolve()
    )
    assert (
        default_config.camera_intrinsics
        == (repo_root / "product_pipeline" / "calibration" / "camera_intrinsics.json").resolve()
    )
    assert default_config.undistort_mode == "pinhole"
    assert default_config.fisheye_balance is None

    assert (
        profile_config.calibration_points
        == (repo_root / "product_pipeline" / "calibration" / "calibration_b_fisheye_10pt.yaml").resolve()
    )
    assert (
        profile_config.camera_intrinsics
        == (repo_root / "product_pipeline" / "calibration" / "camera_intrinsics_fisheye_runtime_b.json").resolve()
    )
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
        calibration_points=(
            repo_root / "product_pipeline" / "calibration" / "calibration_undistorted_8pt.yaml"
        ).resolve(),
        field_spec=(repo_root / "product_pipeline" / "calibration" / "field_37_25x27_75.yaml").resolve(),
        right_offset_frames=0,
        identity_mode="reid",
        team_seeds=team_seeds.resolve(),
        reuse_detections_from=None,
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
    assert argv[argv.index("--identity-mode") + 1] == "reid"
    assert "--camera-intrinsics" in argv
    assert str(camera_intrinsics.resolve()) in argv
    assert "--undistort-mode" in argv
    assert "fisheye" in argv
    assert "--fisheye-balance" in argv
    assert "0.0" in argv


def test_seeded_launcher_output_contract_requires_team_render_surfaces(tmp_path: Path) -> None:
    repo_root = _build_launch_repo(tmp_path)
    seed_path = repo_root / "team_seeds.json"
    seed_path.write_text(
        json.dumps({"team_a_global_ids": [1], "team_b_global_ids": [2]}),
        encoding="utf-8",
    )
    config = replace(
        launch_local.load_launch_config(repo_root),
        team_seeds=seed_path,
        skip_team_detection=False,
    )
    output_dir = repo_root / "output" / "seeded"
    output_dir.mkdir(parents=True)
    (output_dir / "team_identification.json").write_text(
        json.dumps(
            {
                "status": "ok",
                "team_map": {"1": "team_a", "2": "team_b", "3": "goalkeeper"},
                "player_reports": {
                    "1": {"team_id": "team_a", "is_core_player": True},
                    "2": {"team_id": "team_b", "is_core_player": True},
                    "3": {
                        "team_id": "goalkeeper",
                        "base_team_id": "team_a",
                        "is_core_player": True,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    (output_dir / "field_map_timeline.json").write_text(
        json.dumps(
            {
                "frames": [
                    {
                        "players": [
                            {"global_player_id": 1, "team_id": "team_a"},
                            {"global_player_id": 2, "team_id": "team_b"},
                            {"global_player_id": 3, "team_id": "goalkeeper"},
                        ]
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (output_dir / "global_track_map.csv").write_text("global_player_id\n1\n2\n3\n", encoding="utf-8")
    (output_dir / "field_map_overlay.mp4").write_bytes(b"field-map")
    (output_dir / "review_combo_overlay.mp4").write_bytes(b"review")
    manifest = {
        "team_identification": {
            "status": "ok",
            "assigned_team_a_count": 1,
            "assigned_team_b_count": 1,
        },
        "field_map": {
            "render_style": "product",
            "team_legend": {
                "requested": True,
                "enabled": True,
                "roles": [
                    {
                        "team_id": "team_a",
                        "label": "Team A",
                        "color_bgr": [255, 120, 60],
                    },
                    {
                        "team_id": "team_b",
                        "label": "Team B",
                        "color_bgr": [60, 90, 255],
                    },
                ],
            },
        },
    }

    launch_local._validate_team_output_contract(config, output_dir, manifest)


def test_seeded_launcher_output_contract_rejects_disconnected_field_timeline(
    tmp_path: Path,
) -> None:
    repo_root = _build_launch_repo(tmp_path)
    seed_path = repo_root / "team_seeds.json"
    seed_path.write_text(
        json.dumps({"team_a_global_ids": [1], "team_b_global_ids": [2]}),
        encoding="utf-8",
    )
    config = replace(
        launch_local.load_launch_config(repo_root),
        team_seeds=seed_path,
        skip_team_detection=False,
    )
    output_dir = repo_root / "output" / "seeded"
    output_dir.mkdir(parents=True)
    (output_dir / "team_identification.json").write_text(
        json.dumps(
            {
                "status": "ok",
                "team_map": {"1": "team_a", "2": "team_b"},
                "player_reports": {
                    "1": {"team_id": "team_a", "is_core_player": True},
                    "2": {"team_id": "team_b", "is_core_player": True},
                },
            }
        ),
        encoding="utf-8",
    )
    (output_dir / "field_map_timeline.json").write_text(
        json.dumps({"frames": [{"players": [{"global_player_id": 1, "team_id": "team_a"}]}]}),
        encoding="utf-8",
    )
    (output_dir / "global_track_map.csv").write_text("global_player_id\n1\n2\n", encoding="utf-8")
    (output_dir / "field_map_overlay.mp4").write_bytes(b"field-map")
    (output_dir / "review_combo_overlay.mp4").write_bytes(b"review")
    manifest = {
        "team_identification": {
            "status": "ok",
            "assigned_team_a_count": 1,
            "assigned_team_b_count": 1,
        }
    }

    with pytest.raises(RuntimeError, match="field_map_timeline.json does not carry"):
        launch_local._validate_team_output_contract(config, output_dir, manifest)


def test_seeded_launcher_output_contract_rejects_unassigned_core_player(
    tmp_path: Path,
) -> None:
    repo_root = _build_launch_repo(tmp_path)
    seed_path = repo_root / "team_seeds.json"
    seed_path.write_text(
        json.dumps({"team_a_global_ids": [1], "team_b_global_ids": [2]}),
        encoding="utf-8",
    )
    config = replace(
        launch_local.load_launch_config(repo_root),
        team_seeds=seed_path,
        skip_team_detection=False,
    )
    output_dir = repo_root / "output" / "unassigned-core"
    output_dir.mkdir(parents=True)
    (output_dir / "team_identification.json").write_text(
        json.dumps(
            {
                "team_map": {"1": "team_a", "2": "team_b"},
                "player_reports": {
                    "1": {"team_id": "team_a", "is_core_player": True},
                    "2": {"team_id": "team_b", "is_core_player": True},
                    "3": {"team_id": None, "is_core_player": True},
                },
            }
        ),
        encoding="utf-8",
    )
    (output_dir / "global_track_map.csv").write_text("global_player_id\n1\n2\n3\n", encoding="utf-8")
    (output_dir / "field_map_timeline.json").write_text(
        json.dumps(
            {
                "frames": [
                    {
                        "players": [
                            {"global_player_id": 1, "team_id": "team_a"},
                            {"global_player_id": 2, "team_id": "team_b"},
                        ]
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (output_dir / "field_map_overlay.mp4").write_bytes(b"field-map")
    (output_dir / "review_combo_overlay.mp4").write_bytes(b"review")
    manifest = {
        "team_identification": {
            "status": "ok",
            "assigned_team_a_count": 2,
            "assigned_team_b_count": 1,
            "core_player_count": 3,
        }
    }

    with pytest.raises(RuntimeError, match="left sustained core players"):
        launch_local._validate_team_output_contract(config, output_dir, manifest)


def test_seeded_launcher_output_contract_rejects_weak_holdout(tmp_path: Path) -> None:
    repo_root = _build_launch_repo(tmp_path)
    config = replace(
        launch_local.load_launch_config(repo_root),
        team_seeds=repo_root / "team_seeds.json",
        skip_team_detection=False,
    )
    manifest = {
        "team_identification": {
            "status": "ok",
            "assigned_team_a_count": 5,
            "assigned_team_b_count": 5,
            "core_player_count": 10,
            "holdout_accuracy": 0.75,
        }
    }

    with pytest.raises(RuntimeError, match="below the 0.90 product gate"):
        launch_local._validate_team_output_contract(config, repo_root / "output", manifest)


def test_seeded_launcher_output_contract_rejects_goalkeeper_slot_overflow(
    tmp_path: Path,
) -> None:
    repo_root = _build_launch_repo(tmp_path)
    config = replace(
        launch_local.load_launch_config(repo_root),
        team_seeds=repo_root / "team_seeds.json",
        skip_team_detection=False,
    )
    manifest = {
        "team_identification": {
            "status": "ok",
            "assigned_team_a_count": 5,
            "assigned_team_b_count": 5,
            "active_goalkeeper_slot_count_max": 3,
        }
    }

    with pytest.raises(RuntimeError, match="two-goalkeeper product limit"):
        launch_local._validate_team_output_contract(config, repo_root / "output", manifest)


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
    assert (
        args.ball_config
        == (
            repo_root
            / "product_pipeline"
            / "configs"
            / "ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.static_spots.field_of_play.json"
        ).resolve()
    )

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
        (output_dir / "run_manifest.json").write_text(
            json.dumps({"counts": {"global_player_ids": 3}}), encoding="utf-8"
        )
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


def test_practice_session_launches_without_team_seeds(tmp_path: Path) -> None:
    repo_root = _build_launch_repo(tmp_path)
    local = repo_root / "product_pipeline" / "configs" / "local" / "launch.local.yaml"
    local.write_text(local.read_text(encoding="utf-8") + "session_type: practice\n", encoding="utf-8")
    config = replace(launch_local.load_launch_config(repo_root), skip_team_detection=False, team_seeds=None)

    assert config.session_type == "practice"
    launch_local.validate_launch_inputs(config)  # a practice has no sides, so no seeds are required
    argv = launch_local.build_run_game_argv(config, (repo_root / "output" / "practice").resolve())
    args = launch_local.run_game.build_parser().parse_args(argv)
    assert args.session_type == "practice"
    # A practice output carries no team surfaces, so the seeded-team contract does not apply.
    launch_local._validate_team_output_contract(config, repo_root / "output", {"team_identification": {}})


def test_practice_session_rejects_team_seeds(tmp_path: Path) -> None:
    repo_root = _build_launch_repo(tmp_path)
    seed_path = repo_root / "team_seeds.json"
    seed_path.write_text(json.dumps({"team_a_global_ids": [1], "team_b_global_ids": [2]}), encoding="utf-8")
    config = replace(
        launch_local.load_launch_config(repo_root),
        session_type="practice",
        team_seeds=seed_path,
        skip_team_detection=False,
    )

    with pytest.raises(SystemExit, match="team_seeds is configured for a practice"):
        launch_local.validate_launch_inputs(config)


def test_launch_defaults_to_a_match_and_rejects_unknown_session_types(tmp_path: Path) -> None:
    repo_root = _build_launch_repo(tmp_path)
    config = launch_local.load_launch_config(repo_root)
    assert config.session_type == "match"
    argv = launch_local.build_run_game_argv(config, repo_root / "out")
    assert argv[argv.index("--session-type") + 1] == "match"

    local = repo_root / "product_pipeline" / "configs" / "local" / "launch.local.yaml"
    local.write_text(local.read_text(encoding="utf-8") + "session_type: scrimmage\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="session_type must be one of"):
        launch_local.load_launch_config(repo_root)
