from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from . import brain_writer, run_game
from .compute_profile import COMPUTE_PROFILES, STANDARD
from .field_map_export import validate_product_team_render_info
from .practice_session import MATCH, PRACTICE, SESSION_TYPES
from .team_detection import (
    GOALKEEPER,
    TEAM_A,
    TEAM_B,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
PRODUCT_PIPELINE_ROOT = REPO_ROOT / "product_pipeline"
DEFAULT_LAUNCH_CONFIG_PATH = PRODUCT_PIPELINE_ROOT / "configs" / "launch.default.yaml"
DEFAULT_LOCAL_LAUNCH_CONFIG_PATH = PRODUCT_PIPELINE_ROOT / "configs" / "local" / "launch.local.yaml"
EXAMPLE_LOCAL_LAUNCH_CONFIG_PATH = PRODUCT_PIPELINE_ROOT / "configs" / "local" / "launch.local.example.yaml"
DEFAULT_PROFILE_CONFIG_DIR = PRODUCT_PIPELINE_ROOT / "configs" / "profiles"
CALIBRATION_PROFILE_KEYS = (
    "calibration_points",
    "camera_intrinsics",
    "undistort_mode",
    "fisheye_balance",
)


@dataclass(frozen=True)
class LaunchConfig:
    left_video: Path
    right_video: Path
    calibration_points: Path
    field_spec: Path
    right_offset_frames: int
    identity_mode: str
    team_seeds: Path | None
    reuse_detections_from: Path | None
    ball_weights: Path | None
    ball_config: Path | None
    camera_intrinsics: Path | None
    undistort_mode: str | None
    fisheye_balance: float | None
    skip_team_detection: bool
    run_name_prefix: str | None
    output_root: Path
    post_run_brain: bool
    session_type: str = MATCH
    compute_profile: str = STANDARD


def repo_root_for(path: Path | None = None) -> Path:
    return path.resolve() if path is not None else REPO_ROOT


def default_launch_config_path(repo_root: Path | None = None) -> Path:
    return repo_root_for(repo_root) / "product_pipeline" / "configs" / "launch.default.yaml"


def default_local_launch_config_path(repo_root: Path | None = None) -> Path:
    return repo_root_for(repo_root) / "product_pipeline" / "configs" / "local" / "launch.local.yaml"


def example_local_launch_config_path(repo_root: Path | None = None) -> Path:
    return repo_root_for(repo_root) / "product_pipeline" / "configs" / "local" / "launch.local.example.yaml"


def default_profile_config_dir(repo_root: Path | None = None) -> Path:
    return repo_root_for(repo_root) / "product_pipeline" / "configs" / "profiles"


def _load_yaml_dict(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if payload is None:
        return {}
    if not isinstance(payload, dict):
        raise ValueError(f"Launch config must be a YAML mapping: {path}")
    return payload


def _merge_flat_config(
    base: dict[str, Any],
    override: dict[str, Any],
    *,
    source: Path | None = None,
) -> dict[str, Any]:
    changed_profile_keys = {
        key for key in CALIBRATION_PROFILE_KEYS if key in override and override.get(key) != base.get(key)
    }
    if changed_profile_keys:
        missing_profile_keys = [key for key in CALIBRATION_PROFILE_KEYS if key not in override]
        if missing_profile_keys:
            source_label = str(source) if source is not None else "launch override"
            raise SystemExit(
                "Calibration overrides are an atomic profile. "
                f"{source_label} changes {', '.join(sorted(changed_profile_keys))} "
                "but does not explicitly set: "
                f"{', '.join(missing_profile_keys)}. Set calibration_points, "
                "camera_intrinsics, undistort_mode, and fisheye_balance together "
                "so image coordinates cannot inherit the wrong camera transform."
            )

    merged = dict(base)
    for key, value in override.items():
        # Null is meaningful inside a complete calibration profile: raw/pinhole
        # configurations can explicitly clear intrinsics or fisheye balance.
        if value is not None or key in CALIBRATION_PROFILE_KEYS:
            merged[key] = value
    return merged


def _resolve_repo_path(repo_root: Path, value: Any) -> Path | None:
    if value in (None, ""):
        return None
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = repo_root / path
    return path.resolve()


def _coerce_bool(value: Any, *, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
    raise ValueError(f"Expected a boolean-compatible value, got {value!r}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _local_config_help_text(repo_root: Path | None = None) -> str:
    local_config_path = default_local_launch_config_path(repo_root)
    example_config_path = example_local_launch_config_path(repo_root)
    return (
        "Create a local launch profile before using the canonical launcher.\n"
        f"- Copy {example_config_path} to {local_config_path}\n"
        "- Fill in left_video and right_video\n"
        "- Put the promoted Phase2i checkpoint at the configured ball_weights "
        "path (copy or symlink)\n"
        "- For a team-coloured product run, set team_seeds to this match's "
        "seed JSON; set skip_team_detection: true only for an explicit "
        "identity-discovery/player-only pass\n"
        "Then rerun ./scripts/run_skillytics.sh."
    )


def _resolve_profile_config_path(repo_root: Path, profile: str) -> Path:
    profile_value = str(profile).strip()
    if not profile_value:
        raise SystemExit("Launch profile name must not be empty.")
    profile_path = Path(profile_value).expanduser()
    if profile_path.suffix:
        if not profile_path.is_absolute():
            profile_path = repo_root / profile_path
    else:
        profile_path = default_profile_config_dir(repo_root) / f"{profile_value}.yaml"
    profile_path = profile_path.resolve()
    if not profile_path.exists():
        raise SystemExit(f"Launch profile not found: {profile_path}")
    return profile_path


def load_launch_config(
    repo_root: Path | None = None,
    config_path: Path | None = None,
    profile: str | None = None,
) -> LaunchConfig:
    resolved_root = repo_root_for(repo_root)
    base_config = _load_yaml_dict(default_launch_config_path(resolved_root))

    if config_path is None:
        override_path = default_local_launch_config_path(resolved_root)
        if not override_path.exists():
            raise SystemExit(_local_config_help_text(resolved_root))
    else:
        override_path = config_path if config_path.is_absolute() else (resolved_root / config_path)
        override_path = override_path.resolve()
        if not override_path.exists():
            raise SystemExit(f"Launch config not found: {override_path}")

    override_config = _load_yaml_dict(override_path)
    merged = _merge_flat_config(base_config, override_config, source=override_path)
    if profile:
        profile_path = _resolve_profile_config_path(resolved_root, profile)
        profile_config = _load_yaml_dict(profile_path)
        merged = _merge_flat_config(merged, profile_config, source=profile_path)

    missing = [key for key in ("left_video", "right_video", "calibration_points", "field_spec") if not merged.get(key)]
    if missing:
        raise SystemExit(
            f"Launch config is missing required fields: {', '.join(missing)}.\n{_local_config_help_text(resolved_root)}"
        )

    run_name_prefix = str(merged.get("run_name_prefix")).strip() if merged.get("run_name_prefix") is not None else None
    undistort_mode = (
        str(merged.get("undistort_mode")).strip().lower() if merged.get("undistort_mode") is not None else None
    )
    fisheye_balance_value = merged.get("fisheye_balance")
    fisheye_balance = float(fisheye_balance_value) if fisheye_balance_value is not None else None
    identity_mode = str(merged.get("identity_mode", "geometry")).strip().lower()
    session_type = str(merged.get("session_type") or MATCH).strip().lower()
    if session_type not in SESSION_TYPES:
        raise SystemExit(f"session_type must be one of {', '.join(SESSION_TYPES)}; got {session_type!r}.")
    compute_profile = str(merged.get("compute_profile") or STANDARD).strip().lower()
    if compute_profile not in COMPUTE_PROFILES:
        raise SystemExit(f"compute_profile must be one of {', '.join(COMPUTE_PROFILES)}; got {compute_profile!r}.")
    return LaunchConfig(
        left_video=_resolve_repo_path(resolved_root, merged.get("left_video")) or Path(),
        right_video=_resolve_repo_path(resolved_root, merged.get("right_video")) or Path(),
        calibration_points=_resolve_repo_path(resolved_root, merged.get("calibration_points")) or Path(),
        field_spec=_resolve_repo_path(resolved_root, merged.get("field_spec")) or Path(),
        right_offset_frames=int(merged.get("right_offset_frames", 0)),
        identity_mode=identity_mode,
        session_type=session_type,
        compute_profile=compute_profile,
        team_seeds=_resolve_repo_path(resolved_root, merged.get("team_seeds")),
        reuse_detections_from=_resolve_repo_path(resolved_root, merged.get("reuse_detections_from")),
        ball_weights=_resolve_repo_path(resolved_root, merged.get("ball_weights")),
        ball_config=_resolve_repo_path(resolved_root, merged.get("ball_config")),
        camera_intrinsics=_resolve_repo_path(resolved_root, merged.get("camera_intrinsics")),
        undistort_mode=undistort_mode or None,
        fisheye_balance=fisheye_balance,
        skip_team_detection=_coerce_bool(merged.get("skip_team_detection"), default=False),
        run_name_prefix=run_name_prefix or None,
        output_root=_resolve_repo_path(resolved_root, merged.get("output_root")) or (resolved_root / "output"),
        post_run_brain=_coerce_bool(merged.get("post_run_brain"), default=True),
    )


def validate_launch_inputs(config: LaunchConfig) -> None:
    if config.session_type == PRACTICE and config.team_seeds is not None:
        raise SystemExit(
            "Conflicting session settings: team_seeds is configured for a practice "
            "session. A practice has no sides; remove team_seeds, or set "
            "session_type: match for a seeded team run."
        )
    if config.skip_team_detection and config.team_seeds is not None:
        raise SystemExit(
            "Conflicting team settings: team_seeds is configured while "
            "skip_team_detection is true. Remove team_seeds for an explicit "
            "identity-discovery/player-only pass, or set "
            "skip_team_detection: false for the team-coloured product run."
        )
    if config.skip_team_detection and config.reuse_detections_from is not None:
        raise SystemExit(
            "Conflicting discovery settings: reuse_detections_from is configured "
            "while skip_team_detection is true. The identity-discovery pass must "
            "produce fresh detections; remove reuse_detections_from."
        )
    if config.session_type == MATCH and not config.skip_team_detection and config.team_seeds is None:
        raise SystemExit(
            "The canonical product launcher requires match-local team_seeds "
            "when skip_team_detection is false, so it cannot silently export "
            "a minimap with per-player fallback colours. Generate a seed "
            "contact sheet and configure team_seeds, or explicitly set "
            "skip_team_detection: true for the first identity-discovery pass."
        )
    if config.ball_weights is not None and not config.ball_weights.is_file():
        raise SystemExit(
            "The canonical local launcher enables promoted Phase2i ball tracking, "
            "but its checkpoint is missing or is not a file:\n"
            f"- ball_weights={config.ball_weights}\n"
            "Copy or symlink the promoted RF-DETR Base checkpoint to that "
            "repo-relative alias, or override ball_weights in launch.local.yaml "
            "with another compatible checkpoint. For an intentional player-only "
            "diagnostic, invoke product_pipeline.run_game directly without "
            "--ball-weights."
        )
    if config.ball_config is not None and config.ball_weights is not None and not config.ball_config.is_file():
        raise SystemExit(
            "The configured ball tracker recipe is missing or is not a file:\n"
            f"- ball_config={config.ball_config}\n"
            "Restore the promoted 4x8 exit-gate config or set ball_config to a "
            "compatible tracker JSON."
        )
    if config.identity_mode == "reid":
        try:
            run_game.resolve_osnet_checkpoint(allow_download=False)
        except (FileNotFoundError, ValueError) as exc:
            raise SystemExit(str(exc)) from exc

    checks = {
        "left_video": config.left_video,
        "right_video": config.right_video,
        "calibration_points": config.calibration_points,
        "field_spec": config.field_spec,
    }
    if config.ball_weights is not None:
        checks["ball_weights"] = config.ball_weights
    if config.ball_config is not None and config.ball_weights is not None:
        checks["ball_config"] = config.ball_config
    if config.team_seeds is not None:
        checks["team_seeds"] = config.team_seeds
    if config.reuse_detections_from is not None:
        checks["reuse_detections_from"] = config.reuse_detections_from
    if config.camera_intrinsics is not None:
        checks["camera_intrinsics"] = config.camera_intrinsics

    missing = [f"{name}={path}" for name, path in checks.items() if not path.exists()]
    if missing:
        raise SystemExit("Launch config points to missing inputs:\n- " + "\n- ".join(missing))
    if config.team_seeds is not None:
        try:
            seed_payload = json.loads(config.team_seeds.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise SystemExit(f"Unable to read team_seeds JSON: {config.team_seeds}: {exc}") from exc
        if not isinstance(seed_payload, dict):
            raise SystemExit(f"team_seeds must contain a JSON object: {config.team_seeds}")
        for key in ("team_a_global_ids", "team_b_global_ids"):
            values = seed_payload.get(key)
            if not isinstance(values, list) or not values:
                raise SystemExit(f"team_seeds must contain a non-empty {key} list: {config.team_seeds}")
        holdout_payload = seed_payload.get("holdout_labels") or {}
        if not isinstance(holdout_payload, dict):
            raise SystemExit(f"team_seeds holdout_labels must be a JSON object: {config.team_seeds}")
        raw_seed_lists = {
            "team_a": seed_payload["team_a_global_ids"],
            "team_b": seed_payload["team_b_global_ids"],
            "goalkeeper": seed_payload.get("goalkeeper_global_ids") or [],
            "non_player": seed_payload.get("non_player_global_ids") or [],
            "holdout_team_a": holdout_payload.get("team_a") or [],
            "holdout_team_b": holdout_payload.get("team_b") or [],
        }
        invalid_seed_lists = [label for label, values in raw_seed_lists.items() if not isinstance(values, list)]
        if invalid_seed_lists:
            raise SystemExit("team_seeds ID fields must be JSON lists: " + ", ".join(sorted(invalid_seed_lists)))
        try:
            seed_lists = {label: [int(value) for value in values] for label, values in raw_seed_lists.items()}
        except (TypeError, ValueError) as exc:
            raise SystemExit(f"team_seeds team IDs must be integer-compatible values: {config.team_seeds}") from exc
        seen_ids: dict[int, str] = {}
        for label, values in seed_lists.items():
            for global_id in values:
                prior_label = seen_ids.get(global_id)
                if prior_label is not None:
                    raise SystemExit(
                        f"team_seeds assigns global player ID {global_id} to both {prior_label} and {label}."
                    )
                seen_ids[global_id] = label
        seed_identity_mode = seed_payload.get("source_identity_mode")
        if seed_identity_mode is None:
            raise SystemExit("team_seeds must record source_identity_mode for a seeded product run.")
        if seed_identity_mode is not None and str(seed_identity_mode).strip().lower() != config.identity_mode:
            raise SystemExit(
                "team_seeds was authored for identity_mode="
                f"{seed_identity_mode!r}, but the launcher is configured for "
                f"identity_mode={config.identity_mode!r}."
            )
        expected_track_map_hash = seed_payload.get("source_global_track_map_sha256")
        if expected_track_map_hash is None:
            raise SystemExit("team_seeds must record source_global_track_map_sha256 for a seeded product run.")
        if expected_track_map_hash is not None and not re.fullmatch(
            r"[0-9a-fA-F]{64}", str(expected_track_map_hash).strip()
        ):
            raise SystemExit("source_global_track_map_sha256 in team_seeds must be a 64-character SHA-256 digest.")
        seed_source_run = _resolve_repo_path(config.team_seeds.parent, seed_payload.get("source_run"))
        if seed_source_run is None:
            raise SystemExit("team_seeds must record source_run for a seeded product run.")
        if (
            seed_source_run is not None
            and config.reuse_detections_from is not None
            and seed_source_run != config.reuse_detections_from
        ):
            raise SystemExit(
                "team_seeds source_run does not match reuse_detections_from: "
                f"{seed_source_run} != {config.reuse_detections_from}"
            )
        if config.reuse_detections_from is None:
            raise SystemExit(
                "A seeded product pass must configure reuse_detections_from to "
                "the exact identity-discovery run recorded by team_seeds."
            )
    if config.reuse_detections_from is not None:
        reuse_dir = config.reuse_detections_from
        required_reuse_artifacts = [
            reuse_dir / "run_manifest.json",
            reuse_dir / "detections_left_tracks.json",
            reuse_dir / "detections_right_tracks.json",
            reuse_dir / "global_track_map.csv",
        ]
        missing_reuse = [path for path in required_reuse_artifacts if not path.is_file()]
        if missing_reuse:
            raise SystemExit(
                "reuse_detections_from is missing required discovery artifacts:\n- "
                + "\n- ".join(str(path) for path in missing_reuse)
            )
        try:
            reuse_manifest = json.loads((reuse_dir / "run_manifest.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise SystemExit(f"Unable to read discovery run manifest in {reuse_dir}: {exc}") from exc
        reuse_identity_mode = (
            str(
                (reuse_manifest.get("identity") or {}).get(
                    "mode",
                    (reuse_manifest.get("inputs") or {}).get("identity_mode", ""),
                )
            )
            .strip()
            .lower()
        )
        if reuse_identity_mode != config.identity_mode:
            raise SystemExit(
                "reuse_detections_from identity mode does not match the launcher: "
                f"{reuse_identity_mode!r} != {config.identity_mode!r}"
            )
        reuse_inputs = reuse_manifest.get("inputs") or {}
        for key, expected_path in (
            ("left_video", config.left_video),
            ("right_video", config.right_video),
        ):
            actual_value = reuse_inputs.get(key)
            if actual_value and Path(str(actual_value)).expanduser().resolve() != expected_path:
                raise SystemExit(f"reuse_detections_from {key} does not match the launcher input.")
        if config.team_seeds is not None:
            seed_payload = json.loads(config.team_seeds.read_text(encoding="utf-8"))
            expected_track_map_hash = seed_payload.get("source_global_track_map_sha256")
            if expected_track_map_hash is not None:
                actual_track_map_hash = _sha256(reuse_dir / "global_track_map.csv")
                if actual_track_map_hash != str(expected_track_map_hash).strip().lower():
                    raise SystemExit(
                        "reuse_detections_from global_track_map.csv does not match "
                        "source_global_track_map_sha256 from team_seeds."
                    )
    if config.undistort_mode not in {None, "none", "pinhole", "fisheye"}:
        raise SystemExit(f"Unsupported undistort_mode in launch config: {config.undistort_mode!r}")
    if config.identity_mode not in {"geometry", "reid"}:
        raise SystemExit(f"Unsupported identity_mode in launch config: {config.identity_mode!r}")
    if config.undistort_mode in {"pinhole", "fisheye"} and config.camera_intrinsics is None:
        raise SystemExit(
            f"undistort_mode={config.undistort_mode!r} requires camera_intrinsics in the selected launch config/profile"
        )


def _sanitize_auto_slug(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-")
    return slug or "run"


def _validate_explicit_run_name(run_name: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9._-]+", run_name):
        raise SystemExit("`--run-name` must contain only letters, numbers, `.`, `_`, or `-`.")
    return run_name


def build_output_dir(
    config: LaunchConfig,
    *,
    run_name: str | None = None,
    now: datetime | None = None,
) -> Path:
    timestamp = (now or datetime.now()).strftime("%Y%m%d_%H%M%S")
    if run_name:
        slug = _validate_explicit_run_name(run_name)
    else:
        prefix = config.run_name_prefix or config.left_video.stem
        slug = f"{_sanitize_auto_slug(prefix)}__{timestamp}"
    output_dir = config.output_root / slug
    if output_dir.exists():
        raise SystemExit(f"Output directory already exists: {output_dir}")
    return output_dir


def build_run_game_argv(config: LaunchConfig, output_dir: Path) -> list[str]:
    argv = [
        "--left-video",
        str(config.left_video),
        "--right-video",
        str(config.right_video),
        "--calibration-points",
        str(config.calibration_points),
        "--field-spec",
        str(config.field_spec),
        "--right-offset-frames",
        str(config.right_offset_frames),
        "--identity-mode",
        config.identity_mode,
        "--session-type",
        config.session_type,
        "--compute-profile",
        config.compute_profile,
        "--output-dir",
        str(output_dir),
    ]
    if config.camera_intrinsics is not None:
        argv.extend(["--camera-intrinsics", str(config.camera_intrinsics)])
    if config.undistort_mode is not None:
        argv.extend(["--undistort-mode", str(config.undistort_mode)])
    if config.fisheye_balance is not None:
        argv.extend(["--fisheye-balance", str(config.fisheye_balance)])
    if config.ball_weights is not None:
        argv.extend(["--ball-weights", str(config.ball_weights)])
        if config.ball_config is not None:
            argv.extend(["--ball-config", str(config.ball_config)])
    if config.team_seeds is not None:
        argv.extend(["--team-seeds", str(config.team_seeds)])
    if config.reuse_detections_from is not None:
        argv.extend(["--reuse-detections-from", str(config.reuse_detections_from)])
    if config.skip_team_detection:
        argv.append("--skip-team-detection")
    return argv


def run_pipeline_for_launch(config: LaunchConfig, output_dir: Path) -> dict[str, Any]:
    argv = build_run_game_argv(config, output_dir)
    parser = run_game.build_parser()
    args = parser.parse_args(argv)
    team_seed_hash_before = _sha256(config.team_seeds) if config.team_seeds else None
    manifest = run_game.run_pipeline(args)
    if config.team_seeds and _sha256(config.team_seeds) != team_seed_hash_before:
        raise RuntimeError(
            "team_seeds changed while the product pipeline was running; refusing "
            "to accept a render whose jersey-label provenance is unstable."
        )
    _validate_team_output_contract(config, output_dir, manifest)
    return manifest


def _validate_team_output_contract(
    config: LaunchConfig,
    output_dir: Path,
    manifest: dict[str, Any],
) -> None:
    """Refuse to label a seeded local run successful without team surfaces."""

    if config.skip_team_detection or config.session_type == PRACTICE:
        return

    team_summary = manifest.get("team_identification")
    if not isinstance(team_summary, dict) or team_summary.get("status") != "ok":
        status = team_summary.get("status") if isinstance(team_summary, dict) else None
        raise RuntimeError(
            "Seeded team identification did not complete successfully "
            f"(status={status!r}); the run is not a team-coloured product output."
        )
    for key in ("assigned_team_a_count", "assigned_team_b_count"):
        if int(team_summary.get(key, 0)) <= 0:
            raise RuntimeError(
                f"Seeded team identification produced no {key.removeprefix('assigned_').removesuffix('_count')} "
                "players; refusing to accept the product output."
            )
    holdout_accuracy = team_summary.get("holdout_accuracy")
    if holdout_accuracy is not None and float(holdout_accuracy) < 0.9:
        raise RuntimeError(
            "Seeded team-identification holdout accuracy is below the 0.90 "
            f"product gate ({float(holdout_accuracy):.3f})."
        )
    for key in (
        "active_goalkeeper_slot_count_max",
        "active_goalkeeper_identity_count_max",
    ):
        if int(team_summary.get(key, 0)) > 2:
            raise RuntimeError(
                "Seeded team identification exceeded the two-goalkeeper product "
                f"limit ({key}={int(team_summary[key])})."
            )

    team_artifact_path = output_dir / "team_identification.json"
    global_track_map_path = output_dir / "global_track_map.csv"
    field_timeline_path = output_dir / "field_map_timeline.json"
    field_map_path = output_dir / "field_map_overlay.mp4"
    review_combo_path = output_dir / "review_combo_overlay.mp4"
    missing_outputs = [
        path
        for path in (
            team_artifact_path,
            global_track_map_path,
            field_timeline_path,
            field_map_path,
            review_combo_path,
        )
        if not path.is_file() or path.stat().st_size <= 0
    ]
    if missing_outputs:
        raise RuntimeError(
            "Seeded product run is missing required team-rendered outputs:\n- "
            + "\n- ".join(str(path) for path in missing_outputs)
        )

    try:
        team_artifact = json.loads(team_artifact_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Unable to verify team artifact {team_artifact_path}: {exc}") from exc
    team_map = team_artifact.get("team_map") if isinstance(team_artifact, dict) else None
    assigned_roles = {str(value) for value in team_map.values()} if isinstance(team_map, dict) else set()
    missing_roles = {"team_a", "team_b"} - assigned_roles
    if missing_roles:
        raise RuntimeError(
            "team_identification.json does not contain both jersey-team roles: " + ", ".join(sorted(missing_roles))
        )
    player_reports = team_artifact.get("player_reports") if isinstance(team_artifact, dict) else None
    if not isinstance(player_reports, dict):
        raise RuntimeError("team_identification.json has no auditable player_reports mapping")
    unassigned_core_ids = sorted(
        int(gid)
        for gid, report in player_reports.items()
        if isinstance(report, dict)
        and bool(report.get("is_core_player"))
        and not (
            report.get("team_id") in {TEAM_A, TEAM_B}
            or (report.get("team_id") == GOALKEEPER and report.get("base_team_id") in {TEAM_A, TEAM_B})
        )
    )
    if unassigned_core_ids:
        raise RuntimeError(
            "team_identification.json left sustained core players without a "
            "trusted jersey team: " + ", ".join(str(gid) for gid in unassigned_core_ids)
        )

    try:
        field_timeline = json.loads(field_timeline_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Unable to verify field timeline {field_timeline_path}: {exc}") from exc
    frames = field_timeline.get("frames") if isinstance(field_timeline, dict) else None
    rendered_roles = {
        str(player.get("team_id"))
        for frame in frames or []
        if isinstance(frame, dict)
        for player in frame.get("players", [])
        if isinstance(player, dict) and player.get("team_id") is not None
    }
    missing_rendered_roles = {"team_a", "team_b"} - rendered_roles
    if missing_rendered_roles:
        raise RuntimeError(
            "field_map_timeline.json does not carry both jersey-team roles: "
            + ", ".join(sorted(missing_rendered_roles))
        )

    field_map_info = manifest.get("field_map")
    if not isinstance(field_map_info, dict):
        raise RuntimeError("Seeded product manifest has no field_map render metadata")
    validate_product_team_render_info(field_map_info)

    seed_payload = json.loads(config.team_seeds.read_text(encoding="utf-8")) if config.team_seeds else {}
    expected_track_map_hash = seed_payload.get("source_global_track_map_sha256")
    if expected_track_map_hash is not None:
        digest = _sha256(global_track_map_path)
        if digest != str(expected_track_map_hash).strip().lower():
            raise RuntimeError(
                "Seed identity provenance mismatch: global_track_map.csv does not "
                "match source_global_track_map_sha256 from team_seeds."
            )


def refresh_brain_for_run(repo_root: Path, output_dir: Path) -> list[str]:
    warnings: list[str] = []
    manifest_path = output_dir / "run_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Run manifest not found after pipeline run: {manifest_path}")

    try:
        brain_writer.record_run(repo_root, manifest_path)
    except Exception as exc:
        warnings.append(f"brain record-run failed: {exc}")
        return warnings

    try:
        brain_writer.import_gbrain(repo_root, embed_stale=True)
    except SystemExit as exc:
        warnings.append(f"gBrain import failed: {exc}")
    except Exception as exc:  # pragma: no cover - defensive launcher path
        warnings.append(f"gBrain import failed: {exc}")
    return warnings


def launch_local_run(
    *,
    repo_root: Path | None = None,
    config_path: Path | None = None,
    profile: str | None = None,
    run_name: str | None = None,
    no_brain: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    resolved_root = repo_root_for(repo_root)
    config = load_launch_config(resolved_root, config_path, profile)
    validate_launch_inputs(config)
    output_dir = build_output_dir(config, run_name=run_name)
    argv = build_run_game_argv(config, output_dir)

    if dry_run:
        return {
            "status": "dry_run",
            "output_dir": str(output_dir),
            "run_game_argv": argv,
            "post_run_brain": bool(config.post_run_brain and not no_brain),
        }

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    manifest = run_pipeline_for_launch(config, output_dir)

    warnings: list[str] = []
    if config.post_run_brain and not no_brain:
        try:
            warnings.extend(refresh_brain_for_run(resolved_root, output_dir))
        except Exception as exc:  # pragma: no cover - defensive launcher path
            warnings.append(f"post-run brain refresh failed: {exc}")

    return {
        "status": "ok",
        "output_dir": str(output_dir),
        "counts": manifest.get("counts", {}),
        "brain_refresh": "warning" if warnings else ("skipped" if not config.post_run_brain or no_brain else "ok"),
        "warnings": warnings,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Launch the canonical local Skillytics pipeline")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Repo-root-relative alternate launch config. Defaults to product_pipeline/configs/local/launch.local.yaml",
    )
    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        help="Optional additive profile overlay name (or YAML path). Names resolve under product_pipeline/configs/profiles/.",
    )
    parser.add_argument(
        "--run-name", type=str, default=None, help="Exact output directory name under the configured output root"
    )
    parser.add_argument("--no-brain", action="store_true", help="Skip post-run product-brain and gBrain refresh")
    parser.add_argument(
        "--dry-run", action="store_true", help="Print the resolved run_game command without executing it"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    result = launch_local_run(
        config_path=args.config,
        profile=args.profile,
        run_name=args.run_name,
        no_brain=bool(args.no_brain),
        dry_run=bool(args.dry_run),
    )
    stream = sys.stderr if result.get("warnings") else sys.stdout
    print(json.dumps(result, indent=2), file=stream)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
