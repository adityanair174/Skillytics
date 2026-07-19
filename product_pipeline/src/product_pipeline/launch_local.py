from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from . import brain_writer, run_game


REPO_ROOT = Path(__file__).resolve().parents[3]
PRODUCT_PIPELINE_ROOT = REPO_ROOT / "product_pipeline"
DEFAULT_LAUNCH_CONFIG_PATH = PRODUCT_PIPELINE_ROOT / "configs" / "launch.default.yaml"
DEFAULT_LOCAL_LAUNCH_CONFIG_PATH = PRODUCT_PIPELINE_ROOT / "configs" / "local" / "launch.local.yaml"
EXAMPLE_LOCAL_LAUNCH_CONFIG_PATH = PRODUCT_PIPELINE_ROOT / "configs" / "local" / "launch.local.example.yaml"
DEFAULT_PROFILE_CONFIG_DIR = PRODUCT_PIPELINE_ROOT / "configs" / "profiles"


@dataclass(frozen=True)
class LaunchConfig:
    left_video: Path
    right_video: Path
    calibration_points: Path
    field_spec: Path
    right_offset_frames: int
    team_seeds: Path | None
    ball_weights: Path | None
    ball_config: Path | None
    camera_intrinsics: Path | None
    undistort_mode: str | None
    fisheye_balance: float | None
    skip_team_detection: bool
    run_name_prefix: str | None
    output_root: Path
    post_run_brain: bool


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


def _merge_flat_config(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if value is not None:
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


def _local_config_help_text(repo_root: Path | None = None) -> str:
    local_config_path = default_local_launch_config_path(repo_root)
    example_config_path = example_local_launch_config_path(repo_root)
    return (
        "Create a local launch profile before using the canonical launcher.\n"
        f"- Copy {example_config_path} to {local_config_path}\n"
        "- Fill in left_video and right_video\n"
        "- Put the promoted Phase2i checkpoint at the configured ball_weights "
        "path (copy or symlink)\n"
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
    merged = _merge_flat_config(base_config, override_config)
    if profile:
        profile_config = _load_yaml_dict(_resolve_profile_config_path(resolved_root, profile))
        merged = _merge_flat_config(merged, profile_config)

    missing = [key for key in ("left_video", "right_video", "calibration_points", "field_spec") if not merged.get(key)]
    if missing:
        raise SystemExit(
            "Launch config is missing required fields: "
            f"{', '.join(missing)}.\n{_local_config_help_text(resolved_root)}"
        )

    run_name_prefix = str(merged.get("run_name_prefix")).strip() if merged.get("run_name_prefix") is not None else None
    undistort_mode = str(merged.get("undistort_mode")).strip().lower() if merged.get("undistort_mode") is not None else None
    fisheye_balance_value = merged.get("fisheye_balance")
    fisheye_balance = float(fisheye_balance_value) if fisheye_balance_value is not None else None
    return LaunchConfig(
        left_video=_resolve_repo_path(resolved_root, merged.get("left_video")) or Path(),
        right_video=_resolve_repo_path(resolved_root, merged.get("right_video")) or Path(),
        calibration_points=_resolve_repo_path(resolved_root, merged.get("calibration_points")) or Path(),
        field_spec=_resolve_repo_path(resolved_root, merged.get("field_spec")) or Path(),
        right_offset_frames=int(merged.get("right_offset_frames", 0)),
        team_seeds=_resolve_repo_path(resolved_root, merged.get("team_seeds")),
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
    if (
        config.ball_config is not None
        and config.ball_weights is not None
        and not config.ball_config.is_file()
    ):
        raise SystemExit(
            "The configured ball tracker recipe is missing or is not a file:\n"
            f"- ball_config={config.ball_config}\n"
            "Restore the promoted 4x8 exit-gate config or set ball_config to a "
            "compatible tracker JSON."
        )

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
    if config.camera_intrinsics is not None:
        checks["camera_intrinsics"] = config.camera_intrinsics

    missing = [f"{name}={path}" for name, path in checks.items() if not path.exists()]
    if missing:
        raise SystemExit("Launch config points to missing inputs:\n- " + "\n- ".join(missing))
    if config.undistort_mode not in {None, "none", "pinhole", "fisheye"}:
        raise SystemExit(f"Unsupported undistort_mode in launch config: {config.undistort_mode!r}")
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
    if config.skip_team_detection:
        argv.append("--skip-team-detection")
    return argv


def run_pipeline_for_launch(config: LaunchConfig, output_dir: Path) -> dict[str, Any]:
    argv = build_run_game_argv(config, output_dir)
    parser = run_game.build_parser()
    args = parser.parse_args(argv)
    return run_game.run_pipeline(args)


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
    parser.add_argument("--run-name", type=str, default=None, help="Exact output directory name under the configured output root")
    parser.add_argument("--no-brain", action="store_true", help="Skip post-run product-brain and gBrain refresh")
    parser.add_argument("--dry-run", action="store_true", help="Print the resolved run_game command without executing it")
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
