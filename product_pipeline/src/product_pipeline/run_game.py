from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, List

import numpy as np
import yaml

from . import ball_stuck_retry
from .analytics_visuals import export_analytics_visuals
from .associate_global import associate_global_tracks, build_alignment_plan
from .associate_global_reid import associate_global_tracks_reid, load_identity_seeds, merge_identity_config
from .ball_static_object_filter import filter_product_ball_tracks
from .ball_tracking import (
    annotate_ball_projection_metadata,
    default_product_ball_track_config_path,
    fuse_ball_timelines,
    load_ball_track_config,
    make_ball_detector,
    prepare_ball_timeline_for_display,
    run_ball_tracking_single_camera,
)
from .calibrate_field import (
    build_calibration_trust_block,
    load_calibration_points_payload,
    load_field_spec,
    solve_field_calibration_payload,
)
from .calibration_guidance import validate_candidate_calibration_points
from .calibration_pose_check import RUN_SUBDIR, check_run_pose
from .compute_profile import COMPUTE_PROFILES, STANDARD, ComputeProfile, resolve_compute_profile
from .detect_track import VideoDetectorTracker
from .distance_metrics import compute_player_metrics_with_quality
from .field_map_export import (
    bridge_field_map_timeline,
    build_field_map_timeline,
    compute_fusion_stats,
    compute_production_readiness,
    compute_render_coverage_stats,
    export_field_map_overlay,
    field_map_timeline_to_track_timeline,
    filter_field_map_timeline,
    smooth_field_map_timeline,
)
from .frame_alignment import load_frame_times
from .game_analytics import compute_game_analytics
from .goalkeeper_schedule import compute_goalkeeper_schedule, is_keeper_at
from .gpu.identity_features import FeatureStore
from .io_models import now_utc_iso
from .merge_player_tracklets_reid import resolve_osnet_checkpoint
from .metric_projection import (
    annotate_on_field_player_candidates,
    build_projection_support_reference,
    calibration_anchor_coordinate_space,
    expected_detection_transform_mode_for_anchor_space,
    make_image_point_transform,
    project_detections_to_field,
    summarize_on_field_player_candidates,
    summarize_projection_support,
    validate_video_resolution_matches_calibration,
)
from .overlay_export import export_global_overlay, export_review_combo_overlay
from .parallel_cameras import run_cameras
from .pipeline_constants import (
    FIELD_MAP_DEBUG_TRUST_STATES,
    FIELD_MAP_FUSION_MODE_DUAL_CAMERA_CONFIDENCE_WEIGHTED,
    FIELD_MAP_POLISHED_TRUST_STATES,
    PROJECTION_QUALITY_DEGRADED,
    PROJECTION_QUALITY_EXACT,
)
from .pose_schedule import run_pose_schedules
from .post_game_report import build_post_game_report
from .practice_session import MATCH, PRACTICE, SESSION_TYPES, practice_core_players
from .report_export import export_output_bundle, field_positions_frames
from .team_detection import GOALKEEPER, UNASSIGNED, detect_teams
from .team_detection import TEAM_A as TEAM_A_ROLE
from .team_detection import TEAM_B as TEAM_B_ROLE
from .touch_detection import detect_touches, load_touch_model, with_touch_teams


def _load_yaml(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data if isinstance(data, dict) else {}


def _default_config_path() -> Path:
    return Path(__file__).resolve().parents[2] / "configs" / "pipeline.default.yaml"


def _calibration_projection_mode(
    calibration_points_path: Path,
    *,
    has_camera_intrinsics: bool,
) -> str:
    stem = calibration_points_path.stem.lower()
    if has_camera_intrinsics and "undistort" in stem:
        return "undistorted_runtime_space"
    return "raw_image_space"


def _load_json(path: Path | None) -> Dict[str, Any]:
    if path is None or not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _post_filter_ball_track_pair(
    *,
    left_raw: Dict[str, Any],
    right_raw: Dict[str, Any],
    output_dir: Path,
    input_source: str,
    input_paths: Dict[str, Path | None] | None = None,
) -> tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Apply the general Phase2i filters and build manifest evidence.

    ``left_raw`` and ``right_raw`` remain untouched so report export can retain
    them as no-inference audit/reuse artifacts.  Human-confirmed static
    locations are intentionally not part of this product-wide pass.
    """
    left_filtered, left_report = filter_product_ball_tracks(left_raw)
    right_filtered, right_report = filter_product_ball_tracks(right_raw)
    reports = {"left": left_report, "right": right_report}
    post_filter_summary: Dict[str, Any] = {
        "schema_version": 1,
        "enabled": True,
        "applied_before_fusion": True,
        "filter_order": ["static_object", "short_excursion"],
        "confirmed_location_filter_applied": False,
        "input_source": str(input_source),
        "input_artifacts": {
            camera: str(path) if path is not None else None for camera, path in (input_paths or {}).items()
        },
        "raw_audit_artifacts": {
            "left": str(output_dir / "ball_tracks_left_raw.json"),
            "right": str(output_dir / "ball_tracks_right_raw.json"),
        },
        "filtered_artifacts": {
            "left": str(output_dir / "ball_tracks_left.json"),
            "right": str(output_dir / "ball_tracks_right.json"),
        },
        "totals": {
            key: int(sum(int(report.get(key, 0)) for report in reports.values()))
            for key in (
                "input_detected_frames",
                "filterable_detected_frames",
                "unfilterable_detected_frames",
                "removed_static_object_frames",
                "removed_short_excursion_frames",
                "removed_total_frames",
                "output_detected_frames",
            )
        },
        "cameras": reports,
    }
    return left_filtered, right_filtered, post_filter_summary


def _camera_intrinsics_map(payload: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    if not payload:
        return {}
    cameras = payload.get("cameras")
    if isinstance(cameras, dict):
        return {
            "left_camera": dict(cameras.get("left_camera") or {}),
            "right_camera": dict(cameras.get("right_camera") or {}),
        }
    return {
        "left_camera": dict(payload.get("left_camera") or {}),
        "right_camera": dict(payload.get("right_camera") or {}),
    }


def _calibration_declared_projection_mode(calibration_points_path: Path) -> str | None:
    payload = _load_yaml(calibration_points_path)
    audit = payload.get("audit_geometry") if isinstance(payload.get("audit_geometry"), dict) else {}
    value = audit.get("projection_mode") if isinstance(audit, dict) else None
    return str(value) if value else None


def _load_calibration_space_contract(calibration_points_path: Path) -> Dict[str, str | None]:
    payload = _load_yaml(calibration_points_path)
    return {
        "anchor_coordinate_space": calibration_anchor_coordinate_space(payload),
        "image_points_space": str(payload.get("image_points_space")) if payload.get("image_points_space") else None,
        "coordinate_space": str(payload.get("coordinate_space")) if payload.get("coordinate_space") else None,
        "runtime_input_space": str(payload.get("runtime_input_space")) if payload.get("runtime_input_space") else None,
        "detection_transform_before_homography": (
            str(payload.get("detection_transform_before_homography"))
            if payload.get("detection_transform_before_homography")
            else None
        ),
        "source_note": str(payload.get("source_note")) if payload.get("source_note") else None,
    }


def _resolve_projection_config(
    calibration_points_path: Path,
    *,
    undistort_mode: str | None,
    intrinsics_json: Path | None,
    fisheye_balance: float | None,
) -> Dict[str, Any]:
    intrinsics_path = intrinsics_json
    if intrinsics_path is None:
        candidate_intrinsics_path = calibration_points_path.parent / "camera_intrinsics.json"
        if candidate_intrinsics_path.exists():
            intrinsics_path = candidate_intrinsics_path
    raw_intrinsics = _load_json(intrinsics_path)
    camera_intrinsics = _camera_intrinsics_map(raw_intrinsics)

    explicit_mode = undistort_mode is not None
    mode = str(undistort_mode or "").lower()
    if not mode:
        mode = (
            "pinhole"
            if _calibration_projection_mode(
                calibration_points_path,
                has_camera_intrinsics=bool(camera_intrinsics),
            )
            == "undistorted_runtime_space"
            else "none"
        )

    declared_mode = _calibration_declared_projection_mode(calibration_points_path)
    calibration_space_contract = _load_calibration_space_contract(calibration_points_path)
    declared_lower = (declared_mode or "").lower()
    if "fisheye" in declared_lower and mode != "fisheye":
        raise ValueError(
            "Calibration points declare "
            f"projection_mode={declared_mode!r}; candidate fisheye calibration "
            "requires --undistort-mode fisheye."
        )
    if mode == "fisheye" and "fisheye" not in declared_lower:
        raise ValueError(
            "--undistort-mode fisheye requires a calibration YAML declaring "
            "audit_geometry.projection_mode=fisheye_undistorted_candidate_space"
        )
    expected_mode_from_anchor_space = expected_detection_transform_mode_for_anchor_space(
        calibration_space_contract.get("anchor_coordinate_space")
    )
    declared_detection_transform = (
        str(calibration_space_contract.get("detection_transform_before_homography") or "").strip().lower()
    )
    if expected_mode_from_anchor_space is not None and mode != expected_mode_from_anchor_space:
        raise ValueError(
            "Calibration anchor metadata requires detection transform mode "
            f"{expected_mode_from_anchor_space!r}, got {mode!r}."
        )
    if declared_detection_transform and mode != declared_detection_transform:
        raise ValueError(
            "Calibration points declare detection_transform_before_homography="
            f"{declared_detection_transform!r}; got mode {mode!r}."
        )
    if mode in {"pinhole", "fisheye"} and not camera_intrinsics:
        raise ValueError(
            f"--undistort-mode {mode} requires --camera-intrinsics/--intrinsics-json or adjacent camera_intrinsics.json"
        )

    return {
        "mode": mode,
        "explicit_mode": explicit_mode,
        "intrinsics_path": intrinsics_path,
        "raw_intrinsics": raw_intrinsics,
        "camera_intrinsics": camera_intrinsics,
        "declared_calibration_projection_mode": declared_mode,
        "calibration_space_contract": calibration_space_contract,
        "fisheye_balance": fisheye_balance,
    }


def _seconds_list(text: str) -> List[float] | str:
    """'725' or '725,1450' -> [725.0, 1450.0]; an empty string is no breaks; 'auto' stays 'auto'."""
    if text.strip() == "auto":
        return "auto"
    try:
        values = [float(part) for part in text.split(",") if part.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected comma-separated seconds, got {text!r}") from exc
    if any(value < 0 for value in values):
        raise argparse.ArgumentTypeError(f"seconds must not be negative: {text!r}")
    return sorted(values)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Canonical two-camera batch pipeline")

    parser.add_argument("--left-video", type=Path, required=True)
    parser.add_argument("--right-video", type=Path, required=True)
    parser.add_argument("--calibration-points", type=Path, required=True)
    parser.add_argument("--field-spec", type=Path, required=True)
    parser.add_argument("--camera-intrinsics", "--intrinsics-json", dest="camera_intrinsics", type=Path, default=None)
    parser.add_argument("--undistort-mode", type=str, choices=["none", "pinhole", "fisheye"], default=None)
    parser.add_argument("--fisheye-balance", type=float, default=None)
    parser.add_argument("--right-offset-frames", type=int, default=0)
    parser.add_argument(
        "--frame-times",
        type=Path,
        default=None,
        help="each frame's sensor time per camera (frame_alignment.py, written by ground_ingest): pair each "
        "left frame with the right frame taken nearest to it instead of one --right-offset-frames for the "
        "whole match, so frames one camera dropped do not shift later pairs",
    )
    parser.add_argument("--output-dir", type=Path, required=True)

    parser.add_argument("--config", type=Path, default=_default_config_path())
    parser.add_argument("--model-name", type=str, default=None)
    parser.add_argument("--detection-mode", type=str, choices=["model", "mock"], default=None)
    parser.add_argument("--detection-threshold", type=float, default=None)
    parser.add_argument("--class-filter", type=str, default=None)

    parser.add_argument("--assoc-distance-threshold-m", type=float, default=None)
    parser.add_argument("--assoc-min-matches", type=int, default=None)

    parser.add_argument("--min-step-m", type=float, default=None)
    parser.add_argument("--max-speed-mps", type=float, default=None)
    parser.add_argument("--gap-fill-max-frames", type=int, default=None)
    parser.add_argument("--calibration-rmse-hard-fail-m", type=float, default=None)
    parser.add_argument("--overlay-scale", type=float, default=None)
    parser.add_argument("--field-map-trail-frames", type=int, default=None)
    parser.add_argument("--field-map-pixels-per-meter", type=float, default=None)

    # Ball tracking (optional — requires weights)
    parser.add_argument(
        "--ball-weights",
        type=Path,
        default=None,
        help="Path to RF-DETR ball detector checkpoint. Enables ball tracking when provided.",
    )
    parser.add_argument("--ball-model-name", type=str, default="rfdetr-base")
    parser.add_argument(
        "--ball-config",
        type=Path,
        default=None,
        help=(
            "Ball tracker config JSON (default when --ball-weights is used: "
            "promoted hybrid_moderate 4x8 exit-gate config)."
        ),
    )
    parser.add_argument(
        "--ball-proposer",
        type=Path,
        default=None,
        help="Path to motion ball proposer weights (.pt/.pth); required when --ball-config enables proposer_enabled.",
    )
    parser.add_argument(
        "--ball-stuck-retry",
        choices=ball_stuck_retry.MODES,
        default="off",
        help=(
            "on: in match_chunks chunk/slice runs, track a camera's ball again with the still-lock rule when one "
            "off-pitch spot holds 40%% of the slice (a spare ball; ball_stuck_retry.py). A whole-video run tracks once."
        ),
    )
    parser.add_argument(
        "--ball-proximity-m", type=float, default=2.0, help="Proximity threshold for possession assignment."
    )
    parser.add_argument(
        "--touch-detector",
        choices=["classifier", "proximity"],
        default="classifier",
        help=(
            "classifier (default): touches where the ball changes velocity next to a team player, kept by the model "
            "in configs/touch_classifier.v1.json; needs Team A / Team B, so a practice session or a run without team "
            "detection falls back to proximity. proximity: the nearest player within --ball-proximity-m."
        ),
    )
    parser.add_argument(
        "--reuse-detections-from",
        type=Path,
        default=None,
        help="Existing output bundle directory; reuse its person detections (and per-camera ball tracks when no --ball-weights is given) instead of re-running the detectors.",
    )
    parser.add_argument(
        "--identity-mode",
        choices=["geometry", "reid"],
        default="geometry",
        help="Global identity association: geometry (mutual-best field distance) or reid (de-cross split + OSNet appearance merge).",
    )
    parser.add_argument(
        "--per-window-pose",
        choices=["ground", "on", "off"],
        default="ground",
        help=(
            "Project a moved camera with the pose measured around each frame (per_window_pose_inheritance) "
            "instead of one pose per game. ground (default): as the ground entry says (per_window_pose); "
            "on/off: this run only."
        ),
    )
    parser.add_argument(
        "--session-type",
        choices=list(SESSION_TYPES),
        default=MATCH,
        help=(
            "match (default): players count once seeded into Team A / Team B. practice: no sides; players are "
            "decided by presence and movement, and team statistics are not applicable."
        ),
    )
    parser.add_argument(
        "--compute-profile",
        choices=list(COMPUTE_PROFILES),
        default=STANDARD,
        help=(
            "standard (default): runs anywhere, one image per model call, the validated path. gpu: for an "
            "NVIDIA GPU; batches frames and ball search tiles into traced detectors, identity model on the "
            "GPU. It changes how the models run, not what the pipeline decides. gpu-tensorrt: gpu with the ball "
            "model as TensorRT engines (needs TensorRT 10; slightly different numbers, on trial)."
        ),
    )
    parser.add_argument(
        "--sequential-cameras",
        action="store_true",
        help=(
            "Track the cameras one after the other under the gpu profile too (by default it tracks both "
            "at once, with the same results). For comparisons and debugging."
        ),
    )
    parser.add_argument(
        "--identity-split-feature",
        choices=["torso", "cnn", "osnet"],
        default=None,
        help=(
            "Optional de-crossing feature override for --identity-mode reid. The validated ReID-path default is osnet."
        ),
    )
    parser.add_argument(
        "--identity-split-change-threshold",
        type=float,
        default=None,
        help=(
            "Optional ReID de-crossing change threshold override. Lower values split "
            "more aggressively; the validated OSNet default is 0.20."
        ),
    )
    parser.add_argument(
        "--identity-handoff-overlap-trim",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Guarded ReID handoff refinement. Enabled by default in ReID mode; "
            "use --no-identity-handoff-overlap-trim to disable it."
        ),
    )
    parser.add_argument(
        "--identity-seeds",
        type=Path,
        default=None,
        help=(
            "JSON of player tags (schema identity_seeds/1: a few boxes per player, spread over the match) "
            "that name the ReID identities. Needs --identity-mode reid."
        ),
    )
    parser.add_argument(
        "--period-breaks",
        type=_seconds_list,
        default=None,
        help=(
            "Comma-separated seconds from the match start where the teams change ends, such as "
            "half-time (e.g. 725), or 'auto' to find it from the footage. ReID identities are not "
            "linked across them, then paired one-to-one."
        ),
    )
    parser.add_argument(
        "--team-seeds",
        type=Path,
        default=None,
        help="Seed JSON for Team A / Team B identification, or 'auto' to split the kits without a person.",
    )
    parser.add_argument("--skip-team-detection", action="store_true", help="Skip jersey color team detection.")
    parser.add_argument(
        "--videos",
        choices=("all", "none"),
        default="all",
        help="Review videos to draw (camera overlay, field map, its debug version, review combo). 'none' for "
        "production: the player app draws its own overlays on the original footage, and every timeline, "
        "statistic and report is still written.",
    )

    return parser


def _resolve_settings(args: argparse.Namespace, cfg: Dict[str, Any]) -> Dict[str, Any]:
    tracker_cfg = cfg.get("tracker", {})
    assoc_cfg = cfg.get("association", {})
    dist_cfg = cfg.get("distance_metrics", {})
    overlay_cfg = cfg.get("overlay", {})
    field_map_cfg = cfg.get("field_map", {})
    ball_fusion_cfg = cfg.get("ball_fusion", {})
    ball_display_cfg = cfg.get("ball_display", {})
    team_cfg = cfg.get("team_detection", {})

    class_filter = cfg.get("class_filter", ["person", "sports ball"])
    if args.class_filter:
        class_filter = [part.strip() for part in args.class_filter.split(",") if part.strip()]
    max_speed_mps = args.max_speed_mps if args.max_speed_mps is not None else float(dist_cfg.get("max_speed_mps", 11.0))
    identity_overrides = dict(cfg.get("identity", {}))
    identity_split_feature = getattr(args, "identity_split_feature", None)
    if identity_split_feature is not None:
        identity_overrides["split_feature"] = str(identity_split_feature)
        # Let merge_identity_config select the validated threshold for this
        # feature unless the CLI explicitly supplies one below.
        identity_overrides.pop("split_change_threshold", None)
    identity_split_threshold = getattr(args, "identity_split_change_threshold", None)
    if identity_split_threshold is not None:
        identity_overrides["split_change_threshold"] = float(identity_split_threshold)
    identity_handoff_trim = getattr(args, "identity_handoff_overlap_trim", None)
    if identity_handoff_trim is not None:
        identity_overrides["handoff_overlap_trim_enabled"] = bool(identity_handoff_trim)
    period_breaks = getattr(args, "period_breaks", None)
    if period_breaks is not None:
        identity_overrides["period_breaks_s"] = period_breaks if isinstance(period_breaks, str) else list(period_breaks)
    identity_cfg = merge_identity_config(identity_overrides)

    return {
        "model_name": args.model_name or cfg.get("model_name", "rfdetr-large"),
        "detection_mode": args.detection_mode or cfg.get("detection_mode", "model"),
        "detection_threshold": args.detection_threshold
        if args.detection_threshold is not None
        else float(cfg.get("detection_threshold", 0.35)),
        "class_filter": class_filter,
        "tracker_activation_threshold": float(tracker_cfg.get("activation_threshold", 0.5)),
        "tracker_high_conf_threshold": float(tracker_cfg.get("high_conf_threshold", 0.5)),
        "tracker_lost_buffer": int(tracker_cfg.get("lost_buffer", 90)),
        "assoc_distance_threshold_m": args.assoc_distance_threshold_m
        if args.assoc_distance_threshold_m is not None
        else float(assoc_cfg.get("distance_threshold_m", 1.8)),
        "assoc_min_matches": args.assoc_min_matches
        if args.assoc_min_matches is not None
        else int(assoc_cfg.get("min_matches", 3)),
        "session_type": str(getattr(args, "session_type", MATCH)),
        "compute_profile": str(getattr(args, "compute_profile", STANDARD)),
        "identity_mode": str(getattr(args, "identity_mode", "geometry")),
        "identity": identity_cfg,
        "min_step_m": args.min_step_m if args.min_step_m is not None else float(dist_cfg.get("min_step_m", 0.03)),
        "max_speed_mps": max_speed_mps,
        "gap_fill_max_frames": args.gap_fill_max_frames
        if args.gap_fill_max_frames is not None
        else int(dist_cfg.get("gap_fill_max_frames", 45)),
        "fusion_mode": str(dist_cfg.get("fusion_mode", "confidence_weighted")),
        "calibration_rmse_hard_fail_m": args.calibration_rmse_hard_fail_m
        if args.calibration_rmse_hard_fail_m is not None
        else float(dist_cfg.get("calibration_rmse_hard_fail_m", 0.5)),
        "overlay_scale": args.overlay_scale if args.overlay_scale is not None else float(overlay_cfg.get("scale", 0.6)),
        "review_combo_enabled": bool(overlay_cfg.get("review_combo_enabled", True)),
        "review_combo_width": int(overlay_cfg.get("review_combo_width", 1280)),
        "review_combo_top_row_height": int(overlay_cfg.get("review_combo_top_row_height", 360)),
        "review_combo_minimap_height": int(overlay_cfg.get("review_combo_minimap_height", 540)),
        "field_map_trail_frames": args.field_map_trail_frames
        if args.field_map_trail_frames is not None
        else int(field_map_cfg.get("trail_frames", 30)),
        "field_map_pixels_per_meter": args.field_map_pixels_per_meter
        if args.field_map_pixels_per_meter is not None
        else float(field_map_cfg.get("pixels_per_meter", 28.0)),
        "field_map_pitch_style": str(field_map_cfg.get("pitch_style", "pipeline")),
        "field_map_active_player_filter_enabled": bool(field_map_cfg.get("active_player_filter_enabled", True)),
        "field_map_active_player_max_clamp_distance_m": float(
            field_map_cfg.get("active_player_max_clamp_distance_m", 0.75)
        ),
        "field_map_active_player_max_track_off_field_pct": float(
            field_map_cfg.get("active_player_max_track_off_field_pct", 25.0)
        ),
        "field_map_active_player_min_track_frames": int(field_map_cfg.get("active_player_min_track_frames", 15)),
        "field_map_render_style": str(field_map_cfg.get("render_style", "product")),
        "field_map_bridge_max_gap_frames": int(field_map_cfg.get("bridge_max_gap_frames", 150)),
        "field_map_display_smoothing_alpha": float(field_map_cfg.get("display_smoothing_alpha", 0.2)),
        "field_map_display_smoothing_zero_lag": bool(field_map_cfg.get("display_smoothing_zero_lag", True)),
        "field_map_display_hold_frames": int(field_map_cfg.get("display_hold_frames", 3)),
        "field_map_display_fade_frames": int(field_map_cfg.get("display_fade_frames", 5)),
        "field_map_display_max_speed_mps": float(field_map_cfg.get("display_max_speed_mps", max_speed_mps * 1.15)),
        "ball_fusion": {
            "interpolate_max_gap_frames": int(ball_fusion_cfg.get("interpolate_max_gap_frames", 0)),
            "fuse_agreeing_detections": bool(ball_fusion_cfg.get("fuse_agreeing_detections", True)),
            "agreement_tolerance_m": float(ball_fusion_cfg.get("agreement_tolerance_m", 1.5)),
            "max_speed_mps": float(ball_fusion_cfg.get("max_speed_mps", 35.0)),
            "max_projection_clamp_distance_m": float(ball_fusion_cfg.get("max_projection_clamp_distance_m", 0.75)),
        },
        "ball_display": {
            "trail_frames": int(ball_display_cfg.get("trail_frames", 15)),
            "smoothing_passes": int(ball_display_cfg.get("smoothing_passes", 2)),
            "max_speed_mps": float(ball_display_cfg.get("max_speed_mps", 35.0)),
            "camera_switch_reset_speed_mps": float(ball_display_cfg.get("camera_switch_reset_speed_mps", 20.0)),
            "camera_disagreement_max_m": float(ball_display_cfg.get("camera_disagreement_max_m", 1.5)),
            "max_projection_clamp_distance_m": float(ball_display_cfg.get("max_projection_clamp_distance_m", 0.75)),
            "edge_score_min": float(ball_display_cfg.get("edge_score_min", 0.50)),
        },
        "team_detection": {
            "n_samples": int(team_cfg.get("n_samples", 20)),
            "min_bbox_width_px": int(team_cfg.get("min_bbox_width_px", 12)),
            "min_bbox_height_px": int(team_cfg.get("min_bbox_height_px", 12)),
            "detector_score_min": float(team_cfg.get("detector_score_min", 0.4)),
            "min_valid_mask_fraction": float(team_cfg.get("min_valid_mask_fraction", 0.15)),
            "hue_bins": int(team_cfg.get("hue_bins", 24)),
            "saturation_bins": int(team_cfg.get("saturation_bins", 8)),
            "torso_height_ratio": float(team_cfg.get("torso_height_ratio", 0.6)),
            "torso_center_width_ratio": float(team_cfg.get("torso_center_width_ratio", 0.8)),
            "core_player_min_frames": int(team_cfg.get("core_player_min_frames", 45)),
            "core_player_min_presence_ratio": float(team_cfg.get("core_player_min_presence_ratio", 0.15)),
            "core_player_min_median_bbox_area_px2": float(team_cfg.get("core_player_min_median_bbox_area_px2", 1200.0)),
            "prototype_refinement_margin": float(team_cfg.get("prototype_refinement_margin", 0.08)),
            "low_confidence_margin": float(team_cfg.get("low_confidence_margin", 0.02)),
            "unassigned_margin_floor": float(team_cfg.get("unassigned_margin_floor", 0.15)),
            "goal_zone_depth_m": float(team_cfg.get("goal_zone_depth_m", 6.0)),
            "goal_zone_min_dwell_ratio": float(team_cfg.get("goal_zone_min_dwell_ratio", 0.45)),
            "goal_zone_min_frames": int(team_cfg.get("goal_zone_min_frames", 90)),
            "goalkeeper_window_frames": int(team_cfg.get("goalkeeper_window_frames", 150)),
            "goalkeeper_min_window_dwell_ratio": float(team_cfg.get("goalkeeper_min_window_dwell_ratio", 0.4)),
            "goalkeeper_min_window_zone_frames": int(team_cfg.get("goalkeeper_min_window_zone_frames", 30)),
            "feature_block_weights": {
                "hist": float((team_cfg.get("feature_block_weights") or {}).get("hist", 1.0)),
                "lab_ab": float((team_cfg.get("feature_block_weights") or {}).get("lab_ab", 0.6)),
                "l": float((team_cfg.get("feature_block_weights") or {}).get("l", 0.4)),
            },
        },
    }


def _validate_video_capture_format(args: argparse.Namespace) -> None:
    """Stop before any model runs when a video's size is not the one its calibration declares
    (``image_size_px`` in the calibration or the camera intrinsics). The frame rate is checked where a
    match arrives, before any GPU starts (ground_ingest.check_pipeline_fps)."""
    calibration_payload = _load_yaml(args.calibration_points)
    intrinsics_path = args.camera_intrinsics
    if intrinsics_path is None:
        candidate_intrinsics = args.calibration_points.parent / "camera_intrinsics.json"
        if candidate_intrinsics.exists():
            intrinsics_path = candidate_intrinsics
    camera_intrinsics = _camera_intrinsics_map(_load_json(intrinsics_path))
    for video, camera_key in ((args.left_video, "left_camera"), (args.right_video, "right_camera")):
        validate_video_resolution_matches_calibration(
            video, camera_key, calibration_payload, camera_intrinsics.get(camera_key)
        )


def _validate_inputs(
    args: argparse.Namespace,
    *,
    identity_config: Dict[str, Any] | None = None,
) -> None:
    for path_arg in (args.left_video, args.right_video, args.calibration_points, args.field_spec):
        if not path_arg.exists():
            raise FileNotFoundError(f"Missing required input: {path_arg}")
    if args.team_seeds is not None and str(args.team_seeds) != "auto" and not args.team_seeds.exists():
        raise FileNotFoundError(f"Missing team seeds input: {args.team_seeds}")
    if args.camera_intrinsics is not None and not args.camera_intrinsics.exists():
        raise FileNotFoundError(f"Missing camera intrinsics input: {args.camera_intrinsics}")
    _validate_video_capture_format(args)
    frame_times = getattr(args, "frame_times", None)
    if frame_times is not None and not frame_times.is_file():
        raise FileNotFoundError(f"Missing frame times input: {frame_times}")
    ball_weights = getattr(args, "ball_weights", None)
    if ball_weights is not None and not ball_weights.is_file():
        raise FileNotFoundError(
            "Ball tracking was explicitly enabled with --ball-weights, but the "
            f"checkpoint is missing or is not a file: {ball_weights}. "
            "Provide the promoted Phase2i checkpoint (or another compatible "
            "RF-DETR Base checkpoint), or omit --ball-weights for an intentional "
            "player-only low-level run."
        )
    reuse = getattr(args, "reuse_detections_from", None)
    if ball_weights is not None and reuse is not None and (Path(reuse) / "match_chunks.json").exists():
        raise ValueError(
            f"{reuse} was stitched from match chunks and already holds the whole match's ball tracks; "
            "--ball-weights would track the ball over the whole match again. Omit --ball-weights."
        )
    ball_config = getattr(args, "ball_config", None)
    if ball_config is not None and not ball_config.is_file():
        raise FileNotFoundError(
            "The explicit --ball-config path is missing or is not a file: "
            f"{ball_config}. Use {default_product_ball_track_config_path()} for "
            "the promoted 4x8 exit-gate recipe."
        )
    ball_proposer = getattr(args, "ball_proposer", None)
    if ball_proposer is not None and not ball_proposer.is_file():
        raise FileNotFoundError(f"Missing --ball-proposer weights file: {ball_proposer}")
    if str(getattr(args, "ball_stuck_retry", "off")) == "on" and ball_weights is None:
        raise ValueError("--ball-stuck-retry on retries the ball tracker: it needs --ball-weights.")
    if ball_weights is not None:
        resolved_ball_cfg = load_ball_track_config(ball_config or default_product_ball_track_config_path())
        if resolved_ball_cfg.proposer_enabled and ball_proposer is None:
            raise ValueError("Ball config enables proposer_enabled; pass --ball-proposer weights.")
    if str(getattr(args, "identity_mode", "geometry")) == "reid":
        resolved_identity = identity_config or merge_identity_config(None)
        osnet_required = (
            bool(resolved_identity.get("split_enabled", True))
            and str(resolved_identity.get("split_feature", "")).lower() == "osnet"
        ) or str(resolved_identity.get("merge_feature", "")).lower() == "osnet"
        if osnet_required:
            resolve_osnet_checkpoint(allow_download=False)


def _hardware_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "processor": platform.processor(),
    }
    try:
        import torch

        info["cuda_available"] = bool(torch.cuda.is_available())
        info["cuda_device_count"] = int(torch.cuda.device_count())
        if torch.cuda.is_available():
            info["cuda_device"] = str(torch.cuda.get_device_name(0))
    except Exception:
        info["cuda_available"] = None

    return info


def _source_revision() -> Dict[str, Any]:
    """Record enough source provenance to reproduce a rendered evidence run."""
    repo_root = Path(__file__).resolve().parents[3]
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
            timeout=2.0,
        ).stdout.strip()
        status_lines = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=normal"],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
            timeout=2.0,
        ).stdout.splitlines()
        return {
            "repo_root": str(repo_root),
            "git_commit": commit or None,
            "git_dirty": bool(status_lines),
            "git_status_entry_count": len(status_lines),
        }
    except (OSError, subprocess.SubprocessError) as exc:
        return {
            "repo_root": str(repo_root),
            "git_commit": None,
            "git_dirty": None,
            "error": str(exc),
        }


def _serialize_arg_value(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_serialize_arg_value(item) for item in value]
    return str(value)


def player_detector_for(settings: Dict[str, Any], compute_profile: ComputeProfile) -> VideoDetectorTracker:
    """The player detector + tracker the resolved settings ask for (shared with the match-chunk runner)."""
    return VideoDetectorTracker(
        model_name=settings["model_name"],
        detection_threshold=settings["detection_threshold"],
        class_filter=settings["class_filter"],
        tracker_activation_threshold=settings["tracker_activation_threshold"],
        tracker_high_conf_threshold=settings["tracker_high_conf_threshold"],
        tracker_lost_buffer=settings["tracker_lost_buffer"],
        detection_mode=settings["detection_mode"],
        batch_frames=compute_profile.player_batch_frames,
        gpu_inference=compute_profile.gpu_inference,
        half_precision=compute_profile.half_precision,
    )


def image_point_transforms_for(args: argparse.Namespace) -> tuple[Dict[str, Any], Dict[str, Any]]:
    """The game's projection config and the per-camera image-point transforms it implies.

    Shared with the match-chunk runner, so chunks project the ball exactly as a whole run does.
    """
    # Load candidate-scoped projection-space transform. Defaults preserve the
    # legacy adjacent camera_intrinsics.json + pinhole behavior.
    projection_config = _resolve_projection_config(
        args.calibration_points,
        undistort_mode=args.undistort_mode,
        intrinsics_json=args.camera_intrinsics,
        fisheye_balance=args.fisheye_balance,
    )
    camera_intrinsics = projection_config["camera_intrinsics"]
    transforms = {
        camera_key: make_image_point_transform(
            str(projection_config["mode"]),
            camera_intrinsics.get(camera_key),
            fisheye_balance=projection_config.get("fisheye_balance"),
        )
        for camera_key in ("left_camera", "right_camera")
    }
    return projection_config, transforms


def _cuda_peak_memory_gb(compute_profile: ComputeProfile) -> float | None:
    """Most GPU memory the run's tensors held at once (gpu profile only): what decides the GPU size."""
    if not compute_profile.gpu_inference:
        return None
    import torch

    return round(torch.cuda.max_memory_allocated() / 1e9, 2)


def _args_snapshot(args: argparse.Namespace) -> Dict[str, Any]:
    return {key: _serialize_arg_value(value) for key, value in sorted(vars(args).items())}


# Per-track fields written by association/team stages of a previous run; they
# must not leak into a run that recomputes them from reused detections.
_STALE_TRACK_FIELDS = (
    "global_player_id",
    "team_id",
    "team_assignment_source",
    "team_assignment_margin",
    "is_core_player",
)


def _load_identity_features(bundle: Path) -> Dict[str, FeatureStore] | None:
    """Identity features a stitched match-chunk bundle carries (identity_features.py), if any."""
    folders = {camera: bundle / f"identity_{camera}" for camera in ("left", "right")}
    if not all((folder / "store.json").exists() for folder in folders.values()):
        return None
    return {camera: FeatureStore.load(folder) for camera, folder in folders.items()}


def _load_reused_detections(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing reusable detections: {path}")
    with path.open("r", encoding="utf-8") as f:
        detections = json.load(f)
    for frame in detections.get("frames", []):
        for track in frame.get("tracks", []):
            # Undo a previous de-cross split so the reid stage always starts
            # from the tracker's original local ids (keeps reuse idempotent).
            source_local = track.pop("source_local_track_id", None)
            if source_local is not None:
                track["local_track_id"] = int(source_local)
            for field in _STALE_TRACK_FIELDS:
                track.pop(field, None)
    return detections


def _render_team_id_for_frame(
    gid: int,
    report: Dict[str, Any],
    *,
    keeper_intervals: Dict[int, list] | None = None,
    aligned_frame: int | None = None,
) -> str:
    # When team identification ran, every rendered person gets an explicit
    # role. Players without a trusted label (weak margin, fragment tracks,
    # no appearance profile) render as neutral "unassigned" rather than a
    # per-id random color that reads as a phantom team.
    team_id = report.get("team_id") if report.get("team_id") is not None else UNASSIGNED
    if keeper_intervals is None or aligned_frame is None:
        return str(team_id)

    # The schedule is a time gate for identities already classified as
    # goalkeeper. It must not override explicit Team A/Team B/non-player labels:
    # operator labels won in detect_teams(), and rendering must preserve that.
    if team_id == GOALKEEPER:
        if is_keeper_at(keeper_intervals, int(gid), int(aligned_frame)):
            return GOALKEEPER
        # A rotating keeper is a team member between stints: fall back to the
        # appearance-scored base team instead of erasing them to grey.
        base_team = report.get("base_team_id")
        return str(base_team) if base_team is not None else UNASSIGNED
    return str(team_id)


def _apply_team_labels_to_tracks(
    tracks: list[Dict[str, Any]],
    player_reports: Dict[int, Dict[str, Any]],
    keeper_intervals: Dict[int, list] | None = None,
    aligned_frame: int | None = None,
) -> None:
    for track in tracks:
        gid = track.get("global_player_id")
        if gid is None:
            continue
        if str(track.get("class_name", "person")) != "person":
            continue
        report = player_reports.get(int(gid)) or {}
        track["team_id"] = _render_team_id_for_frame(
            int(gid),
            report,
            keeper_intervals=keeper_intervals,
            aligned_frame=aligned_frame,
        )
        track["team_assignment_source"] = report.get("assignment_source")
        track["team_assignment_margin"] = report.get("margin")
        track["is_core_player"] = report.get("is_core_player", False)


def _apply_team_labels_to_detections(
    detections: Dict[str, Any],
    player_reports: Dict[int, Dict[str, Any]],
    keeper_intervals: Dict[int, list] | None = None,
    start_frame: int = 0,
    to_aligned: Callable[[int], int] | None = None,
) -> None:
    for frame in detections.get("frames", []):
        frame_index = int(frame.get("frame_index", 0))
        aligned = to_aligned(frame_index) if to_aligned is not None else frame_index - int(start_frame)
        _apply_team_labels_to_tracks(frame.get("tracks", []), player_reports, keeper_intervals, aligned)


def _apply_team_labels_to_global_timeline(
    global_timeline: Dict[str, Any],
    player_reports: Dict[int, Dict[str, Any]],
    keeper_intervals: Dict[int, list] | None = None,
) -> None:
    for frame in global_timeline.get("frames", []):
        _apply_team_labels_to_tracks(
            frame.get("tracks", []),
            player_reports,
            keeper_intervals,
            int(frame.get("aligned_frame_index", 0)),
        )


def _apply_team_labels_to_field_map_timeline(
    field_map_timeline: Dict[str, Any] | None,
    player_reports: Dict[int, Dict[str, Any]],
    keeper_intervals: Dict[int, list] | None = None,
) -> None:
    if field_map_timeline is None:
        return
    for frame in field_map_timeline.get("frames", []):
        aligned = int(frame.get("aligned_frame_index", 0))
        for player in frame.get("players", []):
            gid = player.get("global_player_id")
            if gid is None:
                continue
            report = player_reports.get(int(gid)) or {}
            player["team_id"] = _render_team_id_for_frame(
                int(gid),
                report,
                keeper_intervals=keeper_intervals,
                aligned_frame=aligned,
            )
            player["team_assignment_source"] = report.get("assignment_source")
            player["team_assignment_margin"] = report.get("margin")
            player["is_core_player"] = report.get("is_core_player")


def _assess_bundle_quality(
    fusion_stats: Dict[str, Any],
    polished_render_stats: Dict[str, Any],
    projection_support: Dict[str, Any],
    analytics_quality: Dict[str, Any] | None,
) -> Dict[str, Any]:
    warnings: list[str] = []

    total_player_frames = max(int(fusion_stats.get("total_player_frames", 0)), 1)
    disagreement_count = int(fusion_stats.get("disagreement_count", 0))
    disagreement_ratio = float(disagreement_count / total_player_frames)
    rendered_fraction = float(polished_render_stats.get("mean_rendered_fraction", 0.0))
    unsupported_pct = float(projection_support.get("unsupported_pct", 0.0) or 0.0)
    degraded_pct = float(projection_support.get("degraded_pct", 0.0) or 0.0)

    if disagreement_count >= 25 and disagreement_ratio >= 0.01:
        warnings.append("material_disagreement_fusion")
    if rendered_fraction < 0.65:
        warnings.append("low_trusted_render_fraction")
    if unsupported_pct >= 25.0:
        warnings.append("high_projection_unsupported_rate")
    if degraded_pct >= 15.0:
        warnings.append("high_projection_degraded_rate")
    if analytics_quality:
        warnings.extend(str(item) for item in analytics_quality.get("warnings", []))
    warnings.extend(str(item) for item in (projection_support.get("risk_flags") or []))

    return {
        "analytics_low_confidence": bool(warnings),
        "warnings": list(dict.fromkeys(warnings)),
        "disagreement_count": disagreement_count,
        "disagreement_ratio": round(disagreement_ratio, 4),
        "mean_trusted_render_fraction": round(rendered_fraction, 4),
        "unsupported_pct": round(unsupported_pct, 4),
        "degraded_pct": round(degraded_pct, 4),
    }


def _maybe_load_calibration_guidance_summary(calibration_points_path: Path) -> Dict[str, Any] | None:
    guidance_path = calibration_points_path.parent / "calibration_guidance.json"
    if not guidance_path.exists():
        return None

    try:
        guidance_payload = json.loads(guidance_path.read_text(encoding="utf-8"))
        report = validate_candidate_calibration_points(
            guidance_payload=guidance_payload,
            candidate_calibration_points_path=calibration_points_path,
        )
    except Exception as exc:  # pragma: no cover - defensive manifest reporting only
        return {
            "guidance_json": str(guidance_path),
            "status": "error",
            "error": str(exc),
        }

    candidate_summary = report.get("candidate_summary") or {}
    return {
        "guidance_json": str(guidance_path),
        "status": str(report.get("status", "unknown")),
        "quality_vs_seed": report.get("quality_vs_seed"),
        "matched_cone_ids": report.get("matched_cone_ids", []),
        "suspicious_count": int(report.get("suspicious_count", 0)),
        "quality_warnings": candidate_summary.get("quality_warnings", []),
        "notes": report.get("notes", []),
    }


def run_pipeline(args: argparse.Namespace) -> Dict[str, Any]:
    cfg = _load_yaml(args.config)
    settings = _resolve_settings(args, cfg)
    _validate_inputs(args, identity_config=settings["identity"])
    identity_seeds = None
    if getattr(args, "identity_seeds", None) is not None:
        if str(getattr(args, "identity_mode", "geometry")) != "reid":
            raise ValueError("--identity-seeds needs --identity-mode reid")
        identity_seeds = load_identity_seeds(json.loads(Path(args.identity_seeds).read_text(encoding="utf-8")))
    compute_profile = resolve_compute_profile(settings["compute_profile"])
    if getattr(args, "sequential_cameras", False):
        compute_profile = replace(compute_profile, parallel_cameras=False)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    timings: Dict[str, float] = {}

    t0 = time.time()
    field_spec = load_field_spec(args.field_spec)
    # The projection config (mode, intrinsics, balance) is resolved from the calibration the run was given,
    # before the pose check can swap in a corrected one, and holds for whichever calibration it projects with.
    projection_config, image_point_transforms = image_point_transforms_for(args)
    projection_mode = str(projection_config["mode"])
    # Held-out evidence belongs to the ground's reference camera pose (calibration_pose_check): it counts if
    # both cameras still hold that pose, or if a camera moved and its corrected pose qualifies, in which case
    # the run projects with the gate's corrected game calibration (pose_check/game_calibration.yaml).
    calibration_points_payload, calibration_pose_check = check_run_pose(
        load_calibration_points_payload(args.calibration_points),
        args.calibration_points,
        {"cam0": args.left_video, "cam1": args.right_video},
        out_dir=args.output_dir / RUN_SUBDIR,
        image_point_transforms=image_point_transforms,
        per_window_pose={"on": True, "off": False}.get(str(getattr(args, "per_window_pose", "ground"))),
    )
    timings["calibration_pose_check"] = time.time() - t0
    t0 = time.time()
    calibration = solve_field_calibration_payload(calibration_points_payload, field_spec)
    timings["calibration_solve"] = time.time() - t0
    left_rmse = float(calibration["left_camera"]["reprojection_rmse_m"])
    right_rmse = float(calibration["right_camera"]["reprojection_rmse_m"])
    rmse_threshold = float(settings["calibration_rmse_hard_fail_m"])
    if left_rmse > rmse_threshold or right_rmse > rmse_threshold:
        raise ValueError(
            "Calibration quality gate failed: "
            f"left_rmse_m={left_rmse:.4f}, right_rmse_m={right_rmse:.4f}, "
            f"threshold_m={rmse_threshold:.4f}."
        )
    calibration_quality = dict(calibration.get("quality") or {})
    calibration_accuracy_validation = dict(calibration_quality.get("accuracy_validation") or {})
    # Only surface the bridged residual under its honest name when the
    # correspondences really were synthetic; native calibrations must not grow
    # a key that implies they were bridged.
    calibration_bridge_consistency: Dict[str, float] = {}
    if "bridge_consistency_rmse_m" in calibration["left_camera"]:
        calibration_bridge_consistency = {
            "left_bridge_consistency_rmse_m": float(calibration["left_camera"]["bridge_consistency_rmse_m"]),
            "right_bridge_consistency_rmse_m": float(calibration["right_camera"]["bridge_consistency_rmse_m"]),
        }
    calibration_guidance_summary = _maybe_load_calibration_guidance_summary(args.calibration_points)

    t0 = time.time()
    identity_features = None
    if getattr(args, "reuse_detections_from", None):
        left_detections = _load_reused_detections(args.reuse_detections_from / "detections_left_tracks.json")
        right_detections = _load_reused_detections(args.reuse_detections_from / "detections_right_tracks.json")
        identity_features = _load_identity_features(args.reuse_detections_from)
    else:
        detector = player_detector_for(settings, compute_profile)
        left_detections, right_detections = detector.process_videos(
            [(args.left_video, "left"), (args.right_video, "right")],
            parallel=compute_profile.parallel_cameras,
        )
    timings["detect_track"] = time.time() - t0

    t0 = time.time()
    left_h = np.asarray(calibration["left_camera"]["homography_img_to_field"], dtype=np.float64)
    right_h = np.asarray(calibration["right_camera"]["homography_img_to_field"], dtype=np.float64)
    # A moved camera under per-window pose: each frame's own homography (empty when one pose serves the game).
    frame_homographies = run_pose_schedules(calibration_pose_check, calibration)

    projection_support_reference = build_projection_support_reference(
        calibration_points_payload,
        image_point_transforms_by_camera=image_point_transforms,
        undistort_mode=projection_mode,
    )

    project_detections_to_field(
        left_detections,
        left_h,
        field_spec,
        clamp=True,
        support_reference=projection_support_reference.get("left_camera"),
        image_point_transform=image_point_transforms.get("left_camera"),
        homography_for_frame=frame_homographies.get("left_camera"),
    )
    project_detections_to_field(
        right_detections,
        right_h,
        field_spec,
        clamp=True,
        support_reference=projection_support_reference.get("right_camera"),
        image_point_transform=image_point_transforms.get("right_camera"),
        homography_for_frame=frame_homographies.get("right_camera"),
    )
    active_player_filter_summary = {}
    if bool(settings["field_map_active_player_filter_enabled"]):
        annotate_on_field_player_candidates(
            left_detections,
            field_spec,
            max_clamp_distance_m=float(settings["field_map_active_player_max_clamp_distance_m"]),
            max_track_off_field_pct=float(settings["field_map_active_player_max_track_off_field_pct"]),
            min_track_frames=int(settings["field_map_active_player_min_track_frames"]),
        )
        annotate_on_field_player_candidates(
            right_detections,
            field_spec,
            max_clamp_distance_m=float(settings["field_map_active_player_max_clamp_distance_m"]),
            max_track_off_field_pct=float(settings["field_map_active_player_max_track_off_field_pct"]),
            min_track_frames=int(settings["field_map_active_player_min_track_frames"]),
        )
        active_player_filter_summary = summarize_on_field_player_candidates(
            {"left": left_detections, "right": right_detections}
        )
    timings["project_field"] = time.time() - t0

    t0 = time.time()
    frame_times_path = getattr(args, "frame_times", None)
    alignment = build_alignment_plan(
        left_frame_count=len(left_detections.get("frames", [])),
        right_frame_count=len(right_detections.get("frames", [])),
        right_offset_frames=args.right_offset_frames,
        frame_times=load_frame_times(frame_times_path) if frame_times_path is not None else None,
    )
    if str(getattr(args, "identity_mode", "geometry")) == "reid":
        association = associate_global_tracks_reid(
            left_detections=left_detections,
            right_detections=right_detections,
            alignment=alignment,
            left_video=args.left_video,
            right_video=args.right_video,
            config=settings["identity"],
            field_length_m=float(field_spec.length_m),
            featurizer_device=compute_profile.featurizer_device,
            parallel_cameras=compute_profile.parallel_cameras,
            features_from=identity_features,
            seeds=identity_seeds,
        )
    else:
        association = associate_global_tracks(
            left_detections=left_detections,
            right_detections=right_detections,
            alignment=alignment,
            distance_threshold_m=settings["assoc_distance_threshold_m"],
            min_matches=settings["assoc_min_matches"],
        )
    timings["associate_global"] = time.time() - t0

    t0 = time.time()
    fps = float(left_detections.get("video_meta", {}).get("fps", 30.0) or 30.0)
    field_map_timeline = build_field_map_timeline(
        global_timeline=association["timeline"],
        camera_rmse_m={"left": left_rmse, "right": right_rmse},
        require_on_field_player=bool(settings["field_map_active_player_filter_enabled"]),
    )
    polished_trust_states = set(FIELD_MAP_POLISHED_TRUST_STATES)
    debug_trust_states = set(FIELD_MAP_DEBUG_TRUST_STATES)
    polished_field_map_timeline = filter_field_map_timeline(
        field_map_timeline,
        {PROJECTION_QUALITY_EXACT},
        allowed_trust_states=polished_trust_states,
    )
    # The debug view is only counted (team labels change no count): count it now, instead of holding
    # one more copy of the whole match's field map to the end (deploy/aws/pilot/README.md, "Finish memory").
    debug_render_stats = compute_render_coverage_stats(
        filter_field_map_timeline(
            field_map_timeline,
            {PROJECTION_QUALITY_EXACT, PROJECTION_QUALITY_DEGRADED},
            allowed_trust_states=debug_trust_states,
        )
    )
    player_metrics, distance_quality = compute_player_metrics_with_quality(
        timeline=field_map_timeline_to_track_timeline(polished_field_map_timeline),
        global_track_map=association["global_track_map"],
        fps=fps,
        min_step_m=settings["min_step_m"],
        max_speed_mps=settings["max_speed_mps"],
        gap_fill_max_frames=settings["gap_fill_max_frames"],
        fusion_mode=settings["fusion_mode"],
        camera_rmse_m={"left": left_rmse, "right": right_rmse},
    )
    timings["distance_metrics"] = time.time() - t0

    # --- Ball tracking (optional) ---
    ball_timeline = None
    ball_display_timeline = None
    ball_camera_tracks = None
    ball_camera_tracks_raw = None
    ball_stats = {}
    ball_fusion_settings = settings["ball_fusion"]
    ball_display_settings = settings["ball_display"]
    if getattr(args, "ball_weights", None) and args.ball_weights:
        t0 = time.time()
        ball_config_path = getattr(args, "ball_config", None) or default_product_ball_track_config_path()
        ball_model_name = str(getattr(args, "ball_model_name", "rfdetr-base"))
        ball_config = load_ball_track_config(ball_config_path)
        ball_proposer_path = getattr(args, "ball_proposer", None)
        # Both cameras at once share one detector; one after the other, each loads its own.
        # With the proposer off, the detector and the trackers are called exactly as before it existed.
        detector_kwargs: Dict[str, Any] = {"proposer_enabled": True} if ball_config.proposer_enabled else {}
        shared_ball_detector = (
            make_ball_detector(ball_model_name, args.ball_weights, compute_profile, **detector_kwargs)
            if compute_profile.parallel_cameras
            else None
        )
        tracker_kwargs: Dict[str, Any] = {"proposer_weights": ball_proposer_path} if ball_proposer_path else {}
        if str(getattr(args, "ball_stuck_retry", "off")) == "on":
            print("[ball] --ball-stuck-retry acts in match_chunks chunk/slice runs only; this run tracks once.")
        left_ball, right_ball = run_cameras(
            [
                partial(
                    run_ball_tracking_single_camera,
                    video_path=video,
                    camera_id=camera_id,
                    weights_path=args.ball_weights,
                    model_name=ball_model_name,
                    homography_img_to_field=homography,
                    field_spec=field_spec,
                    config=ball_config,
                    image_point_transform=image_point_transforms.get(f"{camera_id}_camera"),
                    compute_profile=compute_profile,
                    detector=shared_ball_detector,
                    **tracker_kwargs,
                )
                for video, camera_id, homography in (
                    (args.left_video, "left", left_h),
                    (args.right_video, "right", right_h),
                )
            ],
            compute_profile.parallel_cameras,
        )
        # Keep the unclamped projection as audit evidence. This also makes the
        # fresh and reused paths obey the same projection-quality contract.
        left_ball_raw = annotate_ball_projection_metadata(
            left_ball, left_h, field_spec, homography_for_frame=frame_homographies.get("left_camera")
        )
        right_ball_raw = annotate_ball_projection_metadata(
            right_ball, right_h, field_spec, homography_for_frame=frame_homographies.get("right_camera")
        )
        left_ball, right_ball, post_filter_stats = _post_filter_ball_track_pair(
            left_raw=left_ball_raw,
            right_raw=right_ball_raw,
            output_dir=args.output_dir,
            input_source="fresh_tracker",
        )
        ball_timeline = fuse_ball_timelines(
            left_ball=left_ball,
            right_ball=right_ball,
            alignment_left_start=alignment.left_start_frame,
            alignment_right_start=alignment.right_start_frame,
            aligned_frames=alignment.aligned_frames,
            fps=fps,
            max_speed_mps=float(ball_fusion_settings["max_speed_mps"]),
            interpolate_max_gap=int(ball_fusion_settings["interpolate_max_gap_frames"]),
            fuse_agreeing_detections=bool(ball_fusion_settings["fuse_agreeing_detections"]),
            agree_tol_m=float(ball_fusion_settings["agreement_tolerance_m"]),
            field_spec=field_spec,
            max_projection_clamp_distance_m=float(ball_fusion_settings["max_projection_clamp_distance_m"]),
            right_frame_map=alignment.right_frames,
        )
        ball_camera_tracks = {"left": left_ball, "right": right_ball}
        ball_camera_tracks_raw = {"left": left_ball_raw, "right": right_ball_raw}
        ball_stats = {
            "reused_from": None,
            "weights_path": str(args.ball_weights),
            "model_name": ball_model_name,
            "config_path": str(ball_config_path),
            "left_ball_frames_detected": sum(1 for f in left_ball.get("frames", []) if f.get("ball_detected")),
            "right_ball_frames_detected": sum(1 for f in right_ball.get("frames", []) if f.get("ball_detected")),
            "fused_ball_frames_detected": sum(1 for f in ball_timeline if f.get("ball_detected")),
            "post_filter": post_filter_stats,
        }
        timings["ball_tracking"] = time.time() - t0
    elif getattr(args, "reuse_detections_from", None) and any(
        (args.reuse_detections_from / f"ball_tracks_left{suffix}.json").exists()
        and (args.reuse_detections_from / f"ball_tracks_right{suffix}.json").exists()
        for suffix in ("_raw", "")
    ):
        # No fresh ball run requested: re-fuse the reused bundle's per-camera
        # ball tracks (exact for the same videos + calibration). A bundle stitched
        # from match chunks carries only the raw tracks.
        t0 = time.time()
        reused_raw_left_path = args.reuse_detections_from / "ball_tracks_left_raw.json"
        reused_raw_right_path = args.reuse_detections_from / "ball_tracks_right_raw.json"
        if reused_raw_left_path.exists() and reused_raw_right_path.exists():
            reused_left_path = reused_raw_left_path
            reused_right_path = reused_raw_right_path
            post_filter_input_source = "reused_raw_audit"
        else:
            reused_left_path = args.reuse_detections_from / "ball_tracks_left.json"
            reused_right_path = args.reuse_detections_from / "ball_tracks_right.json"
            post_filter_input_source = "reused_legacy_canonical"
        with reused_left_path.open("r", encoding="utf-8") as f:
            left_ball_raw = json.load(f)
        with reused_right_path.open("r", encoding="utf-8") as f:
            right_ball_raw = json.load(f)
        left_ball_raw = annotate_ball_projection_metadata(
            left_ball_raw, left_h, field_spec, homography_for_frame=frame_homographies.get("left_camera")
        )
        right_ball_raw = annotate_ball_projection_metadata(
            right_ball_raw, right_h, field_spec, homography_for_frame=frame_homographies.get("right_camera")
        )
        left_ball, right_ball, post_filter_stats = _post_filter_ball_track_pair(
            left_raw=left_ball_raw,
            right_raw=right_ball_raw,
            output_dir=args.output_dir,
            input_source=post_filter_input_source,
            input_paths={"left": reused_left_path, "right": reused_right_path},
        )
        ball_timeline = fuse_ball_timelines(
            left_ball=left_ball,
            right_ball=right_ball,
            alignment_left_start=alignment.left_start_frame,
            alignment_right_start=alignment.right_start_frame,
            aligned_frames=alignment.aligned_frames,
            fps=fps,
            max_speed_mps=float(ball_fusion_settings["max_speed_mps"]),
            interpolate_max_gap=int(ball_fusion_settings["interpolate_max_gap_frames"]),
            fuse_agreeing_detections=bool(ball_fusion_settings["fuse_agreeing_detections"]),
            agree_tol_m=float(ball_fusion_settings["agreement_tolerance_m"]),
            field_spec=field_spec,
            max_projection_clamp_distance_m=float(ball_fusion_settings["max_projection_clamp_distance_m"]),
            right_frame_map=alignment.right_frames,
        )
        ball_camera_tracks = {"left": left_ball, "right": right_ball}
        ball_camera_tracks_raw = {"left": left_ball_raw, "right": right_ball_raw}
        ball_stats = {
            "reused_from": str(args.reuse_detections_from),
            "weights_path": None,
            "model_name": None,
            "config_path": None,
            "left_ball_frames_detected": sum(1 for f in left_ball.get("frames", []) if f.get("ball_detected")),
            "right_ball_frames_detected": sum(1 for f in right_ball.get("frames", []) if f.get("ball_detected")),
            "fused_ball_frames_detected": sum(1 for f in ball_timeline if f.get("ball_detected")),
            "post_filter": post_filter_stats,
        }
        timings["ball_tracking"] = time.time() - t0

    if ball_timeline is not None:
        t0 = time.time()
        ball_display_timeline, ball_display_stats = prepare_ball_timeline_for_display(
            ball_timeline,
            fps=fps,
            field_spec=field_spec,
            smoothing_passes=int(ball_display_settings["smoothing_passes"]),
            max_speed_mps=float(ball_display_settings["max_speed_mps"]),
            camera_switch_reset_speed_mps=float(ball_display_settings["camera_switch_reset_speed_mps"]),
            camera_disagreement_max_m=float(ball_display_settings["camera_disagreement_max_m"]),
            max_projection_clamp_distance_m=float(ball_display_settings["max_projection_clamp_distance_m"]),
            edge_score_min=float(ball_display_settings["edge_score_min"]),
        )
        ball_stats["fusion"] = dict(ball_fusion_settings)
        ball_stats["display"] = ball_display_stats
        timings["ball_display_stabilization"] = time.time() - t0

    # --- Team detection (optional) ---
    team_identification_result: Dict[str, Any] = {
        "status": "skipped_by_flag" if getattr(args, "skip_team_detection", False) else "skipped_no_team_seeds",
        "method": "seeded_team_prototypes_v1",
        "team_map": {},
        "analytics_team_map": {},
        "player_reports": {},
        "summary": {
            "core_player_count": 0,
            "filtered_extra_count": 0,
            "assigned_team_a_count": 0,
            "assigned_team_b_count": 0,
            "goalkeeper_count": 0,
            "non_player_count": 0,
            "low_confidence_assignment_count": 0,
            "mean_margin": None,
            "median_margin": None,
        },
        "warning_flags": ["team_identification_skipped_by_flag"]
        if getattr(args, "skip_team_detection", False)
        else ["team_identification_skipped_no_seeds"],
        "warnings": ["team_identification_skipped_by_flag"]
        if getattr(args, "skip_team_detection", False)
        else ["team_identification_skipped_no_seeds"],
        "team_seeds_path": str(args.team_seeds) if args.team_seeds is not None else None,
    }
    team_map: Dict[int, str] = {}
    analytics_team_map: Dict[int, str] = {}
    player_reports: Dict[int, Dict[str, Any]] = {}
    keeper_intervals: Dict[int, list] = {}
    practice_flags: Dict[int, Dict[str, Any]] = {}
    practice_session = getattr(args, "session_type", MATCH) == PRACTICE
    if practice_session:
        # No sides to seed: players are decided by presence and movement on the pitch.
        t0 = time.time()
        practice_flags = practice_core_players(player_metrics, polished_field_map_timeline)
        for row in player_metrics:
            flags = practice_flags.get(int(row["global_player_id"]), {})
            row["team_id"] = None
            row["team_assignment_source"] = "practice_session"
            row["team_assignment_margin"] = None
            row["is_core_player"] = bool(flags.get("is_core_player", False))
            row["practice_filtered_reason"] = flags.get("filtered_reason")
        team_identification_result.update(
            {
                "status": "not_applicable_practice_session",
                "method": "practice_presence_and_movement_v1",
                "warning_flags": [],
                "warnings": [],
            }
        )
        team_identification_result["summary"]["core_player_count"] = sum(
            1 for flags in practice_flags.values() if flags["is_core_player"]
        )
        team_identification_result["practice_core_players"] = {str(k): v for k, v in practice_flags.items()}
        timings["team_detection"] = time.time() - t0
    elif not getattr(args, "skip_team_detection", False):
        t0 = time.time()
        goalkeeper_schedule = compute_goalkeeper_schedule(
            field_map_timeline,
            float(field_spec.length_m),
            goal_zone_depth_m=float(settings["team_detection"]["goal_zone_depth_m"]),
            window_frames=int(settings["team_detection"]["goalkeeper_window_frames"]),
            min_window_dwell_ratio=float(settings["team_detection"]["goalkeeper_min_window_dwell_ratio"]),
            min_window_zone_frames=int(settings["team_detection"]["goalkeeper_min_window_zone_frames"]),
        )
        keeper_intervals = goalkeeper_schedule.get("intervals_by_gid") or {}
        team_identification_result = detect_teams(
            left_detections=left_detections,
            right_detections=right_detections,
            left_video=args.left_video,
            right_video=args.right_video,
            global_track_map=association["global_track_map"],
            team_seeds_path=args.team_seeds,
            player_metrics=player_metrics,
            polished_field_map_timeline=polished_field_map_timeline,
            config=settings["team_detection"],
            field_length_m=float(field_spec.length_m),
            full_field_map_timeline=field_map_timeline,
            goalkeeper_schedule=goalkeeper_schedule,
        )
        team_map = {
            int(gid): str(team_id)
            for gid, team_id in (team_identification_result.get("team_map") or {}).items()
            if team_id is not None
        }
        analytics_team_map = {
            int(gid): str(team_id)
            for gid, team_id in (team_identification_result.get("analytics_team_map") or {}).items()
            if team_id is not None
        }
        player_reports = {
            int(gid): report for gid, report in (team_identification_result.get("player_reports") or {}).items()
        }
        if player_reports:
            _apply_team_labels_to_detections(
                left_detections, player_reports, keeper_intervals, to_aligned=partial(alignment.aligned_index, "left")
            )
            _apply_team_labels_to_detections(
                right_detections, player_reports, keeper_intervals, to_aligned=partial(alignment.aligned_index, "right")
            )
            _apply_team_labels_to_global_timeline(association["timeline"], player_reports, keeper_intervals)
            _apply_team_labels_to_field_map_timeline(field_map_timeline, player_reports, keeper_intervals)
            _apply_team_labels_to_field_map_timeline(polished_field_map_timeline, player_reports, keeper_intervals)
        for row in player_metrics:
            gid = int(row["global_player_id"])
            report = player_reports.get(gid, {})
            row["team_id"] = report.get("team_id")
            row["team_assignment_source"] = report.get("assignment_source")
            row["team_assignment_margin"] = report.get("margin")
            row["is_core_player"] = report.get("is_core_player")
        timings["team_detection"] = time.time() - t0

    # --- Game analytics (possession, passes, touches) ---
    game_analytics_result = None
    if ball_timeline is not None:
        t0 = time.time()
        touches = None
        fallback_reason = None
        if getattr(args, "touch_detector", "classifier") == "classifier":
            if practice_session:
                fallback_reason = "practice_session"
            elif not analytics_team_map:
                fallback_reason = "no_team_labels"
            else:
                # The same positions as field_positions_timeline.json (team labels applied above), read once.
                # Split-off pieces of a player's track take their touch team here only (team_detection's
                # touch_team_min_observations; empty when off).
                touch_team_map = {
                    int(gid): str(team)
                    for gid, team in (team_identification_result.get("touch_team_map") or {}).items()
                    if team is not None
                }
                touches = detect_touches(
                    ball_timeline=ball_timeline,
                    position_frames=with_touch_teams(
                        field_positions_frames(
                            association["timeline"], allowed_projection_qualities={"exact", "degraded"}
                        ),
                        touch_team_map,
                    ),
                    n_frames=int(alignment.aligned_frames),
                    fps=fps,
                    field_size_m=(float(field_spec.length_m), float(field_spec.width_m)),
                    model=load_touch_model(),
                )
        game_analytics_result = compute_game_analytics(
            ball_timeline=ball_timeline,
            field_map_timeline=polished_field_map_timeline,
            team_map=analytics_team_map,
            fps=fps,
            proximity_m=getattr(args, "ball_proximity_m", 2.0),
            allowed_trust_states=polished_trust_states,
            touches=touches,
        )
        if fallback_reason is not None:
            game_analytics_result["quality"]["touch_model"]["fallback_reason"] = fallback_reason
        # Merge per-player analytics into player_metrics
        pa = game_analytics_result.get("player_analytics", {})
        for row in player_metrics:
            gid = int(row["global_player_id"])
            analytics = pa.get(gid, {})
            row["possession_time_s"] = analytics.get("possession_time_s", 0.0)
            row["possession_pct"] = analytics.get("possession_pct", 0.0)
            row["touches"] = analytics.get("touches", 0)
            row["passes_attempted"] = analytics.get("passes_attempted", 0)
            row["passes_completed"] = analytics.get("passes_completed", 0)
            row["pass_accuracy_pct"] = analytics.get("pass_accuracy_pct", 0.0)
            row["tackles_won"] = analytics.get("tackles_won", 0)
            row["tackles_lost"] = analytics.get("tackles_lost", 0)
        timings["game_analytics"] = time.time() - t0

    t0 = time.time()
    analytics_visuals_info = export_analytics_visuals(
        output_dir=args.output_dir,
        field_spec=field_spec,
        field_map_timeline=polished_field_map_timeline,
        player_metrics=player_metrics,
        game_analytics=game_analytics_result,
        ball_timeline=ball_timeline,
        analyzed_duration_s=(alignment.aligned_frames / fps if fps > 0 else None),
    )
    timings["analytics_visuals_export"] = time.time() - t0

    draw_videos = getattr(args, "videos", "all") != "none"
    t0 = time.time()
    overlay_path = args.output_dir / "global_overlay.mp4"
    if draw_videos:
        overlay_info = export_global_overlay(
            left_video=args.left_video,
            right_video=args.right_video,
            left_detections=left_detections,
            right_detections=right_detections,
            alignment=alignment,
            out_path=overlay_path,
            scale=settings["overlay_scale"],
        )
    else:
        overlay_info = {"path": None, "fps": fps, "frames": alignment.aligned_frames, "skipped": "--videos none"}
    timings["overlay_export"] = time.time() - t0

    t0 = time.time()
    field_map_overlay_path = args.output_dir / "field_map_overlay.mp4"
    # Rendered minimap: include degraded (lower-band) players so they do not flicker
    # in/out, and apply velocity-limited EMA smoothing so fusion source-switches and
    # two-camera disagreement do not produce visible 2-3 m jumps. Metrics are computed
    # from the raw polished timeline above, so analytics are unaffected.
    # Product render contract: a confirmed player never blinks out. Bridge
    # per-identity gaps (post-filter, pre-smoothing) so presence holds through
    # short detection/trust dropouts, then judge the result against the
    # production gates below.
    bridged_render_timeline, bridge_stats = bridge_field_map_timeline(
        filter_field_map_timeline(
            field_map_timeline,
            {PROJECTION_QUALITY_EXACT, PROJECTION_QUALITY_DEGRADED},
            allowed_trust_states=debug_trust_states,
        ),
        max_gap_frames=int(settings["field_map_bridge_max_gap_frames"]),
        fps=fps,
        max_bridge_speed_mps=float(settings["field_map_display_max_speed_mps"]),
    )
    render_field_map_timeline = smooth_field_map_timeline(
        bridged_render_timeline,
        fps=fps,
        max_speed_mps=float(settings["max_speed_mps"]),
        alpha=float(settings["field_map_display_smoothing_alpha"]),
        zero_lag=bool(settings["field_map_display_smoothing_zero_lag"]),
    )
    del bridged_render_timeline  # the whole match's timelines are gigabytes: drop each once used
    if player_reports:
        # Bridging copies the anchor observation wholesale. Reapply the
        # time-windowed goalkeeper role so a synthetic row cannot carry a stale
        # gold keeper label beyond its scheduled interval.
        _apply_team_labels_to_field_map_timeline(
            render_field_map_timeline,
            player_reports,
            keeper_intervals,
        )
    # Gates judge the product surface: outfield team players (or, in a practice, the confirmed
    # practice players). Refs, spectators and rotating keepers legitimately leave the pitch.
    if practice_session:
        product_identity_ids = [gid for gid, flags in practice_flags.items() if flags["is_core_player"]] or None
    else:
        product_identity_ids = [gid for gid, role in team_map.items() if role in (TEAM_A_ROLE, TEAM_B_ROLE)] or None
    production_readiness = compute_production_readiness(
        render_field_map_timeline,
        fps=fps,
        identity_filter=product_identity_ids,
        calibration_validated=bool(calibration_accuracy_validation.get("validated")),
        calibration_validation_status=str(calibration_accuracy_validation.get("status", "unvalidated")),
        # People step off and come back in a practice; ADR-0009 (approved 2026-10-11).
        continuity_gates=not practice_session,
    )
    if product_identity_ids:
        production_readiness["identity_filter"] = "practice_core_players" if practice_session else "team_players"
    else:
        production_readiness["identity_filter"] = "all_sustained_identities"
    field_map_debug_overlay_path = args.output_dir / "field_map_overlay_debug.mp4"
    review_combo_overlay_path = args.output_dir / "review_combo_overlay.mp4"
    if not draw_videos:
        field_map_info = {"path": None, "skipped": "--videos none"}
        field_map_debug_info = None
        review_combo_info = None
    else:
        field_map_info = export_field_map_overlay(
            field_map_timeline=render_field_map_timeline,
            field_spec=field_spec,
            out_path=field_map_overlay_path,
            fps=fps,
            trail_frames=int(settings["field_map_trail_frames"]),
            pixels_per_meter=float(settings["field_map_pixels_per_meter"]),
            ball_timeline=ball_display_timeline,
            allowed_projection_qualities={PROJECTION_QUALITY_EXACT, PROJECTION_QUALITY_DEGRADED},
            allowed_trust_states=debug_trust_states,
            display_hold_frames=int(settings["field_map_display_hold_frames"]),
            display_fade_frames=int(settings["field_map_display_fade_frames"]),
            display_max_speed_mps=float(settings["field_map_display_max_speed_mps"]),
            bridgeable_trust_states=debug_trust_states,
            pitch_style=str(settings["field_map_pitch_style"]),
            render_style=str(settings["field_map_render_style"]),
            ball_trail_frames=int(ball_display_settings["trail_frames"]),
            ball_display_max_speed_mps=float(ball_display_settings["max_speed_mps"]),
        )
        field_map_debug_info = export_field_map_overlay(
            field_map_timeline=field_map_timeline,
            field_spec=field_spec,
            out_path=field_map_debug_overlay_path,
            fps=fps,
            trail_frames=int(settings["field_map_trail_frames"]),
            pixels_per_meter=float(settings["field_map_pixels_per_meter"]),
            ball_timeline=ball_timeline,
            allowed_projection_qualities={PROJECTION_QUALITY_EXACT, PROJECTION_QUALITY_DEGRADED},
            allowed_trust_states=debug_trust_states,
            debug_annotations=True,
            display_hold_frames=0,
            display_fade_frames=0,
            pitch_style=str(settings["field_map_pitch_style"]),
            ball_trail_frames=int(settings["field_map_trail_frames"]),
            ball_display_max_speed_mps=float(ball_fusion_settings["max_speed_mps"]),
        )
        review_combo_info = None
        if bool(settings["review_combo_enabled"]):
            review_combo_info = export_review_combo_overlay(
                left_video=args.left_video,
                right_video=args.right_video,
                field_map_video=field_map_overlay_path,
                left_detections=left_detections,
                right_detections=right_detections,
                alignment=alignment,
                out_path=review_combo_overlay_path,
                output_width=int(settings["review_combo_width"]),
                top_row_height=int(settings["review_combo_top_row_height"]),
                minimap_height=int(settings["review_combo_minimap_height"]),
            )
    timings["field_map_export"] = time.time() - t0
    del render_field_map_timeline
    field_map_fusion_mode = FIELD_MAP_FUSION_MODE_DUAL_CAMERA_CONFIDENCE_WEIGHTED
    fusion_stats = compute_fusion_stats(field_map_timeline)
    polished_render_stats = compute_render_coverage_stats(polished_field_map_timeline)

    manifest = {
        "created_at_utc": now_utc_iso(),
        "fps": fps,
        "inputs": {
            "left_video": str(args.left_video),
            "right_video": str(args.right_video),
            "calibration_points": str(args.calibration_points),
            "field_spec": str(args.field_spec),
            "config": str(args.config),
            "camera_intrinsics": (
                str(projection_config.get("intrinsics_path"))
                if projection_config.get("intrinsics_path") is not None
                else None
            ),
            "undistort_mode": projection_mode,
            "fisheye_balance": projection_config.get("fisheye_balance"),
            "team_seeds": str(args.team_seeds) if args.team_seeds is not None else None,
            "right_offset_frames": int(args.right_offset_frames),
            "frame_times": str(frame_times_path) if frame_times_path is not None else None,
            "identity_mode": str(getattr(args, "identity_mode", "geometry")),
            "reuse_detections_from": (
                str(args.reuse_detections_from) if getattr(args, "reuse_detections_from", None) else None
            ),
        },
        "settings": settings,
        "runtime": {
            "cwd": str(Path.cwd()),
            "args": _args_snapshot(args),
            "source_revision": _source_revision(),
            "compute_profile": compute_profile.to_dict(),
            "cuda_peak_memory_gb": _cuda_peak_memory_gb(compute_profile),
        },
        "field": calibration["field"],
        "alignment": alignment.to_dict(),
        "counts": {
            "left_frames": len(left_detections.get("frames", [])),
            "right_frames": len(right_detections.get("frames", [])),
            "aligned_frames": alignment.aligned_frames,
            "global_player_ids": len(association["global_track_map"]),
            "player_metrics_rows": len(player_metrics),
        },
        "identity": association.get("identity_summary", {"mode": "geometry"}),
        "overlay": overlay_info,
        "field_map": {
            **field_map_info,
            "fusion_mode": field_map_fusion_mode,
            "render_projection_qualities": [PROJECTION_QUALITY_EXACT, PROJECTION_QUALITY_DEGRADED],
            "render_trust_states": list(FIELD_MAP_DEBUG_TRUST_STATES),
            "render_position_smoothing": {
                "enabled": True,
                "mode": "velocity_limited_ema",
                "max_speed_mps": float(settings["max_speed_mps"]),
            },
            "debug_overlay_projection_qualities": [PROJECTION_QUALITY_EXACT, PROJECTION_QUALITY_DEGRADED],
            "debug_overlay_trust_states": list(FIELD_MAP_DEBUG_TRUST_STATES),
            "polished_render_stats": polished_render_stats,
            "debug_render_stats": debug_render_stats,
            "active_player_filter": {
                "enabled": bool(settings["field_map_active_player_filter_enabled"]),
                "max_clamp_distance_m": float(settings["field_map_active_player_max_clamp_distance_m"]),
                "max_track_off_field_pct": float(settings["field_map_active_player_max_track_off_field_pct"]),
                "min_track_frames": int(settings["field_map_active_player_min_track_frames"]),
                "summary": active_player_filter_summary,
            },
            "debug_overlay": field_map_debug_info,
            "review_combo_overlay": review_combo_info,
            "render_style": str(settings["field_map_render_style"]),
            "bridge": bridge_stats,
        },
        "production_readiness": production_readiness,
        "fusion_stats": fusion_stats,
        "distance_quality": {
            # Names only that the hard-fail residual bound was not breached.
            # For bridged calibrations that residual is serialization
            # consistency, so this flag is not an accuracy claim -- read
            # calibration_accuracy_validation for that.
            "calibration_gate_passed": True,
            **build_calibration_trust_block(calibration_quality),
            "calibration_pose_check": calibration_pose_check,
            "left_rmse_m": left_rmse,
            "right_rmse_m": right_rmse,
            "rmse_threshold_m": rmse_threshold,
            **calibration_bridge_consistency,
            "player_projection_point_px": "bottom_center_px",
            "matched_point_count": int(calibration_quality.get("matched_point_count", 0)),
            "matched_cone_ids": calibration_quality.get("matched_cone_ids", []),
            "field_point_spread": calibration_quality.get("field_point_spread", {}),
            "quality_warnings": calibration_quality.get("warnings", []),
            "left_inliers": int(calibration["left_camera"].get("inliers", 0)),
            "right_inliers": int(calibration["right_camera"].get("inliers", 0)),
            "left_inlier_ratio": float(calibration["left_camera"].get("inlier_ratio", 0.0)),
            "right_inlier_ratio": float(calibration["right_camera"].get("inlier_ratio", 0.0)),
            "calibration_image_sizes_px": {
                "left_camera": calibration["left_camera"].get("image_size_px"),
                "right_camera": calibration["right_camera"].get("image_size_px"),
            },
            "runtime_video_sizes_px": {
                "left_camera": {
                    "width_px": int(left_detections.get("video_meta", {}).get("width", 0)),
                    "height_px": int(left_detections.get("video_meta", {}).get("height", 0)),
                },
                "right_camera": {
                    "width_px": int(right_detections.get("video_meta", {}).get("width", 0)),
                    "height_px": int(right_detections.get("video_meta", {}).get("height", 0)),
                },
            },
            "calibration_image_size_matches_runtime": {
                "left_camera": calibration["left_camera"].get("image_size_px")
                == {
                    "width_px": int(left_detections.get("video_meta", {}).get("width", 0)),
                    "height_px": int(left_detections.get("video_meta", {}).get("height", 0)),
                }
                if calibration["left_camera"].get("image_size_px")
                else None,
                "right_camera": calibration["right_camera"].get("image_size_px")
                == {
                    "width_px": int(right_detections.get("video_meta", {}).get("width", 0)),
                    "height_px": int(right_detections.get("video_meta", {}).get("height", 0)),
                }
                if calibration["right_camera"].get("image_size_px")
                else None,
            },
            "gap_fill_max_frames": int(settings["gap_fill_max_frames"]),
            "interpolated_points_total": int(distance_quality["interpolated_points_total"]),
            "segments_split_count": int(distance_quality["segments_split_count"]),
            "distance_clamp_events_total": int(distance_quality["distance_clamp_events_total"]),
            "analytics_projection_quality": "exact_only",
            "analytics_trust_states": list(FIELD_MAP_POLISHED_TRUST_STATES),
        },
        "timings_s": timings,
        "hardware": _hardware_info(),
    }
    if calibration_guidance_summary is not None:
        manifest["distance_quality"]["guidance_validation"] = calibration_guidance_summary
    manifest["projection_support"] = summarize_projection_support(
        {"left": left_detections, "right": right_detections},
        field_spec=field_spec,
    )
    if practice_session and product_identity_ids:
        # The publish gate grades the positions that get published: the confirmed players,
        # not spectators standing by the sideline (ADR-0009).
        confirmed_support = summarize_projection_support(
            {"left": left_detections, "right": right_detections},
            field_spec=field_spec,
            identity_filter=product_identity_ids,
        )
        manifest["projection_support_confirmed_players"] = {
            key: confirmed_support[key]
            for key in (
                "exact_pct",
                "degraded_pct",
                "unsupported_pct",
                "total_person_tracks",
                "off_pitch_excluded_count",
            )
        }
    manifest["projection_support"]["undistort_mode"] = projection_mode
    manifest["projection_support"]["projection_mode"] = next(
        (
            value
            for value in [
                (projection_support_reference.get("left_camera") or {}).get("coordinate_space"),
                (projection_support_reference.get("right_camera") or {}).get("coordinate_space"),
            ]
            if value is not None
        ),
        "raw_image_space",
    )
    manifest["projection_support"]["declared_calibration_projection_mode"] = projection_config.get(
        "declared_calibration_projection_mode"
    )
    manifest["projection_support"]["camera_intrinsics_path"] = (
        str(projection_config.get("intrinsics_path")) if projection_config.get("intrinsics_path") is not None else None
    )
    manifest["projection_support"]["support_reference_coordinate_space"] = {
        "left_camera": (projection_support_reference.get("left_camera") or {}).get("coordinate_space"),
        "right_camera": (projection_support_reference.get("right_camera") or {}).get("coordinate_space"),
    }
    manifest["team_identification"] = {
        "status": str(team_identification_result.get("status", "unknown")),
        "method": str(team_identification_result.get("method", "unknown")),
        "seed_path": team_identification_result.get("team_seeds_path"),
        "seed_counts": dict((team_identification_result.get("summary") or {}).get("seed_counts") or {}),
        "core_player_count": int((team_identification_result.get("summary") or {}).get("core_player_count", 0)),
        "filtered_extra_count": int((team_identification_result.get("summary") or {}).get("filtered_extra_count", 0)),
        "assigned_team_a_count": int((team_identification_result.get("summary") or {}).get("assigned_team_a_count", 0)),
        "assigned_team_b_count": int((team_identification_result.get("summary") or {}).get("assigned_team_b_count", 0)),
        "goalkeeper_count": int((team_identification_result.get("summary") or {}).get("goalkeeper_count", 0)),
        "goalkeeper_identity_count": int(
            (team_identification_result.get("summary") or {}).get("goalkeeper_identity_count", 0)
        ),
        "scheduled_goalkeeper_identity_count": int(
            (team_identification_result.get("summary") or {}).get("scheduled_goalkeeper_identity_count", 0)
        ),
        "active_goalkeeper_slot_count_max": int(
            (team_identification_result.get("summary") or {}).get("active_goalkeeper_slot_count_max", 0)
        ),
        "active_goalkeeper_identity_count_max": int(
            (team_identification_result.get("summary") or {}).get("active_goalkeeper_identity_count_max", 0)
        ),
        "non_player_count": int((team_identification_result.get("summary") or {}).get("non_player_count", 0)),
        "low_confidence_assignment_count": int(
            (team_identification_result.get("summary") or {}).get("low_confidence_assignment_count", 0)
        ),
        "unassigned_low_margin_count": int(
            (team_identification_result.get("summary") or {}).get("unassigned_low_margin_count", 0)
        ),
        "auto_goalkeeper_count": int((team_identification_result.get("summary") or {}).get("auto_goalkeeper_count", 0)),
        "mean_margin": (team_identification_result.get("summary") or {}).get("mean_margin"),
        "median_margin": (team_identification_result.get("summary") or {}).get("median_margin"),
        "holdout_accuracy": (team_identification_result.get("summary") or {}).get("holdout_accuracy"),
        "warning_flags": list(team_identification_result.get("warning_flags") or []),
    }

    # Add ball and analytics data to manifest
    if ball_timeline is not None:
        manifest["ball_tracking"] = ball_stats
    if game_analytics_result is not None:
        manifest["game_analytics_summary"] = game_analytics_result.get("summary", {})
        manifest["team_stats"] = game_analytics_result.get("team_stats", {})
        manifest["analytics_quality"] = game_analytics_result.get("quality", {})
    manifest["analytics_visuals"] = analytics_visuals_info
    if team_map:
        manifest["counts"]["teams_detected"] = int(
            sum(
                1
                for key in ("assigned_team_a_count", "assigned_team_b_count")
                if int(manifest["team_identification"].get(key, 0)) > 0
            )
        )
    manifest["bundle_quality"] = _assess_bundle_quality(
        fusion_stats=fusion_stats,
        polished_render_stats=polished_render_stats,
        projection_support=manifest["projection_support"],
        analytics_quality=game_analytics_result.get("quality", {}) if game_analytics_result else None,
    )

    # The consumer-facing report is part of every run: the same gate policy
    # that curates the operator preview decides what any user surface may show.
    t0 = time.time()
    post_game_report = build_post_game_report(
        run_manifest=manifest,
        player_metrics=player_metrics,
        game_analytics=game_analytics_result,
        analytics_visuals_manifest=analytics_visuals_info,
    )
    post_game_report_path = args.output_dir / "post_game_report.json"
    timings["post_game_report"] = time.time() - t0
    manifest["post_game_report"] = {
        "path": post_game_report_path.name,
        "schema_version": post_game_report["schema_version"],
        "gate_policy_version": post_game_report["gate_policy_version"],
        "status": post_game_report["data_quality"]["status"],
    }

    export_output_bundle(
        output_dir=args.output_dir,
        left_detections=left_detections,
        right_detections=right_detections,
        global_track_map=association["global_track_map"],
        global_timeline=association["timeline"],
        player_metrics=player_metrics,
        field_map_timeline=field_map_timeline,
        field_map_timeline_polished=polished_field_map_timeline,
        field_map_overlay_path=field_map_overlay_path if draw_videos else None,
        field_map_overlay_debug_path=field_map_debug_overlay_path if draw_videos else None,
        review_combo_overlay_path=review_combo_overlay_path if review_combo_info is not None else None,
        global_overlay_drawn=draw_videos,
        manifest=manifest,
        ball_timeline=ball_timeline,
        ball_display_timeline=ball_display_timeline,
        ball_camera_tracks=ball_camera_tracks,
        ball_camera_tracks_raw=ball_camera_tracks_raw,
        game_analytics=game_analytics_result,
        analytics_visuals=analytics_visuals_info,
        post_game_report=post_game_report,
        team_identification=team_identification_result
        if str(team_identification_result.get("status")) == "ok"
        else None,
        field_positions_camera_filter=None,
        field_positions_allowed_projection_qualities={"exact", "degraded"},
    )

    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    manifest = run_pipeline(args)
    print(json.dumps({"status": "ok", "output_dir": str(args.output_dir), "counts": manifest["counts"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
