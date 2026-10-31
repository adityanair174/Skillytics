"""Rerun seeded team identification on an existing run_game output bundle.

Reuses the completed detection/association/ball artifacts so the multi-hour
detector stages are not repeated. Applies team labels to timelines and
metrics, recomputes game analytics with the analytics team map, re-renders
the minimap / debug minimap / review combo with team colors, and rewrites
the bundle + manifest through the canonical exporter.

Usage:
    python scripts/rerun_team_identification.py \
        --run output/<bundle_dir> --team-seeds <seeds.json>
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "product_pipeline" / "src"))

from product_pipeline.analytics_visuals import export_analytics_visuals
from product_pipeline.ball_tracking import prepare_ball_timeline_for_display
from product_pipeline.calibrate_field import (
    build_calibration_trust_block,
    load_calibration_points_payload,
    load_field_spec,
    solve_field_calibration_payload,
)
from product_pipeline.calibration_pose_check import apply_pose_check, file_sha256, projected_calibration_file
from product_pipeline.field_map_export import (
    bridge_field_map_timeline,
    compute_production_readiness,
    export_field_map_overlay,
    filter_field_map_timeline,
    smooth_field_map_timeline,
)
from product_pipeline.game_analytics import compute_game_analytics
from product_pipeline.goalkeeper_schedule import compute_goalkeeper_schedule
from product_pipeline.io_models import AlignmentPlan
from product_pipeline.overlay_export import export_review_combo_overlay
from product_pipeline.pipeline_constants import (
    FIELD_MAP_DEBUG_TRUST_STATES,
    FIELD_MAP_POLISHED_TRUST_STATES,
    PROJECTION_QUALITY_DEGRADED,
    PROJECTION_QUALITY_EXACT,
)
from product_pipeline.post_game_report import build_post_game_report
from product_pipeline.report_export import export_output_bundle, mark_output_bundle_updating
from product_pipeline.run_game import (
    _apply_team_labels_to_detections,
    _apply_team_labels_to_field_map_timeline,
    _apply_team_labels_to_global_timeline,
    _source_revision,
)
from product_pipeline.team_detection import detect_teams


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_global_track_map(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            parsed: Dict[str, Any] = {}
            for key, value in row.items():
                value = (value or "").strip()
                if value == "":
                    parsed[key] = None
                elif key in {"global_player_id", "left_track_id", "right_track_id", "left_frames", "right_frames", "match_count"}:
                    parsed[key] = int(float(value))
                elif key == "median_distance_m":
                    parsed[key] = float(value)
                else:
                    parsed[key] = value
            rows.append(parsed)
    return rows


def _resolve_ball_display_settings(settings: Dict[str, Any]) -> Dict[str, Any]:
    cfg = settings.get("ball_display")
    cfg = cfg if isinstance(cfg, dict) else {}
    return {
        "trail_frames": int(cfg.get("trail_frames", 15)),
        "smoothing_passes": int(cfg.get("smoothing_passes", 2)),
        "max_speed_mps": float(cfg.get("max_speed_mps", 35.0)),
        "camera_switch_reset_speed_mps": float(
            cfg.get("camera_switch_reset_speed_mps", 20.0)
        ),
        "camera_disagreement_max_m": float(
            cfg.get("camera_disagreement_max_m", 1.5)
        ),
        "max_projection_clamp_distance_m": float(
            cfg.get("max_projection_clamp_distance_m", 0.75)
        ),
        "edge_score_min": float(cfg.get("edge_score_min", 0.5)),
    }


def _resolve_repo_path(reference: str) -> Path:
    """Resolve a manifest path against the repo, not the process CWD.

    Legacy manifests store repo-relative calibration paths. Resolving those
    against whatever directory the rerun happens to be launched from would
    silently miss the file and downgrade the run to unvalidated.
    """
    candidate = Path(reference)
    if candidate.is_absolute():
        return candidate
    if candidate.exists():
        return candidate
    return REPO_ROOT / candidate


def _reevaluate_calibration_validation(manifest: dict, run_dir: Path | None = None) -> dict:
    """Re-derive the calibration accuracy verdict from the calibration source.

    Rerunning team identification changes which identities are scored, not the
    calibration those identities are projected through -- so the verdict must
    not be recomputed from defaults, which would silently downgrade a validated
    run. Neither is the manifest's stored verdict trusted: it was written by an
    older policy and copying it would let a stale ``validated: true`` survive a
    rule change. The evidence is re-read and re-judged under current rules.
    """
    unvalidated = {
        "calibration_gate_semantics": "unknown",
        "calibration_accuracy_validation": {
            "status": "unvalidated",
            "reason": "Calibration evidence could not be re-read during the team-identification rerun.",
            "validated": False,
            "residual_semantics": "unknown",
        },
        "calibration_evidence": {},
        "calibration_field_geometry": {},
    }
    inputs = manifest.get("inputs") or {}
    calibration_path = inputs.get("calibration_points")
    field_spec_ref = inputs.get("field_spec")
    if not calibration_path or not field_spec_ref:
        return unvalidated
    try:
        # Held-out evidence counts only with the run's own passing pose check
        # for the exact file it projected with (the given one, or the corrected
        # game calibration it wrote); the rerun has the same videos, so it
        # reuses that check.
        pose_check = (manifest.get("distance_quality") or {}).get("calibration_pose_check")
        calibration_file = projected_calibration_file(pose_check, _resolve_repo_path(str(calibration_path)), run_dir)
        payload = load_calibration_points_payload(calibration_file)
        field_spec = load_field_spec(_resolve_repo_path(str(field_spec_ref)))
        payload = apply_pose_check(payload, pose_check, file_sha256(calibration_file))
        # One canonical solve produces the verdict, the evidence, and the field
        # geometry together, exactly as a fresh run does.
        solve = solve_field_calibration_payload(payload, field_spec)
        return {**build_calibration_trust_block(solve.get("quality") or {}), "calibration_pose_check": pose_check}
    except (OSError, ValueError, KeyError):
        # An unreadable or malformed source cannot support a claim.
        return unvalidated


def _load_or_prepare_ball_display_timeline(
    *,
    run_dir: Path,
    ball_timeline: List[Dict[str, Any]],
    fps: float,
    field_spec: Any,
    settings: Dict[str, Any],
) -> tuple[List[Dict[str, Any]], Dict[str, Any] | None, str]:
    display_path = run_dir / "ball_timeline_display.json"
    if display_path.exists():
        payload = _load_json(display_path)
        timeline = payload if isinstance(payload, list) else payload.get("frames", [])
        return list(timeline), None, "saved_display_timeline"

    display_settings = _resolve_ball_display_settings(settings)
    timeline, stats = prepare_ball_timeline_for_display(
        ball_timeline,
        fps=fps,
        field_spec=field_spec,
        smoothing_passes=int(display_settings["smoothing_passes"]),
        max_speed_mps=float(display_settings["max_speed_mps"]),
        camera_switch_reset_speed_mps=float(
            display_settings["camera_switch_reset_speed_mps"]
        ),
        camera_disagreement_max_m=float(
            display_settings["camera_disagreement_max_m"]
        ),
        max_projection_clamp_distance_m=float(
            display_settings["max_projection_clamp_distance_m"]
        ),
        edge_score_min=float(display_settings["edge_score_min"]),
    )
    return timeline, stats, "derived_from_raw_timeline"


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Existing run_game output directory.")
    parser.add_argument("--team-seeds", type=Path, required=True, help="Seed JSON for Team A / Team B identification.")
    args = parser.parse_args(argv)

    run_dir: Path = args.run
    manifest = _load_json(run_dir / "run_manifest.json")
    settings = manifest["settings"]
    inputs = manifest["inputs"]

    left_video = Path(inputs["left_video"])
    right_video = Path(inputs["right_video"])
    for path in (left_video, right_video, args.team_seeds):
        if not path.exists():
            raise FileNotFoundError(f"Missing input: {path}")

    left_detections = _load_json(run_dir / "detections_left_tracks.json")
    right_detections = _load_json(run_dir / "detections_right_tracks.json")
    global_track_map = _load_global_track_map(run_dir / "global_track_map.csv")
    global_timeline = _load_json(run_dir / "global_tracks_timeline.json")
    player_metrics = _load_json(run_dir / "player_metrics.json")
    field_map_timeline = _load_json(run_dir / "field_map_timeline.json")
    polished_field_map_timeline = _load_json(run_dir / "field_map_timeline_polished.json")
    ball_timeline = _load_json(run_dir / "ball_timeline.json")
    ball_camera_tracks = {
        "left": _load_json(run_dir / "ball_tracks_left.json"),
        "right": _load_json(run_dir / "ball_tracks_right.json"),
    }
    field_spec = load_field_spec(Path(inputs["field_spec"]))
    fps = float(manifest["overlay"]["fps"])
    ball_display_settings = _resolve_ball_display_settings(settings)
    ball_display_timeline, derived_display_stats, ball_display_source = (
        _load_or_prepare_ball_display_timeline(
            run_dir=run_dir,
            ball_timeline=ball_timeline,
            fps=fps,
            field_spec=field_spec,
            settings=settings,
        )
    )
    if derived_display_stats is not None:
        manifest.setdefault("ball_tracking", {})["display"] = derived_display_stats
    manifest.setdefault("ball_tracking", {})["display_timeline_source"] = (
        ball_display_source
    )

    team_cfg = settings["team_detection"]
    goalkeeper_schedule = compute_goalkeeper_schedule(
        field_map_timeline,
        float(field_spec.length_m),
        goal_zone_depth_m=float(team_cfg["goal_zone_depth_m"]),
        window_frames=int(team_cfg.get("goalkeeper_window_frames", 150)),
        min_window_dwell_ratio=float(team_cfg.get("goalkeeper_min_window_dwell_ratio", 0.4)),
        min_window_zone_frames=int(team_cfg.get("goalkeeper_min_window_zone_frames", 30)),
    )
    keeper_intervals = goalkeeper_schedule.get("intervals_by_gid") or {}

    result = detect_teams(
        left_detections=left_detections,
        right_detections=right_detections,
        left_video=left_video,
        right_video=right_video,
        global_track_map=global_track_map,
        team_seeds_path=args.team_seeds,
        player_metrics=player_metrics,
        polished_field_map_timeline=polished_field_map_timeline,
        config=settings["team_detection"],
        field_length_m=float(field_spec.length_m),
        full_field_map_timeline=field_map_timeline,
        goalkeeper_schedule=goalkeeper_schedule,
    )
    if str(result.get("status")) != "ok":
        print(json.dumps({"status": result.get("status"), "warnings": result.get("warnings")}, indent=2))
        return 1

    analytics_team_map = {
        int(gid): str(team_id)
        for gid, team_id in (result.get("analytics_team_map") or {}).items()
        if team_id is not None
    }
    player_reports = {int(gid): report for gid, report in (result.get("player_reports") or {}).items()}

    alignment_info = manifest.get("alignment", {})
    _apply_team_labels_to_detections(
        left_detections, player_reports, keeper_intervals, int(alignment_info.get("left_start_frame", 0))
    )
    _apply_team_labels_to_detections(
        right_detections, player_reports, keeper_intervals, int(alignment_info.get("right_start_frame", 0))
    )
    _apply_team_labels_to_global_timeline(global_timeline, player_reports, keeper_intervals)
    _apply_team_labels_to_field_map_timeline(field_map_timeline, player_reports, keeper_intervals)
    _apply_team_labels_to_field_map_timeline(polished_field_map_timeline, player_reports, keeper_intervals)
    for row in player_metrics:
        gid = int(row["global_player_id"])
        report = player_reports.get(gid, {})
        row["team_id"] = report.get("team_id")
        row["team_assignment_source"] = report.get("assignment_source")
        row["team_assignment_margin"] = report.get("margin")
        row["is_core_player"] = report.get("is_core_player")

    game_analytics_result = compute_game_analytics(
        ball_timeline=ball_timeline,
        field_map_timeline=polished_field_map_timeline,
        team_map=analytics_team_map,
        fps=fps,
        proximity_m=float(manifest["runtime"]["args"].get("ball_proximity_m", 2.0)),
        allowed_trust_states=FIELD_MAP_POLISHED_TRUST_STATES,
    )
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

    # Team labels and analytics changed above — the visuals package must be
    # rebuilt or its heatmaps silently keep the previous seeds' assignments.
    analytics_visuals_info = export_analytics_visuals(
        output_dir=run_dir,
        field_spec=field_spec,
        field_map_timeline=polished_field_map_timeline,
        player_metrics=player_metrics,
        game_analytics=game_analytics_result,
        ball_timeline=ball_timeline,
    )

    field_map_overlay_path = run_dir / "field_map_overlay.mp4"
    bridged_render_timeline, bridge_stats = bridge_field_map_timeline(
        filter_field_map_timeline(
            field_map_timeline,
            {PROJECTION_QUALITY_EXACT, PROJECTION_QUALITY_DEGRADED},
            allowed_trust_states=FIELD_MAP_DEBUG_TRUST_STATES,
        ),
        max_gap_frames=int(settings.get("field_map_bridge_max_gap_frames", 150)),
        fps=fps,
        max_bridge_speed_mps=float(settings["field_map_display_max_speed_mps"]),
    )
    render_field_map_timeline = smooth_field_map_timeline(
        bridged_render_timeline,
        fps=fps,
        max_speed_mps=float(settings["max_speed_mps"]),
        alpha=float(settings.get("field_map_display_smoothing_alpha", 0.2)),
        zero_lag=bool(settings.get("field_map_display_smoothing_zero_lag", True)),
    )
    product_identity_ids = [
        int(gid) for gid, role in (result.get("team_map") or {}).items() if role in ("team_a", "team_b")
    ] or None
    calibration_trust = _reevaluate_calibration_validation(manifest, run_dir)
    calibration_validation = calibration_trust["calibration_accuracy_validation"]
    production_readiness = compute_production_readiness(
        render_field_map_timeline,
        fps=fps,
        identity_filter=product_identity_ids,
        calibration_validated=calibration_validation.get("validated") is True,
        calibration_validation_status=str(calibration_validation.get("status", "unvalidated")),
    )
    production_readiness["identity_filter"] = (
        "team_players" if product_identity_ids else "all_sustained_identities"
    )
    field_map_info = export_field_map_overlay(
        field_map_timeline=render_field_map_timeline,
        field_spec=field_spec,
        out_path=field_map_overlay_path,
        fps=fps,
        trail_frames=int(settings["field_map_trail_frames"]),
        pixels_per_meter=float(settings["field_map_pixels_per_meter"]),
        ball_timeline=ball_display_timeline,
        allowed_projection_qualities={PROJECTION_QUALITY_EXACT, PROJECTION_QUALITY_DEGRADED},
        allowed_trust_states=FIELD_MAP_DEBUG_TRUST_STATES,
        display_hold_frames=int(settings["field_map_display_hold_frames"]),
        display_fade_frames=int(settings["field_map_display_fade_frames"]),
        display_max_speed_mps=float(settings["field_map_display_max_speed_mps"]),
        bridgeable_trust_states=FIELD_MAP_DEBUG_TRUST_STATES,
        pitch_style=str(settings["field_map_pitch_style"]),
        render_style=str(settings.get("field_map_render_style", "product")),
        ball_trail_frames=int(ball_display_settings["trail_frames"]),
        ball_display_max_speed_mps=float(ball_display_settings["max_speed_mps"]),
    )
    field_map_debug_overlay_path = run_dir / "field_map_overlay_debug.mp4"
    field_map_debug_info = export_field_map_overlay(
        field_map_timeline=field_map_timeline,
        field_spec=field_spec,
        out_path=field_map_debug_overlay_path,
        fps=fps,
        trail_frames=int(settings["field_map_trail_frames"]),
        pixels_per_meter=float(settings["field_map_pixels_per_meter"]),
        ball_timeline=ball_timeline,
        allowed_projection_qualities={PROJECTION_QUALITY_EXACT, PROJECTION_QUALITY_DEGRADED},
        allowed_trust_states=FIELD_MAP_DEBUG_TRUST_STATES,
        debug_annotations=True,
        display_hold_frames=0,
        display_fade_frames=0,
        pitch_style=str(settings["field_map_pitch_style"]),
        ball_trail_frames=int(settings["field_map_trail_frames"]),
        ball_display_max_speed_mps=float(
            (settings.get("ball_fusion") or {}).get("max_speed_mps", 35.0)
        ),
    )
    review_combo_overlay_path = run_dir / "review_combo_overlay.mp4"
    review_combo_info = None
    if bool(settings.get("review_combo_enabled", True)):
        review_combo_info = export_review_combo_overlay(
            left_video=left_video,
            right_video=right_video,
            field_map_video=field_map_overlay_path,
            left_detections=left_detections,
            right_detections=right_detections,
            alignment=AlignmentPlan(**manifest["alignment"]),
            out_path=review_combo_overlay_path,
            output_width=int(settings["review_combo_width"]),
            top_row_height=int(settings["review_combo_top_row_height"]),
            minimap_height=int(settings["review_combo_minimap_height"]),
        )

    summary = result.get("summary") or {}
    manifest["inputs"]["team_seeds"] = str(args.team_seeds)
    manifest["runtime"]["args"]["team_seeds"] = str(args.team_seeds)
    manifest["team_identification"] = {
        "status": str(result.get("status", "unknown")),
        "method": str(result.get("method", "unknown")),
        "seed_path": result.get("team_seeds_path"),
        "seed_counts": dict(summary.get("seed_counts") or {}),
        "core_player_count": int(summary.get("core_player_count", 0)),
        "filtered_extra_count": int(summary.get("filtered_extra_count", 0)),
        "assigned_team_a_count": int(summary.get("assigned_team_a_count", 0)),
        "assigned_team_b_count": int(summary.get("assigned_team_b_count", 0)),
        "goalkeeper_count": int(summary.get("goalkeeper_count", 0)),
        "goalkeeper_identity_count": int(summary.get("goalkeeper_identity_count", 0)),
        "scheduled_goalkeeper_identity_count": int(summary.get("scheduled_goalkeeper_identity_count", 0)),
        "active_goalkeeper_slot_count_max": int(summary.get("active_goalkeeper_slot_count_max", 0)),
        "active_goalkeeper_identity_count_max": int(summary.get("active_goalkeeper_identity_count_max", 0)),
        "non_player_count": int(summary.get("non_player_count", 0)),
        "low_confidence_assignment_count": int(summary.get("low_confidence_assignment_count", 0)),
        "unassigned_low_margin_count": int(summary.get("unassigned_low_margin_count", 0)),
        "auto_goalkeeper_count": int(summary.get("auto_goalkeeper_count", 0)),
        "mean_margin": summary.get("mean_margin"),
        "median_margin": summary.get("median_margin"),
        "holdout_accuracy": summary.get("holdout_accuracy"),
        "warning_flags": list(result.get("warning_flags") or []),
    }
    manifest["counts"]["teams_detected"] = int(
        sum(
            1
            for key in ("assigned_team_a_count", "assigned_team_b_count")
            if int(manifest["team_identification"].get(key, 0)) > 0
        )
    )
    manifest["field_map"].update(field_map_info)
    manifest["field_map"]["debug_overlay"] = field_map_debug_info
    manifest["field_map"]["review_combo_overlay"] = review_combo_info
    manifest["field_map"]["render_style"] = str(settings.get("field_map_render_style", "product"))
    manifest["field_map"]["bridge"] = bridge_stats
    manifest["production_readiness"] = production_readiness
    # Every trust consumer must be regenerated from the same verdict. Updating
    # readiness alone would leave distance_quality asserting an older accuracy
    # status and an already-written post_game_report.json still publishable.
    manifest.setdefault("distance_quality", {}).update(calibration_trust)
    manifest["game_analytics_summary"] = game_analytics_result.get("summary", {})
    manifest["team_stats"] = game_analytics_result.get("team_stats", {})
    manifest["analytics_quality"] = game_analytics_result.get("quality", {})
    manifest["analytics_visuals"] = analytics_visuals_info
    manifest.setdefault("runtime", {}).setdefault("postprocessing_revisions", {})[
        "team_identification_rerun"
    ] = _source_revision()

    # Rebuild the consumer contract from the updated manifest. Leaving the
    # previous post_game_report.json in place would keep an older, possibly
    # publishable verdict on disk alongside a manifest that now withholds.
    regenerated_report = build_post_game_report(
        manifest,
        player_metrics,
        game_analytics_result,
        analytics_visuals_info,
    )
    report_path = run_dir / "post_game_report.json"
    manifest["post_game_report"] = {
        "path": report_path.name,
        "schema_version": regenerated_report["schema_version"],
        "gate_policy_version": regenerated_report["gate_policy_version"],
        "status": regenerated_report["data_quality"]["status"],
    }

    # Deny customer publication before replacing an existing report/manifest
    # pair. If a later export step fails, the persisted manifest remains
    # operator-only instead of authorizing a partially updated bundle.
    mark_output_bundle_updating(run_dir, manifest)

    export_output_bundle(
        output_dir=run_dir,
        left_detections=left_detections,
        right_detections=right_detections,
        global_track_map=global_track_map,
        global_timeline=global_timeline,
        player_metrics=player_metrics,
        field_map_timeline=field_map_timeline,
        field_map_timeline_polished=polished_field_map_timeline,
        field_map_overlay_path=field_map_overlay_path,
        field_map_overlay_debug_path=field_map_debug_overlay_path,
        review_combo_overlay_path=review_combo_overlay_path if review_combo_info is not None else None,
        manifest=manifest,
        ball_timeline=ball_timeline,
        ball_display_timeline=ball_display_timeline,
        ball_camera_tracks=ball_camera_tracks,
        game_analytics=game_analytics_result,
        analytics_visuals=analytics_visuals_info,
        post_game_report=regenerated_report,
        team_identification=result,
        field_positions_camera_filter=None,
        field_positions_allowed_projection_qualities={"exact", "degraded"},
    )

    print(
        json.dumps(
            {
                "status": "ok",
                "team_identification": manifest["team_identification"],
                "team_stats": manifest["team_stats"],
            },
            indent=2,
            default=str,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
