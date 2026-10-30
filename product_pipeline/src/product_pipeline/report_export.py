from __future__ import annotations

import csv
import io
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List

from .artifact_access import (
    ARTIFACT_ACCESS_DEFAULT_SCOPE,
    ARTIFACT_ACCESS_POLICY_VERSION,
    CUSTOMER_SAFE_OUTPUT_KEYS,
    build_operator_only_artifact_access,
)

REQUIRED_OUTPUTS = [
    "player_metrics.csv",
    "player_metrics.json",
    "global_track_map.csv",
    "global_tracks_timeline.json",
    "field_positions_timeline.json",
    "detections_left_tracks.json",
    "detections_right_tracks.json",
    "global_overlay.mp4",
    "run_manifest.json",
]


def _write_chunks_atomic(path: Path, chunks: Iterable[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            pending: List[str] = []
            size = 0
            for chunk in chunks:
                pending.append(chunk)
                size += len(chunk)
                if size >= 1 << 20:  # write about a megabyte at a time
                    handle.write("".join(pending))
                    pending.clear()
                    size = 0
            handle.write("".join(pending))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _write_text_atomic(path: Path, text: str) -> None:
    _write_chunks_atomic(path, (text,))


def _write_json(path: Path, data: Any) -> None:
    # The same text as json.dumps(data, indent=2), written as it is encoded: dumps keeps every piece
    # of the text in a list until it joins them, four to five times the file's size in memory (the
    # 1.4 GB global timeline of a 24-min match took the finish job from 10.8 to 16.2 GB).
    _write_chunks_atomic(path, json.JSONEncoder(indent=2).iterencode(data))


def _framed_json_chunks(head: Dict[str, Any], frames: Iterable[Any]) -> Iterable[str]:
    """The text of json.dumps({**head, "frames": list(frames)}, indent=2), one frame at a time, so the
    frames need never all exist at once. Exact: an encoded value's only newlines are its layout's
    (strings escape theirs), so a value nested n levels deep is its own text indented by 2n spaces."""
    encoder = json.JSONEncoder(indent=2)
    yield "{"
    for key, value in head.items():
        yield f"\n  {encoder.encode(str(key))}: " + encoder.encode(value).replace("\n", "\n  ") + ","
    yield '\n  "frames": '
    opened = False
    for frame in frames:
        yield ("," if opened else "[") + "\n    " + encoder.encode(frame).replace("\n", "\n    ")
        opened = True
    yield "\n  ]\n}" if opened else "[]\n}"


def _write_csv(path: Path, rows: List[Dict[str, Any]], fieldnames: List[str]) -> None:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fieldnames)
    writer.writeheader()
    for row in rows:
        writer.writerow({k: row.get(k) for k in fieldnames})
    _write_text_atomic(path, buffer.getvalue())


def _build_artifact_access(
    outputs: Dict[str, str],
    post_game_report: Dict[str, Any] | None,
) -> Dict[str, Any]:
    report_scope = (post_game_report or {}).get("report_scope") or {}
    sharing_allowed = report_scope.get("sharing_allowed") is True
    reason_codes = [str(code) for code in report_scope.get("reason_codes") or [] if str(code)]
    if post_game_report is None:
        reason_codes = ["post_game_report_unavailable"]

    if not sharing_allowed:
        return build_operator_only_artifact_access(outputs, reason_codes)

    return {
        "policy_version": ARTIFACT_ACCESS_POLICY_VERSION,
        "default_scope": ARTIFACT_ACCESS_DEFAULT_SCOPE,
        "operator_artifacts": dict(outputs),
        "customer_artifacts": {key: outputs[key] for key in CUSTOMER_SAFE_OUTPUT_KEYS if key in outputs},
        "sharing_allowed": True,
        "reason_codes": reason_codes,
    }


def mark_output_bundle_updating(output_dir: Path, manifest: Dict[str, Any]) -> None:
    """Publish a deny-first marker before rewriting an existing bundle."""
    outputs = manifest.get("outputs")
    operator_outputs = outputs if isinstance(outputs, dict) else {}
    manifest["artifact_access"] = build_operator_only_artifact_access(
        operator_outputs,
        ["bundle_update_in_progress"],
    )
    _write_json(output_dir / "run_manifest.json", manifest)


def _build_field_positions_timeline(
    global_timeline: Dict[str, Any],
    camera_filter: str | None = None,
    allowed_projection_qualities: Iterable[str] | None = None,
) -> Dict[str, Any]:
    return {
        "alignment": global_timeline.get("alignment", {}),
        "frames": list(_field_positions_frames(global_timeline, camera_filter, allowed_projection_qualities)),
    }


def _field_positions_frames(
    global_timeline: Dict[str, Any],
    camera_filter: str | None = None,
    allowed_projection_qualities: Iterable[str] | None = None,
) -> Iterable[Dict[str, Any]]:
    allowed = (
        {str(value) for value in allowed_projection_qualities} if allowed_projection_qualities is not None else None
    )
    for frame in global_timeline.get("frames", []):
        players: List[Dict[str, Any]] = []
        for track in frame.get("tracks", []):
            if camera_filter and str(track.get("camera_id", "unknown")) != camera_filter:
                continue
            gid = track.get("global_player_id")
            xy = track.get("field_xy_m")
            if gid is None or not xy:
                continue
            quality = str(track.get("projection_quality") or "exact")
            if allowed is not None and quality not in allowed:
                continue
            players.append(
                {
                    "global_player_id": int(gid),
                    "camera_id": str(track.get("camera_id", "unknown")),
                    "x_m": float(xy[0]),
                    "y_m": float(xy[1]),
                    "score": float(track.get("score", 0.0)),
                    "x_m_unclamped": float(track["field_xy_m_unclamped"][0])
                    if track.get("field_xy_m_unclamped")
                    else None,
                    "y_m_unclamped": float(track["field_xy_m_unclamped"][1])
                    if track.get("field_xy_m_unclamped")
                    else None,
                    "projection_quality": quality,
                    "projection_support_score": track.get("projection_support_score"),
                    "inside_anchor_hull": track.get("inside_anchor_hull"),
                    "distance_to_anchor_hull_px": track.get("distance_to_anchor_hull_px"),
                    "below_anchor_band_px": track.get("below_anchor_band_px"),
                    "team_id": track.get("team_id"),
                    "team_assignment_source": track.get("team_assignment_source"),
                    "team_assignment_margin": track.get("team_assignment_margin"),
                    "is_core_player": track.get("is_core_player"),
                }
            )

        yield {
            "aligned_frame_index": int(frame.get("aligned_frame_index", -1)),
            "left_frame_index": int(frame.get("left_frame_index", -1)),
            "right_frame_index": int(frame.get("right_frame_index", -1)),
            "players": players,
        }


def export_output_bundle(
    output_dir: Path,
    left_detections: Dict[str, Any],
    right_detections: Dict[str, Any],
    global_track_map: List[Dict[str, Any]],
    global_timeline: Dict[str, Any],
    player_metrics: List[Dict[str, Any]],
    field_map_timeline: Dict[str, Any] | None,
    field_map_overlay_path: Path | None,
    manifest: Dict[str, Any],
    field_map_timeline_polished: Dict[str, Any] | None = None,
    field_map_overlay_debug_path: Path | None = None,
    review_combo_overlay_path: Path | None = None,
    ball_timeline: List[Dict[str, Any]] | None = None,
    ball_camera_tracks: Dict[str, Any] | None = None,
    ball_camera_tracks_raw: Dict[str, Any] | None = None,
    game_analytics: Dict[str, Any] | None = None,
    analytics_visuals: Dict[str, Any] | None = None,
    post_game_report: Dict[str, Any] | None = None,
    team_identification: Dict[str, Any] | None = None,
    field_positions_camera_filter: str | None = None,
    field_positions_allowed_projection_qualities: Iterable[str] | None = None,
    ball_display_timeline: List[Dict[str, Any]] | None = None,
    global_overlay_drawn: bool = True,
) -> Dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    # `run_game --videos none` draws no review videos; every other output is still required.
    required_outputs = [name for name in REQUIRED_OUTPUTS if global_overlay_drawn or not name.endswith(".mp4")]

    left_path = output_dir / "detections_left_tracks.json"
    right_path = output_dir / "detections_right_tracks.json"
    map_csv_path = output_dir / "global_track_map.csv"
    timeline_path = output_dir / "global_tracks_timeline.json"
    field_positions_path = output_dir / "field_positions_timeline.json"
    field_map_timeline_path = output_dir / "field_map_timeline.json"
    field_map_timeline_polished_path = output_dir / "field_map_timeline_polished.json"
    metrics_csv_path = output_dir / "player_metrics.csv"
    metrics_json_path = output_dir / "player_metrics.json"
    manifest_path = output_dir / "run_manifest.json"
    post_game_report_path = output_dir / "post_game_report.json"
    team_identification_path = output_dir / "team_identification.json"

    # The report is the customer-facing contract. Persist it once, first, and
    # publish run_manifest.json last so a successful manifest never points at
    # an older report. In-place reruns call mark_output_bundle_updating first.
    if post_game_report is not None:
        _write_json(post_game_report_path, post_game_report)

    _write_json(left_path, left_detections)
    _write_json(right_path, right_detections)
    _write_json(timeline_path, global_timeline)
    # Written as it is derived from the global timeline, never held whole (a copy of every player row).
    _write_chunks_atomic(
        field_positions_path,
        _framed_json_chunks(
            {"alignment": global_timeline.get("alignment", {})},
            _field_positions_frames(
                global_timeline,
                camera_filter=field_positions_camera_filter,
                allowed_projection_qualities=field_positions_allowed_projection_qualities,
            ),
        ),
    )
    _write_json(metrics_json_path, player_metrics)
    if field_map_timeline is not None:
        _write_json(field_map_timeline_path, field_map_timeline)
    if field_map_timeline_polished is not None:
        _write_json(field_map_timeline_polished_path, field_map_timeline_polished)

    _write_csv(
        map_csv_path,
        global_track_map,
        [
            "global_player_id",
            "left_track_id",
            "left_frames",
            "right_track_id",
            "right_frames",
            "match_count",
            "median_distance_m",
            "camera_support",
            "left_member_track_ids",
            "right_member_track_ids",
        ],
    )

    metrics_fieldnames = [
        "global_player_id",
        "team_id",
        "team_assignment_source",
        "team_assignment_margin",
        "is_core_player",
        "frames_seen",
        "duration_s",
        "observed_time_s",
        "distance_m",
        "distance_per_min_m",
        "avg_speed_mps",
        "max_speed_mps",
        "sustained_top_speed_mps",
        "sustained_top_speed_raw_mps",
        "sustained_speed_valid_window_s",
        "top_speed_capped",
        "max_accel_mps2",
        "max_decel_mps2",
        "accel_capped",
        "accel_efforts_count",
        "decel_efforts_count",
        "walk_distance_m",
        "jog_distance_m",
        "run_distance_m",
        "sprint_distance_m",
        "possession_time_s",
        "possession_pct",
        "touches",
        "passes_attempted",
        "passes_completed",
        "pass_accuracy_pct",
        "camera_support",
    ]
    # Only include fields that exist in the data
    available_fields = set()
    for row in player_metrics:
        available_fields.update(row.keys())
    active_fieldnames = [f for f in metrics_fieldnames if f in available_fields]

    _write_csv(metrics_csv_path, player_metrics, active_fieldnames)

    # Export ball timeline
    ball_timeline_path = output_dir / "ball_timeline.json"
    ball_display_timeline_path = output_dir / "ball_timeline_display.json"
    ball_left_path = output_dir / "ball_tracks_left.json"
    ball_right_path = output_dir / "ball_tracks_right.json"
    ball_left_raw_path = output_dir / "ball_tracks_left_raw.json"
    ball_right_raw_path = output_dir / "ball_tracks_right_raw.json"
    if ball_timeline is not None:
        _write_json(ball_timeline_path, ball_timeline)
    if ball_display_timeline is not None:
        _write_json(ball_display_timeline_path, ball_display_timeline)
    if ball_camera_tracks is not None:
        if ball_camera_tracks.get("left") is not None:
            _write_json(ball_left_path, ball_camera_tracks["left"])
        if ball_camera_tracks.get("right") is not None:
            _write_json(ball_right_path, ball_camera_tracks["right"])
    if ball_camera_tracks_raw is not None:
        if ball_camera_tracks_raw.get("left") is not None:
            _write_json(ball_left_raw_path, ball_camera_tracks_raw["left"])
        if ball_camera_tracks_raw.get("right") is not None:
            _write_json(ball_right_raw_path, ball_camera_tracks_raw["right"])

    # Export game analytics
    analytics_path = output_dir / "game_analytics.json"
    if game_analytics is not None:
        _write_json(analytics_path, game_analytics)
    if team_identification is not None:
        _write_json(team_identification_path, team_identification)
    manifest["outputs"] = {
        "player_metrics_csv": str(metrics_csv_path),
        "player_metrics_json": str(metrics_json_path),
        "global_track_map_csv": str(map_csv_path),
        "global_timeline_json": str(timeline_path),
        "field_positions_timeline_json": str(field_positions_path),
        "detections_left_json": str(left_path),
        "detections_right_json": str(right_path),
        "overlay_mp4": str(output_dir / "global_overlay.mp4"),
        "run_manifest_json": str(manifest_path),
    }
    if not global_overlay_drawn:
        del manifest["outputs"]["overlay_mp4"]
    if field_map_timeline is not None:
        manifest["outputs"]["field_map_timeline_json"] = str(field_map_timeline_path)
    if field_map_timeline_polished is not None:
        manifest["outputs"]["field_map_timeline_polished_json"] = str(field_map_timeline_polished_path)
    if field_map_overlay_path is not None:
        manifest["outputs"]["field_map_overlay_mp4"] = str(field_map_overlay_path)
    if field_map_overlay_debug_path is not None:
        manifest["outputs"]["field_map_overlay_debug_mp4"] = str(field_map_overlay_debug_path)
    if review_combo_overlay_path is not None:
        manifest["outputs"]["review_combo_overlay_mp4"] = str(review_combo_overlay_path)
    if ball_timeline is not None:
        manifest["outputs"]["ball_timeline_json"] = str(ball_timeline_path)
    if ball_display_timeline is not None:
        manifest["outputs"]["ball_timeline_display_json"] = str(ball_display_timeline_path)
    if ball_camera_tracks is not None:
        if ball_camera_tracks.get("left") is not None:
            manifest["outputs"]["ball_tracks_left_json"] = str(ball_left_path)
        if ball_camera_tracks.get("right") is not None:
            manifest["outputs"]["ball_tracks_right_json"] = str(ball_right_path)
    if ball_camera_tracks_raw is not None:
        if ball_camera_tracks_raw.get("left") is not None:
            manifest["outputs"]["ball_tracks_left_raw_json"] = str(ball_left_raw_path)
        if ball_camera_tracks_raw.get("right") is not None:
            manifest["outputs"]["ball_tracks_right_raw_json"] = str(ball_right_raw_path)
    if game_analytics is not None:
        manifest["outputs"]["game_analytics_json"] = str(analytics_path)
    if analytics_visuals is not None:
        manifest["outputs"]["analytics_visuals_manifest_json"] = str(analytics_visuals.get("manifest_path"))
        manifest["outputs"]["analytics_visuals_dir"] = str(analytics_visuals.get("directory"))
    if team_identification is not None:
        manifest["outputs"]["team_identification_json"] = str(team_identification_path)
    if post_game_report is not None:
        manifest["outputs"]["post_game_report_json"] = str(post_game_report_path)
    manifest["required_outputs"] = required_outputs
    manifest["artifact_access"] = _build_artifact_access(manifest["outputs"], post_game_report)

    _write_json(manifest_path, manifest)

    out = {name: str(output_dir / name) for name in required_outputs}
    if field_map_timeline is not None:
        out["field_map_timeline.json"] = str(field_map_timeline_path)
    if field_map_timeline_polished is not None:
        out["field_map_timeline_polished.json"] = str(field_map_timeline_polished_path)
    if field_map_overlay_path is not None:
        out["field_map_overlay.mp4"] = str(field_map_overlay_path)
    if field_map_overlay_debug_path is not None:
        out["field_map_overlay_debug.mp4"] = str(field_map_overlay_debug_path)
    if review_combo_overlay_path is not None:
        out["review_combo_overlay.mp4"] = str(review_combo_overlay_path)
    if analytics_visuals is not None:
        out["analytics_visuals_manifest.json"] = str(analytics_visuals.get("manifest_path"))
    if ball_camera_tracks is not None:
        if ball_camera_tracks.get("left") is not None:
            out["ball_tracks_left.json"] = str(ball_left_path)
        if ball_camera_tracks.get("right") is not None:
            out["ball_tracks_right.json"] = str(ball_right_path)
    if ball_camera_tracks_raw is not None:
        if ball_camera_tracks_raw.get("left") is not None:
            out["ball_tracks_left_raw.json"] = str(ball_left_raw_path)
        if ball_camera_tracks_raw.get("right") is not None:
            out["ball_tracks_right_raw.json"] = str(ball_right_raw_path)
    if ball_display_timeline is not None:
        out["ball_timeline_display.json"] = str(ball_display_timeline_path)
    if team_identification is not None:
        out["team_identification.json"] = str(team_identification_path)
    if post_game_report is not None:
        out["post_game_report.json"] = str(post_game_report_path)
    return out
