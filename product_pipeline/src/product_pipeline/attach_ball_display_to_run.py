from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .field_map_export import (
    bridge_field_map_timeline,
    export_field_map_overlay,
    filter_field_map_timeline,
    smooth_field_map_timeline,
    validate_product_team_render_info,
)
from .goalkeeper_schedule import compute_goalkeeper_schedule, is_keeper_at
from .io_models import AlignmentPlan, FieldSpec, now_utc_iso
from .overlay_export import export_review_combo_overlay
from .pipeline_constants import (
    FIELD_MAP_DEBUG_TRUST_STATES,
    PROJECTION_QUALITY_DEGRADED,
    PROJECTION_QUALITY_EXACT,
)
from .team_detection import (
    GOALKEEPER,
    TEAM_A,
    TEAM_B,
    UNASSIGNED,
    detect_teams,
)


_DEFAULT_SUFFIX = "_external_ball"
_SUFFIX_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Required artifact not found: {path}") from exc


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_global_track_map(path: Path) -> list[dict[str, Any]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        rows = [dict(row) for row in csv.DictReader(handle)]
    if not rows:
        raise ValueError(f"Saved global track map is empty: {path}")
    for ordinal, row in enumerate(rows):
        if row.get("global_player_id") in (None, ""):
            raise ValueError(f"Global track map row {ordinal} has no global_player_id")
        row["global_player_id"] = int(row["global_player_id"])
        for key in ("left_track_id", "right_track_id"):
            row[key] = None if row.get(key) in (None, "") else int(row[key])
    return rows


def _validate_team_seed_provenance(
    path: Path,
    *,
    manifest: Mapping[str, Any],
    global_track_map_sha256: str,
) -> None:
    payload = _read_json(path)
    if not isinstance(payload, Mapping):
        raise ValueError(f"Team seeds payload must be a JSON object: {path}")
    expected_identity_mode = payload.get("source_identity_mode")
    actual_identity_mode = (manifest.get("identity") or {}).get("mode")
    if (
        expected_identity_mode is not None
        and str(expected_identity_mode) != str(actual_identity_mode)
    ):
        raise ValueError(
            "Team seeds source_identity_mode does not match the saved run: "
            f"{expected_identity_mode!r} != {actual_identity_mode!r}"
        )
    expected_map_hash = payload.get("source_global_track_map_sha256")
    if (
        expected_map_hash is not None
        and str(expected_map_hash).strip().lower()
        != str(global_track_map_sha256).lower()
    ):
        raise ValueError(
            "Team seeds source_global_track_map_sha256 does not match the saved run"
        )


def _normalise_suffix(raw: str) -> str:
    suffix = str(raw).strip()
    if not suffix:
        raise ValueError("--suffix must not be empty")
    if not _SUFFIX_RE.fullmatch(suffix):
        raise ValueError(
            "--suffix may contain only letters, numbers, dots, underscores, and hyphens"
        )
    return suffix if suffix.startswith(("_", ".", "-")) else f"_{suffix}"


def _timeline_frames(payload: Any, *, label: str) -> list[dict[str, Any]]:
    frames = payload.get("frames") if isinstance(payload, Mapping) else payload
    if not isinstance(frames, list) or any(not isinstance(row, Mapping) for row in frames):
        raise ValueError(f"{label} must be a JSON list or an object containing a frames list")
    return [dict(row) for row in frames]


def _aligned_indices(frames: Sequence[Mapping[str, Any]], *, label: str) -> list[int]:
    indices: list[int] = []
    for ordinal, row in enumerate(frames):
        if row.get("aligned_frame_index") is None:
            raise ValueError(f"{label} row {ordinal} has no aligned_frame_index")
        indices.append(int(row["aligned_frame_index"]))
    if len(indices) != len(set(indices)):
        raise ValueError(f"{label} contains duplicate aligned_frame_index values")
    return indices


def _resolve_manifest_path(run_dir: Path, value: Any, fallback_name: str) -> Path:
    fallback = run_dir / fallback_name
    if value not in (None, ""):
        candidate = Path(str(value)).expanduser()
        if not candidate.is_absolute():
            candidate = run_dir / candidate
        if candidate.exists():
            return candidate.resolve()
    return fallback.resolve()


def _reconstruct_product_render_timeline(
    field_map_timeline: dict[str, Any],
    manifest: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    settings = dict(manifest.get("settings") or {})
    field_map = dict(manifest.get("field_map") or {})
    fps = float(field_map.get("fps", 30.0))

    projection_qualities = {
        str(value)
        for value in field_map.get(
            "render_projection_qualities",
            (PROJECTION_QUALITY_EXACT, PROJECTION_QUALITY_DEGRADED),
        )
    }
    trust_states = {
        str(value)
        for value in field_map.get("render_trust_states", FIELD_MAP_DEBUG_TRUST_STATES)
    }
    filtered = filter_field_map_timeline(
        field_map_timeline,
        projection_qualities,
        allowed_trust_states=trust_states,
    )

    bridge_max_gap_frames = int(settings.get("field_map_bridge_max_gap_frames", 150))
    display_max_speed_mps = float(settings.get("field_map_display_max_speed_mps", 12.5))
    bridged, bridge_stats = bridge_field_map_timeline(
        filtered,
        max_gap_frames=bridge_max_gap_frames,
        fps=fps,
        max_bridge_speed_mps=display_max_speed_mps,
    )

    player_smoothing_max_speed_mps = float(
        settings.get(
            "max_speed_mps",
            (field_map.get("render_position_smoothing") or {}).get("max_speed_mps", 11.0),
        )
    )
    smoothing_alpha = float(settings.get("field_map_display_smoothing_alpha", 0.2))
    smoothing_zero_lag = bool(settings.get("field_map_display_smoothing_zero_lag", True))
    rendered = smooth_field_map_timeline(
        bridged,
        fps=fps,
        max_speed_mps=player_smoothing_max_speed_mps,
        alpha=smoothing_alpha,
        zero_lag=smoothing_zero_lag,
    )

    recorded_bridge = field_map.get("bridge")
    bridge_matches_recorded = recorded_bridge is None or all(
        bridge_stats.get(key) == value for key, value in dict(recorded_bridge).items()
    )
    if not bridge_matches_recorded:
        raise ValueError(
            "Saved field timeline no longer reproduces the bridge statistics recorded "
            "in run_manifest.json; refusing to label the attachment as the validated render"
        )

    resolved = {
        "fps": fps,
        "render_projection_qualities": sorted(projection_qualities),
        "render_trust_states": sorted(trust_states),
        "bridge_max_gap_frames": bridge_max_gap_frames,
        "display_max_speed_mps": display_max_speed_mps,
        "player_smoothing_max_speed_mps": player_smoothing_max_speed_mps,
        "smoothing_alpha": smoothing_alpha,
        "smoothing_zero_lag": smoothing_zero_lag,
    }
    return rendered, bridge_stats, resolved


def _render_team_id_for_frame(
    gid: int,
    report: Mapping[str, Any],
    *,
    keeper_intervals: Mapping[Any, Sequence[Sequence[int]]] | None,
    aligned_frame: int,
) -> str:
    team_id = report.get("team_id") if report.get("team_id") is not None else UNASSIGNED
    if team_id != GOALKEEPER or keeper_intervals is None:
        return str(team_id)
    if is_keeper_at(dict(keeper_intervals), int(gid), int(aligned_frame)):
        return GOALKEEPER
    base_team = report.get("base_team_id")
    return str(base_team) if base_team is not None else UNASSIGNED


def _has_trusted_competitive_assignment(report: Mapping[str, Any]) -> bool:
    team_id = report.get("team_id")
    if team_id in {TEAM_A, TEAM_B}:
        return True
    return team_id == GOALKEEPER and report.get("base_team_id") in {TEAM_A, TEAM_B}


def _apply_team_labels_to_tracks(
    tracks: Sequence[dict[str, Any]],
    player_reports: Mapping[int, Mapping[str, Any]],
    *,
    keeper_intervals: Mapping[Any, Sequence[Sequence[int]]] | None,
    aligned_frame: int,
) -> None:
    for track in tracks:
        gid = track.get("global_player_id")
        if gid is None or str(track.get("class_name", "person")) != "person":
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
    detections: dict[str, Any],
    player_reports: Mapping[int, Mapping[str, Any]],
    *,
    keeper_intervals: Mapping[Any, Sequence[Sequence[int]]] | None,
    start_frame: int,
) -> None:
    for frame in detections.get("frames", []):
        aligned_frame = int(frame.get("frame_index", 0)) - int(start_frame)
        _apply_team_labels_to_tracks(
            frame.get("tracks", []),
            player_reports,
            keeper_intervals=keeper_intervals,
            aligned_frame=aligned_frame,
        )


def _apply_team_labels_to_field_map(
    field_map_timeline: dict[str, Any],
    player_reports: Mapping[int, Mapping[str, Any]],
    *,
    keeper_intervals: Mapping[Any, Sequence[Sequence[int]]] | None,
) -> None:
    for frame in field_map_timeline.get("frames", []):
        aligned_frame = int(frame.get("aligned_frame_index", 0))
        _apply_team_labels_to_tracks(
            frame.get("players", []),
            player_reports,
            keeper_intervals=keeper_intervals,
            aligned_frame=aligned_frame,
        )


def _run_seeded_team_identification(
    *,
    manifest: Mapping[str, Any],
    field_map_timeline: dict[str, Any],
    polished_field_map_timeline: dict[str, Any],
    left_detections: dict[str, Any],
    right_detections: dict[str, Any],
    left_video: Path,
    right_video: Path,
    global_track_map: list[dict[str, Any]],
    player_metrics: list[dict[str, Any]],
    team_seeds_path: Path,
) -> tuple[dict[str, Any], Mapping[Any, Sequence[Sequence[int]]]]:
    identity_mode = str((manifest.get("identity") or {}).get("mode", ""))
    if identity_mode != "reid":
        raise ValueError(
            "--team-seeds requires a saved ReID run (run_manifest identity.mode='reid')"
        )

    settings = dict(manifest.get("settings") or {})
    team_config_payload = settings.get("team_detection")
    if not isinstance(team_config_payload, Mapping):
        raise ValueError(
            "Saved run has no resolved settings.team_detection configuration; "
            "refusing to classify teams with unrecorded defaults"
        )
    team_config = dict(team_config_payload)
    field = dict(manifest.get("field") or {})
    if field.get("length_m") is None:
        raise ValueError(
            "Saved run has no recorded field.length_m for goalkeeper scheduling"
        )
    required_keeper_settings = (
        "goal_zone_depth_m",
        "goalkeeper_window_frames",
        "goalkeeper_min_window_dwell_ratio",
        "goalkeeper_min_window_zone_frames",
    )
    missing_keeper_settings = [
        key for key in required_keeper_settings if team_config.get(key) is None
    ]
    if missing_keeper_settings:
        raise ValueError(
            "Saved run is missing recorded goalkeeper schedule settings: "
            + ", ".join(missing_keeper_settings)
        )
    field_length_m = float(field["length_m"])
    goalkeeper_schedule = compute_goalkeeper_schedule(
        field_map_timeline,
        field_length_m,
        goal_zone_depth_m=float(team_config["goal_zone_depth_m"]),
        window_frames=int(team_config["goalkeeper_window_frames"]),
        min_window_dwell_ratio=float(
            team_config["goalkeeper_min_window_dwell_ratio"]
        ),
        min_window_zone_frames=int(team_config["goalkeeper_min_window_zone_frames"]),
    )
    result = detect_teams(
        left_detections=left_detections,
        right_detections=right_detections,
        left_video=left_video,
        right_video=right_video,
        global_track_map=global_track_map,
        team_seeds_path=team_seeds_path,
        player_metrics=player_metrics,
        polished_field_map_timeline=polished_field_map_timeline,
        config=team_config,
        field_length_m=field_length_m,
        full_field_map_timeline=field_map_timeline,
        goalkeeper_schedule=goalkeeper_schedule,
    )
    if not isinstance(result, Mapping) or str(result.get("status")) != "ok":
        status = result.get("status") if isinstance(result, Mapping) else type(result).__name__
        raise ValueError(f"Seeded team identification did not complete successfully: {status}")
    result = dict(result)
    reports_payload = result.get("player_reports") or {}
    if not isinstance(reports_payload, Mapping):
        raise ValueError("Seeded team identification returned invalid player_reports")
    rendered_roles = {
        str(report.get("team_id"))
        for report in reports_payload.values()
        if isinstance(report, Mapping) and report.get("team_id") is not None
    }
    missing_roles = [role for role in (TEAM_A, TEAM_B) if role not in rendered_roles]
    if missing_roles:
        raise ValueError(
            "Seeded team identification did not produce both outfield teams; "
            f"missing: {', '.join(missing_roles)}"
        )
    unassigned_core_ids = sorted(
        int(gid)
        for gid, report in reports_payload.items()
        if isinstance(report, Mapping)
        and bool(report.get("is_core_player"))
        and not _has_trusted_competitive_assignment(report)
    )
    if unassigned_core_ids:
        raise ValueError(
            "Seeded team identification left core players unassigned: "
            + ", ".join(str(gid) for gid in unassigned_core_ids)
        )
    holdout_payload = result.get("holdout")
    holdout_accuracy = (
        holdout_payload.get("accuracy")
        if isinstance(holdout_payload, Mapping)
        else (result.get("summary") or {}).get("holdout_accuracy")
    )
    if holdout_accuracy is not None and float(holdout_accuracy) < 0.9:
        raise ValueError(
            "Seeded team identification holdout accuracy is below 0.90: "
            f"{float(holdout_accuracy):.3f}"
        )
    summary = result.get("summary") or {}
    for key in (
        "active_goalkeeper_slot_count_max",
        "active_goalkeeper_identity_count_max",
    ):
        if int(summary.get(key, 0)) > 2:
            raise ValueError(
                f"Seeded team identification exceeded the two-goalkeeper render "
                f"limit ({key}={int(summary[key])})"
            )

    keeper_intervals = goalkeeper_schedule.get("intervals_by_gid") or {}
    player_reports = {
        int(gid): dict(report)
        for gid, report in reports_payload.items()
    }
    _apply_team_labels_to_detections(
        left_detections,
        player_reports,
        keeper_intervals=keeper_intervals,
        start_frame=int((manifest.get("alignment") or {}).get("left_start_frame", 0)),
    )
    _apply_team_labels_to_detections(
        right_detections,
        player_reports,
        keeper_intervals=keeper_intervals,
        start_frame=int((manifest.get("alignment") or {}).get("right_start_frame", 0)),
    )
    _apply_team_labels_to_field_map(
        field_map_timeline,
        player_reports,
        keeper_intervals=keeper_intervals,
    )
    return result, keeper_intervals


def attach_ball_display_to_run(
    *,
    run_dir: Path,
    ball_display_timeline_path: Path,
    output_dir: Path,
    suffix: str = _DEFAULT_SUFFIX,
    team_seeds_path: Path | None = None,
) -> dict[str, Any]:
    """Attach a display-ready ball timeline to a saved product render.

    Identity association, player detection/tracking, projection, metrics, and
    analytics are not recomputed. The player render timeline is rebuilt only
    from the saved field-map timeline and the settings recorded by ``run_game``.
    When ``team_seeds_path`` is supplied, seeded jersey classification runs on
    in-memory copies of the saved ReID artifacts solely to color this additive
    render.
    """

    run_dir = run_dir.expanduser().resolve()
    ball_display_timeline_path = ball_display_timeline_path.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    team_seeds_path = (
        team_seeds_path.expanduser().resolve() if team_seeds_path is not None else None
    )
    suffix = _normalise_suffix(suffix)

    manifest_path = run_dir / "run_manifest.json"
    field_map_timeline_path = run_dir / "field_map_timeline.json"
    left_detections_path = run_dir / "detections_left_tracks.json"
    right_detections_path = run_dir / "detections_right_tracks.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Required artifact not found: {manifest_path}")
    manifest_decode_hash = _sha256(manifest_path)
    manifest = _read_json(manifest_path)
    if not isinstance(manifest, Mapping):
        raise ValueError(f"Expected an object in {manifest_path}")

    inputs = dict(manifest.get("inputs") or {})
    left_video_path = _resolve_manifest_path(
        run_dir, inputs.get("left_video"), "left.mp4"
    )
    right_video_path = _resolve_manifest_path(
        run_dir, inputs.get("right_video"), "right.mp4"
    )
    source_paths: dict[str, Path] = {
        "run_manifest": manifest_path.resolve(),
        "field_map_timeline": field_map_timeline_path.resolve(),
        "detections_left": left_detections_path.resolve(),
        "detections_right": right_detections_path.resolve(),
        "left_video": left_video_path,
        "right_video": right_video_path,
        "ball_display_timeline": ball_display_timeline_path,
    }
    team_source_paths: dict[str, Path] = {}
    if team_seeds_path is not None:
        outputs = dict(manifest.get("outputs") or {})
        team_source_paths = {
            "team_seeds": team_seeds_path,
            "global_track_map": _resolve_manifest_path(
                run_dir, outputs.get("global_track_map_csv"), "global_track_map.csv"
            ),
            "player_metrics": _resolve_manifest_path(
                run_dir, outputs.get("player_metrics_json"), "player_metrics.json"
            ),
            "field_map_timeline_polished": _resolve_manifest_path(
                run_dir,
                outputs.get("field_map_timeline_polished_json"),
                "field_map_timeline_polished.json",
            ),
        }
        source_paths.update(team_source_paths)
    for path in source_paths.values():
        if not path.is_file():
            raise FileNotFoundError(f"Required artifact not found: {path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    field_map_output_path = output_dir / f"field_map_overlay{suffix}.mp4"
    review_combo_output_path = output_dir / f"review_combo_overlay{suffix}.mp4"
    attachment_manifest_path = output_dir / f"ball_attachment_manifest{suffix}.json"
    team_identification_output_path = (
        output_dir / f"team_identification{suffix}.json"
        if team_seeds_path is not None
        else None
    )
    output_paths = [
        field_map_output_path,
        review_combo_output_path,
        attachment_manifest_path,
    ]
    if team_identification_output_path is not None:
        output_paths.append(team_identification_output_path)
    existing = [path for path in output_paths if path.exists()]
    if existing:
        rendered = ", ".join(str(path) for path in existing)
        raise FileExistsError(f"Refusing to overwrite existing attachment artifacts: {rendered}")

    source_hashes_before = {name: _sha256(path) for name, path in source_paths.items()}
    if source_hashes_before["run_manifest"] != manifest_decode_hash:
        raise RuntimeError(
            "run_manifest.json changed while the additive attachment inputs were resolved"
        )

    field_map_payload = _read_json(field_map_timeline_path)
    if not isinstance(field_map_payload, Mapping):
        raise ValueError(f"Expected an object in {field_map_timeline_path}")
    field_frames = _timeline_frames(field_map_payload, label="field-map timeline")
    ball_payload = _read_json(ball_display_timeline_path)
    ball_frames = _timeline_frames(ball_payload, label="ball display timeline")
    field_indices = _aligned_indices(field_frames, label="field-map timeline")
    ball_indices = _aligned_indices(ball_frames, label="ball display timeline")
    if field_indices != ball_indices:
        raise ValueError(
            "Ball display timeline is not frame-aligned with the validated field-map timeline"
        )
    if not any("display_trail_eligible" in row for row in ball_frames):
        raise ValueError(
            "External ball timeline is not display-ready: display_trail_eligible is absent"
        )
    detected_without_trust = [
        int(row["aligned_frame_index"])
        for row in ball_frames
        if row.get("ball_detected") and "display_trail_eligible" not in row
    ]
    if detected_without_trust:
        raise ValueError(
            "External ball timeline has detected rows without display trust metadata; "
            f"first affected frame: {detected_without_trust[0]}"
        )

    alignment_payload = dict(manifest.get("alignment") or {})
    alignment = AlignmentPlan(**alignment_payload)
    if len(field_frames) != int(alignment.aligned_frames):
        raise ValueError(
            "Saved field-map frame count does not match run_manifest.json alignment"
        )
    left_detections_payload = _read_json(left_detections_path)
    right_detections_payload = _read_json(right_detections_path)
    if not isinstance(left_detections_payload, Mapping) or not isinstance(
        right_detections_payload, Mapping
    ):
        raise ValueError("Saved detection artifacts must be JSON objects")
    left_detections = dict(left_detections_payload)
    right_detections = dict(right_detections_payload)
    field_map_for_render = dict(field_map_payload)

    team_identification_result: dict[str, Any] | None = None
    keeper_intervals: Mapping[Any, Sequence[Sequence[int]]] | None = None
    if team_seeds_path is not None:
        _validate_team_seed_provenance(
            team_seeds_path,
            manifest=manifest,
            global_track_map_sha256=source_hashes_before["global_track_map"],
        )
        polished_payload = _read_json(team_source_paths["field_map_timeline_polished"])
        if not isinstance(polished_payload, Mapping):
            raise ValueError("Saved polished field-map timeline must be a JSON object")
        polished_frames = _timeline_frames(
            polished_payload, label="polished field-map timeline"
        )
        if (
            _aligned_indices(polished_frames, label="polished field-map timeline")
            != field_indices
        ):
            raise ValueError(
                "Saved polished field-map timeline is not frame-aligned with the "
                "validated raw field-map timeline"
            )
        player_metrics_payload = _read_json(team_source_paths["player_metrics"])
        if not isinstance(player_metrics_payload, list) or any(
            not isinstance(row, Mapping) for row in player_metrics_payload
        ):
            raise ValueError("Saved player metrics must be a JSON list of objects")
        team_identification_result, keeper_intervals = _run_seeded_team_identification(
            manifest=manifest,
            field_map_timeline=field_map_for_render,
            polished_field_map_timeline=dict(polished_payload),
            left_detections=left_detections,
            right_detections=right_detections,
            left_video=left_video_path,
            right_video=right_video_path,
            global_track_map=_read_global_track_map(
                team_source_paths["global_track_map"]
            ),
            player_metrics=[dict(row) for row in player_metrics_payload],
            team_seeds_path=team_seeds_path,
        )

    rendered_timeline, bridge_stats, resolved_render = _reconstruct_product_render_timeline(
        field_map_for_render, manifest
    )
    if team_identification_result is not None:
        # Bridge rows inherit the previous real observation wholesale. Reapply
        # the schedule after bridging so a synthetic row cannot carry a stale
        # goalkeeper role across a keeper-window boundary.
        _apply_team_labels_to_field_map(
            rendered_timeline,
            {
                int(gid): dict(report)
                for gid, report in (
                    team_identification_result.get("player_reports") or {}
                ).items()
            },
            keeper_intervals=keeper_intervals,
        )

    settings = dict(manifest.get("settings") or {})
    field_map = dict(manifest.get("field_map") or {})
    field = dict(manifest.get("field") or {})
    ball_display_settings = dict(settings.get("ball_display") or {})
    field_spec = FieldSpec(
        length_m=float(field.get("length_m", 37.25)),
        width_m=float(field.get("width_m", 27.75)),
    )
    player_trail_frames = int(
        settings.get("field_map_trail_frames", field_map.get("trail_frames", 30))
    )
    ball_trail_frames = int(
        ball_display_settings.get("trail_frames", field_map.get("ball_trail_frames", 15))
    )
    ball_display_max_speed_mps = float(
        ball_display_settings.get(
            "max_speed_mps",
            (field_map.get("display_smoothing") or {}).get("ball_max_speed_mps", 35.0),
        )
    )

    field_map_info = export_field_map_overlay(
        field_map_timeline=rendered_timeline,
        field_spec=field_spec,
        out_path=field_map_output_path,
        fps=float(resolved_render["fps"]),
        trail_frames=player_trail_frames,
        pixels_per_meter=float(
            settings.get("field_map_pixels_per_meter", field_map.get("pixels_per_meter", 28.0))
        ),
        ball_timeline=ball_frames,
        allowed_projection_qualities=set(resolved_render["render_projection_qualities"]),
        allowed_trust_states=set(resolved_render["render_trust_states"]),
        display_hold_frames=int(settings.get("field_map_display_hold_frames", 3)),
        display_fade_frames=int(settings.get("field_map_display_fade_frames", 5)),
        display_max_speed_mps=float(resolved_render["display_max_speed_mps"]),
        bridgeable_trust_states=set(resolved_render["render_trust_states"]),
        pitch_style=str(
            settings.get(
                "field_map_pitch_style", field_map.get("pitch_style", "claude_dark")
            )
        ),
        render_style=str(
            settings.get(
                "field_map_render_style", field_map.get("render_style", "product")
            )
        ),
        ball_trail_frames=ball_trail_frames,
        ball_display_max_speed_mps=ball_display_max_speed_mps,
    )
    if team_identification_result is not None:
        try:
            validate_product_team_render_info(field_map_info)
        except Exception:
            field_map_output_path.unlink(missing_ok=True)
            raise

    review_settings = dict(field_map.get("review_combo_overlay") or {})
    review_combo_info = export_review_combo_overlay(
        left_video=left_video_path,
        right_video=right_video_path,
        field_map_video=field_map_output_path,
        left_detections=left_detections,
        right_detections=right_detections,
        alignment=alignment,
        out_path=review_combo_output_path,
        output_width=int(settings.get("review_combo_width", review_settings.get("width", 1280))),
        top_row_height=int(settings.get("review_combo_top_row_height", 360)),
        minimap_height=int(
            settings.get(
                "review_combo_minimap_height",
                int(review_settings.get("height", 900))
                - int(settings.get("review_combo_top_row_height", 360)),
            )
        ),
    )

    expected_frames = int(alignment.aligned_frames)
    completed_outputs = (
        ("field-map", field_map_output_path, field_map_info),
        ("review-combo", review_combo_output_path, review_combo_info),
    )
    for label, path, info in completed_outputs:
        if int(info.get("frames", -1)) != expected_frames:
            raise RuntimeError(
                f"{label} render stopped at {info.get('frames')} of {expected_frames} frames"
            )
        if not path.is_file() or path.stat().st_size <= 0:
            raise RuntimeError(f"{label} renderer did not create a non-empty output: {path}")

    source_hashes_after = {name: _sha256(path) for name, path in source_paths.items()}
    if source_hashes_after != source_hashes_before:
        changed = sorted(
            name
            for name, before_hash in source_hashes_before.items()
            if source_hashes_after.get(name) != before_hash
        )
        # The collision check proved these paths did not pre-exist. Remove only
        # the incomplete artifacts created by this failed additive operation so
        # a corrected retry is not blocked by plausible-looking stale videos.
        for incomplete_path in (field_map_output_path, review_combo_output_path):
            try:
                incomplete_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise RuntimeError(
            "A source artifact changed during additive attachment: "
            + ", ".join(changed)
        )

    output_artifacts = {
        "field_map_overlay_mp4": str(field_map_output_path),
        "review_combo_overlay_mp4": str(review_combo_output_path),
        "attachment_manifest_json": str(attachment_manifest_path),
    }
    team_provenance: dict[str, Any] = {
        "enabled": False,
        "computed_for_render": False,
    }
    if team_identification_result is not None:
        if team_identification_output_path is None or team_seeds_path is None:
            raise RuntimeError("Internal error resolving seeded team attachment outputs")
        _write_json(team_identification_output_path, team_identification_result)
        if (
            not team_identification_output_path.is_file()
            or team_identification_output_path.stat().st_size <= 0
        ):
            raise RuntimeError(
                "Team identification writer did not create a non-empty output: "
                f"{team_identification_output_path}"
            )
        output_artifacts["team_identification_json"] = str(
            team_identification_output_path
        )
        team_provenance = {
            "enabled": True,
            "computed_for_render": True,
            "status": str(team_identification_result.get("status")),
            "method": team_identification_result.get("method"),
            "seed_path": str(team_seeds_path),
            "seed_sha256": source_hashes_before["team_seeds"],
            "summary": dict(team_identification_result.get("summary") or {}),
            "warning_flags": list(
                team_identification_result.get("warning_flags") or []
            ),
            "goalkeeper_schedule_applied": True,
            "camera_detection_copies_labeled": True,
            "field_map_timeline_copy_labeled": True,
            "source_input_hash_keys": sorted(team_source_paths),
            "output_json": str(team_identification_output_path),
        }

    result = {
        "schema_version": 1,
        "created_at_utc": now_utc_iso(),
        "operation": (
            "attach_external_ball_display_with_seeded_team_render_without_pipeline_recompute"
            if team_identification_result is not None
            else "attach_external_ball_display_without_reid_recompute"
        ),
        "detection_recomputed": False,
        "identity_recomputed": False,
        "projection_recomputed": False,
        "metrics_recomputed": False,
        "analytics_recomputed": False,
        "team_identification_computed": team_identification_result is not None,
        "source_run_dir": str(run_dir),
        "source_ball_display_timeline": str(ball_display_timeline_path),
        "source_identity_summary": {
            key: (manifest.get("identity") or {}).get(key)
            for key in (
                "mode",
                "global_identity_count",
                "unlinked_twin_count",
                "teleport_event_count",
            )
        },
        "source_run_revision": (manifest.get("runtime") or {}).get("source_revision"),
        "source_hashes_sha256": source_hashes_before,
        "source_artifact_integrity_verified": True,
        "alignment": alignment.to_dict(),
        "frame_count": len(field_frames),
        "render_settings": resolved_render,
        "bridge": {
            **bridge_stats,
            "matches_recorded_manifest": True,
        },
        "ball_display_counts": {
            "detected_frames": sum(1 for row in ball_frames if row.get("ball_detected")),
            "trusted_trail_frames": sum(
                1 for row in ball_frames if row.get("display_trail_eligible") is True
            ),
            "uncertain_frames": sum(
                1
                for row in ball_frames
                if row.get("ball_detected") and row.get("display_trail_eligible") is False
            ),
        },
        "camera_overlay_ball_source": (
            "saved validated-run detections; the external display timeline drives the minimap"
        ),
        "team_identification": team_provenance,
        "outputs": output_artifacts,
        "field_map_export": field_map_info,
        "review_combo_export": review_combo_info,
    }
    _write_json(attachment_manifest_path, result)
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Attach an external display-ready ball timeline to an existing product run "
            "without recomputing detection, ReID, projection, metrics, or analytics. "
            "Optionally classify jerseys from saved ReID artifacts for this additive render."
        )
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--ball-display-timeline", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--team-seeds",
        type=Path,
        help=(
            "Optional match-local Team A/Team B seed JSON. Classification is applied "
            "only to in-memory render copies of the saved ReID artifacts."
        ),
    )
    parser.add_argument(
        "--suffix",
        default=_DEFAULT_SUFFIX,
        help=f"Additive output filename suffix (default: {_DEFAULT_SUFFIX}).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = attach_ball_display_to_run(
            run_dir=args.run_dir,
            ball_display_timeline_path=args.ball_display_timeline,
            output_dir=args.output_dir,
            suffix=args.suffix,
            team_seeds_path=args.team_seeds,
        )
    except (
        FileNotFoundError,
        FileExistsError,
        KeyError,
        TypeError,
        ValueError,
        RuntimeError,
    ) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    summary = {
        "status": "ok",
        "frame_count": result["frame_count"],
        "ball_display_counts": result["ball_display_counts"],
        "outputs": result["outputs"],
    }
    if result.get("team_identification_computed"):
        summary["team_identification"] = {
            "status": result["team_identification"].get("status"),
            "summary": result["team_identification"].get("summary"),
        }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
