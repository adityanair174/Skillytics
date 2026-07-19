from __future__ import annotations

import argparse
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
)
from .io_models import AlignmentPlan, FieldSpec, now_utc_iso
from .overlay_export import export_review_combo_overlay
from .pipeline_constants import (
    FIELD_MAP_DEBUG_TRUST_STATES,
    PROJECTION_QUALITY_DEGRADED,
    PROJECTION_QUALITY_EXACT,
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


def attach_ball_display_to_run(
    *,
    run_dir: Path,
    ball_display_timeline_path: Path,
    output_dir: Path,
    suffix: str = _DEFAULT_SUFFIX,
) -> dict[str, Any]:
    """Attach a display-ready ball timeline to a saved product render.

    Identity association, player detection/tracking, projection, metrics, and
    analytics are not recomputed. The player render timeline is rebuilt only
    from the saved field-map timeline and the settings recorded by ``run_game``.
    """

    run_dir = run_dir.expanduser().resolve()
    ball_display_timeline_path = ball_display_timeline_path.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    suffix = _normalise_suffix(suffix)

    manifest_path = run_dir / "run_manifest.json"
    field_map_timeline_path = run_dir / "field_map_timeline.json"
    left_detections_path = run_dir / "detections_left_tracks.json"
    right_detections_path = run_dir / "detections_right_tracks.json"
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
    source_paths = {
        "run_manifest": manifest_path.resolve(),
        "field_map_timeline": field_map_timeline_path.resolve(),
        "detections_left": left_detections_path.resolve(),
        "detections_right": right_detections_path.resolve(),
        "left_video": left_video_path,
        "right_video": right_video_path,
        "ball_display_timeline": ball_display_timeline_path,
    }
    for path in source_paths.values():
        if not path.is_file():
            raise FileNotFoundError(f"Required artifact not found: {path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    field_map_output_path = output_dir / f"field_map_overlay{suffix}.mp4"
    review_combo_output_path = output_dir / f"review_combo_overlay{suffix}.mp4"
    attachment_manifest_path = output_dir / f"ball_attachment_manifest{suffix}.json"
    output_paths = (
        field_map_output_path,
        review_combo_output_path,
        attachment_manifest_path,
    )
    existing = [path for path in output_paths if path.exists()]
    if existing:
        rendered = ", ".join(str(path) for path in existing)
        raise FileExistsError(f"Refusing to overwrite existing attachment artifacts: {rendered}")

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

    source_hashes_before = {name: _sha256(path) for name, path in source_paths.items()}
    rendered_timeline, bridge_stats, resolved_render = _reconstruct_product_render_timeline(
        dict(field_map_payload), manifest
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

    left_detections = _read_json(left_detections_path)
    right_detections = _read_json(right_detections_path)
    if not isinstance(left_detections, Mapping) or not isinstance(right_detections, Mapping):
        raise ValueError("Saved detection artifacts must be JSON objects")
    review_settings = dict(field_map.get("review_combo_overlay") or {})
    review_combo_info = export_review_combo_overlay(
        left_video=left_video_path,
        right_video=right_video_path,
        field_map_video=field_map_output_path,
        left_detections=dict(left_detections),
        right_detections=dict(right_detections),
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
        raise RuntimeError("A source artifact changed during additive ball attachment")

    result = {
        "schema_version": 1,
        "created_at_utc": now_utc_iso(),
        "operation": "attach_external_ball_display_without_reid_recompute",
        "identity_recomputed": False,
        "analytics_recomputed": False,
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
        "outputs": {
            "field_map_overlay_mp4": str(field_map_output_path),
            "review_combo_overlay_mp4": str(review_combo_output_path),
            "attachment_manifest_json": str(attachment_manifest_path),
        },
        "field_map_export": field_map_info,
        "review_combo_export": review_combo_info,
    }
    _write_json(attachment_manifest_path, result)
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Attach an external display-ready ball timeline to an existing product run "
            "without recomputing ReID or analytics."
        )
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--ball-display-timeline", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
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
    print(
        json.dumps(
            {
                "status": "ok",
                "frame_count": result["frame_count"],
                "ball_display_counts": result["ball_display_counts"],
                "outputs": result["outputs"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
