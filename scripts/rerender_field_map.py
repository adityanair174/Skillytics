"""Re-render ``field_map_overlay.mp4`` from an existing output bundle.

The normal path reuses ``ball_timeline_display.json`` so a re-render preserves
the trust decisions made by ``run_game``.  Older bundles without that artifact
are upgraded in memory from ``ball_timeline.json`` using the same display-only
stabilisation defaults as the product pipeline.

Usage:
    python scripts/rerender_field_map.py --output-dir output/game4_prokick_90s
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

# Add product_pipeline to path
_repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_repo_root / "product_pipeline" / "src"))

from product_pipeline.ball_tracking import (
    interpolate_ball_timeline,
    prepare_ball_timeline_for_display,
)
from product_pipeline.field_map_export import export_field_map_overlay
from product_pipeline.io_models import FieldSpec


_BALL_DISPLAY_DEFAULTS: dict[str, int | float] = {
    "trail_frames": 15,
    "smoothing_passes": 2,
    "max_speed_mps": 35.0,
    "camera_switch_reset_speed_mps": 20.0,
    "camera_disagreement_max_m": 1.5,
    "max_projection_clamp_distance_m": 0.75,
    "edge_score_min": 0.50,
}


def _timeline_frames(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict) and isinstance(payload.get("frames"), list):
        return payload["frames"]
    raise ValueError("ball timeline JSON must be a list or an object containing 'frames'")


def _finite_number(value: Any, fallback: int | float, *, integer: bool = False) -> int | float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return fallback
    if not math.isfinite(number):
        return fallback
    return int(number) if integer else number


def _resolve_ball_display_settings(manifest: dict[str, Any]) -> dict[str, int | float]:
    """Resolve recorded display settings while accepting older manifest shapes."""
    settings = dict(_BALL_DISPLAY_DEFAULTS)

    # Current manifests record the values used by the display preparation under
    # ball_tracking.display.  The other shapes make this helper forward-compatible
    # with bundles that persist their resolved config more directly.
    candidates = [
        (manifest.get("ball_tracking") or {}).get("display") or {},
        (manifest.get("settings") or {}).get("ball_display") or {},
        manifest.get("ball_display") or {},
    ]
    integer_keys = {"trail_frames", "smoothing_passes"}
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        for key, fallback in _BALL_DISPLAY_DEFAULTS.items():
            if key in candidate:
                settings[key] = _finite_number(
                    candidate[key], fallback, integer=key in integer_keys
                )

    # run_game currently records the ball trail alongside the field-map render
    # metadata, rather than inside ball_tracking.display.
    field_map = manifest.get("field_map") or {}
    if isinstance(field_map, dict):
        display_smoothing = field_map.get("display_smoothing") or {}
        recorded_trail = field_map.get("ball_trail_frames")
        if recorded_trail is None and isinstance(display_smoothing, dict):
            recorded_trail = display_smoothing.get("ball_trail_frames")
        if recorded_trail is not None and all(
            "trail_frames" not in candidate
            for candidate in candidates
            if isinstance(candidate, dict)
        ):
            settings["trail_frames"] = _finite_number(
                recorded_trail, _BALL_DISPLAY_DEFAULTS["trail_frames"], integer=True
            )

    settings["trail_frames"] = max(1, int(settings["trail_frames"]))
    settings["smoothing_passes"] = max(0, int(settings["smoothing_passes"]))
    return settings


def _looks_like_display_timeline(frames: list[dict[str, Any]]) -> bool:
    return any(
        "display_trail_eligible" in frame
        or "display_trust" in frame
        or "ball_detected_raw" in frame
        for frame in frames
    )


def _load_ball_timeline(
    *,
    out_dir: Path,
    explicit_path: Path | None,
    manifest: dict[str, Any],
    fps: float,
    field_spec: FieldSpec,
    interpolate_max_gap: int = 0,
) -> tuple[list[dict[str, Any]] | None, Path | None, dict[str, Any] | None]:
    """Load a saved display timeline or derive one from the raw timeline."""
    if explicit_path is not None:
        timeline_path = explicit_path.resolve()
        known_display_artifact = timeline_path.name == "ball_timeline_display.json"
    else:
        display_path = (out_dir / "ball_timeline_display.json").resolve()
        raw_path = (out_dir / "ball_timeline.json").resolve()
        timeline_path = display_path if display_path.exists() else raw_path
        known_display_artifact = timeline_path == display_path

    if not timeline_path.exists():
        return None, timeline_path, None

    with timeline_path.open(encoding="utf-8") as f:
        frames = _timeline_frames(json.load(f))

    display_settings = _resolve_ball_display_settings(manifest)
    already_display_ready = known_display_artifact or _looks_like_display_timeline(frames)
    display_stats: dict[str, Any] | None = None
    if not already_display_ready:
        frames, display_stats = prepare_ball_timeline_for_display(
            frames,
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

    # Compatibility escape hatch for historical commands.  It is intentionally
    # opt-in; the product default never invents measurements inside gaps.
    if interpolate_max_gap > 0:
        frames = interpolate_ball_timeline(
            frames,
            max_gap=int(interpolate_max_gap),
            fps=fps,
            max_speed_mps=float(display_settings["max_speed_mps"]),
        )

    return frames, timeline_path, display_stats


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Re-render field map overlay from existing JSONs.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Existing pipeline output directory.")
    parser.add_argument("--suffix", type=str, default="_smooth", help="Suffix appended to output filename (default: _smooth).")
    parser.add_argument(
        "--trail-frames",
        "--player-trail-frames",
        dest="player_trail_frames",
        type=int,
        default=30,
        help="Player trail length in frames (default: 30).",
    )
    parser.add_argument(
        "--ball-trail-frames",
        type=int,
        default=None,
        help="Ball trail length override (manifest value or 15 by default).",
    )
    parser.add_argument(
        "--ball-display-max-speed-mps",
        type=float,
        default=None,
        help="Ball-only render speed guard override (manifest value or 35 m/s by default).",
    )
    parser.add_argument(
        "--interpolate-max-gap",
        type=int,
        default=0,
        help="Legacy opt-in ball interpolation gap (default: 0/off).",
    )
    parser.add_argument("--field-map-timeline-path", type=Path, default=None, help="Optional explicit field_map_timeline JSON path.")
    parser.add_argument(
        "--ball-timeline-path",
        type=Path,
        default=None,
        help=(
            "Optional explicit ball timeline path. Display-ready timelines are reused; "
            "raw timelines are upgraded with trust-aware display filtering."
        ),
    )
    parser.add_argument("--display-hold-frames", type=int, default=0, help="Hold trusted player positions for this many missing frames.")
    parser.add_argument("--display-fade-frames", type=int, default=0, help="Fade trusted player positions for this many frames after hold.")
    parser.add_argument("--display-max-speed-mps", type=float, default=None, help="Optional speed guard for player display persistence.")
    parser.add_argument("--field-length-m", type=float, default=None)
    parser.add_argument("--field-width-m", type=float, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    out_dir = args.output_dir.resolve()
    if not out_dir.is_dir():
        print(f"ERROR: output directory not found: {out_dir}", file=sys.stderr)
        return 1

    # Load manifest to get field dimensions, FPS, and recorded ball-display settings.
    manifest_path = out_dir / "run_manifest.json"
    manifest: dict[str, Any] = {}
    if manifest_path.exists():
        with manifest_path.open(encoding="utf-8") as f:
            manifest = json.load(f)

    field_cfg = manifest.get("field", {})
    length_m = args.field_length_m or float(field_cfg.get("length_m", 37.25))
    width_m = args.field_width_m or float(field_cfg.get("width_m", 27.75))
    field_spec = FieldSpec(length_m=length_m, width_m=width_m)

    fps = float(manifest.get("field_map", {}).get("fps", 30.0))
    resolved_settings = manifest.get("settings") or {}
    if not isinstance(resolved_settings, dict):
        resolved_settings = {}
    render_style = str(
        resolved_settings.get(
            "field_map_render_style",
            (manifest.get("field_map") or {}).get("render_style", "product"),
        )
    )
    pitch_style = str(resolved_settings.get("field_map_pitch_style", "claude_dark"))
    pixels_per_meter = float(
        resolved_settings.get("field_map_pixels_per_meter", 28.0)
    )
    ball_display_settings = _resolve_ball_display_settings(manifest)
    ball_trail_frames = (
        max(1, int(args.ball_trail_frames))
        if args.ball_trail_frames is not None
        else int(ball_display_settings["trail_frames"])
    )
    ball_display_max_speed_mps = (
        float(args.ball_display_max_speed_mps)
        if args.ball_display_max_speed_mps is not None
        else float(ball_display_settings["max_speed_mps"])
    )

    # Load field map timeline.
    fmt_path = (args.field_map_timeline_path or (out_dir / "field_map_timeline.json")).resolve()
    if not fmt_path.exists():
        print(f"ERROR: field_map_timeline JSON not found: {fmt_path}", file=sys.stderr)
        return 1
    with fmt_path.open(encoding="utf-8") as f:
        field_map_timeline = json.load(f)
    print(f"Loaded field_map_timeline: {fmt_path} ({len(field_map_timeline.get('frames', []))} frames)")

    ball_timeline, bt_path, display_stats = _load_ball_timeline(
        out_dir=out_dir,
        explicit_path=args.ball_timeline_path,
        manifest=manifest,
        fps=fps,
        field_spec=field_spec,
        interpolate_max_gap=max(0, int(args.interpolate_max_gap)),
    )
    if ball_timeline is None:
        print(f"WARNING: ball timeline not found: {bt_path} — rendering without ball.")
    else:
        detected = sum(1 for frame in ball_timeline if frame.get("ball_detected"))
        mode = "derived trust-aware display" if display_stats is not None else "saved display"
        print(f"Loaded ball timeline: {bt_path} ({len(ball_timeline)} frames, {detected} detected; {mode})")
        if display_stats is not None:
            print(
                "Display preparation: "
                f"{display_stats['trusted_trail_frames']} trusted trail frames, "
                f"{display_stats['output_detected_frames'] - display_stats['trusted_trail_frames']} uncertain"
            )
        if args.interpolate_max_gap > 0:
            print(
                "WARNING: explicit legacy interpolation enabled "
                f"(max_gap={args.interpolate_max_gap}); product default is 0."
            )

    out_name = f"field_map_overlay{args.suffix}.mp4"
    out_path = out_dir / out_name

    print(
        f"Rendering → {out_path} "
        f"(player_trail={args.player_trail_frames}, ball_trail={ball_trail_frames}, fps={fps})"
    )
    result = export_field_map_overlay(
        field_map_timeline=field_map_timeline,
        field_spec=field_spec,
        out_path=out_path,
        fps=fps,
        trail_frames=max(1, int(args.player_trail_frames)),
        ball_timeline=ball_timeline,
        display_hold_frames=args.display_hold_frames,
        display_fade_frames=args.display_fade_frames,
        display_max_speed_mps=args.display_max_speed_mps,
        ball_trail_frames=ball_trail_frames,
        ball_display_max_speed_mps=ball_display_max_speed_mps,
        pixels_per_meter=pixels_per_meter,
        pitch_style=pitch_style,
        render_style=render_style,
    )
    print(f"Done: {result['frames']} frames written to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
