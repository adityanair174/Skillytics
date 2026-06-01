"""Re-render field_map_overlay.mp4 from existing output JSONs.

This script re-renders the mini-map video without re-running inference.
It applies the current interpolation and drawing code to existing ball_timeline.json
and field_map_timeline.json files.

Usage:
    python scripts/rerender_field_map.py --output-dir output/game4_prokick_90s [--suffix _smooth]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Add product_pipeline to path
_repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_repo_root / "product_pipeline" / "src"))

from product_pipeline.ball_tracking import interpolate_ball_timeline, sanitise_ball_timeline
from product_pipeline.field_map_export import export_field_map_overlay
from product_pipeline.io_models import FieldSpec


def main() -> None:
    parser = argparse.ArgumentParser(description="Re-render field map overlay from existing JSONs.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Existing pipeline output directory.")
    parser.add_argument("--suffix", type=str, default="_smooth", help="Suffix appended to output filename (default: _smooth).")
    parser.add_argument("--trail-frames", type=int, default=45, help="Ball + player trail length in frames (default: 45).")
    parser.add_argument("--interpolate-max-gap", type=int, default=15, help="Max gap frames to interpolate ball positions (default: 15).")
    parser.add_argument("--field-map-timeline-path", type=Path, default=None, help="Optional explicit field_map_timeline JSON path.")
    parser.add_argument("--ball-timeline-path", type=Path, default=None, help="Optional explicit ball_timeline JSON path.")
    parser.add_argument("--display-hold-frames", type=int, default=0, help="Hold trusted player positions for this many missing frames.")
    parser.add_argument("--display-fade-frames", type=int, default=0, help="Fade trusted player positions for this many frames after hold.")
    parser.add_argument("--display-max-speed-mps", type=float, default=None, help="Optional speed guard for display persistence.")
    parser.add_argument("--field-length-m", type=float, default=None)
    parser.add_argument("--field-width-m", type=float, default=None)
    args = parser.parse_args()

    out_dir = args.output_dir.resolve()
    if not out_dir.is_dir():
        print(f"ERROR: output directory not found: {out_dir}", file=sys.stderr)
        sys.exit(1)

    # Load manifest to get field dimensions and fps
    manifest_path = out_dir / "run_manifest.json"
    manifest: dict = {}
    if manifest_path.exists():
        with manifest_path.open() as f:
            manifest = json.load(f)

    field_cfg = manifest.get("field", {})
    length_m = args.field_length_m or float(field_cfg.get("length_m", 37.25))
    width_m = args.field_width_m or float(field_cfg.get("width_m", 27.75))
    field_spec = FieldSpec(length_m=length_m, width_m=width_m)

    fps = float(manifest.get("field_map", {}).get("fps", 30.0))

    # Load field map timeline
    fmt_path = (args.field_map_timeline_path or (out_dir / "field_map_timeline.json")).resolve()
    if not fmt_path.exists():
        print(f"ERROR: field_map_timeline JSON not found: {fmt_path}", file=sys.stderr)
        sys.exit(1)
    with fmt_path.open() as f:
        field_map_timeline = json.load(f)
    print(f"Loaded field_map_timeline: {fmt_path} ({len(field_map_timeline.get('frames', []))} frames)")

    # Load ball timeline (optional)
    ball_timeline = None
    bt_path = (args.ball_timeline_path or (out_dir / "ball_timeline.json")).resolve()
    if bt_path.exists():
        with bt_path.open() as f:
            raw_bt = json.load(f)
        ball_timeline = raw_bt if isinstance(raw_bt, list) else raw_bt.get("frames", [])
        detected_before = sum(1 for f in ball_timeline if f.get("ball_detected"))
        print(f"Loaded ball_timeline: {bt_path} ({len(ball_timeline)} frames, {detected_before} detected)")

        # 1. Sanitise: velocity gate + re-entry guard
        ball_timeline = sanitise_ball_timeline(ball_timeline)
        after_sanitise = sum(1 for f in ball_timeline if f.get("ball_detected"))
        rejected_vel = sum(1 for f in ball_timeline if f.get("source") == "rejected_velocity")
        rejected_ree = sum(1 for f in ball_timeline if f.get("source") == "rejected_reentry")
        print(f"After sanitise: {after_sanitise} detected "
              f"(-{detected_before - after_sanitise} removed: "
              f"{rejected_vel} velocity-gate, {rejected_ree} re-entry)")

        # 2. Interpolate plausible gaps
        if args.interpolate_max_gap > 0:
            ball_timeline = interpolate_ball_timeline(ball_timeline, max_gap=args.interpolate_max_gap)
            detected_after = sum(1 for f in ball_timeline if f.get("ball_detected"))
            interp_added = detected_after - after_sanitise
            print(f"After interpolation (max_gap={args.interpolate_max_gap}): {detected_after} detected (+{interp_added} interpolated)")
    else:
        print("WARNING: ball_timeline.json not found — rendering without ball.")

    # Output path
    out_name = f"field_map_overlay{args.suffix}.mp4"
    out_path = out_dir / out_name

    print(f"Rendering → {out_path} (trail={args.trail_frames} frames, fps={fps})")
    result = export_field_map_overlay(
        field_map_timeline=field_map_timeline,
        field_spec=field_spec,
        out_path=out_path,
        fps=fps,
        trail_frames=args.trail_frames,
        ball_timeline=ball_timeline,
        display_hold_frames=args.display_hold_frames,
        display_fade_frames=args.display_fade_frames,
        display_max_speed_mps=args.display_max_speed_mps,
    )
    print(f"Done: {result['frames']} frames written to {out_path}")


if __name__ == "__main__":
    main()
