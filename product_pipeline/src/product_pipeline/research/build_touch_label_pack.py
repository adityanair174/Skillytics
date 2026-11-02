"""Build a touch labelling pack from a finished run: side-by-side clips of a few stretches of the match.

Touches, possession and passing come from when and by whom the ball is played, and nothing has measured that
yet. The pack cuts each chosen stretch (a window of aligned frames) out of the exact videos the run read, both
cameras side by side, frame for frame, so clip frame k is aligned frame ``start + k``. A person marks every
touch on it with ``serve_touch_labeler`` (a click on the player, the team, the frame), and
``evaluate_touch_labels`` scores this run or any later run over the same videos against those marks.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

PACK_SCHEMA = "touch_label_pack/1"
SIDES = ("left", "right")


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"JSON payload must be an object: {path}")
    return payload


def parse_window(text: str) -> tuple[float, float]:
    """``MM:SS-MM:SS`` (match clock from the first aligned frame) -> (start_s, end_s)."""
    try:
        start, end = text.split("-")

        def seconds(clock: str) -> float:
            minutes, secs = clock.strip().split(":")
            return int(minutes) * 60 + float(secs)

        start_s, end_s = seconds(start), seconds(end)
    except ValueError as exc:
        raise ValueError(f"Window must look like 03:00-08:00, not {text!r}") from exc
    if end_s <= start_s:
        raise ValueError(f"Window ends before it starts: {text!r}")
    return start_s, end_s


def run_alignment(manifest: Dict[str, Any]) -> Dict[str, int]:
    alignment = manifest.get("alignment") or {}
    if alignment.get("right_frames") or (manifest.get("inputs") or {}).get("frame_times"):
        raise ValueError("Runs paired by frame times are not supported: one offset per match only")
    return {
        "left_start_frame": int(alignment["left_start_frame"]),
        "right_start_frame": int(alignment["right_start_frame"]),
        "aligned_frames": int(alignment["aligned_frames"]),
    }


def window_frames(start_s: float, end_s: float, fps: float, aligned_frames: int) -> tuple[int, int]:
    start = int(round(start_s * fps))
    end = min(int(round(end_s * fps)), aligned_frames)
    if start >= end:
        raise ValueError(f"Window {start_s}-{end_s} s is outside the run's {aligned_frames} aligned frames")
    return start, end


def clip_command(
    videos: Dict[str, str],
    starts: Dict[str, int],
    start_aligned: int,
    frames: int,
    fps: float,
    panels: Sequence[str],
    panel_width: int,
    out: Path,
) -> List[str]:
    """ffmpeg: each camera from its own first frame of the window, scaled, side by side, ``frames`` frames.
    Input seeking with a re-encode is frame-exact on the constant-rate remuxes the pipeline reads."""
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
    for side in panels:
        first = starts[side] + start_aligned
        cmd += ["-ss", f"{first / fps:.6f}", "-i", videos[side]]
    scaled = "".join(f"[{i}:v]scale={panel_width}:-2,setsar=1[p{i}];" for i in range(len(panels)))
    stack = "".join(f"[p{i}]" for i in range(len(panels))) + f"hstack=inputs={len(panels)}[v]"
    cmd += ["-filter_complex", scaled + stack, "-map", "[v]", "-frames:v", str(frames), "-r", f"{fps:g}"]
    cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-g", "15", "-pix_fmt", "yuv420p", "-an"]
    cmd += ["-movflags", "+faststart", str(out)]
    return cmd


def build_touch_label_pack(
    run_dir: Path,
    out_dir: Path,
    windows: Sequence[str],
    panels: Sequence[str] = SIDES,
    panel_width: int = 1280,
    team_notes: Optional[Dict[str, str]] = None,
    left_video: Optional[Path] = None,
    right_video: Optional[Path] = None,
) -> Dict[str, Any]:
    run_dir = run_dir.resolve()
    pack_json = out_dir / "pack.json"
    if (out_dir / "labels.json").exists():
        raise FileExistsError(f"{out_dir} already has labels.json; build the pack somewhere else")
    if sorted(panels) != sorted(SIDES):
        raise ValueError(f"panels must name left and right once each, not {list(panels)}")
    manifest = _load_json(run_dir / "run_manifest.json")
    inputs = manifest.get("inputs") or {}
    fps = float(manifest.get("fps") or (manifest.get("settings") or {}).get("identity", {}).get("fps") or 30.0)
    alignment = run_alignment(manifest)
    videos = {
        "left": str((left_video or Path(inputs["left_video"])).resolve()),
        "right": str((right_video or Path(inputs["right_video"])).resolve()),
    }
    for side, path in videos.items():
        if not Path(path).is_file():
            raise FileNotFoundError(f"{side} video not found: {path}")
    sizes = (manifest.get("distance_quality") or {}).get("runtime_video_sizes_px") or {}
    source_size = {
        side: [int(sizes[f"{side}_camera"]["width_px"]), int(sizes[f"{side}_camera"]["height_px"])]
        if f"{side}_camera" in sizes
        else [1920, 1080]
        for side in SIDES
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "clips").mkdir(exist_ok=True)
    starts = {"left": alignment["left_start_frame"], "right": alignment["right_start_frame"]}
    built: List[Dict[str, Any]] = []
    for i, text in enumerate(windows, start=1):
        start_s, end_s = parse_window(text)
        start, end = window_frames(start_s, end_s, fps, alignment["aligned_frames"])
        clip = Path("clips") / f"w{i}.mp4"
        cmd = clip_command(videos, starts, start, end - start, fps, panels, panel_width, out_dir / clip)
        subprocess.run(cmd, check=True)
        built.append({"id": f"w{i}", "label": text, "start_aligned": start, "end_aligned": end, "clip": str(clip)})
    pack = {
        "schema": PACK_SCHEMA,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_dir": str(run_dir),
        "fps": fps,
        "videos": videos,
        "alignment": alignment,
        "panels": list(panels),
        "panel_width": int(panel_width),
        "source_size": source_size,
        "windows": built,
        "team_notes": dict(team_notes or {}),
    }
    pack_json.write_text(json.dumps(pack, indent=1), encoding="utf-8")
    return pack


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a touch labelling pack (side-by-side clips) from a run.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--window", action="append", required=True, help="MM:SS-MM:SS on the match clock; repeat.")
    parser.add_argument(
        "--panels",
        default="left,right",
        help="Screen order of the cameras, e.g. right,left when the run's right camera films the left half.",
    )
    parser.add_argument("--panel-width", type=int, default=1280)
    parser.add_argument("--team-a", default="", help="How to recognise team A (shown while labelling).")
    parser.add_argument("--team-b", default="", help="How to recognise team B.")
    parser.add_argument("--left-video", type=Path, default=None, help="Defaults to the run manifest's left_video.")
    parser.add_argument("--right-video", type=Path, default=None)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    pack = build_touch_label_pack(
        args.run_dir,
        args.out_dir,
        args.window,
        panels=[p.strip() for p in args.panels.split(",")],
        panel_width=args.panel_width,
        team_notes={"A": args.team_a, "B": args.team_b},
        left_video=args.left_video,
        right_video=args.right_video,
    )
    for window in pack["windows"]:
        frames = window["end_aligned"] - window["start_aligned"]
        print(f"{window['id']} {window['label']}: {frames} frames -> {args.out_dir / window['clip']}")
    print(f"pack={args.out_dir / 'pack.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
