"""Onboard a new game into the canonical pipeline with a manual field calibration.

Three steps, with one human-in-the-loop click step in the middle:

  1. prepare:  python -m product_pipeline.onboard_game prepare <video_dir> --game NAME [--time 120]
       Auto-detects cam0*/cam1* videos, extracts one synced frame from each, and
       generates a self-contained click tool (frames embedded). Open the printed
       HTML, click the field landmarks in both cameras, Download the clicks JSON.

  2. build:    python -m product_pipeline.onboard_game build --game NAME --clicks PATH
       Solves a per-camera point+line homography (checkerboard fisheye intrinsics)
       and writes product_pipeline/calibration/calibration_<game>_fisheye.yaml.

  3. run:      python -m product_pipeline.onboard_game run --game NAME [--clip-start 120 --clip-dur 20]
       Runs the canonical pipeline on a clip with the new calibration ->
       fused review_combo_overlay.mp4 (cam0 left, cam1 right, minimap below).
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import yaml

from . import calibration_from_clicks as cfc

REPO_ROOT = Path(__file__).resolve().parents[3]
PP = REPO_ROOT / "product_pipeline"
CALIB_DIR = PP / "calibration"
OUTPUT_ROOT = REPO_ROOT / "output"
CHECKERBOARD_INTRINSICS = CALIB_DIR / "camera_intrinsics_fisheye_checkerboard_runtime.json"
DEFAULT_FIELD_SPEC = CALIB_DIR / "field_37_25x27_75.yaml"
TEMPLATE = Path(__file__).parent / "assets" / "field_click_tool.template.html"
# `.vision`'s homebrew Python pyexpat needs the newer homebrew libexpat at runtime.
EXPAT_DYLD = "/opt/homebrew/opt/expat/lib"
VIDEO_EXTS = (".mp4", ".mov", ".MOV", ".MP4", ".avi", ".mkv")


def _frames_dir(game: str) -> Path:
    return OUTPUT_ROOT / f"{game}_manual_calibration_frames"


def _manifest_path(game: str) -> Path:
    return _frames_dir(game) / "onboard_manifest.json"


def _calibration_path(game: str) -> Path:
    return CALIB_DIR / f"calibration_{game}_fisheye.yaml"


def _detect_pair(video_dir: Path) -> Tuple[Path, Path]:
    def find(prefix: str) -> Path:
        hits = sorted(p for p in video_dir.iterdir() if p.name.startswith(prefix) and p.suffix in VIDEO_EXTS)
        if not hits:
            raise SystemExit(f"No {prefix}* video found in {video_dir}")
        if len(hits) > 1:
            print(f"  note: multiple {prefix}* videos, using {hits[0].name}")
        return hits[0]

    return find("cam0"), find("cam1")


def _probe(video: Path) -> Tuple[int, int, float]:
    cap = cv2.VideoCapture(str(video))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    return w, h, fps


def _extract_frame(video: Path, time_s: float, out_png: Path) -> None:
    subprocess.run(
        ["ffmpeg", "-nostdin", "-ss", str(time_s), "-i", str(video), "-frames:v", "1", "-y", str(out_png)],
        check=True,
        capture_output=True,
    )


def _data_uri(png: Path) -> str:
    img = cv2.imread(str(png))
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


def _point_options_html(field: cfc.FieldSpec) -> str:
    L, W = field.length_m, field.width_m
    opts = ['      <option value="C">Custom full point: enter L,W</option>']
    for lm in cfc.field_landmarks(field):
        opts.append(f'      <option value="F:{lm["L"]:g},{lm["W"]:g}">{lm["label"]}</option>')
    for val, label in [
        ("W:0", "Line only: far touchline W=0"),
        (f"W:{W:g}", f"Line only: near touchline W={W:g}"),
        (f"L:{L / 2:g}", f"Line only: midline L={L / 2:g}"),
        ("L:0", "Line only: left goal line L=0"),
        (f"L:{L:g}", f"Line only: right goal line L={L:g}"),
    ]:
        opts.append(f'      <option value="{val}">{label}</option>')
    return "\n".join(opts)


def cmd_prepare(args: argparse.Namespace) -> int:
    game = args.game
    field = cfc.FieldSpec(length_m=args.length, width_m=args.width, goal_width_m=args.goal_width)
    if args.left and args.right:
        left, right = Path(args.left), Path(args.right)
    else:
        if not args.video_dir:
            raise SystemExit("Provide a video_dir or both --left and --right")
        left, right = _detect_pair(Path(args.video_dir))
    for v in (left, right):
        if not v.exists():
            raise SystemExit(f"Missing video: {v}")

    fdir = _frames_dir(game)
    fdir.mkdir(parents=True, exist_ok=True)
    _, _, fps = _probe(left)
    frame_no = int(round(args.time * fps))
    left_png = fdir / f"left_frame_{frame_no}_raw.png"
    right_png = fdir / f"right_frame_{frame_no}_raw.png"
    print(f"extracting frames at t={args.time}s (frame {frame_no}) ...")
    _extract_frame(left, args.time, left_png)
    _extract_frame(right, args.time, right_png)

    frames = [
        {"cam": "cam0", "side": "left", "frame": frame_no, "file": left_png.name, "data": _data_uri(left_png)},
        {"cam": "cam1", "side": "right", "frame": frame_no, "file": right_png.name, "data": _data_uri(right_png)},
    ]
    clicks_name = f"{game}_clicks.json"
    html = TEMPLATE.read_text()
    html = (
        html.replace("__GAME__", game)
        .replace("__CLICKS_NAME__", clicks_name)
        .replace("__POINT_OPTIONS__", _point_options_html(field))
        .replace("__FRAMES_JSON__", json.dumps(frames))
    )
    tool = fdir / f"{game}_field_click_tool.html"
    tool.write_text(html)

    _manifest_path(game).write_text(
        json.dumps(
            {
                "game": game,
                "left_video": str(left),
                "right_video": str(right),
                "frame_time_s": args.time,
                "frame_no": frame_no,
                "frames": {"cam0": str(left_png), "cam1": str(right_png)},
                "field": {"length_m": field.length_m, "width_m": field.width_m, "goal_width_m": field.goal_width_m},
            },
            indent=2,
        )
    )

    print(f"\nclick tool: {tool}")
    print("Open it, click landmarks in cam0 then cam1, then Download the clicks JSON.")
    print(f"Then:  python -m product_pipeline.onboard_game build --game {game} --clicks <path-to-{clicks_name}>")
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    game = args.game
    mani = _read_manifest(game)
    fld = (mani or {}).get("field", {})
    field = cfc.FieldSpec(
        length_m=args.length if args.length else fld.get("length_m", 37.25),
        width_m=args.width if args.width else fld.get("width_m", 27.75),
        goal_width_m=args.goal_width if args.goal_width else fld.get("goal_width_m", 3.5),
    )
    clicks = json.loads(Path(args.clicks).read_text())
    intr = cfc.load_intrinsics(CHECKERBOARD_INTRINSICS)
    payload, audit = cfc.build_calibration_payload(clicks, intr, field)

    out = Path(args.out) if args.out else _calibration_path(game)
    out.write_text(yaml.safe_dump(payload, sort_keys=False))
    print(f"==== {game} calibration ====")
    for cam, a in audit.items():
        mean = a["full_point_mean_error_m"]
        mx = a["full_point_max_error_m"]
        mean_s = f"{mean:.3f} m" if mean is not None else "n/a (lines only)"
        max_s = f"{mx:.3f} m" if mx is not None else ""
        print(
            f"  {cam}: {a['full_points']} full pts, {a['line_groups']} line groups; reproj mean={mean_s} {('max=' + max_s) if max_s else ''}"
        )
    print(f"wrote {out}")
    print(f"Then:  python -m product_pipeline.onboard_game run --game {game}")
    return 0


def _read_manifest(game: str) -> Optional[Dict[str, Any]]:
    p = _manifest_path(game)
    return json.loads(p.read_text()) if p.exists() else None


def _ball_defaults() -> Dict[str, Optional[str]]:
    for cfg in (PP / "configs" / "local" / "launch.local.yaml", PP / "configs" / "launch.default.yaml"):
        if cfg.exists():
            data = yaml.safe_load(cfg.read_text()) or {}
            if data.get("ball_weights") or data.get("ball_config"):
                return {"ball_weights": data.get("ball_weights"), "ball_config": data.get("ball_config")}
    return {"ball_weights": None, "ball_config": None}


def cmd_run(args: argparse.Namespace) -> int:
    game = args.game
    mani = _read_manifest(game)
    if not mani:
        raise SystemExit(f"No manifest for '{game}'. Run `prepare` first.")
    calib = _calibration_path(game)
    if not calib.exists():
        raise SystemExit(f"No calibration {calib}. Run `build --game {game} --clicks ...` first.")

    clip_start = args.clip_start if args.clip_start is not None else mani.get("frame_time_s", 120)
    clips_dir = OUTPUT_ROOT / f"{game}_onboard_clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    left_clip = clips_dir / f"{game}_cam0_{int(args.clip_dur)}s.mp4"
    right_clip = clips_dir / f"{game}_cam1_{int(args.clip_dur)}s.mp4"
    for src, dst in [(mani["left_video"], left_clip), (mani["right_video"], right_clip)]:
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-ss",
                str(clip_start),
                "-i",
                str(src),
                "-t",
                str(args.clip_dur),
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "20",
                "-an",
                "-y",
                str(dst),
            ],
            check=True,
            capture_output=True,
        )

    out_dir = Path(args.output_dir) if args.output_dir else OUTPUT_ROOT / f"{game}_onboarded"
    balls = _ball_defaults()
    argv = [
        sys.executable,
        "-u",
        "-m",
        "product_pipeline.run_game",
        "--left-video",
        str(left_clip),
        "--right-video",
        str(right_clip),
        "--calibration-points",
        str(calib),
        "--field-spec",
        str(args.field_spec or DEFAULT_FIELD_SPEC),
        "--camera-intrinsics",
        str(CHECKERBOARD_INTRINSICS),
        "--undistort-mode",
        "fisheye",
        "--fisheye-balance",
        "0.0",
        "--output-dir",
        str(out_dir),
    ]
    if balls["ball_weights"]:
        argv += ["--ball-weights", str(REPO_ROOT / balls["ball_weights"])]
    if balls["ball_config"]:
        argv += ["--ball-config", str(REPO_ROOT / balls["ball_config"])]

    env = {
        **os.environ,
        "DYLD_LIBRARY_PATH": EXPAT_DYLD + ":" + os.environ.get("DYLD_LIBRARY_PATH", ""),
        "PYTHONPATH": str(PP / "src") + ":" + os.environ.get("PYTHONPATH", ""),
    }

    if args.dry_run:
        print("DRY RUN — would execute:\n  " + " ".join(argv))
        print(f"  output -> {out_dir}/review_combo_overlay.mp4")
        return 0
    print(f"running pipeline on {game} ({args.clip_dur}s from t={clip_start}s)  [CPU, ~1 fps] ...")
    proc = subprocess.run(argv, cwd=str(REPO_ROOT), env=env)
    if proc.returncode == 0:
        print(f"\nDONE -> {out_dir}/review_combo_overlay.mp4")
    return proc.returncode


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Onboard a new game with a manual field calibration")
    sub = p.add_subparsers(dest="cmd", required=True)

    def field_args(sp):
        sp.add_argument("--length", type=float, default=0.0, help="field length m (default 37.25 / manifest)")
        sp.add_argument("--width", type=float, default=0.0, help="field width m (default 27.75 / manifest)")
        sp.add_argument("--goal-width", type=float, default=0.0, help="goal width m (default 3.5 / manifest)")

    pp = sub.add_parser("prepare", help="extract frames + generate click tool")
    pp.add_argument("video_dir", nargs="?", help="dir containing cam0*/cam1* videos")
    pp.add_argument("--left")
    pp.add_argument("--right")
    pp.add_argument("--game", required=True)
    pp.add_argument("--time", type=float, default=120.0, help="timestamp (s) for the calibration frame")
    pp.add_argument("--length", type=float, default=37.25)
    pp.add_argument("--width", type=float, default=27.75)
    pp.add_argument("--goal-width", type=float, default=3.5)
    pp.set_defaults(func=cmd_prepare)

    pb = sub.add_parser("build", help="solve calibration from clicks")
    pb.add_argument("--game", required=True)
    pb.add_argument("--clicks", required=True)
    pb.add_argument("--out", default=None)
    field_args(pb)
    pb.set_defaults(func=cmd_build)

    pr = sub.add_parser("run", help="run the pipeline with the new calibration")
    pr.add_argument("--game", required=True)
    pr.add_argument("--clip-start", type=float, default=None)
    pr.add_argument("--clip-dur", type=float, default=20.0)
    pr.add_argument("--output-dir", default=None)
    pr.add_argument("--field-spec", default=None)
    pr.add_argument("--dry-run", action="store_true")
    pr.set_defaults(func=cmd_run)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
