"""Why the ball tracker runs its broad searches, and whether they pay off (BALL_SWEEP_BUDGET_2026_10.md).

`track` runs the production ball tracker on one camera of a match with the search log on
(`log_sweeps`: one record per detector search, local or broad) and writes the camera's ball
timeline next to the log. The log only records, so the timeline is the one a normal run gives.

  DYLD_LIBRARY_PATH=/opt/homebrew/opt/expat/lib PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONPATH=product_pipeline/src \\
  caffeinate -i .vision/bin/python -m product_pipeline.research.ball_sweep_budget track --camera left \\
    --left-video <cam0.mp4> --right-video <cam1.mp4> --calibration-points <calibration.yaml> \\
    --camera-intrinsics <intrinsics.json> --field-spec product_pipeline/calibration/field_37_25x27_75.yaml \\
    --undistort-mode fisheye --fisheye-balance 0.0 --start 9000 --frames 1800 --output-dir <run>

`analyze` joins both cameras' logs with their timelines projected to the pitch and writes
`budget.json` and figures into the run folder (same calibration arguments, `--run-dir <run>`).
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np

from product_pipeline.ball_tracking import default_product_ball_track_config_path, load_ball_track_config
from product_pipeline.calibrate_field import load_field_spec, solve_field_calibration

CAMERAS = ("left", "right")


def _calibration_args(args: argparse.Namespace):
    """run_game's own reading of the calibration: the homographies and per-camera image-point transforms."""
    from product_pipeline import run_game

    game_args = run_game.build_parser().parse_args(
        [
            "--left-video",
            str(args.left_video),
            "--right-video",
            str(args.right_video),
            "--calibration-points",
            str(args.calibration_points),
            "--field-spec",
            str(args.field_spec),
            "--output-dir",
            "/tmp/unused",
            *(["--camera-intrinsics", str(args.camera_intrinsics)] if args.camera_intrinsics else []),
            *(["--undistort-mode", str(args.undistort_mode)] if args.undistort_mode else []),
            *(["--fisheye-balance", str(args.fisheye_balance)] if args.fisheye_balance is not None else []),
        ]
    )
    _, transforms = run_game.image_point_transforms_for(game_args)
    calibration = solve_field_calibration(args.calibration_points, args.field_spec)
    homographies = {
        camera: np.asarray(calibration[f"{camera}_camera"]["homography_img_to_field"], dtype=np.float64)
        for camera in CAMERAS
    }
    return homographies, {camera: transforms.get(f"{camera}_camera") for camera in CAMERAS}


def _git(*argv: str) -> str:
    try:
        return subprocess.run(["git", *argv], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def track(args: argparse.Namespace) -> int:
    from product_pipeline.ball_tracking import run_ball_tracking_single_camera
    from product_pipeline.compute_profile import resolve_compute_profile

    homographies, transforms = _calibration_args(args)
    field_spec = load_field_spec(args.field_spec)
    config_path = args.ball_config or default_product_ball_track_config_path()
    config = load_ball_track_config(config_path)
    profile = resolve_compute_profile(args.compute_profile)
    videos = {"left": args.left_video, "right": args.right_video}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for camera in CAMERAS if args.camera == "both" else (args.camera,):
        started = time.time()
        result = run_ball_tracking_single_camera(
            video_path=videos[camera],
            camera_id=camera,
            weights_path=args.weights,
            model_name=args.model_name,
            homography_img_to_field=homographies[camera],
            field_spec=field_spec,
            config=config,
            image_point_transform=transforms[camera],
            compute_profile=profile,
            start_frame=int(args.start),
            end_frame=int(args.start) + int(args.frames),
            log_sweeps=True,
        )
        wall_s = time.time() - started
        log = result.pop("sweep_log")
        with (args.output_dir / f"sweep_log_{camera}.jsonl").open("w", encoding="utf-8") as f:
            for record in log:
                f.write(json.dumps(record) + "\n")
        (args.output_dir / f"ball_{camera}.json").write_text(json.dumps(result), encoding="utf-8")
        manifest = {
            "camera": camera,
            "video": str(videos[camera]),
            "start_frame": int(args.start),
            "frames": int(args.frames),
            "ball_config": str(config_path),
            "weights": str(args.weights),
            "compute_profile": profile.to_dict(),
            "calibration_points": str(args.calibration_points),
            "camera_intrinsics": str(args.camera_intrinsics),
            "undistort_mode": args.undistort_mode,
            "fisheye_balance": args.fisheye_balance,
            "wall_s": round(wall_s, 1),
            "searches_logged": len(log),
            "git_commit": _git("rev-parse", "HEAD"),
            "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
            "machine": platform.platform(),
            "argv": sys.argv,
        }
        (args.output_dir / f"manifest_{camera}.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        print(json.dumps({k: manifest[k] for k in ("camera", "wall_s", "searches_logged")}), flush=True)
    return 0


def _add_calibration_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--left-video", type=Path, required=True)
    parser.add_argument("--right-video", type=Path, required=True)
    parser.add_argument("--calibration-points", type=Path, required=True)
    parser.add_argument("--camera-intrinsics", type=Path, default=None)
    parser.add_argument("--field-spec", type=Path, required=True)
    parser.add_argument("--undistort-mode", default=None)
    parser.add_argument("--fisheye-balance", type=float, default=None)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("track", help="track one or both cameras with the search log on")
    _add_calibration_arguments(run)
    run.add_argument("--camera", choices=("left", "right", "both"), default="both")
    run.add_argument("--start", type=int, required=True)
    run.add_argument("--frames", type=int, required=True)
    run.add_argument("--weights", type=Path, default=Path("models/ball-rfdetr-base-phase2i.pth"))
    run.add_argument("--model-name", default="rfdetr-base")
    run.add_argument("--ball-config", type=Path, default=None, help="default: the production config")
    run.add_argument("--compute-profile", default="standard")
    run.add_argument("--output-dir", type=Path, required=True)
    run.set_defaults(func=track)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
