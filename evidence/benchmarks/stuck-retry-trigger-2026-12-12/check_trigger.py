"""Which slice-cameras would the stuck-camera retry (ball_stuck_retry.py) have tracked again?

Replays the retry's own test (``judge_camera`` with the still-lock rule's own guard, built from the run's calibration)
over the first-pass ball tracks that real slice runs saved, so the trigger is checked on the outputs production made:

  PYTHONPATH=product_pipeline/src python evidence/benchmarks/stuck-retry-trigger-2026-12-12/check_trigger.py \
      qf1=<live run dir> qf2=<live run dir> [--out summary.json]

A live run dir holds ``slices/chunk_*/{chunk.json,ball_left.json,ball_right.json}`` and ``inputs/`` (calibration
points, field spec, camera intrinsics, left.mp4/right.mp4), as deploy/aws/pilot/profile_finish.py downloads them.
Calibration settings are the prokick-qf ground's (fisheye undistortion, balance 0).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from product_pipeline import run_game
from product_pipeline.ball_stuck_retry import STILL_LOCK_SETTINGS, judge_camera, still_guard, still_lock_config
from product_pipeline.ball_tracking import default_product_ball_track_config_path, load_ball_track_config
from product_pipeline.calibrate_field import load_field_spec, solve_field_calibration


def guards(run: Path) -> dict:
    inputs = run / "inputs"
    argv = [
        "--left-video",
        str(inputs / "left.mp4"),
        "--right-video",
        str(inputs / "right.mp4"),
        "--calibration-points",
        str(inputs / "calibration_points.yaml"),
        "--field-spec",
        str(inputs / "field_spec.yaml"),
        "--camera-intrinsics",
        str(inputs / "camera_intrinsics.json"),
        "--undistort-mode",
        "fisheye",
        "--fisheye-balance",
        "0.0",
        "--output-dir",
        "unused",
    ]
    args = run_game.build_parser().parse_args(argv)
    calibration = solve_field_calibration(args.calibration_points, args.field_spec)
    _config, transforms = run_game.image_point_transforms_for(args)
    field_spec = load_field_spec(args.field_spec)
    margin = float(STILL_LOCK_SETTINGS["static_spot_still_off_pitch_m"])
    return {
        camera: still_guard(
            inputs / f"{camera}.mp4",
            np.asarray(calibration[f"{camera}_camera"]["homography_img_to_field"], dtype=np.float64),
            field_spec,
            transforms.get(f"{camera}_camera"),
            margin,
        )
        for camera in ("left", "right")
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", help="label=<live run dir>")
    parser.add_argument("--out", type=Path, default=None)
    ns = parser.parse_args()
    retry_config = still_lock_config(load_ball_track_config(default_product_ball_track_config_path()))
    min_frames = int(retry_config.static_spot_min_frames)
    summary: dict = {"min_frames": min_frames, "settings": STILL_LOCK_SETTINGS, "runs": {}}
    for spec in ns.runs:
        label, path = spec.split("=", 1)
        run = Path(path)
        guard = guards(run)
        rows = []
        chunks = sorted(run.glob("slices/chunk_*"), key=lambda p: int(p.name.split("_")[-1]))
        for chunk_dir in chunks:
            chunk = json.loads((chunk_dir / "chunk.json").read_text(encoding="utf-8"))["chunk"]
            for camera in ("left", "right"):
                payload = json.loads((chunk_dir / f"ball_{camera}.json").read_text(encoding="utf-8"))
                judged = judge_camera(payload, int(chunk["start"]), int(chunk["end"]), guard[camera], min_frames)
                rows.append({"slice": int(chunk["index"]), "camera": camera, **judged})
        summary["runs"][label] = {
            "slices": len(chunks),
            "retried": [f"{r['slice']}:{r['camera']}" for r in rows if r["stuck"]],
            "rows": rows,
        }
        for camera in ("left", "right"):
            mine = [r for r in rows if r["camera"] == camera]
            shares = " ".join(f"{100 * r['share']:.0f}{'*' if r['stuck'] else ''}" for r in mine)
            print(f"{label} {camera:5s} share % per slice (* = retried): {shares}")
    text = json.dumps(summary, indent=1)
    if ns.out:
        ns.out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
