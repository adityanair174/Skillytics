"""Build a ball-tracker field-of-play mask for one camera, with a preview to check it by eye.

The mask is what ``run_game`` builds internally when ``field_of_play_filter_enabled`` is set;
this tool writes it to a file so ``research.run_ball_track_v2 --field-of-play-mask`` (and the
paired benchmark) can use it on clips that have a calibration. Always look at the preview: a
mask from the wrong pose or camera swaps the pitch for the stands.

Usage (from the repo root):
  DYLD_LIBRARY_PATH=/opt/homebrew/opt/expat/lib PYTHONPATH=product_pipeline/src \\
  .vision/bin/python -m product_pipeline.research.build_field_of_play_mask \\
    --calibration-points product_pipeline/calibration/calibration_game4_pose_recovered.yaml \\
    --camera left_camera \\
    --camera-intrinsics product_pipeline/calibration/camera_intrinsics_fisheye_checkerboard_runtime.json \\
    --video data/test_videos/paired_benchmark_v2/anchor_jan19_cam0.mp4 \\
    --out masks/anchor_jan19_cam0.npz --preview masks/anchor_jan19_cam0.jpg
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from ..calibrate_field import load_field_spec, solve_field_calibration
from ..field_of_play import build_field_of_play_mask
from ..metric_projection import make_image_point_transform
from ..run_game import _resolve_projection_config

DEFAULT_FIELD_SPEC = Path(__file__).resolve().parents[3] / "calibration" / "field_37_25x27_75.yaml"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--calibration-points", type=Path, required=True)
    parser.add_argument("--camera", choices=("left_camera", "right_camera"), required=True)
    parser.add_argument("--camera-intrinsics", type=Path, default=None)
    parser.add_argument("--undistort-mode", choices=("none", "pinhole", "fisheye"), default="fisheye")
    parser.add_argument("--fisheye-balance", type=float, default=0.0)
    parser.add_argument("--field-spec", type=Path, default=DEFAULT_FIELD_SPEC)
    parser.add_argument(
        "--video", type=Path, required=True, help="A clip from this camera and pose (frame size + preview)."
    )
    parser.add_argument("--frame", type=int, default=0, help="Frame to draw the preview on.")
    parser.add_argument("--margin-m", type=float, default=3.0)
    parser.add_argument("--cell-px", type=int, default=8, help="grid cell (the warm-up pitch guard uses 2)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--preview", type=Path, default=None)
    args = parser.parse_args(argv)

    calibration = solve_field_calibration(args.calibration_points, args.field_spec)
    projection = _resolve_projection_config(
        args.calibration_points,
        undistort_mode=args.undistort_mode,
        intrinsics_json=args.camera_intrinsics,
        fisheye_balance=args.fisheye_balance,
    )
    transform = make_image_point_transform(
        str(projection["mode"]),
        projection["camera_intrinsics"].get(args.camera),
        fisheye_balance=projection.get("fisheye_balance"),
    )
    cap = cv2.VideoCapture(str(args.video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError(f"Cannot read frame {args.frame} of {args.video}")
    height, width = frame.shape[:2]
    mask = build_field_of_play_mask(
        width,
        height,
        np.asarray(calibration[args.camera]["homography_img_to_field"], dtype=np.float64),
        load_field_spec(args.field_spec),
        transform,
        margin_m=args.margin_m,
        cell_px=args.cell_px,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    mask.save(args.out)
    summary = {
        "out": str(args.out),
        "calibration_points": str(args.calibration_points),
        "camera": args.camera,
        "camera_intrinsics": str(projection.get("intrinsics_path")),
        "video": str(args.video),
        "margin_m": args.margin_m,
        "cell_px": args.cell_px,
        "frame_coverage": round(mask.coverage, 4),
    }
    if args.preview is not None:
        inside = cv2.resize(mask.inside.astype(np.uint8) * 255, (width, height), interpolation=cv2.INTER_NEAREST)
        shaded = frame.copy()
        shaded[inside == 0] = (shaded[inside == 0] * 0.35).astype(np.uint8)
        contours, _ = cv2.findContours(inside, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(shaded, contours, -1, (0, 255, 255), 3)
        label = f"{args.video.stem}  {args.camera}  pitch + {args.margin_m:g} m"
        cv2.putText(shaded, label, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 255), 3)
        args.preview.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.preview), shaded, [cv2.IMWRITE_JPEG_QUALITY, 85])
        summary["preview"] = str(args.preview)
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
