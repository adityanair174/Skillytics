"""Render per-camera overlay videos (players + ball) on the real footage.

The pipeline's global_overlay.mp4 is a combined side-by-side with players only.
This produces separate left/right camera videos that also show the ball, by
re-projecting the fused ball field position back onto each camera's raw frame
(field -> inverse homography -> fisheye re-distort; round-trip verified exact).
The ball is drawn only on the camera that detected it for that frame.

Usage:
    .venv-detector/bin/python scripts/render_per_camera_overlays.py <run_dir> \
        [--left-video PATH] [--right-video PATH]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(REPO / "product_pipeline" / "src"))
from product_pipeline.calibrate_field import solve_field_calibration
from product_pipeline.metric_projection import make_image_point_transform

CAL = REPO / "product_pipeline" / "calibration" / "calibration_b_fisheye_10pt.yaml"
FIELD = REPO / "product_pipeline" / "calibration" / "field_37_25x27_75.yaml"
INTR = REPO / "product_pipeline" / "calibration" / "camera_intrinsics_fisheye_runtime_b.json"


def _color(tid: int):
    rng = (37 * (tid + 1)) % 255, (91 * (tid + 1)) % 255, (151 * (tid + 1)) % 255
    return int(rng[0]), int(rng[1]), int(rng[2])


def _field_to_raw(field_xy, Hinv, K, D, P):
    """field (m) -> undistorted px -> raw distorted px."""
    u = cv2.perspectiveTransform(np.array([[[field_xy[0], field_xy[1]]]], float), Hinv)[0, 0]
    norm = np.array([[[(u[0] - P[0, 2]) / P[0, 0], (u[1] - P[1, 2]) / P[1, 1]]]], float)
    raw = cv2.fisheye.distortPoints(norm, K, D.reshape(-1, 1))[0, 0]
    return float(raw[0]), float(raw[1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--left-video", type=Path, default=None)
    ap.add_argument("--right-video", type=Path, default=None)
    args = ap.parse_args()
    run = args.run_dir

    calib = solve_field_calibration(CAL, FIELD)
    intr = json.load(open(INTR))["cameras"]
    ball_tl = json.load(open(run / "ball_timeline.json"))
    ball_frames = ball_tl if isinstance(ball_tl, list) else ball_tl.get("frames", [])

    videos = {
        "left": args.left_video or (run / "validation_inputs" / "game4_cam0_10s.mp4"),
        "right": args.right_video or (run / "validation_inputs" / "game4_cam1_10s.mp4"),
    }
    det_files = {"left": run / "detections_left_tracks.json", "right": run / "detections_right_tracks.json"}

    for cam in ("left", "right"):
        src = videos[cam]
        if not Path(src).exists():
            print(f"  SKIP {cam}: source video not found: {src}")
            continue
        H = np.asarray(calib[f"{cam}_camera"]["homography_img_to_field"], float)
        Hinv = np.linalg.inv(H)
        t = make_image_point_transform("fisheye", intr[f"{cam}_camera"], fisheye_balance=0.0)
        K, D, P = t.K, t.dist, t.P

        dets = json.load(open(det_files[cam])).get("frames", [])
        # ball drawn only on the camera that detected it
        ball_by_idx = {
            int(f["aligned_frame_index"]): f["ball_xy_m"]
            for f in ball_frames
            if f.get("ball_detected") and f.get("camera_id") == cam
        }

        cap = cv2.VideoCapture(str(src))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        out_path = run / f"{cam}_camera_overlay.mp4"
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

        i = 0
        ball_drawn = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            # players
            if i < len(dets):
                for tr in dets[i].get("tracks", []):
                    if tr.get("class_name") != "person":
                        continue
                    x1, y1, x2, y2 = [int(v) for v in tr["bbox_xyxy"]]
                    tid = int(tr.get("global_player_id") or tr.get("local_track_id") or 0)
                    c = _color(tid)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), c, 2)
                    cv2.putText(frame, f"P{tid}", (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 2)
            # ball
            if i in ball_by_idx:
                bx, by = _field_to_raw(ball_by_idx[i], Hinv, K, D, P)
                if 0 <= bx < w and 0 <= by < h:
                    cv2.circle(frame, (int(bx), int(by)), 14, (0, 165, 255), 3)
                    cv2.circle(frame, (int(bx), int(by)), 3, (0, 165, 255), -1)
                    cv2.putText(frame, "BALL", (int(bx) + 16, int(by)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
                    ball_drawn += 1
            cv2.putText(frame, f"{cam.upper()}  frame {i}", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            writer.write(frame)
            i += 1
        cap.release()
        writer.release()
        print(f"  wrote {out_path.name}: {i} frames, ball on {ball_drawn} frames")


if __name__ == "__main__":
    main()
