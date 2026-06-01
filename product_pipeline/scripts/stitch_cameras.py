#!/usr/bin/env python3
"""
Stitch cam0 (left) and cam1 (right) into a single panoramic image.

Uses the product camera intrinsics for undistortion and OpenCV's Stitcher
in PANORAMA mode. Bottom-pads frames before stitching so the Stitcher's
internal rectangular crop doesn't eat into the real bottom-of-field content.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def load_intrinsics(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def undistort_frame(frame: np.ndarray, K: np.ndarray, dist: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    new_K, roi = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), alpha=0.0)
    und = cv2.undistort(frame, K, dist, None, new_K)
    x, y, rw, rh = roi
    if rw > 0 and rh > 0:
        und = und[y : y + rh, x : x + rw]
    return und


def extract_frame(video_path: Path, frame_num: int = 0) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video_path}")
    if frame_num > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise RuntimeError(f"Cannot read frame {frame_num} from {video_path}")
    return frame


def pad_bottom_replicate(frame: np.ndarray, pad: int) -> np.ndarray:
    """Extend frame downward by repeating the last row."""
    padded = np.zeros((frame.shape[0] + pad, frame.shape[1], 3), dtype=np.uint8)
    padded[: frame.shape[0]] = frame
    for i in range(pad):
        padded[frame.shape[0] + i] = frame[-1]
    return padded


def stitch_full(left: np.ndarray, right: np.ndarray, bottom_pad: int = 200) -> np.ndarray:
    """
    Stitch via OpenCV Stitcher, preserving the full bottom extent.

    Pads both frames at the bottom before estimateTransform so the
    Stitcher's internal crop eats into the padding instead of the real
    field content. Then trims rows that are <10% real content.
    """
    left_p = pad_bottom_replicate(left, bottom_pad)
    right_p = pad_bottom_replicate(right, bottom_pad)

    stitcher = cv2.Stitcher.create(cv2.Stitcher_PANORAMA)
    stitcher.setWaveCorrection(False)

    status = stitcher.estimateTransform([left_p, right_p])
    if status != cv2.Stitcher_OK:
        raise RuntimeError(f"estimateTransform failed (status={status})")

    status, pano = stitcher.composePanorama([left_p, right_p])
    if status != cv2.Stitcher_OK:
        raise RuntimeError(f"composePanorama failed (status={status})")

    gray = cv2.cvtColor(pano, cv2.COLOR_BGR2GRAY)
    w = pano.shape[1]

    # Trim rows from the bottom where <10% of pixels have content
    last_good = pano.shape[0] - 1
    for row in range(pano.shape[0] - 1, -1, -1):
        coverage = np.sum(gray[row] > 2) / w
        if coverage >= 0.10:
            last_good = row
            break

    # Trim empty columns on left/right
    col_content = np.any(gray > 2, axis=0)
    cols = np.where(col_content)[0]
    first_col = cols[0] if len(cols) else 0
    last_col = cols[-1] + 1 if len(cols) else w

    pano = pano[: last_good + 1, first_col:last_col]
    return pano


def main():
    parser = argparse.ArgumentParser(description="Stitch cam0 (left) + cam1 (right)")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("/Users/adityanair/Desktop/Footy-videos-Adi/Markings"),
    )
    parser.add_argument(
        "--intrinsics",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "calibration" / "camera_intrinsics.json",
    )
    parser.add_argument("--frame", type=int, default=60, help="Frame number to extract")
    parser.add_argument("--out", type=Path, default=None, help="Output path (default: input-dir/stitched.png)")
    parser.add_argument("--no-undistort", action="store_true", help="Skip undistortion")
    parser.add_argument("--bottom-pad", type=int, default=200, help="Bottom padding to prevent crop")
    args = parser.parse_args()

    out_path = args.out or args.input_dir / "stitched.png"

    cam0_path = sorted(args.input_dir.glob("cam0_*.mp4"))[0]
    cam1_path = sorted(args.input_dir.glob("cam1_*.mp4"))[0]
    print(f"cam0 (left):  {cam0_path.name}")
    print(f"cam1 (right): {cam1_path.name}")

    print(f"Extracting frame {args.frame} from both videos...")
    frame_left = extract_frame(cam0_path, args.frame)
    frame_right = extract_frame(cam1_path, args.frame)

    if not args.no_undistort and args.intrinsics.exists():
        print("Undistorting with camera intrinsics...")
        intrinsics = load_intrinsics(args.intrinsics)

        K_left = np.array(intrinsics["left_camera"]["K"], dtype=np.float64)
        dist_left = np.array(intrinsics["left_camera"]["dist"], dtype=np.float64)
        K_right = np.array(intrinsics["right_camera"]["K"], dtype=np.float64)
        dist_right = np.array(intrinsics["right_camera"]["dist"], dtype=np.float64)

        frame_left = undistort_frame(frame_left, K_left, dist_left)
        frame_right = undistort_frame(frame_right, K_right, dist_right)
        print(f"  Left:  {frame_left.shape[1]}x{frame_left.shape[0]}")
        print(f"  Right: {frame_right.shape[1]}x{frame_right.shape[0]}")

    cv2.imwrite(str(args.input_dir / "cam0_frame.png"), frame_left)
    cv2.imwrite(str(args.input_dir / "cam1_frame.png"), frame_right)
    print("Saved individual frames")

    print(f"Stitching (bottom_pad={args.bottom_pad})...")
    pano = stitch_full(frame_left, frame_right, bottom_pad=args.bottom_pad)
    print(f"Stitched: {pano.shape[1]}x{pano.shape[0]}")

    cv2.imwrite(str(out_path), pano)
    print(f"Saved to: {out_path}")


if __name__ == "__main__":
    main()
