"""Fisheye checkerboard calibration from a capture video/frames + validation.

Detects checkerboard corners across many frames, runs cv2.fisheye.calibrate to
get fresh K/D, writes a candidate intrinsics JSON, then VALIDATES by undistorting
the clicked cone grid and re-running the row-straightness test (the bent lower
rows should flatten).

Usage:
  .vision/bin/python scripts/process_checkerboard_calibration.py \
      --camera left --video /abs/cam0_checkerboard.mp4 --corners 9x6 --square-mm 90

  (--frames-dir DIR may be used instead of --video)
Output: product_pipeline/calibration/camera_intrinsics_checkerboard_<cam>.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
CAL = REPO / "product_pipeline" / "calibration"
sys.path.insert(0, str(REPO / "product_pipeline" / "src"))


def collect_frames(args):
    if args.frames_dir:
        for p in sorted(Path(args.frames_dir).glob("*.png")) + sorted(Path(args.frames_dir).glob("*.jpg")):
            img = cv2.imread(str(p))
            if img is not None:
                yield img
        return
    cap = cv2.VideoCapture(str(args.video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    step = max(1, n // 400) if n else max(1, args.frame_step)  # ~400 candidates max
    i = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if i % step == 0:
            yield fr
        i += 1
    cap.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", choices=["left", "right"], required=True)
    ap.add_argument("--video", type=Path, default=None)
    ap.add_argument("--frames-dir", type=Path, default=None)
    ap.add_argument("--corners", required=True, help="inner corners, e.g. 9x6")
    ap.add_argument("--square-mm", type=float, required=True)
    ap.add_argument("--frame-step", type=int, default=10)
    args = ap.parse_args()
    if not args.video and not args.frames_dir:
        ap.error("need --video or --frames-dir")

    cw, ch = (int(x) for x in args.corners.lower().split("x"))
    sq = args.square_mm / 1000.0  # metres
    objp = np.zeros((cw * ch, 3), np.float64)
    objp[:, :2] = np.mgrid[0:cw, 0:ch].T.reshape(-1, 2) * sq

    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    objpoints, imgpoints, centers = [], [], []
    size = None
    scanned = found = 0
    for fr in collect_frames(args):
        scanned += 1
        gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        size = gray.shape[::-1]
        ok, corners = cv2.findChessboardCorners(gray, (cw, ch), flags)
        if not ok:
            continue
        corners = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), crit)
        # coverage de-dup: skip frames whose board centre is near an already-kept one
        ctr = corners.reshape(-1, 2).mean(0)
        if any(np.hypot(*(ctr - c)) < 40 for c in centers):
            continue
        centers.append(ctr)
        objpoints.append(objp.reshape(1, -1, 3).copy())
        imgpoints.append(corners.reshape(1, -1, 2).astype(np.float64))
        found += 1
    print(f"scanned {scanned} frames, kept {found} well-spread detections")
    if found < 8:
        print("NOT ENOUGH detections (<8). Recapture with the board covering more of the frame, esp. the bottom corners.")
        return

    K = np.zeros((3, 3)); D = np.zeros((4, 1))
    cflags = cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW
    # drop frames that fail CALIB_CHECK_COND
    while len(objpoints) >= 8:
        try:
            rms, K, D, _, _ = cv2.fisheye.calibrate(
                objpoints, imgpoints, size, K, D,
                flags=cflags | cv2.fisheye.CALIB_CHECK_COND, criteria=crit)
            break
        except cv2.error as e:
            msg = str(e)
            idx = None
            if "CALIB_CHECK_COND" in msg and "input array" in msg:
                import re
                m = re.search(r"input array (\d+)", msg)
                idx = int(m.group(1)) if m else None
            if idx is None:
                # retry without CHECK_COND
                rms, K, D, _, _ = cv2.fisheye.calibrate(objpoints, imgpoints, size, K, D, flags=cflags, criteria=crit)
                break
            del objpoints[idx]; del imgpoints[idx]
    print(f"fisheye.calibrate RMS reproj: {rms:.3f}px on {len(objpoints)} frames")
    print(f"  K: fx={K[0,0]:.1f} fy={K[1,1]:.1f} cx={K[0,2]:.1f} cy={K[1,2]:.1f}")
    print(f"  D: {D.ravel().tolist()}")

    out = CAL / f"camera_intrinsics_checkerboard_{args.camera}.json"
    out.write_text(json.dumps({
        "camera": args.camera, "model": "fisheye",
        "image_size_px": {"width_px": size[0], "height_px": size[1]},
        "fisheye_K": K.tolist(), "fisheye_D": D.ravel().tolist(),
        "calibration_rms_px": float(rms), "frames_used": len(objpoints),
        "checkerboard": {"inner_corners": [cw, ch], "square_mm": args.square_mm},
        "note": "Candidate from checkerboard calibration; not promoted. Validate before use.",
    }, indent=2))
    print(f"wrote {out}")

    # --- VALIDATE: undistort the cone grid, re-test row straightness ---
    grid = CAL / f"grid_clicks_{args.camera}.json"
    if grid.exists():
        from product_pipeline.metric_projection import make_image_point_transform, transform_point
        cl = [c for c in json.loads(grid.read_text())["clicks"] if c.get("status") == "clicked"]
        t = make_image_point_transform("fisheye", {"fisheye_K": K.tolist(), "fisheye_D": D.ravel().tolist(),
                                                   "image_size_px": {"width_px": size[0], "height_px": size[1]}},
                                       fisheye_balance=0.0)
        und = {(c["w_m"], c["l_m"]): transform_point((c["u"], c["v"]), t) for c in cl}

        def bend(pts):
            p = np.array(pts, float)
            if len(p) < 3:
                return None
            cc = p.mean(0); _, _, V = np.linalg.svd(p - cc); n = np.array([-V[0, 1], V[0, 0]])
            return float(np.max(np.abs((p - cc) @ n)))
        print("\nVALIDATION — undistorted cone-row bend with NEW intrinsics (was W20~300px):")
        for w in [0, 5, 10, 15, 20]:
            row = [und[(w, l)] for l in [0, 5, 10, 15, 20, 25, 30, 35, 37.25] if (w, l) in und]
            b = bend(row)
            if b is not None:
                print(f"  W={w:>4g}: {b:>6.1f} px  ({len(row)} pts)")
        print("  -> if W=20 dropped to single/low double digits, the new intrinsics fixed the lower band.")


if __name__ == "__main__":
    main()
