#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def load_npz(npz_path: Path):
    d = np.load(npz_path)
    K = d["K"].astype(np.float64)
    D = d["D"].astype(np.float64).reshape(-1)
    dim = tuple(int(x) for x in d.get("DIM", d.get("dim", [0, 0])))
    return K, D, dim


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate fisheye-undistorted click frames using candidate new_K/balance")
    ap.add_argument("--left-image", default="product_pipeline/calibration/cam0_marking_frame.png")
    ap.add_argument("--right-image", default="product_pipeline/calibration/cam1_marking_frame.png")
    ap.add_argument("--left-npz", default="multi-cam-tracker/Association/calib/left_fisheye_calib.npz")
    ap.add_argument("--right-npz", default="multi-cam-tracker/Association/calib/right_fisheye_calib.npz")
    ap.add_argument("--intrinsics-candidate", default="product_pipeline/calibration/camera_intrinsics_fisheye_candidate.json")
    ap.add_argument("--out-dir", default="product_pipeline/calibration/generated_lower_anchor_guides/manual_full_cone_review_pack")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    intr = json.loads(Path(args.intrinsics_candidate).read_text())
    balance = str(intr.get("selected_balance", 0.0))
    image_w = int(intr["image_size_px"]["width_px"])
    image_h = int(intr["image_size_px"]["height_px"])

    left_img = cv2.imread(str(Path(args.left_image)))
    right_img = cv2.imread(str(Path(args.right_image)))
    if left_img is None or right_img is None:
        raise RuntimeError("Failed to load one or both native click images")

    lh, lw = left_img.shape[:2]
    rh, rw = right_img.shape[:2]
    if (lw, lh) != (image_w, image_h) or (rw, rh) != (image_w, image_h):
        raise RuntimeError(
            f"Image-size mismatch: expected {(image_w, image_h)} from candidate intrinsics, got left {(lw, lh)} right {(rw, rh)}"
        )

    K_l, D_l, dim_l = load_npz(Path(args.left_npz))
    K_r, D_r, dim_r = load_npz(Path(args.right_npz))

    if dim_l != (0, 0) and dim_l != (image_w, image_h):
        raise RuntimeError(f"Left NPZ DIM mismatch: {dim_l} vs expected {(image_w, image_h)}")
    if dim_r != (0, 0) and dim_r != (image_w, image_h):
        raise RuntimeError(f"Right NPZ DIM mismatch: {dim_r} vs expected {(image_w, image_h)}")

    newK_l = np.array(intr["left_camera"]["newK_by_balance"][balance], dtype=np.float64)
    newK_r = np.array(intr["right_camera"]["newK_by_balance"][balance], dtype=np.float64)

    und_l = cv2.fisheye.undistortImage(left_img, K_l, D_l, Knew=newK_l, new_size=(image_w, image_h))
    und_r = cv2.fisheye.undistortImage(right_img, K_r, D_r, Knew=newK_r, new_size=(image_w, image_h))

    left_out = out_dir / "left_fisheye_undistorted_click_frame.png"
    right_out = out_dir / "right_fisheye_undistorted_click_frame.png"
    cv2.imwrite(str(left_out), und_l)
    cv2.imwrite(str(right_out), und_r)

    report = {
        "selected_balance": float(balance),
        "image_size_px": {"width_px": image_w, "height_px": image_h},
        "left": {
            "source_npz": args.left_npz,
            "npz_dim": dim_l,
            "newK": newK_l.tolist(),
            "output_image": str(left_out),
        },
        "right": {
            "source_npz": args.right_npz,
            "npz_dim": dim_r,
            "newK": newK_r.tolist(),
            "output_image": str(right_out),
        },
        "notes": [
            "Candidate-only undistorted click frames.",
            "No solve/audit/promotion performed."
        ]
    }
    rep_path = out_dir / "fisheye_click_frame_generation_report.json"
    rep_path.write_text(json.dumps(report, indent=2))

    print(f"wrote {left_out}")
    print(f"wrote {right_out}")
    print(f"wrote {rep_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
