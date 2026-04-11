#!/usr/bin/env python3
"""Produce the undistorted calibration YAML + intrinsics JSON.

Takes the merged 8-point candidate, estimates k1 per camera,
undistorts the image points, solves the standard homography on
undistorted points, and exports:
  1. calibration_undistorted_8pt.yaml — standard homography YAML (for pipeline)
  2. camera_intrinsics.json — K and dist per camera (for undistorting detections)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "product_pipeline" / "src"))

REPO = Path(__file__).resolve().parents[1]
MERGED_PATH = REPO / "product_pipeline" / "calibration" / "markings_merged_v2v3_candidate.yaml"
FIELD_SPEC_PATH = REPO / "product_pipeline" / "calibration" / "field_37_25x27_75.yaml"
OUT_DIR = REPO / "product_pipeline" / "calibration"


def estimate_k1_intrinsics(img_pts: np.ndarray, field_pts: np.ndarray,
                           image_size: tuple) -> dict:
    """Estimate camera matrix and k1-only distortion."""
    obj_pts = np.zeros((len(field_pts), 3), dtype=np.float32)
    obj_pts[:, :2] = field_pts.astype(np.float32)

    flags = (cv2.CALIB_FIX_ASPECT_RATIO |
             cv2.CALIB_FIX_PRINCIPAL_POINT |
             cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3 |
             cv2.CALIB_ZERO_TANGENT_DIST)

    ret, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        [obj_pts], [img_pts.astype(np.float32)],
        image_size, None, None, flags=flags
    )

    return {
        "K": K,
        "dist": dist,
        "k1": float(dist.ravel()[0]),
        "rvec": rvecs[0],
        "tvec": tvecs[0],
        "reproj_error": ret,
    }


def undistort_points(img_pts: np.ndarray, K: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """Undistort image points using camera matrix and distortion coefficients."""
    pts = img_pts.reshape(-1, 1, 2).astype(np.float64)
    undistorted = cv2.undistortPoints(pts, K, dist, P=K)
    return undistorted.reshape(-1, 2)


def solve_homography(img_pts: np.ndarray, field_pts: np.ndarray):
    H, mask = cv2.findHomography(img_pts, field_pts, cv2.RANSAC, 5.0)
    n = len(img_pts)
    src = np.hstack([img_pts, np.ones((n, 1))]).T
    proj = H @ src
    proj = proj[:2] / proj[2:]
    errors = np.sqrt(np.sum((proj.T - field_pts) ** 2, axis=1))
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    return H, rmse, errors


def main():
    with open(MERGED_PATH) as f:
        raw = yaml.safe_load(f)

    cone_ids = raw["left_camera"]["cone_ids"]
    field_pts = np.array(raw["left_camera"]["field_points_m"], dtype=np.float64)

    intrinsics = {}
    undistorted_yaml = {
        "field": raw["field"],
    }

    print("=" * 70)
    print("UNDISTORTED CALIBRATION GENERATION")
    print("=" * 70)

    for cam_key in ["left_camera", "right_camera"]:
        img_pts = np.array(raw[cam_key]["image_points"], dtype=np.float64)
        img_size = (
            int(raw[cam_key]["image_size_px"]["width_px"]),
            int(raw[cam_key]["image_size_px"]["height_px"]),
        )

        # Estimate k1
        calib = estimate_k1_intrinsics(img_pts, field_pts, img_size)
        K = calib["K"]
        dist = calib["dist"]
        k1 = calib["k1"]

        # Undistort image points
        undist_pts = undistort_points(img_pts, K, dist)

        # Solve homography on undistorted points
        H, rmse, errors = solve_homography(undist_pts, field_pts)

        print(f"\n--- {cam_key} ---")
        print(f"  k1 = {k1:.6f}")
        print(f"  Undistorted RMSE: {rmse:.4f}m  ({'✅ PASS' if rmse <= 0.5 else '❌ FAIL'})")
        print(f"  Per-point errors:")
        for i, (cid, err) in enumerate(zip(cone_ids, errors)):
            orig = img_pts[i]
            undist = undist_pts[i]
            shift = np.linalg.norm(orig - undist)
            print(f"    {cid:15s}: {err:.4f}m  (pixel shift: {shift:.1f}px)")

        # Store for YAML
        undistorted_yaml[cam_key] = {
            "image_size_px": raw[cam_key]["image_size_px"],
            "cone_ids": cone_ids,
            "image_points": [[round(float(x), 2), round(float(y), 2)] for x, y in undist_pts],
            "field_points_m": raw[cam_key]["field_points_m"],
        }

        # Store intrinsics
        intrinsics[cam_key] = {
            "K": K.tolist(),
            "dist": dist.ravel().tolist(),
            "k1": k1,
            "image_size_px": raw[cam_key]["image_size_px"],
        }

    # Write undistorted calibration YAML
    calib_out = OUT_DIR / "calibration_undistorted_8pt.yaml"
    with open(calib_out, "w") as f:
        yaml.dump(undistorted_yaml, f, default_flow_style=False, sort_keys=False)
    print(f"\n✅ Undistorted calibration YAML: {calib_out}")

    # Write camera intrinsics JSON
    intrinsics_out = OUT_DIR / "camera_intrinsics.json"
    intrinsics_out.write_text(json.dumps(intrinsics, indent=2))
    print(f"✅ Camera intrinsics JSON: {intrinsics_out}")

    # Verify: solve using the pipeline's standard solver
    print(f"\n{'=' * 70}")
    print("VERIFICATION: Solve undistorted YAML with pipeline's standard solver")
    print("=" * 70)

    from product_pipeline.calibrate_field import solve_field_calibration
    result = solve_field_calibration(calib_out, FIELD_SPEC_PATH)

    for cam_key in ["left_camera", "right_camera"]:
        cam = result[cam_key]
        rmse = cam["reprojection_rmse_m"]
        inliers = cam["inliers"]
        total = cam["matched_point_count"]
        gate = "✅ PASS" if rmse <= 0.5 else "❌ FAIL"
        print(f"  {cam_key}: RMSE={rmse:.4f}m  inliers={inliers}/{total}  {gate}")

    quality = result.get("quality", {})
    spread = quality.get("field_point_spread", {})
    warnings = quality.get("warnings", [])
    print(f"  X coverage: {spread.get('x_span_m', 0):.1f}m ({spread.get('x_span_ratio', 0):.1%})")
    print(f"  Y coverage: {spread.get('y_span_m', 0):.1f}m ({spread.get('y_span_ratio', 0):.1%})")
    print(f"  Warnings: {warnings or 'none'}")


if __name__ == "__main__":
    main()
