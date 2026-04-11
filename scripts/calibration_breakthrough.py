#!/usr/bin/env python3
"""Calibration breakthrough analysis.

1. Leave-one-out on merged 8-point candidate to find the poison point(s)
2. Full camera calibration with lens distortion (cv2.calibrateCamera)
3. Compare undistorted-homography RMSE vs raw homography RMSE
4. If distortion helps: produce undistorted calibration YAML
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "product_pipeline" / "src"))

REPO = Path(__file__).resolve().parents[1]
FIELD_SPEC_PATH = REPO / "product_pipeline" / "calibration" / "field_37_25x27_75.yaml"
MERGED_PATH = REPO / "product_pipeline" / "calibration" / "markings_merged_v2v3_candidate.yaml"


def load_calib_yaml(path: Path) -> Dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


def solve_homography(img_pts: np.ndarray, field_pts: np.ndarray) -> Tuple[np.ndarray, float, np.ndarray]:
    """RANSAC homography solve. Returns H, RMSE, inlier_mask."""
    H, mask = cv2.findHomography(img_pts, field_pts, cv2.RANSAC, 5.0)
    if H is None:
        return np.eye(3), 999.0, np.zeros(len(img_pts), dtype=bool)
    # Compute reprojection RMSE on ALL points
    n = len(img_pts)
    src = np.hstack([img_pts, np.ones((n, 1))]).T  # 3xN
    proj = H @ src  # 3xN
    proj = proj[:2] / proj[2:]  # 2xN
    errors = np.sqrt(np.sum((proj.T - field_pts) ** 2, axis=1))
    rmse_all = float(np.sqrt(np.mean(errors ** 2)))
    inlier_mask = mask.ravel().astype(bool) if mask is not None else np.ones(n, dtype=bool)
    rmse_inliers = float(np.sqrt(np.mean(errors[inlier_mask] ** 2))) if inlier_mask.any() else rmse_all
    return H, rmse_inliers, inlier_mask


def per_point_errors(H: np.ndarray, img_pts: np.ndarray, field_pts: np.ndarray) -> List[float]:
    """Per-point reprojection error in meters."""
    n = len(img_pts)
    src = np.hstack([img_pts, np.ones((n, 1))]).T
    proj = H @ src
    proj = proj[:2] / proj[2:]
    return [float(np.linalg.norm(proj[:, i] - field_pts[i])) for i in range(n)]


def camera_calibrate(img_pts: np.ndarray, field_pts: np.ndarray, image_size: Tuple[int, int],
                     fix_principal_point: bool = True) -> Dict[str, Any]:
    """Full camera calibration with distortion."""
    # 3D object points: field_xy with z=0
    obj_pts = np.zeros((len(field_pts), 3), dtype=np.float32)
    obj_pts[:, :2] = field_pts.astype(np.float32)

    flags = cv2.CALIB_FIX_ASPECT_RATIO
    if fix_principal_point:
        flags |= cv2.CALIB_FIX_PRINCIPAL_POINT

    ret, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        [obj_pts], [img_pts.astype(np.float32)],
        image_size, None, None, flags=flags
    )

    # Reprojection via projectPoints
    projected, _ = cv2.projectPoints(obj_pts, rvecs[0], tvecs[0], K, dist)
    projected = projected.reshape(-1, 2)
    errors = np.sqrt(np.sum((projected - img_pts) ** 2, axis=1))
    rmse_px = float(np.sqrt(np.mean(errors ** 2)))

    # Undistort the image points
    undistorted = cv2.undistortPoints(img_pts.reshape(-1, 1, 2), K, dist, P=K)
    undistorted = undistorted.reshape(-1, 2)

    # Solve homography on undistorted points
    H_undist, rmse_undist, mask_undist = solve_homography(undistorted, field_pts)
    per_pt_undist = per_point_errors(H_undist, undistorted, field_pts)

    return {
        "reprojection_rmse_px": rmse_px,
        "K": K.tolist(),
        "dist": dist.ravel().tolist(),
        "undistorted_homography_rmse_m": rmse_undist,
        "undistorted_per_point_errors_m": [round(e, 4) for e in per_pt_undist],
        "undistorted_inlier_mask": mask_undist.tolist(),
        "undistorted_points": undistorted.tolist(),
        "H_undistorted": H_undist.tolist(),
    }


def main():
    raw = load_calib_yaml(MERGED_PATH)
    cone_ids = raw["left_camera"]["cone_ids"]
    n = len(cone_ids)

    print("=" * 80)
    print("PART 1: LEAVE-ONE-OUT ON MERGED 8-POINT CANDIDATE")
    print("=" * 80)

    for cam_key in ["left_camera", "right_camera"]:
        img_pts = np.array(raw[cam_key]["image_points"], dtype=np.float64)
        field_pts = np.array(raw[cam_key]["field_points_m"], dtype=np.float64)

        # Full solve
        H_full, rmse_full, mask_full = solve_homography(img_pts, field_pts)
        errors_full = per_point_errors(H_full, img_pts, field_pts)

        print(f"\n--- {cam_key} (all 8 points) ---")
        print(f"  RMSE: {rmse_full:.4f}m")
        print(f"  Inliers: {mask_full.sum()}/{n}")
        print(f"  Per-point errors:")
        for i, (cid, err) in enumerate(zip(cone_ids, errors_full)):
            status = "✅" if mask_full[i] else "❌ OUTLIER"
            print(f"    {cid:15s}: {err:.4f}m  {status}")

        # Leave-one-out
        print(f"\n  Leave-one-out:")
        for drop_idx in range(n):
            mask = np.ones(n, dtype=bool)
            mask[drop_idx] = False
            img_sub = img_pts[mask]
            field_sub = field_pts[mask]
            _, rmse_loo, mask_loo = solve_homography(img_sub, field_sub)
            gate = "✅" if rmse_loo <= 0.5 else "❌"
            print(f"    Drop {cone_ids[drop_idx]:15s}: RMSE={rmse_loo:.4f}m  inliers={mask_loo.sum()}/7  {gate}")

    print(f"\n{'=' * 80}")
    print("PART 2: FULL CAMERA CALIBRATION WITH LENS DISTORTION")
    print("=" * 80)

    results = {}
    for cam_key in ["left_camera", "right_camera"]:
        img_pts = np.array(raw[cam_key]["image_points"], dtype=np.float64)
        field_pts = np.array(raw[cam_key]["field_points_m"], dtype=np.float64)
        img_size = (
            int(raw[cam_key]["image_size_px"]["width_px"]),
            int(raw[cam_key]["image_size_px"]["height_px"]),
        )

        # Raw homography baseline
        H_raw, rmse_raw, _ = solve_homography(img_pts, field_pts)
        raw_errors = per_point_errors(H_raw, img_pts, field_pts)

        # Camera calibration with distortion
        try:
            calib = camera_calibrate(img_pts, field_pts, img_size, fix_principal_point=True)
            dist_coeffs = calib["dist"]

            print(f"\n--- {cam_key} ---")
            print(f"  Raw homography RMSE:         {rmse_raw:.4f}m")
            print(f"  Camera model reproj RMSE:     {calib['reprojection_rmse_px']:.2f}px")
            print(f"  Undistorted homography RMSE:  {calib['undistorted_homography_rmse_m']:.4f}m")
            print(f"  Distortion coefficients: k1={dist_coeffs[0]:.6f}  k2={dist_coeffs[1]:.6f}  p1={dist_coeffs[2]:.6f}  p2={dist_coeffs[3]:.6f}  k3={dist_coeffs[4]:.6f}")

            print(f"\n  Per-point comparison (raw vs undistorted):")
            for i, cid in enumerate(cone_ids):
                raw_e = raw_errors[i]
                und_e = calib["undistorted_per_point_errors_m"][i]
                delta = und_e - raw_e
                arrow = "⬇️ better" if delta < -0.01 else ("⬆️ worse" if delta > 0.01 else "≈ same")
                print(f"    {cid:15s}: raw={raw_e:.4f}m  undist={und_e:.4f}m  ({arrow})")

            improvement = rmse_raw - calib["undistorted_homography_rmse_m"]
            pct = (improvement / rmse_raw) * 100 if rmse_raw > 0 else 0
            print(f"\n  RMSE improvement: {improvement:.4f}m ({pct:.1f}%)")

            results[cam_key] = {
                "raw_rmse_m": rmse_raw,
                "undistorted_rmse_m": calib["undistorted_homography_rmse_m"],
                "improvement_m": improvement,
                "dist_coeffs": dist_coeffs,
                "K": calib["K"],
            }

        except Exception as e:
            print(f"\n--- {cam_key} ---")
            print(f"  Camera calibration FAILED: {e}")
            results[cam_key] = {"error": str(e)}

    # Also try with fewer distortion params (just k1)
    print(f"\n{'=' * 80}")
    print("PART 3: MINIMAL DISTORTION MODEL (k1 only)")
    print("=" * 80)

    for cam_key in ["left_camera", "right_camera"]:
        img_pts = np.array(raw[cam_key]["image_points"], dtype=np.float64)
        field_pts = np.array(raw[cam_key]["field_points_m"], dtype=np.float64)
        img_size = (
            int(raw[cam_key]["image_size_px"]["width_px"]),
            int(raw[cam_key]["image_size_px"]["height_px"]),
        )

        obj_pts = np.zeros((len(field_pts), 3), dtype=np.float32)
        obj_pts[:, :2] = field_pts.astype(np.float32)

        flags = (cv2.CALIB_FIX_ASPECT_RATIO |
                 cv2.CALIB_FIX_PRINCIPAL_POINT |
                 cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3 |
                 cv2.CALIB_ZERO_TANGENT_DIST)

        try:
            ret, K, dist, rvecs, tvecs = cv2.calibrateCamera(
                [obj_pts], [img_pts.astype(np.float32)],
                img_size, None, None, flags=flags
            )

            undistorted = cv2.undistortPoints(img_pts.reshape(-1, 1, 2), K, dist, P=K).reshape(-1, 2)
            H_undist, rmse_undist, _ = solve_homography(undistorted, field_pts)

            H_raw, rmse_raw, _ = solve_homography(img_pts, field_pts)
            improvement = rmse_raw - rmse_undist

            k1 = float(dist.ravel()[0])
            print(f"\n--- {cam_key} ---")
            print(f"  k1 = {k1:.6f}")
            print(f"  Raw RMSE:        {rmse_raw:.4f}m")
            print(f"  k1-only RMSE:    {rmse_undist:.4f}m")
            print(f"  Improvement:     {improvement:.4f}m ({improvement/rmse_raw*100:.1f}%)")

            gate = "✅ PASS" if rmse_undist <= 0.5 else "❌ FAIL"
            print(f"  Gate (≤0.5m):    {gate}")
        except Exception as e:
            print(f"\n--- {cam_key}: FAILED ({e}) ---")

    # Save results
    out_path = REPO / "output" / "calibration_breakthrough_analysis.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Convert numpy arrays for JSON serialization
    def jsonable(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, (np.int64, np.int32)):
            return int(obj)
        if isinstance(obj, (np.float64, np.float32)):
            return float(obj)
        return obj

    out_path.write_text(json.dumps(results, indent=2, default=jsonable))
    print(f"\nResults saved to: {out_path}")


if __name__ == "__main__":
    main()
