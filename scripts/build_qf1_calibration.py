"""
Stage-1 converter: QF-1 manual clicks -> run_game-native fisheye calibration YAML.

Reads clicks exported by output/qf1_manual_calibration_frames/qf1_field_click_tool.html
({cam, side, frame, image, L, W, u, v}), undistorts the clicked raw pixels with the
checkerboard fisheye intrinsics using the EXACT same call run_game uses at runtime
(metric_projection.transform_points -> cv2.fisheye.undistortPoints(K, D, P=newK_P)),
and emits a single calibration YAML with per-camera image_points (in fisheye-undistorted
space) + field_points_m. run_game then solves the per-camera homography itself.

Only FULL points (both L and W) are used (run_game's native solve is point-only).
Reports per-point reprojection error so you can judge quality before the run.

Usage:
  .vision/bin/python scripts/build_qf1_calibration.py \
      [--clicks product_pipeline/calibration/qf1_clicks.json] \
      [--out product_pipeline/calibration/calibration_qf1_fisheye.yaml]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path("/Users/adityanair/Dev/skillytics")
CAL = ROOT / "product_pipeline/calibration"
FIELD_L, FIELD_W = 37.25, 27.75

# clicks "cam" -> intrinsics camera key + run_game camera key
CAM_MAP = {
    "cam0": "left_camera",
    "cam1": "right_camera",
}


def undistort(uv: list[tuple[float, float]], cam_intr: dict) -> np.ndarray:
    """Identical to metric_projection.make_image_point_transform(mode='fisheye')."""
    K = np.array(cam_intr["fisheye_K"], dtype=np.float64)
    D = np.array(cam_intr["fisheye_D"], dtype=np.float64).reshape(-1, 1)
    P = np.array(cam_intr["newK_P"], dtype=np.float64)
    pts = np.asarray(uv, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.fisheye.undistortPoints(pts, K, D, P=P).reshape(-1, 2)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clicks", type=Path, default=CAL / "qf1_clicks.json")
    ap.add_argument("--out", type=Path, default=CAL / "calibration_qf1_fisheye.yaml")
    ap.add_argument(
        "--intrinsics",
        type=Path,
        default=CAL / "camera_intrinsics_fisheye_checkerboard_runtime.json",
    )
    args = ap.parse_args()

    if not args.clicks.exists():
        raise SystemExit(f"Clicks file not found: {args.clicks}\n"
                         f"Download qf1_clicks.json from the click tool and save it there.")

    clicks = json.loads(args.clicks.read_text())
    intr = json.loads(args.intrinsics.read_text())["cameras"]

    payload: dict = {
        "field": {"length_m": FIELD_L, "width_m": FIELD_W},
        "coordinate_space": "fisheye_undistorted_balance_0.000",
        "image_points_space": "fisheye_undistorted_balance_0.000",
        "runtime_input_space": "raw_image_space",
        "detection_transform_before_homography": "fisheye",
        "undistort_mode": "fisheye",
        "fisheye_balance": 0.0,
        "audit_geometry": {
            "projection_mode": "fisheye_undistorted_candidate_space",
            "fisheye_balance": 0.0,
        },
        "source_note": "QF-1 manual clicks, undistorted with checkerboard fisheye intrinsics (P=newK_P).",
    }

    print(f"clicks: {args.clicks}  ({len(clicks)} total)")
    ok = True
    for cam, cam_key in CAM_MAP.items():
        cam_clicks = [c for c in clicks if c.get("cam") == cam]
        full = [c for c in cam_clicks if c.get("L") is not None and c.get("W") is not None]
        line_only = len(cam_clicks) - len(full)
        if line_only:
            print(f"  [{cam}] {line_only} line-only click(s) ignored (native solve is point-only).")
        if len(full) < 4:
            print(f"  [{cam}] ERROR: only {len(full)} full points; need >=4.")
            ok = False
            continue

        raw_uv = [(float(c["u"]), float(c["v"])) for c in full]
        field_pts = [(float(c["L"]), float(c["W"])) for c in full]
        cone_ids = [f"P_x{c['L']:g}_y{c['W']:g}" for c in full]
        und = undistort(raw_uv, intr[cam_key])

        # trial homography (undistorted image -> field) for a quality read
        H, _ = cv2.findHomography(und.astype(np.float64),
                                  np.asarray(field_pts, dtype=np.float64), 0)
        proj = cv2.perspectiveTransform(und.reshape(-1, 1, 2).astype(np.float64), H).reshape(-1, 2)
        errs = np.hypot(*(proj - np.asarray(field_pts)).T)
        print(f"  [{cam}->{cam_key}] {len(full)} full points  "
              f"reproj mean={errs.mean():.3f} m  max={errs.max():.3f} m")
        for (L, W), e in zip(field_pts, errs):
            flag = "  <<HIGH" if e > 0.6 else ""
            print(f"        ({L:7.3f},{W:6.3f})  err={e:5.3f} m{flag}")

        payload[cam_key] = {
            "image_size_px": {"width_px": 1920, "height_px": 1080},
            "cone_ids": cone_ids,
            "image_points": [[round(float(x), 2), round(float(y), 2)] for x, y in und],
            "field_points_m": [[L, W] for L, W in field_pts],
        }

    if not ok:
        raise SystemExit("Aborted: a camera had <4 full points. Add clicks and re-export.")

    args.out.write_text(yaml.safe_dump(payload, sort_keys=False))
    print(f"\nwrote {args.out}")
    print("Run with:  --calibration-points", args.out,
          "--camera-intrinsics", args.intrinsics, "--undistort-mode fisheye --fisheye-balance 0.0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
