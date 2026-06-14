"""
Decisive test: does the existing `newpose` homography (built in fisheye-undistorted
space from the Markings-2 / current-pose clip) correctly project the user's NEW
game4 frame-236 raw clicks onto the true field corners?

If yes  -> game4 == current pose -> existing calibration already applies to game4.
If no   -> camera pose differs / clicks bad -> need a fresh game4 solve.

Pipeline per point:
  raw pixel (u,v)  --cv2.fisheye.undistortPoints(K=fisheye_K, D=fisheye_D, P=newK_P)-->
  undistorted pixel  --homography_image_to_field-->  field (L,W) meters
"""
import json
import numpy as np
import cv2
from pathlib import Path

CAL = Path("/Users/adityanair/Dev/skillytics/product_pipeline/calibration")

intr = json.loads((CAL / "camera_intrinsics_fisheye_checkerboard_runtime.json").read_text())

# User's game4 frame-236 RAW full-point clicks (L, W, u, v) from the codex tool.
GAME4 = {
    "cam0": {
        "intr_key": "left_camera",
        "homo": "calibration_newpose_cam0.json",
        "pts": [
            # (L,    W,     u,    v)
            (0.0,   0.0,   702,  434),
            (37.25, 0.0,   1736, 365),
            (0.0,   27.75, 0,    919),
        ],
    },
    "cam1": {
        "intr_key": "right_camera",
        "homo": "calibration_newpose_cam1.json",
        "pts": [
            (37.25, 27.75, 1919, 765),
            (0.0,   0.0,   183,  419),
            (37.25, 0.0,   1229, 381),
        ],
    },
}


def undistort(uv, cam):
    K = np.array(cam["fisheye_K"], dtype=np.float64)
    D = np.array(cam["fisheye_D"], dtype=np.float64).reshape(-1, 1)
    P = np.array(cam["newK_P"], dtype=np.float64)
    pts = np.array(uv, dtype=np.float64).reshape(-1, 1, 2)
    out = cv2.fisheye.undistortPoints(pts, K, D, P=P)
    return out.reshape(-1, 2)


for cam_id, spec in GAME4.items():
    cam = intr["cameras"][spec["intr_key"]]
    H = np.array(json.loads((CAL / spec["homo"]).read_text())["homography_image_to_field"])
    raw = np.array([[u, v] for (_, _, u, v) in spec["pts"]], dtype=np.float64)
    truth = np.array([[L, W] for (L, W, _, _) in spec["pts"]], dtype=np.float64)

    und = undistort(raw, cam)
    # apply homography image->field
    ones = np.ones((und.shape[0], 1))
    hp = (H @ np.hstack([und, ones]).T).T
    field = hp[:, :2] / hp[:, 2:3]

    print(f"\n===== {cam_id}  (existing newpose homography vs game4 frame-236 clicks) =====")
    print(f"{'truth(L,W)':>16} {'raw(u,v)':>14} {'undist(u,v)':>16} {'proj(L,W)':>18} {'err_m':>8}")
    errs = []
    for (L, W, u, v), (uu, vv), (pl, pw) in zip(spec["pts"], und, field):
        e = float(np.hypot(pl - L, pw - W))
        errs.append(e)
        print(f"{L:7.2f},{W:6.2f} {u:6.0f},{v:5.0f} {uu:8.1f},{vv:7.1f} {pl:9.2f},{pw:7.2f} {e:8.2f}")
    print(f"  mean corner error = {np.mean(errs):.2f} m   max = {np.max(errs):.2f} m")
