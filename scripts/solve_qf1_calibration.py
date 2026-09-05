"""
QF-1 per-camera field calibration via point+LINE DLT (generalized from
solve_game4_calibration.py), then emit a run_game-native fisheye YAML.

Uses full points (corners, goal-post bases, halfway) AND line traces
(touchlines W=0/27.75, goal lines L=0/37.25, midline L=18.625) so a camera
with collinear full points still solves robustly. Undistortion matches runtime
exactly: cv2.fisheye.undistortPoints(K, D, P=newK_P).

Outputs:
  product_pipeline/calibration/calibration_qf1_cam0.json / _cam1.json  (per-cam homography + audit)
  product_pipeline/calibration/calibration_qf1_fisheye.yaml            (run_game-native, bridged)
"""
from __future__ import annotations
import json
import sys
import numpy as np
import cv2
import yaml
from pathlib import Path

ROOT = Path("/Users/adityanair/Dev/skillytics")
sys.path.insert(0, str(ROOT / "product_pipeline" / "src"))

from product_pipeline.calibration_evidence import (  # noqa: E402
    PROVENANCE_SYNTHETIC_BRIDGE,
    build_evidence_payload,
    build_in_sample_fit,
)
CAL = ROOT / "product_pipeline/calibration"
FIELD_L, FIELD_W = 37.25, 27.75
intr = json.loads((CAL / "camera_intrinsics_fisheye_checkerboard_runtime.json").read_text())
clicks = json.loads((CAL / "qf1_clicks.json").read_text())
CAMS = {"cam0": "left_camera", "cam1": "right_camera"}

T_img = np.array([[1 / 960., 0, -1.0], [0, 1 / 960., -540 / 960.], [0, 0, 1]])
T_world = np.array([[1 / 20., 0, -18.625 / 20.], [0, 1 / 20., -13.875 / 20.], [0, 0, 1]])
Ti_img = np.linalg.inv(T_img)
Ti_world = np.linalg.inv(T_world)


def undistort(uv, camkey):
    cam = intr["cameras"][camkey]
    K = np.array(cam["fisheye_K"]); D = np.array(cam["fisheye_D"]).reshape(-1, 1); P = np.array(cam["newK_P"])
    return cv2.fisheye.undistortPoints(np.asarray(uv, float).reshape(-1, 1, 2), K, D, P=P).reshape(-1, 2)


def fit_line(pts):
    pts = np.asarray(pts, float); m = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - m); a, b = vt[-1]; c = -(a * m[0] + b * m[1])
    return np.array([a, b, c])


def norm_point_rows(Xw, Yw, u, v):
    Xn = T_world @ np.array([Xw, Yw, 1.0]); Xn /= Xn[2]
    xn = T_img @ np.array([u, v, 1.0]); xn /= xn[2]
    Xw_, Yw_ = Xn[0], Xn[1]; u_, v_ = xn[0], xn[1]
    return [[0, 0, 0, -Xw_, -Yw_, -1, v_ * Xw_, v_ * Yw_, v_],
            [Xw_, Yw_, 1, 0, 0, 0, -u_ * Xw_, -u_ * Yw_, -u_]]


def norm_line_rows(world_line, img_line):
    m = Ti_world.T @ np.asarray(world_line, float); l = Ti_img.T @ np.asarray(img_line, float)
    a, b, c = l; p, q, r = m; row1 = [0] * 9; row2 = [0] * 9
    row1[1] += r * a; row1[4] += r * b; row1[7] += r * c
    row1[2] += -q * a; row1[5] += -q * b; row1[8] += -q * c
    row2[2] += p * a; row2[5] += p * b; row2[8] += p * c
    row2[0] += -r * a; row2[3] += -r * b; row2[6] += -r * c
    return [row1, row2]


def solve(cam):
    pts = [c for c in clicks if c["cam"] == cam]
    full = [(c["L"], c["W"], c["u"], c["v"]) for c in pts if c["L"] is not None and c["W"] is not None]
    groups = {}
    for c in pts:
        L, W = c["L"], c["W"]
        if L is not None and W is not None:
            continue
        if L is not None and W is None:
            key = ("L", L); wl = [1.0, 0.0, -L]
        elif W is not None and L is None:
            key = ("W", W); wl = [0.0, 1.0, -W]
        else:
            continue
        groups.setdefault(key, [wl, []])[1].append((c["u"], c["v"]))
    for L, W, u, v in full:
        if W in (0.0, FIELD_W):
            groups.setdefault(("W", W), [[0, 1, -W], []])[1].append((u, v))
        if L in (0.0, 18.625, 37.25):
            groups.setdefault(("L", L), [[1, 0, -L], []])[1].append((u, v))
    A = []
    full_und = undistort([(u, v) for _, _, u, v in full], CAMS[cam]) if full else np.zeros((0, 2))
    for (L, W, _, _), (u, v) in zip(full, full_und):
        A += norm_point_rows(L, W, u, v)
    line_fits = {}
    for key, (wl, uvs) in groups.items():
        if len(uvs) < 2:
            continue
        und = undistort(uvs, CAMS[cam]); il = fit_line(und); line_fits[key] = (wl, il, und)
        A += norm_line_rows(wl, il)
    A = np.array(A)
    _, _, vt = np.linalg.svd(A)
    H = Ti_img @ vt[-1].reshape(3, 3) @ T_world; H /= H[2, 2]
    Hi = np.linalg.inv(H); Hi /= Hi[2, 2]
    return H, Hi, full, full_und, line_fits


def proj(Hi, uv):
    p = Hi @ np.array([uv[0], uv[1], 1.0]); return p[:2] / p[2]


BRIDGE_FP = [(5, 5), (32, 5), (32, 22), (5, 22), (18.625, 13.875), (18.625, 5), (9, 18), (28, 18)]

payload = {
    "field": {"length_m": FIELD_L, "width_m": FIELD_W},
    "coordinate_space": "fisheye_undistorted_balance_0.000",
    "image_points_space": "fisheye_undistorted_balance_0.000",
    "runtime_input_space": "raw_image_space",
    "detection_transform_before_homography": "fisheye",
    "undistort_mode": "fisheye",
    "fisheye_balance": 0.0,
    "audit_geometry": {"projection_mode": "fisheye_undistorted_candidate_space", "fisheye_balance": 0.0},
    "source_note": "QF-1 manual clicks; per-camera point+line DLT in fisheye-undistorted space; native YAML bridged via synthetic correspondences.",
}

print("==== QF-1 calibration solve ====")
in_sample_by_camera: dict[str, dict[str, list[float]]] = {}
for cam, cam_key in CAMS.items():
    H, Hi, full, full_und, line_fits = solve(cam)
    errs = [float(np.hypot(*(proj(Hi, (u, v)) - np.array([L, W])))) for (L, W, _, _), (u, v) in zip(full, full_und)]
    print(f"\n[{cam}] {len(full)} full pts, {len(line_fits)} line groups")
    for (L, W, ru, rv), e in zip(full, errs):
        print(f"    ({L:7.3f},{W:6.3f}) raw({ru:4d},{rv:4d})  err={e:5.3f} m")
    if errs:
        print(f"    full-point mean={np.mean(errs):.3f}  max={np.max(errs):.3f} m")
    line_devs: list[float] = []
    for key, (wl, il, und) in sorted(line_fits.items()):
        vals = np.array([proj(Hi, p) for p in und])
        dev = np.abs(vals[:, 1] - key[1]) if key[0] == "W" else np.abs(vals[:, 0] - key[1])
        line_devs.extend(float(value) for value in dev)
        print(f"    line {key[0]}={key[1]:<7} n={len(und):2d} mean|dev|={dev.mean():.3f} max={dev.max():.3f} m")

    # Retain the residuals that the real observations produced. These are the
    # only quality numbers this solve can honestly report; the bridged
    # correspondences written below cannot express error of any kind.
    in_sample_by_camera[cam_key] = {
        "point_residuals_m": [float(value) for value in errs],
        "line_deviations_m": line_devs,
    }

    (CAL / f"calibration_qf1_{cam}.json").write_text(
        json.dumps(
            {
                "camera": cam, "homography_image_to_field": Hi.tolist(),
                "coordinate_space": "fisheye_undistorted_balance_0.000",
                "undistort_mode": "fisheye", "fisheye_balance": 0.0,
                "intrinsics_reference_path": "product_pipeline/calibration/camera_intrinsics_fisheye_checkerboard_runtime.json",
                "clicked_points_path": "product_pipeline/calibration/qf1_clicks.json",
                "solve_method": "normalized point+line DLT",
                "full_point_mean_error_m": float(np.mean(errs)) if errs else None,
                "full_point_max_error_m": float(np.max(errs)) if errs else None,
                "created_from_manual_clicks": True,
            },
            indent=2,
        )
        + "\n"
    )

    img_pts = []
    for L, W in BRIDGE_FP:
        p = H @ np.array([L, W, 1.0]); p = p[:2] / p[2]
        img_pts.append([round(float(p[0]), 2), round(float(p[1]), 2)])
    payload[cam_key] = {
        "image_size_px": {"width_px": 1920, "height_px": 1080},
        "image_points": img_pts,
        "field_points_m": [[float(L), float(W)] for L, W in BRIDGE_FP],
        # The point+line solve is constrained by every manual field-line
        # click, not only the synthetic bridge correspondences above. Preserve
        # that real observed image coverage for projection-support gating.
        "support_image_points": [
            [round(float(u), 2), round(float(v), 2)]
            for u, v in undistort(
                [(c["u"], c["v"]) for c in clicks if c["cam"] == cam],
                cam_key,
            )
        ],
    }

payload["calibration_evidence"] = build_evidence_payload(
    correspondence_provenance=PROVENANCE_SYNTHETIC_BRIDGE,
    bridge={
        "generator": "scripts/solve_qf1_calibration.py",
        "solver": "normalized point+line DLT",
        "clicks_path": "product_pipeline/calibration/qf1_clicks.json",
        "note": (
            "image_points are H-projections of field_points_m. A residual "
            "measured against them describes serialization consistency, not "
            "calibration accuracy."
        ),
    },
    in_sample_fit=build_in_sample_fit(in_sample_by_camera),
)

out = CAL / "calibration_qf1_fisheye.yaml"
out.write_text(yaml.safe_dump(payload, sort_keys=False))
print(f"\nwrote {out}")
print(f"wrote calibration_qf1_cam0.json / _cam1.json")
