"""Build a run_game-native fisheye calibration from manual field-landmark clicks.

This is the reusable core of the new-game onboarding workflow. Given clicks
exported by the field click tool ({cam, L, W, u, v}) and the checkerboard fisheye
intrinsics, it solves a per-camera image->field homography via a normalized
point+LINE DLT (robust even when full points are collinear, e.g. clicked along a
single touchline) and emits a single calibration YAML that ``run_game`` ingests
natively under ``--undistort-mode fisheye``.

Clicked raw pixels are undistorted with the EXACT call the runtime uses
(``metric_projection.make_image_point_transform(mode="fisheye")`` ->
``cv2.fisheye.undistortPoints(K, D, P=newK_P)``), so calibration space and runtime
detection space match. The solved homography is written into the native YAML as
exact synthetic point correspondences, which ``run_game``'s ``findHomography``
recovers losslessly.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

CAM_TO_INTRINSICS_KEY = {"cam0": "left_camera", "cam1": "right_camera"}
_WORLD_NORM_SCALE = 20.0  # conditioning scale for the DLT (not the solution)


@dataclass
class FieldSpec:
    length_m: float = 37.25
    width_m: float = 27.75
    goal_width_m: float = 3.5

    @property
    def half_goal(self) -> float:
        return self.goal_width_m / 2.0


def field_landmarks(field: FieldSpec) -> List[Dict[str, Any]]:
    """The canonical full-point landmark set (both coords known)."""
    L, W = field.length_m, field.width_m
    cy = W / 2.0
    return [
        {"name": "corner_0_0", "L": 0.0, "W": 0.0, "label": "Corner (0, 0)"},
        {"name": "corner_L_0", "L": L, "W": 0.0, "label": f"Corner ({L:g}, 0)"},
        {"name": "corner_0_W", "L": 0.0, "W": W, "label": f"Corner (0, {W:g})"},
        {"name": "corner_L_W", "L": L, "W": W, "label": f"Corner ({L:g}, {W:g})"},
        {"name": "halfway_top", "L": L / 2, "W": 0.0, "label": f"Halfway × touchline ({L / 2:g}, 0)"},
        {"name": "halfway_bot", "L": L / 2, "W": W, "label": f"Halfway × touchline ({L / 2:g}, {W:g})"},
        {
            "name": "lgoal_near",
            "L": 0.0,
            "W": cy - field.half_goal,
            "label": f"LEFT goal post base (0, {cy - field.half_goal:g})",
        },
        {
            "name": "lgoal_far",
            "L": 0.0,
            "W": cy + field.half_goal,
            "label": f"LEFT goal post base (0, {cy + field.half_goal:g})",
        },
        {
            "name": "rgoal_near",
            "L": L,
            "W": cy - field.half_goal,
            "label": f"RIGHT goal post base ({L:g}, {cy - field.half_goal:g})",
        },
        {
            "name": "rgoal_far",
            "L": L,
            "W": cy + field.half_goal,
            "label": f"RIGHT goal post base ({L:g}, {cy + field.half_goal:g})",
        },
    ]


def _undistort(uv, cam_intr: Dict[str, Any]) -> np.ndarray:
    K = np.array(cam_intr["fisheye_K"], float)
    D = np.array(cam_intr["fisheye_D"], float).reshape(-1, 1)
    P = np.array(cam_intr["newK_P"], float)
    pts = np.asarray(uv, float).reshape(-1, 1, 2)
    return cv2.fisheye.undistortPoints(pts, K, D, P=P).reshape(-1, 2)


def _norm_img(w: float, h: float) -> np.ndarray:
    s = 2.0 / w
    return np.array([[s, 0, -1.0], [0, s, -h / w], [0, 0, 1.0]])


def _norm_world(field: FieldSpec) -> np.ndarray:
    s = 1.0 / _WORLD_NORM_SCALE
    return np.array([[s, 0, -(field.length_m / 2) * s], [0, s, -(field.width_m / 2) * s], [0, 0, 1.0]])


def _fit_line(pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, float)
    m = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - m)
    a, b = vt[-1]
    return np.array([a, b, -(a * m[0] + b * m[1])])


def _point_rows(T_w, T_i, Xw, Yw, u, v):
    Xn = T_w @ np.array([Xw, Yw, 1.0])
    Xn /= Xn[2]
    xn = T_i @ np.array([u, v, 1.0])
    xn /= xn[2]
    Xw_, Yw_, u_, v_ = Xn[0], Xn[1], xn[0], xn[1]
    return [[0, 0, 0, -Xw_, -Yw_, -1, v_ * Xw_, v_ * Yw_, v_], [Xw_, Yw_, 1, 0, 0, 0, -u_ * Xw_, -u_ * Yw_, -u_]]


def _line_rows(Ti_w, Ti_i, world_line, img_line):
    m = Ti_w.T @ np.asarray(world_line, float)
    image_line = Ti_i.T @ np.asarray(img_line, float)
    a, b, c = image_line
    p, q, r = m
    row1 = [0.0] * 9
    row2 = [0.0] * 9
    row1[1] += r * a
    row1[4] += r * b
    row1[7] += r * c
    row1[2] += -q * a
    row1[5] += -q * b
    row1[8] += -q * c
    row2[2] += p * a
    row2[5] += p * b
    row2[8] += p * c
    row2[0] += -r * a
    row2[3] += -r * b
    row2[6] += -r * c
    return [row1, row2]


def solve_camera(cam_clicks: List[Dict[str, Any]], cam_intr: Dict[str, Any], field: FieldSpec):
    """Return (H world->undistorted_image, Hi image->field, audit dict)."""
    w = float(cam_intr.get("image_size_px", {}).get("width_px", 1920))
    h = float(cam_intr.get("image_size_px", {}).get("height_px", 1080))
    T_i, T_w = _norm_img(w, h), _norm_world(field)
    Ti_i, Ti_w = np.linalg.inv(T_i), np.linalg.inv(T_w)
    L_lines = {0.0, field.length_m / 2, field.length_m}
    W_lines = {0.0, field.width_m}

    full = [(c["L"], c["W"], c["u"], c["v"]) for c in cam_clicks if c.get("L") is not None and c.get("W") is not None]
    groups: Dict[Tuple[str, float], list] = {}
    for c in cam_clicks:
        Lv, Wv = c.get("L"), c.get("W")
        if Lv is not None and Wv is not None:
            continue
        if Lv is not None and Wv is None:
            groups.setdefault(("L", Lv), [[1.0, 0.0, -Lv], []])[1].append((c["u"], c["v"]))
        elif Wv is not None and Lv is None:
            groups.setdefault(("W", Wv), [[0.0, 1.0, -Wv], []])[1].append((c["u"], c["v"]))
    for Lv, Wv, u, v in full:  # full points also constrain their field lines
        if Wv in W_lines:
            groups.setdefault(("W", Wv), [[0.0, 1.0, -Wv], []])[1].append((u, v))
        if Lv in L_lines:
            groups.setdefault(("L", Lv), [[1.0, 0.0, -Lv], []])[1].append((u, v))

    A: list = []
    full_und = _undistort([(u, v) for _, _, u, v in full], cam_intr) if full else np.zeros((0, 2))
    for (Lv, Wv, _, _), (u, v) in zip(full, full_und):
        A += _point_rows(T_w, T_i, Lv, Wv, u, v)
    line_fits = {}
    for key, (wl, uvs) in groups.items():
        if len(uvs) < 2:
            continue
        und = _undistort(uvs, cam_intr)
        il = _fit_line(und)
        line_fits[key] = (wl, il, und)
        A += _line_rows(Ti_w, Ti_i, wl, il)

    if len(A) < 8:
        raise ValueError(
            f"Not enough constraints (need >=4 points or >=2 line groups); got {len(full)} full pts, {len(line_fits)} lines"
        )

    _, _, vt = np.linalg.svd(np.array(A))
    H = Ti_i @ vt[-1].reshape(3, 3) @ T_w
    H /= H[2, 2]
    Hi = np.linalg.inv(H)
    Hi /= Hi[2, 2]

    errs = []
    for (Lv, Wv, _, _), (u, v) in zip(full, full_und):
        p = Hi @ np.array([u, v, 1.0])
        p = p[:2] / p[2]
        errs.append(float(np.hypot(p[0] - Lv, p[1] - Wv)))
    audit = {
        "full_points": len(full),
        "line_groups": len(line_fits),
        "full_point_mean_error_m": float(np.mean(errs)) if errs else None,
        "full_point_max_error_m": float(np.max(errs)) if errs else None,
        "per_point_errors_m": errs,
    }
    return H, Hi, audit


def _bridge_field_points(field: FieldSpec) -> List[Tuple[float, float]]:
    L, W = field.length_m, field.width_m
    fr = [(0.13, 0.18), (0.86, 0.18), (0.86, 0.79), (0.13, 0.79), (0.5, 0.5), (0.5, 0.18), (0.24, 0.65), (0.75, 0.65)]
    return [(round(fx * L, 3), round(fy * W, 3)) for fx, fy in fr]


def build_calibration_payload(
    clicks: List[Dict[str, Any]],
    intrinsics: Dict[str, Any],
    field: FieldSpec,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Solve both cameras and return (run_game-native YAML payload, audit-by-camera)."""
    cams = intrinsics["cameras"]
    payload: Dict[str, Any] = {
        "field": {"length_m": field.length_m, "width_m": field.width_m},
        "coordinate_space": "fisheye_undistorted_balance_0.000",
        "image_points_space": "fisheye_undistorted_balance_0.000",
        "runtime_input_space": "raw_image_space",
        "detection_transform_before_homography": "fisheye",
        "undistort_mode": "fisheye",
        "fisheye_balance": 0.0,
        "audit_geometry": {"projection_mode": "fisheye_undistorted_candidate_space", "fisheye_balance": 0.0},
        "source_note": "Manual-click onboarding: per-camera point+line DLT in fisheye-undistorted space; native YAML bridged via synthetic correspondences.",
    }
    bridge_fp = _bridge_field_points(field)
    audit_by_cam: Dict[str, Any] = {}
    for cam, cam_key in CAM_TO_INTRINSICS_KEY.items():
        cam_clicks = [c for c in clicks if c.get("cam") == cam]
        if not cam_clicks:
            continue
        cam_intr = cams[cam_key]
        H, Hi, audit = solve_camera(cam_clicks, cam_intr, field)
        audit_by_cam[cam] = audit
        img_pts = []
        for Lv, Wv in bridge_fp:
            p = H @ np.array([Lv, Wv, 1.0])
            p = p[:2] / p[2]
            img_pts.append([round(float(p[0]), 2), round(float(p[1]), 2)])
        size = cam_intr.get("image_size_px", {"width_px": 1920, "height_px": 1080})
        payload[cam_key] = {
            "image_size_px": size,
            "image_points": img_pts,
            "field_points_m": [[float(L), float(W)] for L, W in bridge_fp],
        }
    if "left_camera" not in payload or "right_camera" not in payload:
        raise ValueError("Clicks must cover both cam0 and cam1")
    return payload, audit_by_cam


def load_intrinsics(path: Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text())
