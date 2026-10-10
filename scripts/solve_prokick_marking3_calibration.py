#!/usr/bin/env python3
"""Solve the Pro Kick ground calibration from the Marking-3 cone grid (recorded 2026-10-10).

Layout, as confirmed by the operator on 2026-10-10:
  * Along the length, cones were TAPED every 5 m from the left goal line
    (L = 0, 5, ..., 35) plus one on the right goal line (L = 37.25).
  * Across the width, rows were laid BY EYE, except two rows whose width is
    fixed by the pitch itself: the tall cones on the far edge (W = 0) and the
    cones on the painted near touchline (W = 27.75).
  * Box markers (penalty spots, D-box corners) and the stacked centre marker are
    not on the taped grid; they are measured outputs, never solve inputs.

So every grid cone's L is known, but its W is known only on the two touchline
rows. Both cameras are solved jointly in the runtime's fisheye-undistorted pixel
space, with the four interior row widths as shared unknowns. Image-space
residuals with a robust loss; nothing is fit in metres.

Held-out validation follows the evidence contract in
``product_pipeline.calibration_evidence``. Only touchline cones carry full 2-D
truth, so they are the only eligible held-out points. A held-out cone is removed
from the solve entirely (both cameras). Interior cones can only check length
(their width is a solve output), so that check is reported separately as a
single-axis deviation and never enters the contract's ``mean_m``.

The shipped homography is the training-only solve, bridged into the run_game
YAML as exact synthetic correspondences (``findHomography`` recovers it
losslessly).

Usage (from the repo root):
  PYTHONPATH=product_pipeline/src .vision/bin/python scripts/solve_prokick_marking3_calibration.py \
    --marker-left-video  ~/Desktop/Marking-3/cam0_2026-06-27_20-33-24.mp4 \
    --marker-right-video ~/Desktop/Marking-3/cam1_2026-06-27_20-33-24.mp4 \
    [--decision pass --decided-by <github user> --decided-on YYYY-MM-DD]

Without --decision pass the YAML records the held-out evidence with
``decision: pending_review``, which the contract rejects, so metres-based
metrics stay withheld until a human signs off.
"""

from __future__ import annotations

import argparse
import itertools
import json
from datetime import date
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import cv2
import numpy as np
import yaml
from product_pipeline.calibration_evidence import (
    evaluate_held_out_validation,
    summarize_line_deviations,
    summarize_point_residuals,
)
from product_pipeline.calibration_from_clicks import FieldSpec, _bridge_field_points
from product_pipeline.metric_projection import make_image_point_transform, transform_points
from scipy.optimize import least_squares

REPO = Path(__file__).resolve().parents[1]
CAL = REPO / "product_pipeline" / "calibration"
CAMS = ("cam0", "cam1")
CAM_KEY = {"cam0": "left_camera", "cam1": "right_camera"}
FIELD = FieldSpec(length_m=37.25, width_m=27.75)
FIXED_ROWS = {"R0": 0.0, "R5": FIELD.width_m}  # far edge cones, painted near touchline
FREE_ROWS = ("R1", "R2", "R3", "R4")  # laid by eye: estimated, shared by both cameras
FREE_ROW_INIT = (4.625, 9.25, 13.875, 23.125)
END_L = FIELD.length_m
# Shipped hold-out set: alternate far-edge cones across the whole length, plus
# one near-touchline cone per camera so the near band is tested too. N30 stays
# in training: without at least one W=27.75 cone the width scale is unanchored.
DEFAULT_HOLDOUT = ("F5", "F15", "F25", "F35", "N5", "N37.25")
COORDINATE_SPACE = "fisheye_undistorted_balance_0.000"


# ---------------------------------------------------------------- inputs


def load_intrinsics(path: Path) -> Dict[str, Dict[str, Any]]:
    payload = json.loads(path.read_text())
    cameras = payload.get("cameras", payload)
    return {cam: dict(cameras[CAM_KEY[cam]]) for cam in CAMS}


def load_observations(path: Path, intrinsics: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    payload = json.loads(path.read_text())
    transforms = {cam: make_image_point_transform("fisheye", intrinsics[cam]) for cam in CAMS}
    observations = payload["observations"]
    for obs in observations:
        obs["und"] = {
            cam: transform_points(np.asarray([uv], dtype=np.float64), transforms[cam])[0].astype(float).tolist()
            for cam, uv in obs["cams"].items()
        }
    return observations


def median_frame(video: Path, step: int = 60) -> np.ndarray:
    cap = cv2.VideoCapture(str(video))
    frames = []
    index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if index % step == 0:
            frames.append(frame)
        index += 1
    cap.release()
    if not frames:
        raise RuntimeError(f"No frames read from {video}")
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


# ---------------------------------------------------------------- solve


def _grid(observations: Iterable[Dict[str, Any]], exclude: Iterable[str] = ()) -> List[Dict[str, Any]]:
    skip = set(exclude)
    return [o for o in observations if o["role"] == "grid" and o["id"] not in skip]


def _to_image(G: np.ndarray, L: float, W: float) -> np.ndarray:
    q = G @ np.array([L, W, 1.0])
    return q[:2] / q[2]


def _to_field(H: np.ndarray, uv: Sequence[float]) -> np.ndarray:
    q = H @ np.array([uv[0], uv[1], 1.0])
    return q[:2] / q[2]


def _initial_guess(observations: List[Dict[str, Any]]) -> np.ndarray:
    """Per-camera DLT on the two fixed-width rows plus nominal interior rows."""
    rows = dict(FIXED_ROWS, **dict(zip(FREE_ROWS, FREE_ROW_INIT)))
    x0 = []
    for cam in CAMS:
        img, fld = [], []
        for o in _grid(observations):
            if cam in o["und"]:
                img.append(o["und"][cam])
                fld.append([o["L"], rows[o["row"]]])
        G, _ = cv2.findHomography(np.asarray(fld, float), np.asarray(img, float), 0)
        x0.append((G / G[2, 2]).ravel()[:8])
    return np.concatenate(x0 + [np.asarray(FREE_ROW_INIT, float)])


def solve(
    observations: List[Dict[str, Any]],
    exclude: Iterable[str] = (),
    free_end: bool = False,
    x0: np.ndarray | None = None,
) -> Dict[str, Any]:
    rows = _grid(observations, exclude)
    start = _initial_guess(observations) if x0 is None else np.asarray(x0, float)
    if free_end and start.size == 20:
        start = np.append(start, END_L)
    elif not free_end and start.size == 21:
        start = start[:20]

    def unpack(x: np.ndarray):
        G = {cam: np.append(x[8 * i : 8 * i + 8], 1.0).reshape(3, 3) for i, cam in enumerate(CAMS)}
        widths = dict(FIXED_ROWS)
        widths.update({row: float(x[16 + i]) for i, row in enumerate(FREE_ROWS)})
        end_l = float(x[20]) if free_end else END_L
        return G, widths, end_l

    def residuals(x: np.ndarray) -> np.ndarray:
        G, widths, end_l = unpack(x)
        out = []
        for o in rows:
            L = end_l if abs(o["L"] - END_L) < 1e-9 else o["L"]
            for cam, uv in o["und"].items():
                out.extend(_to_image(G[cam], L, widths[o["row"]]) - np.asarray(uv))
        return np.asarray(out)

    fit = least_squares(residuals, start, loss="soft_l1", f_scale=1.0, x_scale="jac", max_nfev=20000)
    G, widths, end_l = unpack(fit.x)
    return {
        "G": G,
        "H": {cam: np.linalg.inv(G[cam]) / np.linalg.inv(G[cam])[2, 2] for cam in CAMS},
        "widths": widths,
        "end_l": end_l,
        "x": fit.x[:20],
        "success": bool(fit.success),
        "excluded": sorted(set(exclude)),
    }


def point_errors(sol: Dict[str, Any], observations: List[Dict[str, Any]], ids: Iterable[str] | None = None):
    wanted = None if ids is None else set(ids)
    out = []
    for o in _grid(observations):
        if wanted is not None and o["id"] not in wanted:
            continue
        L = sol["end_l"] if abs(o["L"] - END_L) < 1e-9 else o["L"]
        W = sol["widths"][o["row"]]
        for cam, uv in o["und"].items():
            f = _to_field(sol["H"][cam], uv)
            px = float(np.hypot(*(_to_image(sol["G"][cam], L, W) - np.asarray(uv))))
            out.append(
                {
                    "id": o["id"],
                    "camera": cam,
                    "row": o["row"],
                    "truth_m": [L, W],
                    "projected_m": [float(f[0]), float(f[1])],
                    "dL_m": float(f[0] - L),
                    "dW_m": float(f[1] - W),
                    "error_m": float(np.hypot(f[0] - L, f[1] - W)),
                    "reprojection_px": px,
                }
            )
    return out


def full_truth_ids(observations: List[Dict[str, Any]]) -> List[str]:
    """Cones whose BOTH coordinates are known independently of any solve."""
    return [o["id"] for o in _grid(observations) if o["row"] in FIXED_ROWS]


# ---------------------------------------------------------------- analysis


def analyse(observations: List[Dict[str, Any]], holdout: Sequence[str]) -> Dict[str, Any]:
    everything = solve(observations)
    x0 = everything["x"]
    free_end = solve(observations, free_end=True, x0=x0)
    far = [o["id"] for o in _grid(observations) if o["row"] == "R0"]
    near = [o["id"] for o in _grid(observations) if o["row"] == "R5"]

    folds = {cam: [] for cam in CAMS}
    for combo in itertools.combinations(far, 4):
        sol = solve(observations, exclude=combo, x0=x0)
        errs = point_errors(sol, observations, combo)
        for cam in CAMS:
            values = [e["error_m"] for e in errs if e["camera"] == cam]
            if len(values) >= 4:
                folds[cam].append(float(np.mean(values)))

    near_loo = {}
    for cone in near:
        sol = solve(observations, exclude=[cone], x0=x0)
        near_loo[cone] = {e["camera"]: e["error_m"] for e in point_errors(sol, observations, [cone])}

    length_only = {cam: [] for cam in CAMS}
    for o in _grid(observations):
        if o["row"] in FIXED_ROWS:
            continue
        sol = solve(observations, exclude=[o["id"]], x0=x0)
        for e in point_errors(sol, observations, [o["id"]]):
            length_only[e["camera"]].append(e["dL_m"])

    shipped = solve(observations, exclude=holdout, x0=x0)
    held = point_errors(shipped, observations, holdout)

    measured = {}
    for o in observations:
        if o["role"] == "grid":
            continue
        per_cam = {cam: _to_field(shipped["H"][cam], uv).round(3).tolist() for cam, uv in o["und"].items()}
        measured[o["id"]] = {"role": o["role"], "note": o.get("note", ""), "field_m_by_camera": per_cam}

    return {
        "all_points_fit": {
            "widths_m": everything["widths"],
            "in_sample": {
                cam: summarize_point_residuals(
                    [e["error_m"] for e in point_errors(everything, observations) if e["camera"] == cam]
                )
                for cam in CAMS
            },
        },
        "end_line_check": {
            "nominal_L_m": END_L,
            "estimated_L_m": free_end["end_l"],
            "note": "Right-goal-line cones re-estimated with L free; agreement confirms the 37.25 m length.",
        },
        "kfold_far_touchline_k4": {
            cam: {
                "folds": len(v),
                "mean_of_fold_means_m": float(np.mean(v)),
                "worst_fold_mean_m": float(np.max(v)),
                "folds_over_1m": int(np.sum(np.asarray(v) > 1.0)),
            }
            for cam, v in folds.items()
        },
        "near_touchline_leave_one_out_m": near_loo,
        "interior_length_only_leave_one_out": {cam: summarize_line_deviations(v) for cam, v in length_only.items()},
        "shipped": shipped,
        "held_out_points": held,
        "box_and_centre_markers_measured": measured,
    }


# ---------------------------------------------------------------- outputs


def bridge_payload(
    sol: Dict[str, Any], intrinsics: Dict[str, Dict[str, Any]], observations: List[Dict[str, Any]]
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "field": {"length_m": FIELD.length_m, "width_m": FIELD.width_m},
        "coordinate_space": COORDINATE_SPACE,
        "image_points_space": COORDINATE_SPACE,
        "runtime_input_space": "raw_image_space",
        "detection_transform_before_homography": "fisheye",
        "undistort_mode": "fisheye",
        "fisheye_balance": 0.0,
        "audit_geometry": {"projection_mode": "fisheye_undistorted_candidate_space", "fisheye_balance": 0.0},
    }
    in_sample = {}
    for cam in CAMS:
        field_pts = _bridge_field_points(FIELD)
        image_pts = [_to_image(sol["G"][cam], L, W) for L, W in field_pts]
        image_pts = [[round(float(p[0]), 4), round(float(p[1]), 4)] for p in image_pts]
        recovered, _ = cv2.findHomography(np.asarray(image_pts, float), np.asarray(field_pts, float), cv2.RANSAC, 3.0)
        residuals = [
            float(np.hypot(*(_to_field(recovered, uv) - np.asarray(f)))) for uv, f in zip(image_pts, field_pts)
        ]
        in_sample[CAM_KEY[cam]] = {
            "full_point_count": len(field_pts),
            "line_observation_count": 0,
            "point_residual_m": summarize_point_residuals(residuals),
        }
        size = intrinsics[cam].get("image_size_px", {"width_px": 1920, "height_px": 1080})
        # The runtime grades projection support against the hull of image_points unless this is given.
        # The bridge points are synthetic, so the support region is the measured cones (fit + held out).
        support = [[round(float(c), 2) for c in o["und"][cam]] for o in _grid(observations) if cam in o["und"]]
        payload[CAM_KEY[cam]] = {
            "image_size_px": size,
            "image_points": image_pts,
            "field_points_m": [[float(L), float(W)] for L, W in field_pts],
            "support_image_points": support,
        }
    return payload, in_sample


def _field_to_raw(G: np.ndarray, transform, pts: np.ndarray):
    und = cv2.perspectiveTransform(np.asarray(pts, float).reshape(-1, 1, 2), G).reshape(-1, 2)
    hom = np.c_[und, np.ones(len(und))] @ np.linalg.inv(transform.P).T
    norm = hom[:, :2] / hom[:, 2:3]
    ok = (hom[:, 2] > 0) & (np.abs(norm) < 3.5).all(1)
    raw = cv2.fisheye.distortPoints(norm.reshape(-1, 1, 2), transform.K, transform.dist.reshape(-1, 1)).reshape(-1, 2)
    return raw, ok


def render_evidence(cam: str, frame: np.ndarray, sol: Dict[str, Any], observations, holdout, intrinsics, out: Path):
    transform = make_image_point_transform("fisheye", intrinsics[cam])
    G, H, widths = sol["G"][cam], sol["H"][cam], sol["widths"]
    h, w = frame.shape[:2]
    overlay = frame.copy()

    def polyline(pts, colour, thickness):
        raw, ok = _field_to_raw(G, transform, np.asarray(pts))
        segment = []
        for q, good in zip(raw, ok):
            if good and -50 < q[0] < w + 50 and -50 < q[1] < h + 50:
                segment.append(q)
                continue
            if len(segment) > 1:
                cv2.polylines(overlay, [np.asarray(segment, np.int32)], False, colour, thickness, cv2.LINE_AA)
            segment = []
        if len(segment) > 1:
            cv2.polylines(overlay, [np.asarray(segment, np.int32)], False, colour, thickness, cv2.LINE_AA)

    for L in (0, 5, 10, 15, 20, 25, 30, 35, END_L):
        polyline([[L, v] for v in np.linspace(0, FIELD.width_m, 120)], (255, 255, 255), 1)
    for v in (0.0, FIELD.width_m):
        polyline([[length, v] for length in np.linspace(0, FIELD.length_m, 160)], (255, 255, 255), 2)
    for row in FREE_ROWS:
        polyline([[length, widths[row]] for length in np.linspace(0, FIELD.length_m, 160)], (190, 190, 190), 1)
    image = cv2.addWeighted(overlay, 0.8, frame, 0.2, 0)

    held = set(holdout)
    errors = []
    for o in observations:
        if cam not in o["cams"]:
            continue
        u, v = (int(round(c)) for c in o["cams"][cam])
        if o["role"] == "grid" and o["id"] in held:
            L, W = o["L"], widths[o["row"]]
            predicted, _ = _field_to_raw(G, transform, np.asarray([[L, W]]))
            f = _to_field(H, o["und"][cam])
            err = float(np.hypot(f[0] - L, f[1] - W))
            errors.append(err)
            cv2.circle(image, (u, v), 14, (255, 0, 255), 2, cv2.LINE_AA)
            cv2.drawMarker(
                image, tuple(int(c) for c in predicted[0]), (255, 255, 0), cv2.MARKER_CROSS, 18, 2, cv2.LINE_AA
            )
            tx, ty = min(max(u + 14, 5), w - 190), max(v - 14, 110)
            for colour, thick in (((0, 0, 0), 4), ((255, 0, 255), 2)):
                cv2.putText(
                    image, f"{o['id']} {err:.2f}m", (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.62, colour, thick, cv2.LINE_AA
                )
        elif o["role"] == "grid":
            cv2.circle(image, (u, v), 10, (0, 220, 0), 2, cv2.LINE_AA)
        else:
            cv2.circle(image, (u, v), 10, (0, 165, 255), 2, cv2.LINE_AA)
    bar = np.zeros((86, w, 3), np.uint8)
    line1 = f"Pro Kick | Marking-3 (recorded 2026-10-10) | {cam} raw frame | grid = training-only solve, drawn through the fisheye model"
    line2 = (
        f"HELD-OUT (magenta = cone, cyan + = predicted): n={len(errors)} mean={np.mean(errors):.3f} m "
        f"max={np.max(errors):.3f} m | green = training cone | orange = box/centre markers (not used)"
    )
    cv2.putText(bar, line1, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(bar, line2, (12, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
    path = out / f"{cam}_marking3_heldout.jpg"
    cv2.imwrite(str(path), np.vstack([bar, image]), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return path


def render_topdown(frames: Dict[str, np.ndarray], sol, observations, holdout, intrinsics, out: Path) -> Path:
    ppm, margin = 25, 3.0
    width = int((FIELD.length_m + 2 * margin) * ppm)
    height = int((FIELD.width_m + 2 * margin) * ppm)
    A = np.array([[ppm, 0, margin * ppm], [0, ppm, margin * ppm], [0, 0, 1]], float)
    acc = np.zeros((height, width, 3), np.float32)
    weight = np.zeros((height, width, 1), np.float32)
    xs = (np.arange(width) / ppm - margin)[None, :, None]
    for cam in CAMS:
        transform = make_image_point_transform("fisheye", intrinsics[cam])
        maps = cv2.fisheye.initUndistortRectifyMap(
            transform.K,
            transform.dist.reshape(-1, 1),
            np.eye(3),
            transform.P,
            (frames[cam].shape[1], frames[cam].shape[0]),
            cv2.CV_32FC1,
        )
        und = cv2.remap(frames[cam], *maps, interpolation=cv2.INTER_LINEAR)
        M = A @ sol["H"][cam]
        warped = cv2.warpPerspective(und, M, (width, height)).astype(np.float32)
        mask = cv2.warpPerspective(np.ones(und.shape[:2], np.float32), M, (width, height))[..., None]
        prefer = np.clip(((xs - FIELD.length_m / 2) * (1 if cam == "cam1" else -1)) / 4 + 0.5, 0.05, 1)
        acc += warped * mask * prefer
        weight += mask * prefer
    top = (acc / np.maximum(weight, 1e-6)).astype(np.uint8)

    def P(L, W):
        return int(margin * ppm + L * ppm), int(margin * ppm + W * ppm)

    for L in (0, 5, 10, 15, 20, 25, 30, 35, END_L):
        cv2.line(top, P(L, 0), P(L, FIELD.width_m), (255, 255, 255), 1, cv2.LINE_AA)
    cv2.rectangle(top, P(0, 0), P(FIELD.length_m, FIELD.width_m), (255, 255, 255), 2)
    held = set(holdout)
    for o in _grid(observations):
        colour = (255, 0, 255) if o["id"] in held else (0, 220, 0)
        cv2.circle(top, P(o["L"], sol["widths"][o["row"]]), 7, colour, 2, cv2.LINE_AA)
    cv2.putText(
        top,
        "Top-down from both cameras (training-only solve). White: 5 m length grid + pitch outline. "
        "Circles: cone positions (magenta = held out). Black = not visible to either camera.",
        (10, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    path = out / "topdown_marking3.jpg"
    cv2.imwrite(str(path), top, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return path


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--observations", type=Path, default=CAL / "prokick_marking3_observations.json")
    ap.add_argument(
        "--camera-intrinsics", type=Path, default=CAL / "camera_intrinsics_fisheye_checkerboard_runtime.json"
    )
    ap.add_argument("--marker-left-video", type=Path, required=True)
    ap.add_argument("--marker-right-video", type=Path, required=True)
    ap.add_argument("--output-yaml", type=Path, default=CAL / "calibration_prokick_marking3.yaml")
    ap.add_argument("--evidence-dir", type=Path, default=CAL / "evidence" / "prokick_marking3")
    ap.add_argument("--reference-dir", type=Path, default=CAL / "reference_frames")
    ap.add_argument("--holdout", nargs="+", default=list(DEFAULT_HOLDOUT))
    ap.add_argument("--decision", choices=("pending_review", "pass"), default="pending_review")
    ap.add_argument("--decided-by", default=None)
    ap.add_argument("--decided-on", default=None)
    args = ap.parse_args(argv)
    if args.decision == "pass" and not args.decided_by:
        ap.error("--decision pass needs --decided-by (the human who reviewed the evidence)")

    intrinsics = load_intrinsics(args.camera_intrinsics)
    observations = load_observations(args.observations, intrinsics)
    eligible = set(full_truth_ids(observations))
    bad = [cone for cone in args.holdout if cone not in eligible]
    if bad:
        ap.error(f"hold-out cones must have full 2-D truth (touchline rows); not eligible: {bad}")

    report = analyse(observations, args.holdout)
    shipped = report["shipped"]
    held = report["held_out_points"]
    per_camera = {
        CAM_KEY[cam]: summarize_point_residuals([e["error_m"] for e in held if e["camera"] == cam]) for cam in CAMS
    }

    args.evidence_dir.mkdir(parents=True, exist_ok=True)
    frames = {"cam0": median_frame(args.marker_left_video), "cam1": median_frame(args.marker_right_video)}
    # Empty-pitch frames of this pose: the reference later games register against to detect a moved camera.
    args.reference_dir.mkdir(parents=True, exist_ok=True)
    for cam in CAMS:
        cv2.imwrite(str(args.reference_dir / f"prokick_marking3_{cam}_reference.png"), frames[cam])
    artifacts = [
        render_evidence(cam, frames[cam], shipped, observations, args.holdout, intrinsics, args.evidence_dir)
        for cam in CAMS
    ]
    artifacts.append(render_topdown(frames, shipped, observations, args.holdout, intrinsics, args.evidence_dir))
    rel = [str(p.resolve().relative_to(REPO)) for p in artifacts]
    obs_rel = str(args.observations.resolve().relative_to(REPO))

    payload, in_sample = bridge_payload(shipped, intrinsics, observations)
    widths = {k: round(v, 3) for k, v in shipped["widths"].items()}
    payload["source_note"] = (
        "Pro Kick ground, camera pose of 2026-10-10 (Marking-3 cone clip; the Raspberry Pi clock stamped the files "
        "2026-06-27). Joint two-camera solve on the taped cone grid (L every 5 m from the left goal line), interior "
        f"row widths estimated: {widths}. Training-only homography; held-out cones never entered the solve. "
        "Generated by scripts/solve_prokick_marking3_calibration.py."
    )
    kfold = report["kfold_far_touchline_k4"]
    held_out_block: Dict[str, Any] = {
        "status": "available",
        "independent_of_solve": True,
        "decision": args.decision,
        "method": (
            "Cone grid taped along the length (5 m from the left goal line, right goal line at 37.25 m). Both cameras "
            "solved jointly in fisheye-undistorted pixel space with the interior row widths as shared unknowns; the two "
            "touchline rows fix the width scale (far-edge cones at W=0, painted near touchline at W=27.75). Held-out "
            f"cones {list(args.holdout)} were removed from the solve entirely (both cameras); only touchline cones are "
            "eligible because only they have independent 2-D truth. Exhaustive k=4 over the nine far-edge cones "
            f"(126 folds): cam0 mean {kfold['cam0']['mean_of_fold_means_m']:.3f} m, worst fold "
            f"{kfold['cam0']['worst_fold_mean_m']:.3f} m; cam1 mean {kfold['cam1']['mean_of_fold_means_m']:.3f} m, "
            f"worst fold {kfold['cam1']['worst_fold_mean_m']:.3f} m; folds over 1.0 m: "
            f"{kfold['cam0']['folds_over_1m']}/{kfold['cam1']['folds_over_1m']}."
        ),
        "limitations": (
            "All cones come from one 16 s clip at one pose, so this measures interpolation within the pose, not drift "
            "across days. Interior rows were laid by eye, so interior cones validate length only; that single-axis "
            "check is reported separately (interior_length_only_leave_one_out) and is NOT part of mean_m. Each camera "
            "has one near-touchline held-out cone; the rest are on the far touchline. The strip within ~2-3 m of the "
            "near touchline around halfway is outside both cameras' view."
        ),
        "evidence_artifacts": rel,
        "per_camera": {
            key: dict(
                stats,
                source=obs_rel,
                note="Touchline cones: length taped, width fixed by the touchline. Excluded from the solve in both cameras.",
            )
            for key, stats in per_camera.items()
        },
        "supplementary": {
            "kfold_far_touchline_k4": kfold,
            "near_touchline_leave_one_out_m": report["near_touchline_leave_one_out_m"],
            "interior_length_only_leave_one_out": report["interior_length_only_leave_one_out"],
            "end_line_check": report["end_line_check"],
            "estimated_row_widths_m": widths,
        },
    }
    if args.decision == "pass":
        held_out_block["decided_by"] = args.decided_by
        held_out_block["decided_on"] = args.decided_on or date.today().isoformat()
    payload["calibration_evidence"] = {
        "schema_version": 2,
        "correspondence_provenance": "synthetic_bridge",
        "bridge": {
            "generator": "scripts/solve_prokick_marking3_calibration.py",
            "solver": "joint two-camera homography, robust image-space least squares, shared interior row widths",
            "observations": obs_rel,
            "note": "image_points are projections of field_points_m through the training-only homography, so the "
            "in-sample residuals below only check serialization. Accuracy is held_out_validation.",
        },
        "in_sample_fit": {
            "kind": "in_sample",
            "note": "Serialization check of the bridged correspondences; carries no accuracy meaning.",
            "thresholds": None,
            "threshold_decision_required": True,
            **in_sample,
        },
        "held_out_validation": held_out_block,
    }
    args.output_yaml.write_text(yaml.safe_dump(payload, sort_keys=False, width=120))

    verdict = evaluate_held_out_validation(held_out_block, schema_version=2, repo_root=REPO)
    summary = {
        "output_yaml": str(args.output_yaml.resolve().relative_to(REPO)),
        "held_out_per_camera": per_camera,
        "held_out_points": held,
        "contract_verdict": verdict,
        **{k: v for k, v in report.items() if k not in ("shipped", "held_out_points")},
        "shipped_row_widths_m": shipped["widths"],
        "shipped_homography_image_to_field": {CAM_KEY[c]: shipped["H"][c].tolist() for c in CAMS},
    }
    (args.evidence_dir / "solve_report.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    print(
        json.dumps(
            {
                "yaml": summary["output_yaml"],
                "accepted": verdict["accepted"],
                "rejections": verdict["rejections"],
                "held_out": {
                    k: {"n": v["n"], "mean_m": round(v["mean_m"], 3), "max_m": round(v["max_m"], 3)}
                    for k, v in per_camera.items()
                },
            },
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
