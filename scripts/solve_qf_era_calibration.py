#!/usr/bin/env python3
"""Solve the QF-era Pro Kick calibration (2025-07-05: Game 2, QF-1, QF-2) as a lens-fixed camera model.

The Marking-3 calibration (2026-10-10) cannot be carried over by turning the cameras. With the
checkerboard lens, both calibrations put the cameras on the same pole (at the halfway line, on the near
touchline), but in July 2025 they sat about 0.8 m lower. Turning the Marking-3 calibration alone leaves
QF-1's corners and goal posts about 1 m out (up to 2.5 m), and image matching across those 15 months
finds too few features to do better.

So each camera is solved from the QF-1 clicks (qf1_clicks.json, frame 3600) as a physical camera: the
lens is known, which leaves six unknowns (where the camera is and which way it points). They are fitted
in the runtime's fisheye-undistorted pixel space: point-to-point for full points (corners, goal-post
bases, halfway x far touchline), point-to-line for points clicked along the touchlines and the halfway
line, with a soft-L1 loss. The earlier QF-1 solve was a free 8-parameter homography, which can bend to
fit a misplaced click; six physical parameters cannot. Clicks within 50 px of the frame border are
dropped, because the lens model is least reliable there (cam1's near corner was clicked at u=0).

QF-era label swap (user-confirmed 2026-09-18, qf_era_session_mapping.json): file cam0 was recorded by
the body that is cam1 today (right lens; it sees the right half of the pitch), and file cam1 by today's
cam0. Like every earlier QF-1 run, this calibration keeps the file labels: left_camera = file cam0,
right_camera = file cam1. The lenses that belong to those labels are written to
camera_intrinsics_qf_era.json, and the qf1-fisheye profile pairs the two files.

Every click constrains the fit, so held-out validation is unavailable and metres-based metrics stay
withheld. The solve report holds leave-one-out errors over the full points, the comparison with the
earlier method and with a turned Marking-3 calibration, and the camera positions.

Usage (from the repo root):
  PYTHONPATH=product_pipeline/src .vision/bin/python scripts/solve_qf_era_calibration.py \
    [--qf1-dir "$HOME/Desktop/Footy-videos-Adi/Game Data/Pro Kick - Tournament/QF-1"]

Without the QF-1 videos the calibration and report are still written; the evidence images are skipped.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence

import cv2
import numpy as np
import yaml
from product_pipeline.calibration_evidence import build_evidence_payload, build_in_sample_fit
from product_pipeline.calibration_from_clicks import FieldSpec, _bridge_field_points, solve_camera
from product_pipeline.metric_projection import make_image_point_transform, transform_points
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[1]
CAL = REPO / "product_pipeline" / "calibration"
FIELD = FieldSpec(length_m=37.25, width_m=27.75)
FILES = ("cam0", "cam1")
SLOT = {"cam0": "left_camera", "cam1": "right_camera"}  # QF-era file label -> calibration slot (kept)
TODAYS_LENS = {"cam0": "right_camera", "cam1": "left_camera"}  # QF-era file -> the body's lens today
VIEW = {"cam0": "right half", "cam1": "left half"}
EDGE_PX = 50.0
LOSS_SCALE_PX = 3.0
COORDINATE_SPACE = "fisheye_undistorted_balance_0.000"
QF1_FRAME = 3600
QF1_STEM = "2025-07-05_16-52-17"
DEFAULT_QF1_DIR = Path.home() / "Desktop" / "Footy-videos-Adi" / "Game Data" / "Pro Kick - Tournament" / "QF-1"
REFERENCE_CALIBRATIONS = {
    "marking3_2026_10_10": CAL / "calibration_prokick_marking3.yaml",
    "january_marker_2026_01_12": CAL / "calibration_oldpose_rebuilt_fisheye_checkerboard.yaml",
}


# ---------------------------------------------------------------- inputs


def load_lenses(path: Path, mapping: Dict[str, str] = TODAYS_LENS) -> Dict[str, Dict[str, Any]]:
    """QF-era file label -> lens payload (fisheye_K, fisheye_D, newK_P, image_size_px)."""
    cameras = json.loads(Path(path).read_text())["cameras"]
    return {f: dict(cameras[mapping[f]]) for f in FILES}


def load_clicks(path: Path, lenses: Dict[str, Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    """Clicks per QF-era file, undistorted with the same call the runtime uses."""
    rows = json.loads(Path(path).read_text())
    out: Dict[str, List[Dict[str, Any]]] = {}
    for f in FILES:
        lens = lenses[f]
        size = lens.get("image_size_px", {"width_px": 1920, "height_px": 1080})
        width, height = float(size["width_px"]), float(size["height_px"])
        transform = make_image_point_transform("fisheye", lens)
        clicks = []
        for row in rows:
            if row["cam"] != f:
                continue
            u, v = float(row["u"]), float(row["v"])
            if row["L"] is not None and row["W"] is not None:
                kind = "full"
            elif row["L"] is not None:
                kind = "L"
            else:
                kind = "W"
            clicks.append(
                {
                    "L": row["L"],
                    "W": row["W"],
                    "kind": kind,
                    "raw": [u, v],
                    "und": transform_points(np.asarray([[u, v]], float), transform)[0].astype(float).tolist(),
                    "edge": min(u, v, width - 1 - u, height - 1 - v) < EDGE_PX,
                }
            )
        out[f] = clicks
    return out


# ---------------------------------------------------------------- camera model


def camera_homography(P: np.ndarray, params: Sequence[float]) -> np.ndarray:
    """Field (L, W, 1) -> undistorted image for a camera at params[3:] turned by rotation vector params[:3]."""
    R = Rotation.from_rotvec(np.asarray(params[:3], float)).as_matrix()
    G = P @ R @ np.c_[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], -np.asarray(params[3:], float)]
    return G / G[2, 2]


def pose_from_homography(G: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Nearest physical camera (rotation vector, centre) to a field->image homography, lens known."""
    M = np.linalg.inv(P) @ G
    M = M / np.sqrt(np.linalg.norm(M[:, 0]) * np.linalg.norm(M[:, 1]))
    if (M @ np.array([FIELD.length_m / 2, FIELD.width_m / 2, 1.0]))[2] < 0:
        M = -M
    U, _, Vt = np.linalg.svd(np.c_[M[:, 0], M[:, 1], np.cross(M[:, 0], M[:, 1])])
    R = U @ Vt
    return np.r_[Rotation.from_matrix(R).as_rotvec(), -R.T @ M[:, 2]]


def residuals_px(G: np.ndarray, clicks: Sequence[Dict[str, Any]]) -> np.ndarray:
    """Undistorted-pixel residuals: point-to-point for full points, point-to-line for line points."""
    Ginv_T = np.linalg.inv(G).T
    out: List[float] = []
    for click in clicks:
        x = np.asarray(click["und"], float)
        if click["kind"] == "full":
            q = G @ np.array([click["L"], click["W"], 1.0])
            out.extend(q[:2] / q[2] - x)
            continue
        field_line = np.array([1.0, 0.0, -click["L"]]) if click["kind"] == "L" else np.array([0.0, 1.0, -click["W"]])
        line = Ginv_T @ field_line
        out.append(float(line @ np.r_[x, 1.0]) / float(np.hypot(line[0], line[1])))
    return np.asarray(out)


def fit_camera(clicks: Sequence[Dict[str, Any]], P: np.ndarray, start: Sequence[float]) -> np.ndarray:
    result = least_squares(
        lambda p: residuals_px(camera_homography(P, p), clicks),
        np.asarray(start, float),
        loss="soft_l1",
        f_scale=LOSS_SCALE_PX,
    )
    return result.x


def free_homography(clicks: Sequence[Dict[str, Any]], lens: Dict[str, Any]) -> np.ndarray:
    """The earlier QF-1 method: normalized point+line DLT, 8 free parameters."""
    rows = [{"L": c["L"], "W": c["W"], "u": c["raw"][0], "v": c["raw"][1]} for c in clicks]
    G, _, _ = solve_camera(rows, lens, FIELD)
    return G / G[2, 2]


def turned_homography(G_ref: np.ndarray, P: np.ndarray, rotvec: Sequence[float]) -> np.ndarray:
    """A reference calibration with the camera turned in place (same position and lens)."""
    G = P @ Rotation.from_rotvec(np.asarray(rotvec, float)).as_matrix() @ np.linalg.inv(P) @ G_ref
    return G / G[2, 2]


def field_error_m(G: np.ndarray, click: Dict[str, Any]) -> float:
    """Metres between a click seen through the calibration and where it is on the pitch."""
    q = np.linalg.inv(G) @ np.r_[np.asarray(click["und"], float), 1.0]
    L, W = q[:2] / q[2]
    if click["kind"] == "full":
        return float(np.hypot(L - click["L"], W - click["W"]))
    return float(abs(L - click["L"])) if click["kind"] == "L" else float(abs(W - click["W"]))


def leave_one_out(
    clicks: Sequence[Dict[str, Any]], solve: Callable[[List[Dict[str, Any]]], np.ndarray]
) -> List[Dict[str, Any]]:
    """Refit without each full point and measure that point."""
    out = []
    for i, click in enumerate(clicks):
        if click["kind"] != "full":
            continue
        G = solve([c for j, c in enumerate(clicks) if j != i])
        out.append({"L": click["L"], "W": click["W"], "error_m": round(field_error_m(G, click), 4)})
    return out


def _stats(errors: Sequence[float]) -> Dict[str, Any]:
    values = np.asarray(list(errors), float)
    return {"n": int(values.size), "mean_m": round(float(values.mean()), 4), "max_m": round(float(values.max()), 4)}


def reference_camera(path: Path, slot: str, P: np.ndarray) -> Dict[str, Any]:
    """Camera position implied by another visit's calibration (same body, same lens)."""
    block = yaml.safe_load(Path(path).read_text())[slot]
    H, _ = cv2.findHomography(np.asarray(block["image_points"], float), np.asarray(block["field_points_m"], float), 0)
    G = np.linalg.inv(H)
    G = G / G[2, 2]
    pose = pose_from_homography(G, P)
    return {"G": G, "pose": pose}


def describe_camera(pose: Sequence[float]) -> Dict[str, float]:
    L, W, Z = (float(v) for v in pose[3:])
    return {"length_m": round(L, 2), "width_m": round(W, 2), "height_m": round(-Z, 2)}


def solve_file(
    f: str, clicks: List[Dict[str, Any]], lens: Dict[str, Any], label_lens_clicks, label_lens
) -> Dict[str, Any]:
    P = np.asarray(lens["newK_P"], float)
    used = [c for c in clicks if not c["edge"]]
    start = pose_from_homography(free_homography(used, lens), P)
    pose = fit_camera(used, P, start)
    G = camera_homography(P, pose)

    def model(subset):
        return camera_homography(P, fit_camera(subset, P, pose))

    label_used = [c for c in label_lens_clicks if not c["edge"]]
    loo = {
        "camera_model": leave_one_out(used, model),
        "free_homography_swapped_lens": leave_one_out(used, lambda subset: free_homography(subset, lens)),
        "free_homography_lens_by_label (earlier QF-1 file)": leave_one_out(
            label_used, lambda subset: free_homography(subset, label_lens)
        ),
    }

    references = {}
    for name, path in REFERENCE_CALIBRATIONS.items():
        ref = reference_camera(path, TODAYS_LENS[f], P)
        rotvec = Rotation.from_matrix(
            Rotation.from_rotvec(pose[:3]).as_matrix() @ Rotation.from_rotvec(ref["pose"][:3]).as_matrix().T
        ).as_rotvec()
        rotvec = least_squares(
            lambda r: residuals_px(turned_homography(ref["G"], P, r), used),
            rotvec,
            loss="soft_l1",
            f_scale=LOSS_SCALE_PX,
        ).x
        turned = turned_homography(ref["G"], P, rotvec)
        references[name] = {
            "camera": describe_camera(ref["pose"]),
            "camera_moved_m": round(float(np.linalg.norm(pose[3:] - ref["pose"][3:])), 3),
            "turned_only": {
                "turn_deg": round(float(np.degrees(np.linalg.norm(rotvec))), 3),
                "full_points_in_sample": _stats(field_error_m(turned, c) for c in used if c["kind"] == "full"),
                "leave_one_out": _stats(
                    e["error_m"]
                    for e in leave_one_out(
                        used,
                        lambda subset, ref=ref, rotvec=rotvec: turned_homography(
                            ref["G"],
                            P,
                            least_squares(
                                lambda r: residuals_px(turned_homography(ref["G"], P, r), subset),
                                rotvec,
                                loss="soft_l1",
                                f_scale=LOSS_SCALE_PX,
                            ).x,
                        ),
                    )
                ),
            },
            "_G_turned": turned,
        }

    return {
        "file": f,
        "slot": SLOT[f],
        "lens_of_todays": TODAYS_LENS[f],
        "view": VIEW[f],
        "clicks": {
            "full": sum(c["kind"] == "full" and not c["edge"] for c in clicks),
            "line": sum(c["kind"] != "full" and not c["edge"] for c in clicks),
            "dropped_at_frame_edge": [{"L": c["L"], "W": c["W"], "raw": c["raw"]} for c in clicks if c["edge"]],
        },
        "camera": describe_camera(pose),
        "rotation_vector": [round(float(v), 6) for v in pose[:3]],
        "in_sample": {
            "point_residuals_m": [field_error_m(G, c) for c in used if c["kind"] == "full"],
            "line_deviations_m": [field_error_m(G, c) for c in used if c["kind"] != "full"],
            "median_px": round(float(np.median(np.abs(residuals_px(G, used)))), 3),
        },
        "leave_one_out": {name: {"points": pts, **_stats(p["error_m"] for p in pts)} for name, pts in loo.items()},
        "references": references,
        "_G": G,
        "_P": P,
    }


# ---------------------------------------------------------------- outputs


def write_qf_era_lenses(source: Path, out: Path) -> Dict[str, Any]:
    payload = json.loads(Path(source).read_text())
    cameras = payload["cameras"]
    rel = str(Path(source).resolve().relative_to(REPO)) if Path(source).resolve().is_relative_to(REPO) else str(source)
    swapped = {
        "notes": (
            "QF-era recordings only (2025-07-05: Game 2, QF-1, QF-2). Those files label the cameras the other way "
            "round from the bodies (user-confirmed 2026-09-18; qf_era_session_mapping.json): file cam0 was recorded "
            "by the body that is cam1 today, file cam1 by today's cam0. Here left_camera (file cam0) carries today's "
            "right_camera lens and right_camera (file cam1) today's left_camera lens. Do not use for any other "
            "recordings. Generated by scripts/solve_qf_era_calibration.py from " + rel + "."
        ),
        "selected_balance": payload.get("selected_balance"),
        "source": rel,
        "qf_era_mapping": {SLOT[f]: {"qf_era_file": f, "lens_of_todays": TODAYS_LENS[f]} for f in FILES},
        "cameras": {SLOT[f]: dict(cameras[TODAYS_LENS[f]]) for f in FILES},
    }
    Path(out).write_text(json.dumps(swapped, indent=2) + "\n")
    return swapped


def bridge_block(G: np.ndarray, lens: Dict[str, Any], clicks: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    field_pts = _bridge_field_points(FIELD)
    image_pts = []
    for L, W in field_pts:
        q = G @ np.array([L, W, 1.0])
        image_pts.append([round(float(q[0] / q[2]), 4), round(float(q[1] / q[2]), 4)])
    # findHomography on the bridge points must give back the camera model exactly.
    H, _ = cv2.findHomography(np.asarray(image_pts, float), np.asarray(field_pts, float), 0)
    check = cv2.perspectiveTransform(np.asarray(image_pts, float).reshape(-1, 1, 2), H).reshape(-1, 2)
    worst = float(np.max(np.linalg.norm(check - np.asarray(field_pts, float), axis=1)))
    if worst > 1e-3:
        raise RuntimeError(f"bridge does not reproduce the camera model ({worst:.6f} m)")
    return {
        "image_size_px": lens.get("image_size_px", {"width_px": 1920, "height_px": 1080}),
        "image_points": image_pts,
        "field_points_m": [[float(L), float(W)] for L, W in field_pts],
        # The bridge points are synthetic; the projection support region is where clicks were made.
        "support_image_points": [
            [round(float(x), 2), round(float(y), 2)] for c in clicks if not c["edge"] for x, y in [c["und"]]
        ],
    }


def _field_to_raw(G: np.ndarray, lens: Dict[str, Any], pts: np.ndarray):
    transform = make_image_point_transform("fisheye", lens)
    hom = np.c_[np.asarray(pts, float), np.ones(len(pts))] @ G.T
    hom = hom * np.sign((G @ np.array([FIELD.length_m / 2, FIELD.width_m / 2, 1.0]))[2])
    und = hom[:, :2] / np.where(np.abs(hom[:, 2:3]) > 1e-9, hom[:, 2:3], 1e-9)
    norm = np.c_[und, np.ones(len(und))] @ np.linalg.inv(transform.P).T
    norm = norm[:, :2] / norm[:, 2:3]
    ok = (hom[:, 2] > 0) & (np.abs(norm) < 3.5).all(1)
    raw = cv2.fisheye.distortPoints(norm.reshape(-1, 1, 2), transform.K, transform.dist.reshape(-1, 1)).reshape(-1, 2)
    return raw, ok


def _draw_pitch(image: np.ndarray, G: np.ndarray, lens: Dict[str, Any], colour, thickness: int, grid: bool) -> None:
    h, w = image.shape[:2]
    L, W = FIELD.length_m, FIELD.width_m
    lines = [[(0, 0), (L, 0)], [(L, 0), (L, W)], [(L, W), (0, W)], [(0, W), (0, 0)], [(L / 2, 0), (L / 2, W)]]
    lines += [[(0, W / 2 - FIELD.half_goal), (0, W / 2 + FIELD.half_goal)]]
    lines += [[(L, W / 2 - FIELD.half_goal), (L, W / 2 + FIELD.half_goal)]]
    if grid:
        lines = [[(x, 0), (x, W)] for x in np.arange(5.0, L, 5.0)] + [[(0, y), (L, y)] for y in np.arange(5.0, W, 5.0)]
    for a, b in lines:
        raw, ok = _field_to_raw(G, lens, np.linspace(a, b, 400))
        segment: List[np.ndarray] = []
        for q, good in zip(raw, ok):
            if good and -50 < q[0] < w + 50 and -50 < q[1] < h + 50:
                segment.append(q)
                continue
            if len(segment) > 1:
                cv2.polylines(image, [np.asarray(segment, np.int32)], False, colour, thickness, cv2.LINE_AA)
            segment = []
        if len(segment) > 1:
            cv2.polylines(image, [np.asarray(segment, np.int32)], False, colour, thickness, cv2.LINE_AA)


def median_background(video: Path, centre: int = QF1_FRAME, count: int = 15, step: int = 90) -> np.ndarray:
    cap = cv2.VideoCapture(str(video))
    frames = []
    for i in range(count):
        cap.set(cv2.CAP_PROP_POS_FRAMES, centre + (i - count // 2) * step)
        ok, frame = cap.read()
        if ok:
            frames.append(frame)
    cap.release()
    if not frames:
        raise RuntimeError(f"No frames read from {video}")
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def render_camera_model(f: str, frame: np.ndarray, solved: Dict[str, Any], lens, clicks, out: Path) -> Path:
    image = frame.copy()
    _draw_pitch(image, solved["_G"], lens, (230, 230, 230), 1, grid=True)
    _draw_pitch(image, solved["_G"], lens, (60, 255, 60), 3, grid=False)
    loo = {(p["L"], p["W"]): p["error_m"] for p in solved["leave_one_out"]["camera_model"]["points"]}
    for c in clicks:
        u, v = (int(round(x)) for x in c["raw"])
        if c["edge"]:
            cv2.circle(image, (u, v), 9, (0, 0, 255), 2, cv2.LINE_AA)
        elif c["kind"] == "full":
            cv2.circle(image, (u, v), 11, (0, 255, 255), 2, cv2.LINE_AA)
            text = f"{loo[(c['L'], c['W'])]:.2f} m"
            for colour, thick in (((0, 0, 0), 4), ((0, 255, 255), 2)):
                cv2.putText(image, text, (u + 12, v - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, thick, cv2.LINE_AA)
        else:
            cv2.circle(image, (u, v), 4, (0, 255, 255), -1, cv2.LINE_AA)
    cam = solved["camera"]
    stats = solved["leave_one_out"]["camera_model"]
    bar = np.zeros((86, image.shape[1], 3), np.uint8)
    line1 = (
        f"QF-1 (2025-07-05) file {f} = {solved['view']} | lens of today's {solved['lens_of_todays']} | camera model: "
        f"L {cam['length_m']} m, W {cam['width_m']} m, height {cam['height_m']} m"
    )
    line2 = (
        f"green: pitch outline, halfway, goal mouths; white: 5 m grid | yellow: clicks (labels = error when left out "
        f"of the fit; mean {stats['mean_m']:.2f} m, max {stats['max_m']:.2f} m) | red: dropped, at the frame edge"
    )
    cv2.putText(bar, line1, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(bar, line2, (12, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    path = out / f"qf1_{f}_camera_model.jpg"
    cv2.imwrite(str(path), np.vstack([bar, image]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return path


def render_turned_vs_model(frames: Dict[str, np.ndarray], solved: Dict[str, Dict[str, Any]], lenses, clicks, out: Path):
    crops = []
    for f, box in (("cam1", (0, 120, 960, 900)), ("cam0", (960, 120, 1920, 900))):
        image = frames[f].copy()
        turned = solved[f]["references"]["marking3_2026_10_10"]["_G_turned"]
        _draw_pitch(image, turned, lenses[f], (0, 140, 255), 2, grid=False)
        _draw_pitch(image, solved[f]["_G"], lenses[f], (60, 255, 60), 2, grid=False)
        for c in clicks[f]:
            if c["kind"] == "full":
                colour = (0, 0, 255) if c["edge"] else (0, 255, 255)
                cv2.circle(image, tuple(int(round(x)) for x in c["raw"]), 6, colour, 2, cv2.LINE_AA)
        x0, y0, x1, y1 = box
        crop = image[y0:y1, x0:x1].copy()
        cv2.rectangle(crop, (0, 0), (x1 - x0, 44), (0, 0, 0), -1)
        title = f"QF-1 {solved[f]['view']} (file {f})"
        cv2.putText(crop, title, (10, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        crops.append(crop)
    legend = np.zeros((50, sum(c.shape[1] for c in crops), 3), np.uint8)
    cv2.putText(
        legend,
        "orange: Marking-3 calibration, camera turned only     green: lens fixed, camera position + turn fitted to "
        "QF-1     circles: clicked landmarks",
        (12, 33),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    path = out / "qf1_marking3_turned_vs_camera_model.jpg"
    cv2.imwrite(str(path), np.vstack([np.hstack(crops), legend]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return path


def render_painted_marks(frames, solved, lenses, out: Path) -> Path:
    """Crops around where the QF-era calibration puts the marks Marking-3 measured (box corners, spots)."""
    report = json.loads((CAL / "evidence" / "prokick_marking3" / "solve_report.json").read_text())
    marks = {
        name: np.mean(list(m["field_m_by_camera"].values()), axis=0)
        for name, m in report["box_and_centre_markers_measured"].items()
        if m["role"] in ("dbox", "penalty_spot")
    }
    tiles = []
    for f in ("cam1", "cam0"):
        for name, (L, W) in marks.items():
            raw, ok = _field_to_raw(solved[f]["_G"], lenses[f], np.asarray([[L, W]]))
            u, v = raw[0]
            if not ok[0] or not (60 <= u < frames[f].shape[1] - 60 and 60 <= v < frames[f].shape[0] - 60):
                continue
            x0, y0 = int(u) - 60, int(v) - 60
            crop = cv2.resize(frames[f][y0 : y0 + 120, x0 : x0 + 120], (240, 240), interpolation=cv2.INTER_CUBIC)
            cv2.drawMarker(crop, (int((u - x0) * 2), int((v - y0) * 2)), (255, 0, 255), cv2.MARKER_CROSS, 26, 1)
            cv2.putText(crop, f"{f} {name}", (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 1, cv2.LINE_AA)
            cv2.putText(crop, f"({L:.1f}, {W:.1f})", (5, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            tiles.append(crop)
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    path = out / "qf1_marking3_painted_marks.jpg"
    cv2.imwrite(str(path), np.vstack([np.hstack(tiles[i : i + 4]) for i in range(0, len(tiles), 4)]))
    return path


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clicks", type=Path, default=CAL / "qf1_clicks.json")
    ap.add_argument(
        "--camera-intrinsics", type=Path, default=CAL / "camera_intrinsics_fisheye_checkerboard_runtime.json"
    )
    ap.add_argument(
        "--qf1-dir", type=Path, default=DEFAULT_QF1_DIR, help="Folder with the QF-1 videos (evidence images)."
    )
    ap.add_argument("--output-yaml", type=Path, default=CAL / "calibration_qf_era_camera_model.yaml")
    ap.add_argument("--output-intrinsics", type=Path, default=CAL / "camera_intrinsics_qf_era.json")
    ap.add_argument("--evidence-dir", type=Path, default=CAL / "evidence" / "qf_era_camera_model")
    args = ap.parse_args(argv)

    lenses = load_lenses(args.camera_intrinsics)
    label_lenses = load_lenses(args.camera_intrinsics, mapping={"cam0": "left_camera", "cam1": "right_camera"})
    clicks = load_clicks(args.clicks, lenses)
    label_clicks = load_clicks(args.clicks, label_lenses)
    solved = {f: solve_file(f, clicks[f], lenses[f], label_clicks[f], label_lenses[f]) for f in FILES}

    write_qf_era_lenses(args.camera_intrinsics, args.output_intrinsics)
    payload: Dict[str, Any] = {
        "field": {"length_m": FIELD.length_m, "width_m": FIELD.width_m},
        "coordinate_space": COORDINATE_SPACE,
        "image_points_space": COORDINATE_SPACE,
        "runtime_input_space": "raw_image_space",
        "detection_transform_before_homography": "fisheye",
        "undistort_mode": "fisheye",
        "fisheye_balance": 0.0,
        "audit_geometry": {"projection_mode": "fisheye_undistorted_candidate_space", "fisheye_balance": 0.0},
        "source_note": (
            "Pro Kick, camera pose of the 2025-07-05 afternoon (Game 2, QF-1, QF-2 share it). Lens-fixed camera model "
            "per camera fitted to the QF-1 clicks (frame 3600). Keeps the QF-era file labels: left_camera = file cam0 "
            "(sees the right half), right_camera = file cam1; pair ONLY with camera_intrinsics_qf_era.json (the lenses "
            "of those files). Generated by scripts/solve_qf_era_calibration.py."
        ),
    }
    for f in FILES:
        payload[SLOT[f]] = bridge_block(solved[f]["_G"], lenses[f], clicks[f])
    clicks_rel = str(args.clicks.resolve().relative_to(REPO))
    payload["calibration_evidence"] = build_evidence_payload(
        correspondence_provenance="synthetic_bridge",
        bridge={
            "generator": "scripts/solve_qf_era_calibration.py",
            "solver": "lens-fixed camera model (position + direction, 6 parameters) per camera, robust least squares "
            "in fisheye-undistorted pixels, point-to-point and point-to-line",
            "clicks_path": clicks_rel,
            "camera_intrinsics": str(args.output_intrinsics.resolve().relative_to(REPO)),
            "note": "image_points are projections of field_points_m through the fitted camera model; findHomography "
            "recovers it exactly. in_sample_fit holds the click residuals.",
        },
        in_sample_fit=build_in_sample_fit(
            {
                SLOT[f]: {
                    "point_residuals_m": solved[f]["in_sample"]["point_residuals_m"],
                    "line_deviations_m": solved[f]["in_sample"]["line_deviations_m"],
                }
                for f in FILES
            }
        ),
        held_out_validation={
            "status": "unavailable",
            "reason": (
                "Every QF-1 click constrains the camera-model fit, so no independent truth exists for this pose. "
                "Leave-one-out over the full points (evidence/qf_era_camera_model/solve_report.json) is "
                "cross-validation, not held-out evidence."
            ),
        },
    )
    args.output_yaml.write_text(yaml.safe_dump(payload, sort_keys=False, width=120))

    args.evidence_dir.mkdir(parents=True, exist_ok=True)
    artifacts = []
    videos = {f: args.qf1_dir / f"{f}_{QF1_STEM}.mp4" for f in FILES}
    if all(v.exists() for v in videos.values()):
        frames = {f: median_background(v) for f, v in videos.items()}
        artifacts += [
            render_camera_model(f, frames[f], solved[f], lenses[f], clicks[f], args.evidence_dir) for f in FILES
        ]
        artifacts.append(render_turned_vs_model(frames, solved, lenses, clicks, args.evidence_dir))
        artifacts.append(render_painted_marks(frames, solved, lenses, args.evidence_dir))
    else:
        print(f"QF-1 videos not found under {args.qf1_dir}; evidence images skipped")

    def public(entry: Dict[str, Any]) -> Dict[str, Any]:
        if isinstance(entry, dict):
            return {k: public(v) for k, v in entry.items() if not k.startswith("_")}
        return entry

    report = {
        "output_yaml": str(args.output_yaml.resolve().relative_to(REPO)),
        "output_intrinsics": str(args.output_intrinsics.resolve().relative_to(REPO)),
        "evidence_artifacts": [str(p.resolve().relative_to(REPO)) for p in artifacts],
        "edge_px": EDGE_PX,
        "per_file": {f: public(solved[f]) for f in FILES},
    }
    for f in FILES:
        report["per_file"][f]["in_sample"]["point_residual_stats"] = _stats(solved[f]["in_sample"]["point_residuals_m"])
        report["per_file"][f]["in_sample"]["point_residuals_m"] = [
            round(e, 4) for e in solved[f]["in_sample"]["point_residuals_m"]
        ]
        report["per_file"][f]["in_sample"]["line_deviations_m"] = [
            round(e, 4) for e in solved[f]["in_sample"]["line_deviations_m"]
        ]
    (args.evidence_dir / "solve_report.json").write_text(json.dumps(report, indent=2, default=float) + "\n")
    print(
        json.dumps(
            {
                f: {
                    "camera": solved[f]["camera"],
                    "leave_one_out_mean_m": {k: v["mean_m"] for k, v in report["per_file"][f]["leave_one_out"].items()},
                    "marking3_turned_only_loo_mean_m": report["per_file"][f]["references"]["marking3_2026_10_10"][
                        "turned_only"
                    ]["leave_one_out"]["mean_m"],
                }
                for f in FILES
            },
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
