#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np

BALANCES = [0.0, 0.3, 0.6, 1.0]

# Mapping used for diagnostic only: P-grid ids to previously clicked raw/native C-point ids.
P_TO_C = {
    "P13": "C01",
    "P14": "C02",
    "P12": "C03",
    "P15": "C04",
    "P16": "C05",
    "P11": "C15",
    "P07": "C07",
    "P08": "C08",
    "P10": "C16",
    "P06": "C06",
    "P02": "C11",
    "P09": "C09",
    "P04": "C13",
}

REQUIRED_POINTS = ["P13", "P14", "P12", "P15", "P16", "P11", "P07", "P08", "P10", "P06", "P02", "P09", "P04"]


def load_npz(npz_path: Path):
    d = np.load(npz_path)
    K = d["K"].astype(np.float64)
    D = d["D"].astype(np.float64).reshape(-1)
    dim = tuple(int(x) for x in d.get("DIM", d.get("dim", [0, 0])))
    return K, D, dim


def load_raw_clicks(path: Path) -> Dict[Tuple[str, str], Tuple[float, float]]:
    data = json.loads(path.read_text())
    out: Dict[Tuple[str, str], Tuple[float, float]] = {}
    for r in data.get("rows", []):
        if r.get("status") != "manually_clicked":
            continue
        pid = str(r.get("point_id", "")).strip()
        cam = str(r.get("camera", "")).strip()
        u = r.get("pixel_u")
        v = r.get("pixel_v")
        if pid and cam and u is not None and v is not None:
            out[(cam, pid)] = (float(u), float(v))
    return out


def undistort_point(u: float, v: float, K: np.ndarray, D: np.ndarray, newK: np.ndarray) -> Tuple[float, float]:
    pts = np.array([[[u, v]]], dtype=np.float64)
    out = cv2.fisheye.undistortPoints(pts, K, D, R=np.eye(3), P=newK)
    return float(out[0, 0, 0]), float(out[0, 0, 1])


def in_bounds(u: float, v: float, w: int, h: int) -> bool:
    return 0.0 <= u < float(w) and 0.0 <= v < float(h)


def main() -> int:
    repo = Path("/Users/adityanair/Dev/skillytics")
    out_dir = repo / "output/fisheye_candidate_diagnostic/click_frame_visibility"
    out_dir.mkdir(parents=True, exist_ok=True)

    left_img_path = repo / "product_pipeline/calibration/cam0_marking_frame.png"
    right_img_path = repo / "product_pipeline/calibration/cam1_marking_frame.png"
    left_img = cv2.imread(str(left_img_path))
    right_img = cv2.imread(str(right_img_path))
    if left_img is None or right_img is None:
        raise RuntimeError("Failed to load raw marking frames")

    h, w = left_img.shape[:2]
    if right_img.shape[:2] != (h, w):
        raise RuntimeError(f"Left/right frame shape mismatch: left={left_img.shape[:2]} right={right_img.shape[:2]}")

    left_npz = repo / "multi-cam-tracker/Association/calib/left_fisheye_calib.npz"
    right_npz = repo / "multi-cam-tracker/Association/calib/right_fisheye_calib.npz"
    K_l, D_l, dim_l = load_npz(left_npz)
    K_r, D_r, dim_r = load_npz(right_npz)

    if dim_l != (0, 0) and dim_l != (w, h):
        raise RuntimeError(f"Left NPZ DIM mismatch: {dim_l} vs frame {(w, h)}")
    if dim_r != (0, 0) and dim_r != (w, h):
        raise RuntimeError(f"Right NPZ DIM mismatch: {dim_r} vs frame {(w, h)}")

    raw_clicks = load_raw_clicks(
        repo / "product_pipeline/calibration/generated_lower_anchor_guides/manual_full_cone_review_pack/manual_click_sequence_review.json"
    )

    report = {
        "image_size": {"width": w, "height": h},
        "npz_dims": {"left": dim_l, "right": dim_r},
        "mapping_note": "P-grid visibility estimated from prior raw/native C-point clicks via P_TO_C map.",
        "p_to_c_map": P_TO_C,
        "balances": {},
    }

    for bal in BALANCES:
        newK_l = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(K_l, D_l, (w, h), np.eye(3), balance=bal)
        newK_r = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(K_r, D_r, (w, h), np.eye(3), balance=bal)

        und_l = cv2.fisheye.undistortImage(left_img, K_l, D_l, Knew=newK_l, new_size=(w, h))
        und_r = cv2.fisheye.undistortImage(right_img, K_r, D_r, Knew=newK_r, new_size=(w, h))

        left_out = out_dir / f"left_balance_{bal:.1f}.png"
        right_out = out_dir / f"right_balance_{bal:.1f}.png"
        cv2.imwrite(str(left_out), und_l)
        cv2.imwrite(str(right_out), und_r)

        left_ov = und_l.copy()
        right_ov = und_r.copy()

        per_point = {}
        for p in REQUIRED_POINTS:
            c = P_TO_C[p]
            l_raw = raw_clicks.get(("left_camera", c))
            r_raw = raw_clicks.get(("right_camera", c))

            l_res: dict[str, object] = {"has_raw_anchor": l_raw is not None}
            r_res: dict[str, object] = {"has_raw_anchor": r_raw is not None}

            if l_raw is not None:
                lu, lv = undistort_point(l_raw[0], l_raw[1], K_l, D_l, newK_l)
                l_vis = in_bounds(lu, lv, w, h)
                l_res.update({"und_u": lu, "und_v": lv, "visible_in_frame": l_vis})
                color = (0, 220, 0) if l_vis else (0, 0, 255)
                if np.isfinite(lu) and np.isfinite(lv):
                    cv2.circle(left_ov, (int(round(lu)), int(round(lv))), 5, color, -1)
                    cv2.putText(left_ov, p, (int(round(lu)) + 6, int(round(lv)) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

            if r_raw is not None:
                ru, rv = undistort_point(r_raw[0], r_raw[1], K_r, D_r, newK_r)
                r_vis = in_bounds(ru, rv, w, h)
                r_res.update({"und_u": ru, "und_v": rv, "visible_in_frame": r_vis})
                color = (0, 220, 0) if r_vis else (0, 0, 255)
                if np.isfinite(ru) and np.isfinite(rv):
                    cv2.circle(right_ov, (int(round(ru)), int(round(rv))), 5, color, -1)
                    cv2.putText(right_ov, p, (int(round(ru)) + 6, int(round(rv)) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

            per_point[p] = {"left_camera": l_res, "right_camera": r_res}

        left_ov_out = out_dir / f"left_balance_{bal:.1f}_visibility_overlay.png"
        right_ov_out = out_dir / f"right_balance_{bal:.1f}_visibility_overlay.png"
        cv2.imwrite(str(left_ov_out), left_ov)
        cv2.imwrite(str(right_ov_out), right_ov)

        report["balances"][str(bal)] = {
            "left_image": str(left_out),
            "right_image": str(right_out),
            "left_overlay": str(left_ov_out),
            "right_overlay": str(right_ov_out),
            "left_newK": newK_l.tolist(),
            "right_newK": newK_r.tolist(),
            "per_point": per_point,
            "p02_left_visible": per_point["P02"]["left_camera"].get("visible_in_frame"),
        }

    report_path = out_dir / "click_frame_visibility_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(f"wrote {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
