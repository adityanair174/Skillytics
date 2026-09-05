from __future__ import annotations

import cv2
import numpy as np
import pytest

from product_pipeline import calibration_from_clicks as cfc


def _intrinsics(K: np.ndarray, D: np.ndarray) -> dict:
    cam = {
        "fisheye_K": K.tolist(),
        "fisheye_D": D.reshape(-1).tolist(),
        "newK_P": K.tolist(),  # P == K so undistorted space is K-pixel space
        "image_size_px": {"width_px": 1920, "height_px": 1080},
    }
    return {"cameras": {"left_camera": dict(cam), "right_camera": dict(cam)}}


def _distort(norm_xy: np.ndarray, K: np.ndarray, D: np.ndarray) -> np.ndarray:
    return cv2.fisheye.distortPoints(norm_xy.reshape(-1, 1, 2).astype(np.float64), K, D.reshape(-1, 1)).reshape(-1, 2)


def test_field_landmarks_default():
    lms = cfc.field_landmarks(cfc.FieldSpec())
    assert len(lms) == 10
    left_goal_ws = {round(landmark["W"], 3) for landmark in lms if landmark["L"] == 0.0}
    assert 12.125 in left_goal_ws and 15.625 in left_goal_ws  # 3.5m goal centered at 13.875


def test_solve_recovers_known_homography_through_fisheye():
    field = cfc.FieldSpec()
    K = np.array([[800.0, 0, 960.0], [0, 800.0, 540.0], [0, 0, 1.0]])
    D = np.array([0.12, -0.10, 0.02, -0.01])
    intr = _intrinsics(K, D)

    # known world -> undistorted(K-pixel) homography
    src = np.float32([[0, 0], [field.length_m, 0], [field.length_m, field.width_m], [0, field.width_m]])
    dst = np.float32([[420, 300], [1500, 340], [1430, 900], [360, 860]])
    H = cv2.getPerspectiveTransform(src, dst).astype(np.float64)
    Kinv = np.linalg.inv(K)

    clicks = []
    for cam in ("cam0", "cam1"):
        for lm in cfc.field_landmarks(field):
            up = H @ np.array([lm["L"], lm["W"], 1.0])
            up = up[:2] / up[2]  # undistorted pixel
            norm = Kinv @ np.array([up[0], up[1], 1.0])
            norm = norm[:2] / norm[2]
            raw = _distort(np.array([norm]), K, D)[0]  # raw (distorted) pixel
            clicks.append({"cam": cam, "L": lm["L"], "W": lm["W"], "u": float(raw[0]), "v": float(raw[1])})

    payload, audit = cfc.build_calibration_payload(clicks, intr, field)

    for cam in ("cam0", "cam1"):
        assert audit[cam]["full_point_mean_error_m"] < 0.02, audit[cam]

    # required run_game fisheye schema
    assert payload["coordinate_space"].startswith("fisheye_undistorted")
    assert payload["audit_geometry"]["projection_mode"] == "fisheye_undistorted_candidate_space"
    assert payload["detection_transform_before_homography"] == "fisheye"

    # native YAML synthetic correspondences recover the homography losslessly
    for key in ("left_camera", "right_camera"):
        ip = np.array(payload[key]["image_points"], float)
        fp = np.array(payload[key]["field_points_m"], float)
        Hrec, _ = cv2.findHomography(ip, fp, 0)
        proj = cv2.perspectiveTransform(ip.reshape(-1, 1, 2), Hrec).reshape(-1, 2)
        assert np.max(np.hypot(*(proj - fp).T)) < 1e-2


def test_requires_both_cameras():
    field = cfc.FieldSpec()
    K = np.array([[800.0, 0, 960.0], [0, 800.0, 540.0], [0, 0, 1.0]])
    intr = _intrinsics(K, np.zeros(4))
    clicks = [
        {"cam": "cam0", "L": lm["L"], "W": lm["W"], "u": 100.0 + i, "v": 200.0 + 2 * i}
        for i, lm in enumerate(cfc.field_landmarks(field))
    ]
    with pytest.raises(ValueError):
        cfc.build_calibration_payload(clicks, intr, field)
