"""The drift gate measures known camera tilts on the real Pro Kick reference and fails closed."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import pytest
from product_pipeline.calibration_drift_gate import (
    CORRECTED,
    NOT_VERIFIED,
    UNCHANGED,
    DriftGateThresholds,
    _detect_features,
    _make_detector,
    check_window,
    covered_area_shift,
    game_calibration,
    load_ground,
)
from product_pipeline.metric_projection import make_image_point_transform
from product_pipeline.research.calibration_pose_recovery import undistort_image

GROUND = Path(__file__).resolve().parents[1] / "calibration" / "grounds" / "prokick.yaml"


def _tilt(P: np.ndarray, degrees: float) -> np.ndarray:
    """Image motion of a camera turning about its horizontal axis (what a sagging mount does)."""
    t = np.radians(degrees)
    R = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(t), -np.sin(t)], [0.0, np.sin(t), np.cos(t)]])
    H = P @ R @ np.linalg.inv(P)
    return H / H[2, 2]


@pytest.fixture(scope="module")
def cam0():
    ground = load_ground(GROUND)
    camera = ground["cameras"]["cam0"]
    reference = undistort_image(cv2.imread(str(camera["reference_frame"])), camera["intrinsics"])
    detector, _ = _make_detector("sift")
    P = make_image_point_transform("fisheye", dict(camera["intrinsics"])).P
    return ground, camera, reference, _detect_features(reference, detector, None), P


def test_identical_view_is_unchanged(cam0):
    _, camera, reference, features, P = cam0
    result = check_window(reference, features, reference.copy(), camera, P, DriftGateThresholds())
    assert result["status"] == UNCHANGED
    assert result["covered_area_shift_m"]["p90"] < 0.01
    assert result["camera_rotation_deg"] < 0.01


@pytest.mark.parametrize("degrees", [0.1, 0.4])
def test_known_tilt_is_measured(cam0, degrees):
    _, camera, reference, features, P = cam0
    H_true = _tilt(P, degrees)
    moved = cv2.warpPerspective(reference, H_true, (reference.shape[1], reference.shape[0]))
    result = check_window(reference, features, moved, camera, P, DriftGateThresholds())
    expected = covered_area_shift(H_true, camera["H_ref"], camera["support_ref"])
    assert result["camera_rotation_deg"] == pytest.approx(degrees, abs=0.01)
    assert result["covered_area_shift_m"]["p90"] == pytest.approx(np.percentile(expected, 90), abs=0.03)
    assert result["status"] == (CORRECTED if np.percentile(expected, 90) > 0.25 else UNCHANGED)


def test_unrelated_view_is_not_verified(cam0):
    _, camera, reference, features, P = cam0
    unrelated = cv2.flip(reference, 1)
    assert check_window(reference, features, unrelated, camera, P, DriftGateThresholds())["status"] == NOT_VERIFIED


def _gate(ground, cam0_info):
    return {
        "gate_version": "test",
        "ground": "prokick",
        "reference_calibration": "ref.yaml",
        "thresholds": asdict(DriftGateThresholds()),
        "_ground": ground,
        "cameras": {"cam0": cam0_info, "cam1": {"decision": UNCHANGED, "max_covered_area_shift_p90_m": 0.02}},
    }


def test_steady_small_correction_inherits_validation(cam0):
    ground, _, _, _, P = cam0
    info = {
        "decision": CORRECTED,
        "game_reference_to_target": _tilt(P, 0.2).tolist(),
        "max_covered_area_shift_p90_m": 0.45,
        "within_game_spread_p90_m": 0.03,
    }
    payload = game_calibration(_gate(ground, info))
    held_out = payload["calibration_evidence"]["held_out_validation"]
    assert held_out["status"] == "available" and held_out["decision"] == "pass"
    assert held_out["pose_inheritance"]["per_camera"]["cam0"]["eligible"] is True
    # The corrected camera gets new bridge points; the unchanged one keeps the reference's.
    assert payload["left_camera"]["image_points"] != ground["calibration"]["left_camera"]["image_points"]
    assert payload["right_camera"]["image_points"] == ground["calibration"]["right_camera"]["image_points"]


@pytest.mark.parametrize(
    "info",
    [
        {"decision": CORRECTED, "max_covered_area_shift_p90_m": 3.0, "within_game_spread_p90_m": 0.03},
        {"decision": CORRECTED, "max_covered_area_shift_p90_m": 0.5, "within_game_spread_p90_m": 0.4},
        {"decision": NOT_VERIFIED},
    ],
    ids=["correction_too_large", "unsteady_within_game", "not_verified"],
)
def test_unqualified_pose_withholds_validation(cam0, info):
    ground, _, _, _, P = cam0
    if info["decision"] == CORRECTED:
        info = dict(info, game_reference_to_target=_tilt(P, 0.2).tolist())
    held_out = game_calibration(_gate(ground, info))["calibration_evidence"]["held_out_validation"]
    assert held_out["status"] == "unavailable"
    assert held_out["reference_held_out_validation"]["decision"] == "pass"


def test_unchanged_game_keeps_reference_validation(cam0):
    ground = cam0[0]
    gate = {
        "gate_version": "test",
        "ground": "prokick",
        "reference_calibration": "ref.yaml",
        "thresholds": {},
        "_ground": ground,
        "cameras": {cam: {"decision": UNCHANGED, "max_covered_area_shift_p90_m": 0.02} for cam in ("cam0", "cam1")},
    }
    payload = game_calibration(gate)
    assert payload["calibration_evidence"]["held_out_validation"]["status"] == "available"
    assert payload["pose_check"]["decisions"] == {"cam0": UNCHANGED, "cam1": UNCHANGED}
