"""The QF-era solve: a lens-fixed camera model recovers a known camera from pitch clicks, a turned
reference cannot stand in for a camera that moved, and the files keep the QF-era labels."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "solve_qf_era_calibration.py"
INTRINSICS = REPO / "product_pipeline" / "calibration" / "camera_intrinsics_fisheye_checkerboard_runtime.json"


@pytest.fixture(scope="module")
def solver():
    spec = importlib.util.spec_from_file_location("solve_qf_era_calibration", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def P():
    return np.asarray(json.loads(INTRINSICS.read_text())["cameras"]["right_camera"]["newK_P"], float)


def _looking_at(centre, target):
    """Pose (rotation vector, centre) of a camera at ``centre`` looking at ``target``, image-down toward the turf."""
    forward = np.asarray(target, float) - np.asarray(centre, float)
    forward /= np.linalg.norm(forward)
    down = np.array([0.0, 0.0, 1.0])  # field axes (L, W, Z): the turf is at Z = 0, the camera at negative Z
    down = down - (down @ forward) * forward
    down /= np.linalg.norm(down)
    R = np.vstack([np.cross(down, forward), down, forward])
    return np.r_[Rotation.from_matrix(R).as_rotvec(), centre]


def _clicks(solver, G, noise_px=0.7, seed=0):
    """QF-1-like clicks on the right half: goal end, halfway and both touchlines."""
    rng = np.random.default_rng(seed)
    full = [(37.25, 0.0), (37.25, 27.75), (18.625, 0.0), (37.25, 12.125), (37.25, 15.625)]
    lines = [(L, 0.0, "W") for L in (20, 24, 28, 32, 36)]
    lines += [(18.625, W, "L") for W in (4, 8, 12, 16, 20)]
    lines += [(L, 27.75, "W") for L in (30, 33, 36)]
    clicks = []
    for L, W, kind in [(L, W, "full") for L, W in full] + lines:
        q = G @ np.array([L, W, 1.0])
        und = q[:2] / q[2] + rng.normal(0, noise_px, 2)
        clicks.append(
            {
                "L": L if kind in ("full", "L") else None,
                "W": W if kind in ("full", "W") else None,
                "kind": kind,
                "raw": und.tolist(),
                "und": und.tolist(),
                "edge": False,
            }
        )
    return clicks


def test_pose_round_trips_through_a_homography(solver, P):
    pose = _looking_at([18.4, 27.8, -5.6], [30.0, 8.0, 0.0])
    back = solver.pose_from_homography(solver.camera_homography(P, pose), P)
    np.testing.assert_allclose(back[3:], pose[3:], atol=1e-6)
    np.testing.assert_allclose(
        Rotation.from_rotvec(back[:3]).as_matrix(), Rotation.from_rotvec(pose[:3]).as_matrix(), atol=1e-6
    )


def test_camera_model_recovers_a_known_camera(solver, P):
    truth = _looking_at([18.4, 27.8, -5.6], [30.0, 8.0, 0.0])
    clicks = _clicks(solver, solver.camera_homography(P, truth))
    start = truth + np.r_[np.radians([2.0, -1.5, 1.0]), 0.6, -0.4, 0.5]
    pose = solver.fit_camera(clicks, P, start)

    assert np.linalg.norm(pose[3:] - truth[3:]) < 0.15
    G = solver.camera_homography(P, pose)
    assert max(solver.field_error_m(G, c) for c in clicks if c["kind"] == "full") < 0.1
    loo = solver.leave_one_out(clicks, lambda subset: solver.camera_homography(P, solver.fit_camera(subset, P, pose)))
    assert len(loo) == 5 and np.mean([p["error_m"] for p in loo]) < 0.15


def test_a_turn_cannot_stand_in_for_a_camera_that_moved(solver, P):
    """The QF-1 finding: the same pole 0.8 m higher, turned, still misses the pitch by about a metre."""
    truth = _looking_at([18.4, 27.8, -5.6], [30.0, 8.0, 0.0])
    reference = _looking_at([18.4, 27.8, -6.4], [26.0, 10.0, 0.0])
    clicks = _clicks(solver, solver.camera_homography(P, truth), noise_px=0.0)
    G_ref = solver.camera_homography(P, reference)
    turn = least_squares(lambda r: solver.residuals_px(solver.turned_homography(G_ref, P, r), clicks), np.zeros(3)).x
    turned = solver.turned_homography(G_ref, P, turn)
    turned_error = np.mean([solver.field_error_m(turned, c) for c in clicks if c["kind"] == "full"])

    model = solver.camera_homography(P, solver.fit_camera(clicks, P, reference))
    model_error = np.mean([solver.field_error_m(model, c) for c in clicks if c["kind"] == "full"])
    assert turned_error > 0.5
    assert model_error < 0.01


def test_bridge_reproduces_the_model_and_supports_on_the_clicks(solver, P):
    lens = dict(json.loads(INTRINSICS.read_text())["cameras"]["right_camera"])
    G = solver.camera_homography(P, _looking_at([18.4, 27.8, -5.6], [30.0, 8.0, 0.0]))
    clicks = _clicks(solver, G)
    clicks[0]["edge"] = True
    block = solver.bridge_block(G, lens, clicks)

    assert len(block["image_points"]) == len(block["field_points_m"]) == 8
    assert len(block["support_image_points"]) == len(clicks) - 1


def test_qf_era_lens_file_swaps_the_lenses_and_keeps_the_file_labels(solver, tmp_path):
    out = tmp_path / "lenses.json"
    solver.write_qf_era_lenses(INTRINSICS, out)
    written = json.loads(out.read_text())
    today = json.loads(INTRINSICS.read_text())["cameras"]

    assert written["cameras"]["left_camera"]["fisheye_K"] == today["right_camera"]["fisheye_K"]
    assert written["cameras"]["right_camera"]["fisheye_K"] == today["left_camera"]["fisheye_K"]
    assert written["qf_era_mapping"]["left_camera"] == {"qf_era_file": "cam0", "lens_of_todays": "right_camera"}
