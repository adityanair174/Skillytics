"""The Marking-3 joint solve recovers a known pose and known row widths from a synthetic cone grid."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "solve_prokick_marking3_calibration.py"


@pytest.fixture(scope="module")
def solver():
    spec = importlib.util.spec_from_file_location("solve_prokick_marking3_calibration", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Field -> undistorted-image homographies shaped like the two mounted cameras.
TRUE_G = {
    "cam0": np.array([[38.0, -9.0, 620.0], [-1.5, 20.0, 300.0], [0.0004, 0.022, 1.0]]),
    "cam1": np.array([[36.0, 8.5, 120.0], [1.2, 19.0, 270.0], [-0.0003, 0.021, 1.0]]),
}
TRUE_ROWS = {"R0": 0.0, "R1": 4.1, "R2": 9.0, "R3": 13.9, "R4": 23.6, "R5": 27.75}


def _synthetic_observations(noise_px: float = 0.0, seed: int = 0):
    rng = np.random.default_rng(seed)
    columns = [0, 5, 10, 15, 20, 25, 30, 35, 37.25]
    observations = []
    for row, width in TRUE_ROWS.items():
        for length in columns if row != "R5" else (5, 30, 37.25):
            und = {}
            for cam, G in TRUE_G.items():
                q = G @ np.array([length, width, 1.0])
                und[cam] = (q[:2] / q[2] + rng.normal(0.0, noise_px, 2)).tolist()
            observations.append({"id": f"{row}_{length:g}", "L": float(length), "row": row, "role": "grid", "und": und})
    return observations


def test_joint_solve_recovers_pose_and_row_widths(solver):
    observations = _synthetic_observations()
    sol = solver.solve(observations)
    for row, width in TRUE_ROWS.items():
        assert sol["widths"][row] == pytest.approx(width, abs=1e-4)
    errors = [e["error_m"] for e in solver.point_errors(sol, observations)]
    assert max(errors) < 1e-4


def test_held_out_cones_measure_real_error_under_pixel_noise(solver):
    observations = _synthetic_observations(noise_px=1.0, seed=3)
    holdout = ["R0_5", "R0_15", "R0_25", "R0_35", "R5_5"]
    sol = solver.solve(observations, exclude=holdout)
    held = solver.point_errors(sol, observations, holdout)
    assert {e["id"] for e in held} == set(holdout)
    assert 0.0 < np.mean([e["error_m"] for e in held]) < 0.3


def test_only_touchline_cones_have_full_truth(solver):
    observations = _synthetic_observations()
    eligible = set(solver.full_truth_ids(observations))
    assert all(cone.startswith(("R0_", "R5_")) for cone in eligible)
    assert "R3_20" not in eligible  # interior row width is a solve output, not truth
