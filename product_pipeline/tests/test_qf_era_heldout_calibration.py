"""The QF-era held-out calibration: its evidence block meets the contract (a person's decision aside), the
withheld points never reach the fit, the QF-1 profile wires it, and the drift gate can load the QF-era ground entry."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml
from product_pipeline.calibrate_field import solve_field_calibration
from product_pipeline.calibration_drift_gate import load_ground
from product_pipeline.calibration_evidence import evaluate_held_out_validation, parse_calibration_evidence
from product_pipeline.run_game import _resolve_projection_config

REPO = Path(__file__).resolve().parents[2]
CAL = REPO / "product_pipeline" / "calibration"
PROFILES = REPO / "product_pipeline" / "configs" / "profiles"
SCRIPT = REPO / "scripts" / "validate_qf_era_calibration_heldout.py"
CALIBRATION = CAL / "calibration_qf_era_heldout.yaml"


@pytest.fixture(scope="module")
def validator():
    sys.path.insert(0, str(SCRIPT.parent))
    spec = importlib.util.spec_from_file_location("validate_qf_era_calibration_heldout", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def payload():
    return yaml.safe_load(CALIBRATION.read_text())


def test_held_out_block_meets_the_contract_apart_from_the_decision(payload):
    evidence = parse_calibration_evidence(payload)
    held_out = payload["calibration_evidence"]["held_out_validation"]
    verdict = evaluate_held_out_validation(
        held_out,
        schema_version=evidence["schema_version"],
        field_diagonal_m=float(np.hypot(37.25, 27.75)),
        repo_root=REPO,
    )
    assert verdict["attempted"]
    assert set(verdict["rejections"]) <= {"no_explicit_pass_decision"}
    for camera in ("left_camera", "right_camera"):
        assert held_out["per_camera"][camera]["n"] == 4
        assert held_out["per_camera"][camera]["mean_m"] <= 1.0


def test_withheld_points_never_reach_the_fit(validator, payload):
    qf = validator.qf
    lenses = qf.load_lenses(CAL / "camera_intrinsics_fisheye_checkerboard_runtime.json")
    clicks = qf.load_clicks(CAL / "qf1_clicks.json", lenses)
    for f in qf.FILES:
        solved = validator.solve_heldout(f, clicks[f], lenses[f])
        trained_full = [(c["L"], c["W"]) for c in solved["_train"] if c["kind"] == "full"]
        assert trained_full == [validator.KEEP[f]]
        assert not {(c["L"], c["W"]) for c in solved["_held"]} & set(trained_full)
        assert len(solved["_held"]) == 4
        # The committed calibration is this fit: its bridge points come back through the solved camera.
        block = payload[qf.SLOT[f]]
        H, _ = cv2.findHomography(
            np.asarray(block["image_points"], float), np.asarray(block["field_points_m"], float), 0
        )
        G = np.linalg.inv(H)
        np.testing.assert_allclose(G / G[2, 2], solved["_G"] / solved["_G"][2, 2], rtol=1e-4, atol=1e-6)


def test_qf1_heldout_profile_changes_only_the_calibration():
    """qf1-heldout (QF-1 only) keeps qf1-fisheye's lenses and transform; only its calibration is validated."""
    heldout = yaml.safe_load((PROFILES / "qf1-heldout.yaml").read_text())
    fisheye = yaml.safe_load((PROFILES / "qf1-fisheye.yaml").read_text())
    assert REPO / heldout["calibration_points"] == CALIBRATION
    for key in ("camera_intrinsics", "undistort_mode", "fisheye_balance"):
        assert heldout[key] == fisheye[key]
    cfg = _resolve_projection_config(
        CALIBRATION,
        undistort_mode=str(heldout["undistort_mode"]),
        intrinsics_json=REPO / heldout["camera_intrinsics"],
        fisheye_balance=float(heldout["fisheye_balance"]),
    )
    assert cfg["mode"] == "fisheye"
    assert cfg["intrinsics_path"] == CAL / "camera_intrinsics_qf_era.json"
    validation = solve_field_calibration(CALIBRATION, CAL / "field_37_25x27_75.yaml")["quality"]["accuracy_validation"]
    assert validation["status"] == "held_out_validated"
    assert validation["validated"] is True


def test_drift_gate_loads_the_qf_era_ground():
    ground = load_ground(CAL / "grounds" / "prokick_qf_era.yaml", root=REPO)
    assert ground["calibration_path"] == CALIBRATION
    for cam in ("cam0", "cam1"):
        assert ground["cameras"][cam]["reference_frame"].exists()
