"""Runtime-launchability guards for the calibration-B opt-in profile.

These tests exercise the REAL committed profile + calibration assets through the
actual runtime resolver (`run_game._resolve_projection_config`) — not synthetic
fixtures. They exist because a prior promoted B asset passed the comparison
harness but was NOT runtime-launchable (it lacked
`audit_geometry.projection_mode`), and no test caught it. The lesson encoded
here: "passing the comparison harness != runtime-ready."
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from product_pipeline.calibrate_field import solve_field_calibration
from product_pipeline.calibration_evidence import ACCURACY_IN_SAMPLE_ONLY
from product_pipeline.metric_projection import make_image_point_transform
from product_pipeline.run_game import _resolve_projection_config

REPO = Path(__file__).resolve().parents[2]
CAL_DIR = REPO / "product_pipeline" / "calibration"
CONFIG_DIR = REPO / "product_pipeline" / "configs"
DEFAULT_CONFIG = CONFIG_DIR / "launch.default.yaml"
B_PROFILE = CONFIG_DIR / "profiles" / "calibration-b.yaml"
QF1_PROFILE = CONFIG_DIR / "profiles" / "qf1-fisheye.yaml"
DEFAULT_A = CAL_DIR / "calibration_undistorted_8pt.yaml"
HISTORICAL_10PT = CAL_DIR / "calibration_points.yaml"
B_CALIBRATION = CAL_DIR / "calibration_b_fisheye_10pt.yaml"
FIELD_SPEC = CAL_DIR / "field_37_25x27_75.yaml"


def _load_yaml(path: Path) -> dict:
    assert path.exists(), f"tracked config missing: {path}"
    return yaml.safe_load(path.read_text())


def _resolve_tracked_runtime(config_path: Path) -> dict:
    config = _load_yaml(config_path)
    return _resolve_projection_config(
        REPO / config["calibration_points"],
        undistort_mode=str(config["undistort_mode"]),
        intrinsics_json=REPO / config["camera_intrinsics"],
        fisheye_balance=(float(config["fisheye_balance"]) if config.get("fisheye_balance") is not None else None),
    )


def test_default_calibration_resolves_to_pinhole() -> None:
    """The committed launcher default must explicitly resolve A via pinhole."""
    assert DEFAULT_A.exists()
    cfg = _resolve_tracked_runtime(DEFAULT_CONFIG)
    assert cfg["mode"] == "pinhole"
    assert cfg["explicit_mode"] is True
    assert cfg["intrinsics_path"] == CAL_DIR / "camera_intrinsics.json"
    transform = make_image_point_transform(cfg["mode"], cfg["camera_intrinsics"].get("left_camera"))
    assert transform.mode == "pinhole"


def test_calibration_b_profile_is_runtime_launchable() -> None:
    """The REAL B profile + assets must resolve through the runtime resolver.

    This is the guard that would have caught the missing audit_geometry block.
    """
    profile = _load_yaml(B_PROFILE)
    cal = REPO / profile["calibration_points"]
    intr = REPO / profile["camera_intrinsics"]
    assert cal.exists(), f"B calibration missing: {cal}"
    assert intr.exists(), f"B intrinsics missing: {intr}"

    cfg = _resolve_projection_config(
        cal,
        undistort_mode=str(profile["undistort_mode"]),
        intrinsics_json=intr,
        fisheye_balance=float(profile.get("fisheye_balance", 0.0)),
    )
    assert cfg["mode"] == "fisheye"
    transform = make_image_point_transform(
        cfg["mode"],
        cfg["camera_intrinsics"].get("left_camera"),
        fisheye_balance=cfg.get("fisheye_balance"),
    )
    assert transform.mode == "fisheye"


def test_calibration_b_assets_are_self_describing() -> None:
    """B calibration must declare its coordinate space + fisheye projection mode."""
    profile = _load_yaml(B_PROFILE)
    payload = yaml.safe_load((REPO / profile["calibration_points"]).read_text())
    assert payload.get("coordinate_space", "").startswith("fisheye_undistorted")
    assert payload.get("detection_transform_before_homography") == "fisheye"
    audit = payload.get("audit_geometry") or {}
    assert "fisheye" in str(audit.get("projection_mode", "")).lower()


def test_b_runtime_assets_live_under_calibration_not_output() -> None:
    """Opt-in B must not depend on any generated output/ artifact at runtime."""
    profile = _load_yaml(B_PROFILE)
    for key in ("calibration_points", "camera_intrinsics"):
        rel = str(profile[key])
        assert rel.startswith("product_pipeline/calibration/"), rel
        assert "output/" not in rel, rel
    # the calibration's own intrinsics_reference must also be a stable repo path
    payload = yaml.safe_load((REPO / profile["calibration_points"]).read_text())
    ref = str(payload.get("intrinsics_reference", ""))
    assert ref.startswith("product_pipeline/calibration/"), ref
    assert "output/" not in ref, ref


def test_qf1_profile_is_runtime_launchable() -> None:
    """QF-1's checked-in profile must preserve its fisheye coordinate contract."""
    profile = _load_yaml(QF1_PROFILE)
    cfg = _resolve_tracked_runtime(QF1_PROFILE)

    assert profile["run_name_prefix"] == "qf1_fisheye"
    assert cfg["mode"] == "fisheye"
    assert cfg["explicit_mode"] is True
    # QF-era files label the cameras the other way round from the bodies; this file holds their lenses.
    assert cfg["intrinsics_path"] == CAL_DIR / "camera_intrinsics_qf_era.json"
    assert cfg["fisheye_balance"] == 0.0
    transform = make_image_point_transform(
        cfg["mode"],
        cfg["camera_intrinsics"].get("left_camera"),
        fisheye_balance=cfg["fisheye_balance"],
    )
    assert transform.mode == "fisheye"


def test_qf1_profile_remains_in_sample_only() -> None:
    profile = _load_yaml(QF1_PROFILE)
    solved = solve_field_calibration(REPO / profile["calibration_points"], FIELD_SPEC)
    validation = solved["quality"]["accuracy_validation"]

    assert validation["status"] == ACCURACY_IN_SAMPLE_ONLY
    assert validation["validated"] is False


@pytest.mark.parametrize(
    "calibration_path",
    [DEFAULT_A, HISTORICAL_10PT, B_CALIBRATION],
    ids=["default-a", "historical-10pt", "calibration-b"],
)
def test_non_held_out_calibrations_do_not_claim_validation(calibration_path: Path) -> None:
    solved = solve_field_calibration(calibration_path, FIELD_SPEC)
    validation = solved["quality"]["accuracy_validation"]

    assert validation["status"] != "held_out_validated"
    assert validation["validated"] is False
