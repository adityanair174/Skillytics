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

import yaml

from product_pipeline.metric_projection import make_image_point_transform
from product_pipeline.run_game import _resolve_projection_config

REPO = Path(__file__).resolve().parents[2]
CAL_DIR = REPO / "product_pipeline" / "calibration"
PROFILE = REPO / "product_pipeline" / "configs" / "profiles" / "calibration-b.yaml"
DEFAULT_A = CAL_DIR / "calibration_undistorted_8pt.yaml"


def _load_profile() -> dict:
    assert PROFILE.exists(), f"opt-in profile missing: {PROFILE}"
    return yaml.safe_load(PROFILE.read_text())


def test_default_calibration_resolves_to_pinhole() -> None:
    """Default runtime (no profile) must still resolve A via pinhole."""
    assert DEFAULT_A.exists()
    cfg = _resolve_projection_config(
        DEFAULT_A, undistort_mode=None, intrinsics_json=None, fisheye_balance=None
    )
    assert cfg["mode"] == "pinhole"
    transform = make_image_point_transform(
        cfg["mode"], cfg["camera_intrinsics"].get("left_camera")
    )
    assert transform.mode == "pinhole"


def test_calibration_b_profile_is_runtime_launchable() -> None:
    """The REAL B profile + assets must resolve through the runtime resolver.

    This is the guard that would have caught the missing audit_geometry block.
    """
    profile = _load_profile()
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
        cfg["mode"], cfg["camera_intrinsics"].get("left_camera"),
        fisheye_balance=cfg.get("fisheye_balance"),
    )
    assert transform.mode == "fisheye"


def test_calibration_b_assets_are_self_describing() -> None:
    """B calibration must declare its coordinate space + fisheye projection mode."""
    profile = _load_profile()
    payload = yaml.safe_load((REPO / profile["calibration_points"]).read_text())
    assert payload.get("coordinate_space", "").startswith("fisheye_undistorted")
    assert payload.get("detection_transform_before_homography") == "fisheye"
    audit = payload.get("audit_geometry") or {}
    assert "fisheye" in str(audit.get("projection_mode", "")).lower()


def test_b_runtime_assets_live_under_calibration_not_output() -> None:
    """Opt-in B must not depend on any generated output/ artifact at runtime."""
    profile = _load_profile()
    for key in ("calibration_points", "camera_intrinsics"):
        rel = str(profile[key])
        assert rel.startswith("product_pipeline/calibration/"), rel
        assert "output/" not in rel, rel
    # the calibration's own intrinsics_reference must also be a stable repo path
    payload = yaml.safe_load((REPO / profile["calibration_points"]).read_text())
    ref = str(payload.get("intrinsics_reference", ""))
    assert ref.startswith("product_pipeline/calibration/"), ref
    assert "output/" not in ref, ref
