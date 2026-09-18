from __future__ import annotations

import pytest
from product_pipeline.research.calibration_same_day_benchmark import (
    MappingProbe,
    classify_no_drift,
)


def test_mapping_probe_keeps_reference_and_target_roles_explicit() -> None:
    probe = MappingProbe.from_mapping(
        {
            "reference_channel": "cam1",
            "reference_intrinsics_profile": "cam1",
            "target_intrinsics_profile": "cam1",
            "reference_calibration": "qf1_h2_cam1.json",
        }
    )

    assert probe.reference_channel == "cam1"
    assert probe.reference_intrinsics_profile == "cam1"
    assert probe.target_intrinsics_profile == "cam1"
    assert probe.same_image_domain("cam1") is True
    assert probe.same_image_domain("cam0") is False


def test_no_drift_requires_accepted_registration_and_noise_floor() -> None:
    assert classify_no_drift(True, 0.20, 0.28) == {
        "status": "no_drift",
        "mean_displacement_m": 0.20,
        "threshold_m": 0.28,
    }
    assert classify_no_drift(True, 0.30, 0.28)["status"] == "drift"
    assert classify_no_drift(False, 0.01, 0.28)["status"] == "not_testable"


def test_mapping_probe_rejects_incomplete_roles() -> None:
    with pytest.raises(ValueError, match="target_intrinsics_profile"):
        MappingProbe.from_mapping(
            {
                "reference_channel": "cam0",
                "reference_intrinsics_profile": "cam0",
                "reference_calibration": "qf1_h2_cam0.json",
            }
        )
