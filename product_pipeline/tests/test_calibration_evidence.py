"""Regression tests for the calibration quality evidence contract.

These lock down the distinction the pipeline previously collapsed: a residual
measured against synthetic bridge correspondences is not calibration accuracy,
and no amount of in-sample fit quality substitutes for held-out validation.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import yaml
from product_pipeline.calibrate_field import (
    load_calibration_points_payload,
    solve_field_calibration_payload,
)
from product_pipeline.calibration_evidence import (
    ACCURACY_HELD_OUT_VALIDATED,
    ACCURACY_IN_SAMPLE_ONLY,
    ACCURACY_UNVALIDATED,
    EVIDENCE_KEY,
    PROVENANCE_MEASURED,
    PROVENANCE_SYNTHETIC_BRIDGE,
    PROVENANCE_UNKNOWN,
    CalibrationEvidenceError,
    build_accuracy_validation,
    build_evidence_payload,
    build_in_sample_fit,
    parse_calibration_evidence,
    summarize_line_deviations,
    summarize_point_residuals,
)
from product_pipeline.io_models import FieldSpec

CALIBRATION_DIR = Path(__file__).resolve().parents[1] / "calibration"
QF1_YAML = CALIBRATION_DIR / "calibration_qf1_fisheye.yaml"
GAME4_YAML = CALIBRATION_DIR / "calibration_game4_bridged.yaml"
NATIVE_YAML = CALIBRATION_DIR / "calibration_points_16pt.yaml"


@pytest.fixture
def field_spec() -> FieldSpec:
    return FieldSpec(length_m=37.25, width_m=27.75)


# --------------------------------------------------------------------------
# Residual summarisation
# --------------------------------------------------------------------------


def test_point_residual_summary_reports_distribution_not_just_mean():
    stats = summarize_point_residuals([0.1, 0.2, 0.3, 0.4, 1.0])
    assert stats["n"] == 5
    assert stats["mean_m"] == pytest.approx(0.4)
    assert stats["median_m"] == pytest.approx(0.3)
    assert stats["max_m"] == pytest.approx(1.0)
    # RMSE exceeds the mean whenever the tail is heavy; reporting only a mean
    # would have hidden the 1.0 m outlier.
    assert stats["rmse_m"] > stats["mean_m"]


def test_line_deviation_summary_uses_absolute_single_axis_error():
    signed = summarize_line_deviations([-0.5, 0.5])
    assert signed["mean_m"] == pytest.approx(0.5)
    assert signed["max_m"] == pytest.approx(0.5)


def test_empty_residual_population_reports_none_not_zero():
    stats = summarize_point_residuals([])
    assert stats["n"] == 0
    # Zero would read as perfect accuracy. Missing evidence must be null.
    assert stats["mean_m"] is None
    assert stats["rmse_m"] is None


# --------------------------------------------------------------------------
# Provenance parsing and missing evidence
# --------------------------------------------------------------------------


def test_absent_evidence_block_is_unknown_not_measured():
    parsed = parse_calibration_evidence({})
    assert parsed["declared"] is False
    assert parsed["correspondence_provenance"] == PROVENANCE_UNKNOWN
    assert parsed["held_out_validation"]["status"] == "unavailable"


def test_bridged_evidence_without_in_sample_fit_is_rejected():
    payload = {
        EVIDENCE_KEY: {
            "schema_version": 1,
            "correspondence_provenance": PROVENANCE_SYNTHETIC_BRIDGE,
        }
    }
    with pytest.raises(CalibrationEvidenceError, match="in_sample_fit"):
        parse_calibration_evidence(payload)


def test_unknown_provenance_value_is_rejected():
    payload = {EVIDENCE_KEY: {"schema_version": 1, "correspondence_provenance": "trust_me"}}
    with pytest.raises(CalibrationEvidenceError, match="correspondence_provenance"):
        parse_calibration_evidence(payload)


def test_wrong_schema_version_is_rejected():
    payload = {EVIDENCE_KEY: {"schema_version": 99, "correspondence_provenance": PROVENANCE_MEASURED}}
    with pytest.raises(CalibrationEvidenceError, match="schema_version"):
        parse_calibration_evidence(payload)


def test_malformed_held_out_status_is_rejected():
    payload = {
        EVIDENCE_KEY: {
            "schema_version": 1,
            "correspondence_provenance": PROVENANCE_MEASURED,
            "held_out_validation": {"status": "probably_fine"},
        }
    }
    with pytest.raises(CalibrationEvidenceError, match="held_out_validation.status"):
        parse_calibration_evidence(payload)


# --------------------------------------------------------------------------
# Accuracy validation status
# --------------------------------------------------------------------------


def test_in_sample_evidence_alone_never_reaches_validated():
    evidence = parse_calibration_evidence(
        {
            EVIDENCE_KEY: build_evidence_payload(
                correspondence_provenance=PROVENANCE_MEASURED,
                in_sample_fit=build_in_sample_fit(
                    {"left_camera": {"point_residuals_m": [0.01] * 20}},
                ),
            )
        }
    )
    validation = build_accuracy_validation(evidence)
    # Near-zero in-sample residual on many points is still not accuracy.
    assert validation["status"] == ACCURACY_IN_SAMPLE_ONLY
    assert validation["validated"] is False


def test_held_out_evidence_is_the_only_path_to_validated():
    evidence = parse_calibration_evidence(
        {
            EVIDENCE_KEY: build_evidence_payload(
                correspondence_provenance=PROVENANCE_MEASURED,
                in_sample_fit=build_in_sample_fit({}),
                held_out_validation={"status": "available", "median_error_m": 0.3},
            )
        }
    )
    validation = build_accuracy_validation(evidence)
    assert validation["status"] == ACCURACY_HELD_OUT_VALIDATED
    assert validation["validated"] is True


def test_no_evidence_at_all_is_unvalidated():
    validation = build_accuracy_validation(parse_calibration_evidence({}))
    assert validation["status"] == ACCURACY_UNVALIDATED
    assert validation["validated"] is False


# --------------------------------------------------------------------------
# QF1: the bridged calibration this contract was written for
# --------------------------------------------------------------------------


def test_qf1_declares_bridged_provenance_and_real_residuals():
    payload = load_calibration_points_payload(QF1_YAML)
    parsed = parse_calibration_evidence(payload)
    assert parsed["correspondence_provenance"] == PROVENANCE_SYNTHETIC_BRIDGE

    fit = parsed["in_sample_fit"]
    left = fit["left_camera"]
    right = fit["right_camera"]
    # The genuine manual-click evidence: few full points, many line traces.
    assert left["full_point_count"] == 5
    assert right["full_point_count"] == 6
    assert left["line_observation_count"] > left["full_point_count"]

    # Real residuals are centimetres-to-decimetres, not the ~1e-4 m the bridged
    # solve reports. If this ever collapses toward zero the bridge has leaked
    # into the in-sample evidence.
    assert left["point_residual_m"]["rmse_m"] > 0.05
    assert right["point_residual_m"]["rmse_m"] > 0.05


def test_qf1_solve_labels_residual_as_bridge_consistency(field_spec):
    payload = load_calibration_points_payload(QF1_YAML)
    result = solve_field_calibration_payload(payload, field_spec)

    quality = result["quality"]
    assert quality["residual_semantics"] == "bridge_consistency"
    assert quality["accuracy_validation"]["validated"] is False
    assert "bridged_correspondences_residual_not_accuracy" in quality["warnings"]
    assert "calibration_accuracy_unvalidated" in quality["warnings"]

    # The synthetic number is preserved, under a name that says what it is.
    left = result["left_camera"]
    assert left["bridge_consistency_rmse_m"] == pytest.approx(left["reprojection_rmse_m"])
    assert left["bridge_consistency_rmse_m"] < 0.01
    assert left["residual_semantics"] == "bridge_consistency"


def test_qf1_bridge_residual_is_far_smaller_than_real_error(field_spec):
    """The defect in one assertion: bridged residual vs genuine residual."""
    payload = load_calibration_points_payload(QF1_YAML)
    result = solve_field_calibration_payload(payload, field_spec)
    bridged = result["left_camera"]["bridge_consistency_rmse_m"]
    genuine = parse_calibration_evidence(payload)["in_sample_fit"]["left_camera"]["point_residual_m"]["rmse_m"]
    assert bridged * 100 < genuine, (
        f"bridged residual {bridged:.6f} m must not be mistaken for accuracy; genuine in-sample RMSE is {genuine:.4f} m"
    )


def test_qf1_support_points_are_not_treated_as_correspondences(field_spec):
    """support_image_points define the trust hull only."""
    payload = load_calibration_points_payload(QF1_YAML)
    left = payload["left_camera"]
    assert len(left["support_image_points"]) > len(left["image_points"])

    result = solve_field_calibration_payload(payload, field_spec)
    # The solve must consume only the declared correspondences.
    assert result["left_camera"]["matched_point_count"] == len(left["image_points"])
    assert len(result["left_camera"]["per_point_fit"]) == len(left["image_points"])


# --------------------------------------------------------------------------
# Backward compatibility: ordinary non-bridged calibrations
# --------------------------------------------------------------------------


@pytest.mark.skipif(not NATIVE_YAML.exists(), reason="native calibration fixture absent")
def test_native_calibration_keeps_working_and_gains_no_bridge_key(field_spec):
    payload = load_calibration_points_payload(NATIVE_YAML)
    result = solve_field_calibration_payload(payload, field_spec)

    # Existing contract preserved.
    assert "homography_img_to_field" in result["left_camera"]
    assert math.isfinite(float(result["left_camera"]["reprojection_rmse_m"]))

    # A native calibration must never look bridged.
    assert "bridge_consistency_rmse_m" not in result["left_camera"]
    assert "bridge_consistency_rmse_m" not in result["right_camera"]
    assert result["quality"]["residual_semantics"] == "in_sample_reprojection"


@pytest.mark.skipif(not NATIVE_YAML.exists(), reason="native calibration fixture absent")
def test_undeclared_calibration_is_still_unvalidated(field_spec):
    """Back-compat must not mean silently granting an accuracy claim."""
    payload = load_calibration_points_payload(NATIVE_YAML)
    result = solve_field_calibration_payload(payload, field_spec)
    assert result["quality"]["accuracy_validation"]["validated"] is False
    assert "calibration_accuracy_unvalidated" in result["quality"]["warnings"]


@pytest.mark.skipif(not GAME4_YAML.exists(), reason="game4 fixture absent")
def test_game4_bridged_calibration_does_not_claim_accuracy(field_spec):
    payload = load_calibration_points_payload(GAME4_YAML)
    result = solve_field_calibration_payload(payload, field_spec)
    quality = result["quality"]
    # Game4 predates the evidence contract and declares nothing, so it must
    # land on unknown provenance and an unvalidated status rather than
    # inheriting QF1's declarations or being assumed measured.
    assert quality["evidence"]["declared"] is False
    assert quality["evidence"]["correspondence_provenance"] == PROVENANCE_UNKNOWN
    assert quality["accuracy_validation"]["validated"] is False
    assert "correspondence_provenance_undeclared" in quality["warnings"]


def test_yaml_round_trips_through_safe_dump():
    """The emitted evidence block must survive serialization unchanged."""
    payload = build_evidence_payload(
        correspondence_provenance=PROVENANCE_SYNTHETIC_BRIDGE,
        in_sample_fit=build_in_sample_fit({"left_camera": {"point_residuals_m": [0.25, 0.5]}}),
    )
    restored = yaml.safe_load(yaml.safe_dump(payload, sort_keys=False))
    assert restored == payload
