"""Regression tests for the calibration quality evidence contract.

These lock down the distinction the pipeline previously collapsed: a residual
measured against synthetic bridge correspondences is not calibration accuracy,
and no amount of in-sample fit quality substitutes for held-out validation.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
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
    ACCURACY_UNVERIFIED_RESIDUAL,
    EVIDENCE_KEY,
    PROVENANCE_MEASURED,
    PROVENANCE_SYNTHETIC_BRIDGE,
    PROVENANCE_UNKNOWN,
    CalibrationEvidenceError,
    build_accuracy_validation,
    build_evidence_payload,
    build_evidence_warnings,
    build_in_sample_fit,
    parse_calibration_evidence,
    residual_semantics,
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


def _valid_held_out() -> dict:
    """A held-out block that meets every requirement."""
    return {
        "status": "available",
        "independent_of_solve": True,
        "decision": "pass",
        # Must be a real, non-empty image a reviewer can actually look at.
        "evidence_artifacts": ["product_pipeline/calibration/cam0_marking_frame.png"],
        "per_camera": {
            "left_camera": {"n": 12, "mean_m": 0.30, "median_m": 0.28, "p90_m": 0.45, "max_m": 0.52, "rmse_m": 0.33},
            "right_camera": {"n": 10, "mean_m": 0.35, "median_m": 0.33, "p90_m": 0.50, "max_m": 0.61, "rmse_m": 0.38},
        },
    }


def _validate_with(held_out: dict):
    return build_accuracy_validation(
        parse_calibration_evidence(
            {
                EVIDENCE_KEY: build_evidence_payload(
                    correspondence_provenance=PROVENANCE_MEASURED,
                    in_sample_fit=build_in_sample_fit({}),
                    held_out_validation=held_out,
                )
            }
        )
    )


def test_held_out_evidence_is_the_only_path_to_validated():
    validation = _validate_with(_valid_held_out())
    assert validation["status"] == ACCURACY_HELD_OUT_VALIDATED
    assert validation["validated"] is True
    assert "held_out_rejections" not in validation


def test_bare_available_status_does_not_grant_validation():
    """The original fail-open: declaring availability is not evidence."""
    validation = _validate_with({"status": "available"})
    assert validation["validated"] is False
    assert validation["status"] != ACCURACY_HELD_OUT_VALIDATED
    assert set(validation["held_out_rejections"]) >= {
        "independence_not_asserted",
        "no_explicit_pass_decision",
        "visual_evidence_missing",
        "per_camera_observations_missing",
    }


def test_nonsensical_held_out_error_value_cannot_validate():
    block = _valid_held_out()
    block["per_camera"]["left_camera"] = {
        "n": 3,
        "mean_m": -5.0,
        "median_m": -5.0,
        "p90_m": -5.0,
        "max_m": -5.0,
        "rmse_m": -5.0,
    }
    validation = _validate_with(block)
    assert validation["validated"] is False
    assert "left_camera_statistics_invalid" in validation["held_out_rejections"]


@pytest.mark.parametrize(
    "mutate, expected",
    [
        (lambda b: b.__setitem__("independent_of_solve", False), "independence_not_asserted"),
        (lambda b: b.__setitem__("decision", "fail"), "no_explicit_pass_decision"),
        (lambda b: b.__setitem__("evidence_artifacts", []), "visual_evidence_missing"),
        (lambda b: b["per_camera"].pop("right_camera"), "right_camera_observations_missing"),
        (lambda b: b["per_camera"].__setitem__("left_camera", {"n": 0}), "left_camera_insufficient_observations"),
    ],
)
def test_each_held_out_requirement_fails_closed(mutate, expected):
    block = _valid_held_out()
    mutate(block)
    validation = _validate_with(block)
    assert validation["validated"] is False, expected
    assert expected in validation["held_out_rejections"]


def test_zero_observation_camera_cannot_validate():
    block = _valid_held_out()
    block["per_camera"]["left_camera"] = {
        "n": 0,
        "mean_m": None,
        "median_m": None,
        "p90_m": None,
        "max_m": None,
        "rmse_m": None,
    }
    validation = _validate_with(block)
    assert validation["validated"] is False
    assert "left_camera_insufficient_observations" in validation["held_out_rejections"]


# --------------------------------------------------------------------------
# Unknown provenance is its own state, not in-sample
# --------------------------------------------------------------------------


def test_undeclared_provenance_with_residuals_is_unverified_not_in_sample():
    evidence = parse_calibration_evidence(
        {
            EVIDENCE_KEY: build_evidence_payload(
                correspondence_provenance=PROVENANCE_UNKNOWN,
                in_sample_fit=build_in_sample_fit({"left_camera": {"point_residuals_m": [0.2, 0.3]}}),
            )
        }
    )
    validation = build_accuracy_validation(evidence)
    assert validation["status"] == ACCURACY_UNVERIFIED_RESIDUAL
    assert validation["status"] != ACCURACY_IN_SAMPLE_ONLY
    assert validation["validated"] is False
    assert "residual_population_unverified" in build_evidence_warnings(validation)


# --------------------------------------------------------------------------
# Malformed numeric evidence
# --------------------------------------------------------------------------


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -0.5])
def test_non_physical_residual_values_are_rejected(bad):
    with pytest.raises(CalibrationEvidenceError):
        summarize_point_residuals([0.1, bad])


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_non_finite_line_deviations_are_rejected(bad):
    with pytest.raises(CalibrationEvidenceError):
        summarize_line_deviations([0.1, bad])


def test_signed_line_deviations_remain_accepted():
    """Sign is meaningful on input; only magnitude is summarized."""
    stats = summarize_line_deviations([-0.4, 0.2])
    assert stats["max_m"] == pytest.approx(0.4)


def test_persisted_stats_inconsistent_with_declared_count_are_rejected():
    payload = {
        EVIDENCE_KEY: {
            "schema_version": 1,
            "correspondence_provenance": PROVENANCE_MEASURED,
            "in_sample_fit": {
                "left_camera": {
                    "full_point_count": 9,
                    "point_residual_m": {
                        "n": 4,
                        "mean_m": 0.2,
                        "median_m": 0.2,
                        "p90_m": 0.3,
                        "max_m": 0.3,
                        "rmse_m": 0.22,
                    },
                }
            },
        }
    }
    with pytest.raises(CalibrationEvidenceError, match="disagrees with full_point_count"):
        parse_calibration_evidence(payload)


def test_persisted_stats_with_impossible_ordering_are_rejected():
    payload = {
        EVIDENCE_KEY: {
            "schema_version": 1,
            "correspondence_provenance": PROVENANCE_MEASURED,
            "in_sample_fit": {
                "left_camera": {
                    "point_residual_m": {
                        "n": 4,
                        "mean_m": 0.2,
                        "median_m": 0.2,
                        "p90_m": 0.9,
                        "max_m": 0.3,
                        "rmse_m": 0.22,
                    },
                }
            },
        }
    }
    with pytest.raises(CalibrationEvidenceError, match="max_m"):
        parse_calibration_evidence(payload)


def test_empty_population_reporting_zero_instead_of_null_is_rejected():
    payload = {
        EVIDENCE_KEY: {
            "schema_version": 1,
            "correspondence_provenance": PROVENANCE_MEASURED,
            "in_sample_fit": {
                "left_camera": {
                    "point_residual_m": {
                        "n": 0,
                        "mean_m": 0.0,
                        "median_m": 0.0,
                        "p90_m": 0.0,
                        "max_m": 0.0,
                        "rmse_m": 0.0,
                    },
                }
            },
        }
    }
    with pytest.raises(CalibrationEvidenceError, match="must be null when n == 0"):
        parse_calibration_evidence(payload)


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
    assert result["quality"]["evidence"]["correspondence_provenance"] == PROVENANCE_MEASURED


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


# --------------------------------------------------------------------------
# Promotion gate: measurability is not the same failure as a high RMSE
# --------------------------------------------------------------------------


def test_bridged_candidate_fails_measurability_not_the_numeric_rmse_gate(field_spec):
    """A bridged candidate's RMSE is ~0, so reporting 'RMSE too high' would lie."""
    from product_pipeline.calibration_rebuild import residual_evidence_gates

    payload = load_calibration_points_payload(QF1_YAML)
    candidate_solve = solve_field_calibration_payload(payload, field_spec)

    gates = residual_evidence_gates(candidate_solve, 0.5)
    assert gates["residual_is_measurable"] is False
    # The numeric bound is genuinely satisfied -- the residual is near zero.
    assert gates["rmse_under_threshold"] is True


def test_native_candidate_reports_measurable_residual(field_spec):
    from product_pipeline.calibration_rebuild import residual_evidence_gates

    payload = load_calibration_points_payload(NATIVE_YAML)
    candidate_solve = solve_field_calibration_payload(payload, field_spec)
    assert residual_evidence_gates(candidate_solve, 100.0)["residual_is_measurable"] is True


def test_never_attempting_validation_is_not_reported_as_rejection() -> None:
    """Absence of an attempt must not read as evidence offered and refused."""
    from product_pipeline.calibration_evidence import evaluate_held_out_validation

    assessment = evaluate_held_out_validation({"status": "unavailable"})
    assert assessment["accepted"] is False
    assert assessment["attempted"] is False
    assert assessment["rejections"] == []

    validation = build_accuracy_validation(
        parse_calibration_evidence(
            {
                EVIDENCE_KEY: build_evidence_payload(
                    correspondence_provenance=PROVENANCE_SYNTHETIC_BRIDGE,
                    in_sample_fit=build_in_sample_fit({"left_camera": {"point_residuals_m": [0.2]}}),
                )
            }
        )
    )
    assert "held_out_rejections" not in validation
    assert "held_out_validation_rejected" not in build_evidence_warnings(validation)


def test_failed_attempt_is_reported_as_rejection() -> None:
    from product_pipeline.calibration_evidence import evaluate_held_out_validation

    assessment = evaluate_held_out_validation({"status": "available"})
    assert assessment["attempted"] is True
    assert assessment["rejections"]


# --------------------------------------------------------------------------
# Hardened held-out acceptance
# --------------------------------------------------------------------------


def test_absurd_error_magnitudes_cannot_validate():
    """999,999 m is a broken measurement, not a bad calibration."""
    block = _valid_held_out()
    for camera in block["per_camera"].values():
        camera.update(
            {
                "n": 12,
                "mean_m": 999999.0,
                "median_m": 999999.0,
                "p90_m": 999999.0,
                "max_m": 999999.0,
                "rmse_m": 999999.0,
            }
        )
    validation = _validate_with(block)
    assert validation["validated"] is False
    assert "left_camera_error_physically_implausible" in validation["held_out_rejections"]
    assert "right_camera_error_physically_implausible" in validation["held_out_rejections"]


def test_nonexistent_evidence_artifact_cannot_validate():
    block = _valid_held_out()
    block["evidence_artifacts"] = ["evidence/does_not_exist_anywhere.png"]
    validation = _validate_with(block)
    assert validation["validated"] is False
    assert "visual_evidence_not_a_readable_image" in validation["held_out_rejections"]


@pytest.mark.parametrize(
    "artifact",
    [
        "product_pipeline/calibration/qf1_clicks.json",  # data, not a picture
        "product_pipeline/calibration/README.md",  # prose, not a picture
        "product_pipeline/calibration",  # a directory
    ],
)
def test_non_visual_artifacts_do_not_satisfy_the_evidence_gate(artifact):
    """A reviewer must have been able to look at something."""
    block = _valid_held_out()
    block["evidence_artifacts"] = [artifact]
    validation = _validate_with(block)
    assert validation["validated"] is False
    assert "visual_evidence_not_a_readable_image" in validation["held_out_rejections"]


@pytest.mark.parametrize(
    ("filename", "contents"),
    [
        ("one_byte.png", b"x"),
        ("truncated.jpg", b"\xff\xd8\xff\xe0\x00\x10JFIF"),
        ("renamed_text.mp4", b"this is text, not a video"),
    ],
)
def test_corrupt_visual_artifacts_do_not_satisfy_the_evidence_gate(tmp_path, filename, contents):
    artifact = tmp_path / filename
    artifact.write_bytes(contents)
    block = _valid_held_out()
    block["evidence_artifacts"] = [str(artifact)]

    validation = _validate_with(block)

    assert validation["validated"] is False
    assert "visual_evidence_not_a_readable_image" in validation["held_out_rejections"]


def test_decodable_image_satisfies_the_visual_evidence_gate(tmp_path):
    artifact = tmp_path / "projection_overlay.png"
    assert cv2.imwrite(str(artifact), np.full((24, 32, 3), 127, dtype=np.uint8))
    block = _valid_held_out()
    block["evidence_artifacts"] = [str(artifact)]

    validation = _validate_with(block)

    assert validation["validated"] is True


def test_decodable_video_satisfies_the_visual_evidence_gate(tmp_path):
    artifact = tmp_path / "projection_overlay.mp4"
    writer = cv2.VideoWriter(str(artifact), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (32, 24))
    try:
        assert writer.isOpened()
        writer.write(np.full((24, 32, 3), 127, dtype=np.uint8))
    finally:
        writer.release()
    block = _valid_held_out()
    block["evidence_artifacts"] = [str(artifact)]

    validation = _validate_with(block)

    assert validation["validated"] is True


def test_decoded_visual_evidence_uses_the_stricter_accuracy_policy_version(tmp_path):
    from product_pipeline.calibration_evidence import ACCURACY_POLICY_VERSION

    artifact = tmp_path / "projection_overlay.png"
    assert cv2.imwrite(str(artifact), np.full((24, 32, 3), 127, dtype=np.uint8))
    block = _valid_held_out()
    block["evidence_artifacts"] = [str(artifact)]

    validation = _validate_with(block)

    assert validation["validated"] is True
    assert ACCURACY_POLICY_VERSION == "calibration_accuracy_policy/2.1.0"
    assert validation["accuracy_policy_version"] == ACCURACY_POLICY_VERSION


@pytest.mark.parametrize("bad", [2.9, True, "2.9", None, "two"])
def test_fractional_and_boolean_schema_versions_are_rejected(bad):
    with pytest.raises(CalibrationEvidenceError, match="schema_version"):
        parse_calibration_evidence(
            {EVIDENCE_KEY: {"schema_version": bad, "correspondence_provenance": PROVENANCE_MEASURED}}
        )


@pytest.mark.parametrize(
    "stats, why",
    [
        ({"n": 3, "mean_m": 0.2, "median_m": 0.9, "p90_m": 0.1, "max_m": 1.0, "rmse_m": 0.25}, "median > p90"),
        ({"n": 3, "mean_m": 0.2, "median_m": 0.2, "p90_m": 0.3, "max_m": 0.4, "rmse_m": 99.0}, "rmse > max"),
    ],
)
def test_mathematically_impossible_summaries_are_rejected(stats, why):
    from product_pipeline.calibration_evidence import _validate_residual_stats

    with pytest.raises(CalibrationEvidenceError):
        _validate_residual_stats(stats, "x")


def test_solver_uses_the_real_field_diagonal_not_the_fallback(field_spec):
    """Plausibility must be bounded by the pitch actually being solved."""
    import math as _math

    from product_pipeline.calibration_evidence import HELD_OUT_MAX_PLAUSIBLE_ERROR_M

    diagonal = _math.hypot(field_spec.length_m, field_spec.width_m)
    assert diagonal < HELD_OUT_MAX_PLAUSIBLE_ERROR_M
    # An error of 47 m is impossible on a 37.25 x 27.75 m pitch (diagonal
    # ~46.5 m) but would pass the generic 50 m fallback.
    from product_pipeline.calibration_evidence import evaluate_held_out_validation

    block = _valid_held_out()
    block["per_camera"]["left_camera"].update(
        {"n": 12, "mean_m": 0.3, "median_m": 0.3, "p90_m": 0.4, "max_m": 47.0, "rmse_m": 0.4}
    )
    # 47 m clears the generic 50 m fallback but is impossible on this pitch.
    assert evaluate_held_out_validation(block)["accepted"] is True
    strict = evaluate_held_out_validation(block, field_diagonal_m=diagonal)
    assert "left_camera_error_physically_implausible" in strict["rejections"]


def test_v1_schema_can_never_yield_a_validated_verdict():
    """v1 predates the acceptance requirements, so it cannot satisfy them."""
    from product_pipeline.calibration_evidence import evaluate_held_out_validation

    assessment = evaluate_held_out_validation(_valid_held_out(), schema_version=1)
    assert assessment["accepted"] is False
    assert "schema_predates_held_out_requirements" in assessment["rejections"]


def test_v1_evidence_still_parses_for_its_in_sample_content():
    parsed = parse_calibration_evidence(
        {
            EVIDENCE_KEY: {
                "schema_version": 1,
                "correspondence_provenance": PROVENANCE_MEASURED,
                "in_sample_fit": {"left_camera": {"full_point_count": 0}},
            }
        }
    )
    assert parsed["schema_version"] == 1


def test_unsupported_schema_version_is_rejected():
    with pytest.raises(CalibrationEvidenceError, match="schema_version"):
        parse_calibration_evidence(
            {EVIDENCE_KEY: {"schema_version": 99, "correspondence_provenance": PROVENANCE_MEASURED}}
        )


def test_empty_bridged_evidence_is_rejected():
    """A shell that satisfies the letter of the requirement supplies nothing."""
    with pytest.raises(CalibrationEvidenceError, match="at least one real"):
        parse_calibration_evidence(
            {
                EVIDENCE_KEY: build_evidence_payload(
                    correspondence_provenance=PROVENANCE_SYNTHETIC_BRIDGE,
                    in_sample_fit=build_in_sample_fit({}),
                )
            }
        )


def test_unknown_provenance_residual_is_not_measurable():
    """Undeclared provenance must not pass a gate that tests measurability."""
    from product_pipeline.calibration_evidence import residual_is_measurable

    assert residual_semantics(PROVENANCE_UNKNOWN) == "unverified_provenance"
    assert residual_is_measurable(residual_semantics(PROVENANCE_UNKNOWN)) is False
    assert residual_is_measurable(residual_semantics(PROVENANCE_SYNTHETIC_BRIDGE)) is False
    assert residual_is_measurable(residual_semantics(PROVENANCE_MEASURED)) is True


# --------------------------------------------------------------------------
# Threshold semantics: exactly one approved acceptance statistic
# --------------------------------------------------------------------------


def test_mean_error_is_the_only_statistic_that_gates_acceptance():
    """The repo rule is --fail-mean-error-m, so the mean is what gates."""
    from product_pipeline.calibration_evidence import (
        ACCEPTANCE_STATISTIC,
        HELD_OUT_MAX_ACCEPTED_MEAN_ERROR_M,
    )

    assert ACCEPTANCE_STATISTIC == "mean_m"
    assert HELD_OUT_MAX_ACCEPTED_MEAN_ERROR_M == 1.0

    block = _valid_held_out()
    block["per_camera"]["left_camera"].update(
        {"n": 12, "mean_m": 1.5, "median_m": 1.4, "p90_m": 1.8, "max_m": 2.0, "rmse_m": 1.6}
    )
    validation = _validate_with(block)
    assert validation["validated"] is False
    assert "left_camera_mean_error_exceeds_policy" in validation["held_out_rejections"]


def test_large_max_error_does_not_gate_when_mean_is_within_policy():
    """max/p90/rmse are recorded, never gated: no unapproved threshold."""
    block = _valid_held_out()
    block["per_camera"]["left_camera"].update(
        {"n": 12, "mean_m": 0.4, "median_m": 0.3, "p90_m": 1.9, "max_m": 3.0, "rmse_m": 0.9}
    )
    validation = _validate_with(block)
    # 3.0 m max would fail a 1.0 m maximum-error rule -- which is precisely the
    # rule the project never approved.
    assert validation["validated"] is True


def test_payload_declared_bound_is_ignored_and_recorded():
    """The evidence does not choose its own passing threshold."""
    block = _valid_held_out()
    block["accepted_max_error_m"] = 999.0
    validation = _validate_with(block)
    assert validation["validated"] is True, "a declared bound must neither help nor block"
    policy = validation["accuracy_policy"]
    assert policy["payload_declared_bound_ignored"] == 999.0
    assert policy["owner"] == "project"


def test_unapproved_statistics_are_explicitly_ungated():
    validation = _validate_with(_valid_held_out())
    unapproved = validation["accuracy_policy"]["unapproved_statistic_thresholds"]
    assert set(unapproved) == {"median_m", "p90_m", "max_m", "rmse_m"}
    assert all(value is None for value in unapproved.values())


def test_both_cameras_need_sufficient_independent_observations():
    from product_pipeline.calibration_evidence import HELD_OUT_MIN_OBSERVATIONS_PER_CAMERA

    # 4 = the minimum that determines a planar homography.
    assert HELD_OUT_MIN_OBSERVATIONS_PER_CAMERA == 4
    for camera_key in ("left_camera", "right_camera"):
        block = _valid_held_out()
        block["per_camera"][camera_key]["n"] = 3
        validation = _validate_with(block)
        assert validation["validated"] is False
        assert f"{camera_key}_insufficient_observations" in validation["held_out_rejections"]


def test_policy_is_recorded_even_when_no_validation_was_attempted():
    """An artifact must state what acceptance requires, not just the verdict."""
    validation = build_accuracy_validation(parse_calibration_evidence({}))
    policy = validation["accuracy_policy"]
    assert policy["version"].startswith("calibration_accuracy_policy/")
    assert policy["acceptance_statistic"] == "mean_m"
    assert policy["max_accepted_mean_error_m"] == 1.0


def test_plausibility_is_separate_from_acceptance():
    """Implausible values are rejected as broken, not as inaccurate."""
    block = _valid_held_out()
    block["per_camera"]["left_camera"].update(
        {"n": 12, "mean_m": 0.3, "median_m": 0.3, "p90_m": 0.4, "max_m": 999999.0, "rmse_m": 0.4}
    )
    validation = _validate_with(block)
    assert validation["validated"] is False
    assert "left_camera_error_physically_implausible" in validation["held_out_rejections"]
    assert "left_camera_mean_error_exceeds_policy" not in validation["held_out_rejections"]


def test_field_geometry_provenance_records_qf1_dimensions(field_spec):
    """The plausibility bound must be traceable to the real pitch."""
    payload = load_calibration_points_payload(QF1_YAML)
    result = solve_field_calibration_payload(payload, field_spec)

    geometry = result["quality"]["field_geometry"]
    assert geometry["length_m"] == pytest.approx(37.25)
    assert geometry["width_m"] == pytest.approx(27.75)
    assert geometry["diagonal_m"] == pytest.approx(46.45, abs=0.01)
    assert geometry["diagonal_derivation"] == "hypot(length_m, width_m)"

    policy = result["quality"]["accuracy_validation"]["accuracy_policy"]
    assert policy["physical_plausibility_basis"] == "field_diagonal_m"
    assert policy["physical_plausibility_ceiling_m"] == pytest.approx(geometry["diagonal_m"])
