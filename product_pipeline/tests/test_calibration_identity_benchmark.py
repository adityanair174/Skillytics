from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from product_pipeline.research.calibration_identity_benchmark import (
    CameraSessionMapping,
    SessionMapping,
    benchmark_intrinsics_hypotheses,
    homography_projection_stability,
    select_reference_assignment,
    write_candidate_calibrations,
)


def _zero_distortion_intrinsics() -> dict[str, object]:
    return {
        "fisheye_K": [[100.0, 0.0, 0.0], [0.0, 100.0, 0.0], [0.0, 0.0, 1.0]],
        "fisheye_D": [0.0, 0.0, 0.0, 0.0],
        "newK_P": [[100.0, 0.0, 0.0], [0.0, 100.0, 0.0], [0.0, 0.0, 1.0]],
    }


def _synthetic_clicks() -> list[dict[str, float | str | None]]:
    points = [(0.0, 0.0), (10.0, 0.0), (0.0, 10.0), (10.0, 10.0), (5.0, 5.0), (15.0, 7.0)]
    clicks = [{"cam": "cam0", "L": x, "W": y, "u": x, "v": y} for x, y in points]
    clicks.extend(
        {
            "cam": "cam0",
            "L": None,
            "W": 0.0,
            "u": x,
            "v": 0.0,
        }
        for x in (2.0, 4.0, 6.0, 8.0)
    )
    return clicks


def test_session_mapping_keeps_capture_sensor_and_position_distinct() -> None:
    mapping = SessionMapping(
        ground_id="ground01",
        session_pose="2026-09-18-session-01",
        cameras=(
            CameraSessionMapping(
                capture_channel="cam0",
                physical_sensor="sensor_A",
                intrinsics_profile="IMX708_A",
                mount_position="field_right",
                reference_calibration="ground01_right",
                session_pose="2026-09-18-session-01",
            ),
            CameraSessionMapping(
                capture_channel="cam1",
                physical_sensor="sensor_B",
                intrinsics_profile="IMX708_B",
                mount_position="field_left",
                reference_calibration="ground01_left",
                session_pose="2026-09-18-session-01",
            ),
        ),
    )

    assert mapping.camera("cam0").mount_position == "field_right"
    assert mapping.camera("cam0").intrinsics_profile == "IMX708_A"
    assert mapping.to_dict()["cameras"][0]["capture_channel"] == "cam0"


def test_session_mapping_rejects_duplicate_mount_positions() -> None:
    camera = CameraSessionMapping(
        capture_channel="cam0",
        physical_sensor="sensor_A",
        intrinsics_profile="IMX708_A",
        mount_position="field_right",
        reference_calibration="ground01_right",
        session_pose="session",
    )

    duplicate_position = CameraSessionMapping(
        capture_channel="cam1",
        physical_sensor="sensor_B",
        intrinsics_profile="IMX708_B",
        mount_position="field_right",
        reference_calibration="ground01_right",
        session_pose="session",
    )

    with pytest.raises(ValueError, match="mount_position"):
        SessionMapping(
            ground_id="ground01",
            session_pose="session",
            cameras=(camera, duplicate_position),
        )


def test_qf_era_mapping_is_explicit_and_date_bounded() -> None:
    path = Path(__file__).parents[1] / "calibration" / "qf_era_session_mapping.json"
    mapping = SessionMapping.from_mapping(json.loads(path.read_text(encoding="utf-8")))

    assert mapping.camera("cam0").intrinsics_profile == "cam1"
    assert mapping.camera("cam1").intrinsics_profile == "cam0"
    assert mapping.to_dict()["session_pose"] == "qf-era-2025-07-05"


def test_reference_assignment_is_global_and_fails_when_ambiguous() -> None:
    selected = select_reference_assignment(
        {
            "cam0": {"left": 0.91, "right": 0.22},
            "cam1": {"left": 0.18, "right": 0.94},
        },
        min_score=0.5,
        min_margin=0.1,
    )
    assert selected.accepted is True
    assert selected.assignment == {"cam0": "left", "cam1": "right"}

    ambiguous = select_reference_assignment(
        {
            "cam0": {"left": 0.44, "right": 0.47},
            "cam1": {"left": 0.39, "right": 0.41},
        },
        min_score=0.3,
        min_margin=0.1,
    )
    assert ambiguous.accepted is False
    assert ambiguous.assignment is None
    assert ambiguous.reason == "assignment_margin_too_small"


def test_hypothesis_benchmark_reports_leave_one_out_generalization() -> None:
    intrinsics = {"IMX708_A": _zero_distortion_intrinsics(), "IMX708_B": _zero_distortion_intrinsics()}
    report = benchmark_intrinsics_hypotheses(
        _synthetic_clicks(),
        intrinsics_by_profile=intrinsics,
        hypotheses={
            "H1": {"cam0": "IMX708_A"},
            "H2": {"cam0": "IMX708_B"},
        },
        camera_ids=("cam0",),
        holdout_sizes=(1, 2),
    )

    assert report["H1"]["cam0"]["leave_one_out"]["full_points"]["n"] == 6
    assert report["H2"]["cam0"]["holdout_feasibility"]["1"]["successful"] > 0
    assert np.isfinite(report["H1"]["cam0"]["leave_one_out"]["full_points"]["mean_m"])


def test_projection_stability_reports_pairwise_field_disagreement() -> None:
    report = homography_projection_stability(
        homographies=(
            np.eye(3, dtype=np.float64),
            np.asarray([[1.0, 0.0, 0.1], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        ),
        raw_image_points=((0.0, 0.0), (1.0, 1.0)),
        intrinsics=_zero_distortion_intrinsics(),
    )

    assert report["pair_count"] == 1
    assert report["pairwise_delta_m"]["mean_m"] == pytest.approx(0.1, abs=1e-6)


def test_candidate_writer_preserves_hypothesis_and_validation(tmp_path) -> None:
    report = {
        "hypotheses": {
            "H2": {
                "cam0": {
                    "status": "success",
                    "intrinsics_profile": "IMX708_B",
                    "homography_image_to_field": np.eye(3),
                    "in_sample": {"full_points": {"mean_m": 0.1}},
                    "leave_one_out": {"full_points": {"mean_m": 0.2}},
                    "holdout_feasibility": {},
                }
            }
        }
    }

    paths = write_candidate_calibrations(
        report,
        tmp_path,
        clicks_path="qf1_clicks.json",
        intrinsics_path="intrinsics.json",
        hypothesis_name="H2",
        provenance_status="qf_era_historical_correction_candidate",
    )

    payload = json.loads((tmp_path / "calibration_h2_cam0.json").read_text(encoding="utf-8"))
    assert paths["cam0"].endswith("calibration_h2_cam0.json")
    assert payload["mapping_hypothesis"] == "H2"
    assert payload["provenance_status"] == "qf_era_historical_correction_candidate"
    assert payload["validation"]["leave_one_out"]["full_points"]["mean_m"] == pytest.approx(0.2)
