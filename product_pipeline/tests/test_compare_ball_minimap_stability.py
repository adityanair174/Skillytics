from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest


SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from compare_ball_minimap_stability import compare_timelines  # noqa: E402


def _baseline_row(frame: int, xy: tuple[float, float] | None) -> dict:
    row = {"aligned_frame_index": frame, "ball_detected": xy is not None}
    if xy is not None:
        row.update(
            {
                "ball_xy_m": list(xy),
                "source": "detection",
                "fusion_decision": "left_only",
            }
        )
    return row


def _candidate_row(
    frame: int,
    xy: tuple[float, float],
    raw_xy: tuple[float, float],
    *,
    segment_id: int,
    reset: bool,
    reset_reason: str | None = None,
) -> dict:
    row = {
        "aligned_frame_index": frame,
        "ball_detected": True,
        "ball_xy_m": list(xy),
        "ball_xy_m_raw": list(raw_xy),
        "source": "detection",
        "fusion_decision": "fused_agree",
        "display_trust": "trusted_fused",
        "display_trail_eligible": True,
        "display_segment_id": segment_id,
        "display_trail_reset": reset,
    }
    if reset_reason is not None:
        row["display_trail_reset_reason"] = reset_reason
    return row


def test_report_measures_jitter_reduction_displacement_counts_and_acceptance():
    baseline = [
        _baseline_row(0, (0.0, 0.0)),
        _baseline_row(1, (1.0, 0.0)),
        _baseline_row(2, (1.0, 1.0)),
        _baseline_row(3, (2.0, 1.0)),
        _baseline_row(4, (2.0, 2.0)),
    ]
    candidate = [
        _candidate_row(0, (0.0, 0.0), (0.0, 0.0), segment_id=0, reset=True, reset_reason="segment_start"),
        _candidate_row(1, (0.25, 0.0), (0.20, 0.10), segment_id=0, reset=False),
        _candidate_row(2, (0.50, 0.0), (0.50, 0.20), segment_id=0, reset=False),
        _candidate_row(3, (0.75, 0.0), (0.80, 0.10), segment_id=0, reset=False),
        _candidate_row(4, (1.00, 0.0), (1.00, 0.00), segment_id=0, reset=False),
    ]

    report = compare_timelines(baseline, candidate, fps=30.0)

    assert report["kinematics"]["baseline"]["speed_mps"]["count"] == 4
    assert report["kinematics"]["baseline"]["acceleration_mps2"]["count"] == 3
    assert report["kinematics"]["candidate"]["speed_mps"]["p50"] == pytest.approx(7.5)
    assert report["kinematics"]["candidate"]["acceleration_mps2"]["p95"] == pytest.approx(0.0)
    assert report["kinematics"]["acceleration_p95_reduction_pct"] == pytest.approx(100.0)
    assert report["kinematics"]["presentation_acceleration_p95_reduction_pct"] == pytest.approx(100.0)
    assert report["kinematics"]["same_sample_acceleration_p95_reduction_pct"] == pytest.approx(100.0)

    displacement = report["candidate_smoothing_displacement_m"]
    assert displacement["count"] == 5
    assert displacement["p95"] <= 0.2
    assert report["counts"]["candidate"]["by_source"] == {"detection": 5}
    assert report["counts"]["candidate"]["by_display_trust"] == {"trusted_fused": 5}
    assert report["counts"]["candidate"]["by_fusion_decision"] == {"fused_agree": 5}
    assert report["counts"]["candidate"]["by_reset_reason"] == {"segment_start": 1}
    assert report["trail_integrity"]["violation_count"] == 0
    assert report["acceptance"]["same_sample_acceleration_p95_reduction_gte_50_pct"] is True
    assert report["acceptance"]["passed"] is True


def test_metric_segments_do_not_cross_detection_gaps_or_display_segment_breaks():
    baseline = [
        _baseline_row(0, (0.0, 0.0)),
        _baseline_row(1, (1.0, 0.0)),
        _baseline_row(2, None),
        _baseline_row(3, (10.0, 0.0)),
        _baseline_row(4, (11.0, 0.0)),
    ]
    candidate = [
        _candidate_row(0, (0.0, 0.0), (0.0, 0.0), segment_id=0, reset=True, reset_reason="segment_start"),
        _candidate_row(1, (1.0, 0.0), (1.0, 0.0), segment_id=0, reset=False),
        _candidate_row(2, (8.0, 0.0), (8.0, 0.0), segment_id=1, reset=True, reset_reason="speed"),
        {
            "aligned_frame_index": 3,
            "ball_detected": True,
            "ball_xy_m": [9.0, 0.0],
            "display_trail_eligible": False,
            "display_trail_reset": True,
            "display_trust": "uncertain_edge",
            "display_rejection_reason": "low_score_edge",
            "source": "rejected_edge_prediction",
        },
        _candidate_row(4, (10.0, 0.0), (10.0, 0.0), segment_id=2, reset=True, reset_reason="gap"),
    ]

    report = compare_timelines(baseline, candidate, fps=10.0)

    assert report["kinematics"]["baseline"]["segment_count"] == 2
    assert report["kinematics"]["baseline"]["speed_mps"]["count"] == 2
    assert report["kinematics"]["baseline"]["acceleration_mps2"]["count"] == 0
    assert report["kinematics"]["candidate"]["segment_count"] == 3
    assert report["kinematics"]["candidate"]["speed_mps"]["count"] == 1
    assert report["counts"]["candidate"]["by_rejection_reason"] == {"low_score_edge": 1}
    assert report["trail_integrity"]["violation_count"] == 0


def test_trail_integrity_reports_unsafe_segment_structure():
    candidate = [
        _candidate_row(0, (0.0, 0.0), (0.0, 0.0), segment_id=0, reset=True, reset_reason="segment_start"),
        _candidate_row(1, (1.0, 0.0), (1.0, 0.0), segment_id=1, reset=False),
        {"aligned_frame_index": 2, "ball_detected": False},
        _candidate_row(3, (2.0, 0.0), (2.0, 0.0), segment_id=1, reset=False),
        {
            "aligned_frame_index": 4,
            "ball_detected": True,
            "ball_xy_m": [3.0, 0.0],
            "display_trail_eligible": False,
            "display_segment_id": 7,
        },
    ]

    report = compare_timelines([], candidate)
    violations = report["trail_integrity"]["violations_by_type"]

    assert violations["segment_change_without_reset"] == 1
    assert violations["segment_continues_across_break"] == 1
    assert violations["trail_restart_without_reset"] == 1
    assert violations["ineligible_row_has_segment_id"] == 1
    assert report["trail_integrity"]["violation_count"] == 4
    assert report["acceptance"]["zero_trail_integrity_violations"] is False
    assert report["acceptance"]["passed"] is False


def test_acceptance_does_not_confuse_filtering_with_smoothing():
    baseline = [
        _baseline_row(0, (0.0, 0.0)),
        _baseline_row(1, (1.0, 0.0)),
        _baseline_row(2, (1.0, 3.0)),
        _baseline_row(3, (2.0, 3.0)),
        _baseline_row(4, (2.0, 6.0)),
    ]
    candidate_positions = [(0.0, 0.0), (0.25, 0.0), (0.50, 0.1), (0.75, 0.0)]
    candidate = [
        _candidate_row(
            frame,
            position,
            position,
            segment_id=0,
            reset=frame == 0,
            reset_reason="segment_start" if frame == 0 else None,
        )
        for frame, position in enumerate(candidate_positions)
    ]

    report = compare_timelines(baseline, candidate, fps=30.0)

    assert report["kinematics"]["presentation_acceleration_p95_reduction_pct"] > 50.0
    assert report["kinematics"]["same_sample_acceleration_p95_reduction_pct"] == pytest.approx(0.0)
    assert report["acceptance"]["same_sample_acceleration_p95_reduction_gte_50_pct"] is False
    assert report["acceptance"]["passed"] is False


def test_cli_prints_json_and_writes_identical_optional_report(tmp_path: Path):
    baseline_path = tmp_path / "ball_timeline.json"
    candidate_path = tmp_path / "ball_timeline_display.json"
    output_path = tmp_path / "reports" / "stability.json"
    baseline = [
        _baseline_row(0, (0.0, 0.0)),
        _baseline_row(1, (1.0, 0.0)),
        _baseline_row(2, (1.0, 1.0)),
    ]
    candidate = [
        _candidate_row(0, (0.0, 0.0), (0.0, 0.0), segment_id=0, reset=True, reset_reason="segment_start"),
        _candidate_row(1, (0.5, 0.0), (0.5, 0.1), segment_id=0, reset=False),
        _candidate_row(2, (1.0, 0.0), (1.0, 0.0), segment_id=0, reset=False),
    ]
    baseline_path.write_text(json.dumps(baseline))
    candidate_path.write_text(json.dumps(candidate))

    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "compare_ball_minimap_stability.py"),
            "--baseline",
            str(baseline_path),
            "--candidate",
            str(candidate_path),
            "--fps",
            "20",
            "--output",
            str(output_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    stdout_report = json.loads(completed.stdout)
    file_report = json.loads(output_path.read_text())
    assert stdout_report == file_report
    assert stdout_report["fps"] == 20.0
    assert stdout_report["inputs"]["baseline"] == str(baseline_path.resolve())
    assert stdout_report["inputs"]["candidate"] == str(candidate_path.resolve())


def test_compare_rejects_non_positive_fps():
    with pytest.raises(ValueError, match="greater than zero"):
        compare_timelines([], [], fps=0.0)
