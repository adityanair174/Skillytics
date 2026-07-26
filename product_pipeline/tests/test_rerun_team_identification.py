from __future__ import annotations

import json
from pathlib import Path

from product_pipeline.io_models import FieldSpec

from scripts.rerun_team_identification import (
    _load_or_prepare_ball_display_timeline,
    _resolve_ball_display_settings,
)


def test_rerun_team_prefers_saved_ball_display_timeline(tmp_path: Path) -> None:
    saved = [
        {
            "aligned_frame_index": 0,
            "ball_detected": True,
            "ball_xy_m": [4.0, 5.0],
            "display_trail_eligible": True,
        }
    ]
    (tmp_path / "ball_timeline_display.json").write_text(
        json.dumps(saved),
        encoding="utf-8",
    )

    timeline, stats, source = _load_or_prepare_ball_display_timeline(
        run_dir=tmp_path,
        ball_timeline=[],
        fps=30.0,
        field_spec=FieldSpec(length_m=37.25, width_m=27.75),
        settings={},
    )

    assert timeline == saved
    assert stats is None
    assert source == "saved_display_timeline"


def test_rerun_team_derives_safe_display_when_old_bundle_has_only_raw(
    tmp_path: Path,
) -> None:
    raw = [
        {
            "aligned_frame_index": 0,
            "ball_detected": True,
            "ball_xy_m": [4.0, 5.0],
            "source": "detection",
            "camera_id": "left",
            "score": 0.9,
        },
        {
            "aligned_frame_index": 1,
            "ball_detected": True,
            "ball_xy_m": [4.1, 5.0],
            "source": "prediction",
            "camera_id": "left",
            "score": 0.2,
        },
    ]

    timeline, stats, source = _load_or_prepare_ball_display_timeline(
        run_dir=tmp_path,
        ball_timeline=raw,
        fps=30.0,
        field_spec=FieldSpec(length_m=37.25, width_m=27.75),
        settings={},
    )

    assert source == "derived_from_raw_timeline"
    assert timeline[0]["ball_detected"] is True
    assert timeline[1]["ball_detected"] is False
    assert stats is not None
    assert stats["rejected_prediction_frames"] == 1
    assert _resolve_ball_display_settings({})["trail_frames"] == 15
    assert _resolve_ball_display_settings({})["max_speed_mps"] == 35.0


def test_team_rerun_preserves_validated_calibration() -> None:
    """A team-ID rerun must not silently erase an accuracy verdict."""
    from scripts.rerun_team_identification import _carry_forward_calibration_validation

    manifest = {
        "distance_quality": {"calibration_accuracy_validation": {"status": "held_out_validated", "validated": True}}
    }
    assert _carry_forward_calibration_validation(manifest) == (True, "held_out_validated")


def test_team_rerun_does_not_invent_validation_when_absent() -> None:
    from scripts.rerun_team_identification import _carry_forward_calibration_validation

    assert _carry_forward_calibration_validation({}) == (False, "unvalidated")
    assert _carry_forward_calibration_validation(
        {"distance_quality": {"calibration_accuracy_validation": {"status": "in_sample_only", "validated": False}}}
    ) == (False, "in_sample_only")
