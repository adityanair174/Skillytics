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


def test_team_rerun_reevaluates_evidence_instead_of_copying_manifest() -> None:
    """A stale `validated: true` must not survive a policy change."""
    from scripts.rerun_team_identification import _reevaluate_calibration_validation

    # The manifest asserts it was validated; the real QF-1 evidence is bridged
    # and unvalidated. Re-evaluation must follow the evidence, not the claim.
    manifest = {
        "inputs": {"calibration_points": "product_pipeline/calibration/calibration_qf1_fisheye.yaml"},
        "distance_quality": {"calibration_accuracy_validation": {"status": "held_out_validated", "validated": True}},
    }
    verdict = _reevaluate_calibration_validation(manifest)
    assert verdict["validated"] is False
    assert verdict["status"] != "held_out_validated"


def test_team_rerun_does_not_invent_validation_when_source_missing() -> None:
    from scripts.rerun_team_identification import _reevaluate_calibration_validation

    assert _reevaluate_calibration_validation({})["validated"] is False
    assert _reevaluate_calibration_validation({})["status"] == "unvalidated"
    missing = _reevaluate_calibration_validation({"inputs": {"calibration_points": "/nonexistent/does_not_exist.yaml"}})
    assert missing["validated"] is False
    assert missing["status"] == "unvalidated"


def test_team_rerun_resolves_relative_paths_against_the_repo_not_cwd(tmp_path, monkeypatch) -> None:
    """A repo-relative manifest path must not depend on the launch directory."""
    from scripts.rerun_team_identification import _reevaluate_calibration_validation

    monkeypatch.chdir(tmp_path)
    verdict = _reevaluate_calibration_validation(
        {"inputs": {"calibration_points": "product_pipeline/calibration/calibration_qf1_fisheye.yaml"}}
    )
    # Resolvable from an unrelated CWD, so it reports QF-1's real status
    # instead of collapsing to "could not read".
    assert verdict["status"] == "in_sample_only"
