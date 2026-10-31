from __future__ import annotations

import json
from pathlib import Path

import pytest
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
        "inputs": {
            "calibration_points": "product_pipeline/calibration/calibration_qf1_fisheye.yaml",
            "field_spec": "product_pipeline/calibration/field_37_25x27_75.yaml",
        },
        "distance_quality": {"calibration_accuracy_validation": {"status": "held_out_validated", "validated": True}},
    }
    trust = _reevaluate_calibration_validation(manifest)
    verdict = trust["calibration_accuracy_validation"]
    assert verdict["validated"] is False
    assert verdict["status"] != "held_out_validated"

    # The whole trust block is refreshed together: a stale evidence block or
    # field geometry would contradict a freshly derived verdict.
    assert trust["calibration_evidence"]["correspondence_provenance"] == "synthetic_bridge"
    assert trust["calibration_field_geometry"]["diagonal_m"] == pytest.approx(46.45, abs=0.01)
    assert trust["calibration_gate_semantics"] == "bridge_consistency"


def test_team_rerun_does_not_invent_validation_when_source_missing() -> None:
    from scripts.rerun_team_identification import _reevaluate_calibration_validation

    empty = _reevaluate_calibration_validation({})["calibration_accuracy_validation"]
    assert empty["validated"] is False
    assert empty["status"] == "unvalidated"

    missing = _reevaluate_calibration_validation(
        {
            "inputs": {
                "calibration_points": "/nonexistent/does_not_exist.yaml",
                "field_spec": "product_pipeline/calibration/field_37_25x27_75.yaml",
            }
        }
    )["calibration_accuracy_validation"]
    assert missing["validated"] is False
    assert missing["status"] == "unvalidated"


def test_team_rerun_resolves_relative_paths_against_the_repo_not_cwd(tmp_path, monkeypatch) -> None:
    """A repo-relative manifest path must not depend on the launch directory."""
    from scripts.rerun_team_identification import _reevaluate_calibration_validation

    monkeypatch.chdir(tmp_path)
    trust = _reevaluate_calibration_validation(
        {
            "inputs": {
                "calibration_points": "product_pipeline/calibration/calibration_qf1_fisheye.yaml",
                "field_spec": "product_pipeline/calibration/field_37_25x27_75.yaml",
            }
        }
    )
    # Resolvable from an unrelated CWD, so it reports QF-1's real status
    # instead of collapsing to "could not read".
    assert trust["calibration_accuracy_validation"]["status"] == "in_sample_only"


def test_team_rerun_has_report_builder_available_at_runtime() -> None:
    import scripts.rerun_team_identification as rerun

    assert callable(rerun.build_post_game_report)


def test_team_rerun_keeps_the_runs_own_pose_check() -> None:
    """Re-solving a held-out calibration keeps its validation only with the run's passing pose check."""
    from product_pipeline.calibration_pose_check import FAILED, PASSED, file_sha256

    from scripts.rerun_team_identification import REPO_ROOT, _reevaluate_calibration_validation

    calibration = "product_pipeline/calibration/calibration_prokick_marking3.yaml"
    sha = file_sha256(REPO_ROOT / calibration)

    def status(pose_check):
        manifest = {
            "inputs": {
                "calibration_points": calibration,
                "field_spec": "product_pipeline/calibration/field_37_25x27_75.yaml",
            },
            "distance_quality": {"calibration_pose_check": pose_check},
        }
        return _reevaluate_calibration_validation(manifest)["calibration_accuracy_validation"]["status"]

    assert status({"status": PASSED, "calibration_sha256": sha}) == "held_out_validated"
    assert status({"status": FAILED, "calibration_sha256": sha, "reasons": ["cam1 moved"]}) == "in_sample_only"
    # A run from before the per-run pose check recorded none: its evidence is not carried over.
    assert status(None) == "in_sample_only"


def test_team_rerun_re_solves_the_corrected_calibration_the_run_projected_with(tmp_path) -> None:
    """A run that projected with the gate's corrected pose is re-judged from that file, checksum-bound."""
    import yaml
    from product_pipeline.calibration_pose_check import PASSED, PROJECTION_CORRECTED, RUN_SUBDIR, file_sha256

    from scripts.rerun_team_identification import REPO_ROOT, _reevaluate_calibration_validation

    calibration = "product_pipeline/calibration/calibration_prokick_marking3.yaml"
    corrected = yaml.safe_load((REPO_ROOT / calibration).read_text(encoding="utf-8"))
    corrected["left_camera"]["image_points"] = [[x + 3.0, y - 2.0] for x, y in corrected["left_camera"]["image_points"]]
    corrected["pose_check"] = {"decisions": {"cam0": "corrected", "cam1": "unchanged"}}
    written = tmp_path / RUN_SUBDIR / "game_calibration.yaml"
    written.parent.mkdir()
    written.write_text(yaml.safe_dump(corrected, sort_keys=False), encoding="utf-8")
    record = {
        "status": PASSED,
        "calibration_sha256": file_sha256(REPO_ROOT / calibration),
        "projection": PROJECTION_CORRECTED,
        "projection_calibration_sha256": file_sha256(written),
    }
    manifest = {
        "inputs": {
            "calibration_points": calibration,
            "field_spec": "product_pipeline/calibration/field_37_25x27_75.yaml",
        },
        "distance_quality": {"calibration_pose_check": record},
    }

    def status(run_dir):
        return _reevaluate_calibration_validation(manifest, run_dir)["calibration_accuracy_validation"]["status"]

    assert status(tmp_path) == "held_out_validated"
    # Without the run directory the corrected file cannot be found, and the given file is not what it projected.
    assert status(None) == "in_sample_only"
    written.write_text(written.read_text(encoding="utf-8") + "# edited\n", encoding="utf-8")
    assert status(tmp_path) == "in_sample_only"
