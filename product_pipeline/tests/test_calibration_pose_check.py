"""A run keeps its calibration's held-out evidence only when its own videos still hold the ground's pose."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import product_pipeline.calibration_drift_gate as drift_gate
import product_pipeline.calibration_evidence as calibration_evidence
import pytest
import yaml
from product_pipeline.calibrate_field import solve_field_calibration_payload
from product_pipeline.calibration_evidence import build_accuracy_validation, parse_calibration_evidence
from product_pipeline.io_models import FieldSpec
from product_pipeline.run_game import main

from product_pipeline import calibration_pose_check as pose_check

PIPELINE = Path(__file__).resolve().parents[1]
CALIBRATION = PIPELINE / "calibration"
GROUNDS = CALIBRATION / "grounds"
MARKING3 = CALIBRATION / "calibration_prokick_marking3.yaml"
QF_ERA_HELDOUT = CALIBRATION / "calibration_qf_era_heldout.yaml"
FIELD = FieldSpec(length_m=37.25, width_m=27.75)


def _payload(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _status(payload: dict) -> str:
    return solve_field_calibration_payload(payload, FIELD)["quality"]["accuracy_validation"]["status"]


def _video(path: Path, frame, frames: int = 6, fps: float = 3.0) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (frame.shape[1], frame.shape[0]))
    for _ in range(frames):
        writer.write(frame)
    writer.release()
    return path


def _reference_videos(directory: Path, ground: str, flip_cam0: bool = False) -> dict:
    entry = yaml.safe_load((GROUNDS / f"{ground}.yaml").read_text(encoding="utf-8"))
    videos = {}
    for cam in ("cam0", "cam1"):
        frame = cv2.imread(str(PIPELINE.parent / entry["reference_frames"][cam]))
        if flip_cam0 and cam == "cam0":
            frame = cv2.flip(frame, 1)
        videos[cam] = _video(directory / f"{ground}_{cam}{'_flipped' if flip_cam0 else ''}.mp4", frame)
    return videos


def _edited(path: Path, directory: Path) -> Path:
    payload = _payload(path)
    payload["left_camera"]["image_points"][0][0] += 0.5
    edited = directory / "edited.yaml"
    edited.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return edited


def test_a_calibration_binds_to_the_ground_that_holds_it(tmp_path):
    assert pose_check.find_grounds(MARKING3) == [GROUNDS / "prokick.yaml"]
    assert pose_check.find_grounds(QF_ERA_HELDOUT) == [GROUNDS / "prokick_qf_era.yaml"]
    assert pose_check.find_grounds(_edited(MARKING3, tmp_path)) == []


@pytest.mark.parametrize(("ground", "calibration"), [("prokick", MARKING3), ("prokick_qf_era", QF_ERA_HELDOUT)])
def test_footage_in_the_reference_pose_keeps_held_out_validation(tmp_path, ground, calibration):
    videos = _reference_videos(tmp_path, ground)
    payload, record = pose_check.check_run_pose(_payload(calibration), calibration, videos, out_dir=tmp_path / "pc")

    assert record["status"] == pose_check.PASSED, record
    assert record["ground"] == ground
    assert {cam: info["decision"] for cam, info in record["per_camera"].items()} == {
        "cam0": "unchanged",
        "cam1": "unchanged",
    }
    assert payload == _payload(calibration)
    assert _status(payload) == "held_out_validated"
    for name in ("report", "game_calibration", "overlay_cam0", "overlay_cam1"):
        assert Path(record["outputs"][name]).stat().st_size > 0
    # The gate's game calibration for an unchanged game is the same calibration, so a run given it binds too.
    assert pose_check.find_grounds(Path(record["outputs"]["game_calibration"])) == [GROUNDS / f"{ground}.yaml"]


def test_footage_out_of_the_reference_pose_withdraws_held_out_validation(tmp_path):
    videos = _reference_videos(tmp_path, "prokick", flip_cam0=True)
    payload, record = pose_check.check_run_pose(_payload(MARKING3), MARKING3, videos)

    assert record["status"] == pose_check.FAILED
    assert record["per_camera"]["cam0"]["decision"] == "not_verified"
    assert record["per_camera"]["cam1"]["decision"] == "unchanged"
    assert any(reason.startswith("cam0 pose not verified") for reason in record["reasons"])
    held_out = payload["calibration_evidence"]["held_out_validation"]
    assert held_out["status"] == "unavailable"
    assert "cam0 pose not verified" in held_out["reason"]
    assert (
        held_out["reference_held_out_validation"] == _payload(MARKING3)["calibration_evidence"]["held_out_validation"]
    )
    assert _status(payload) == "in_sample_only"
    # Only the trust verdict changes: the run projects with exactly the calibration it was given.
    original = _payload(MARKING3)
    assert {k: v for k, v in payload.items() if k != "calibration_evidence"} == {
        k: v for k, v in original.items() if k != "calibration_evidence"
    }
    solved, unchecked = (
        solve_field_calibration_payload(payload, FIELD),
        solve_field_calibration_payload(original, FIELD),
    )
    for camera in ("left_camera", "right_camera"):
        assert solved[camera]["homography_img_to_field"] == unchecked[camera]["homography_img_to_field"]


def _fake_gate(cam0_decision: str, **cam0):
    def run_gate(ground_path, videos, *, window_s):
        return {
            "gate_version": drift_gate.GATE_VERSION,
            "ground": "prokick",
            "thresholds": {},
            "window_s": window_s,
            "cameras": {
                "cam0": {"decision": cam0_decision, "windows": [{}] * 3, **cam0},
                "cam1": {"decision": drift_gate.UNCHANGED, "windows": [{}] * 3, "max_covered_area_shift_p90_m": 0.1},
            },
        }

    return run_gate


def test_a_moved_camera_does_not_count_even_when_its_corrected_pose_would_inherit(monkeypatch):
    # QF-2's left camera is the other case: corrected, but too unsteady to inherit (spread p90 0.35 m).
    monkeypatch.setattr(
        drift_gate,
        "run_gate",
        _fake_gate(drift_gate.CORRECTED, max_covered_area_shift_p90_m=0.6, within_game_spread_p90_m=0.1),
    )
    payload, record = pose_check.check_run_pose(_payload(MARKING3), MARKING3, {"cam0": "l.mp4", "cam1": "r.mp4"})

    assert record["status"] == pose_check.FAILED
    assert record["per_camera"]["cam0"]["corrected_pose_would_inherit"] is True
    assert "this run projects with the reference pose" in record["reasons"][0]
    assert _status(payload) == "in_sample_only"


def _no_gate(monkeypatch) -> list:
    calls: list = []
    monkeypatch.setattr(drift_gate, "run_gate", lambda *args, **kwargs: calls.append(args))
    return calls


def test_a_calibration_claiming_no_held_out_evidence_is_not_checked(monkeypatch):
    calls = _no_gate(monkeypatch)
    in_sample = CALIBRATION / "calibration_qf_era_camera_model.yaml"
    payload, record = pose_check.check_run_pose(_payload(in_sample), in_sample, {"cam0": "l.mp4", "cam1": "r.mp4"})
    assert record["status"] == pose_check.NOT_REQUIRED
    assert payload == _payload(in_sample)
    assert calls == []


def test_a_calibration_no_ground_holds_fails_closed_without_running_the_gate(tmp_path, monkeypatch):
    calls = _no_gate(monkeypatch)
    edited = _edited(MARKING3, tmp_path)
    payload, record = pose_check.check_run_pose(_payload(edited), edited, {"cam0": "l.mp4", "cam1": "r.mp4"})
    assert record["status"] == pose_check.FAILED
    assert record["reasons"] == ["no ground entry holds this calibration as its reference"]
    assert _status(payload) == "in_sample_only"
    assert calls == []


def test_a_gate_error_fails_closed(monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("Could not open video: l.mp4")

    monkeypatch.setattr(drift_gate, "run_gate", broken)
    payload, record = pose_check.check_run_pose(_payload(MARKING3), MARKING3, {"cam0": "l.mp4", "cam1": "r.mp4"})
    assert record["status"] == pose_check.FAILED
    assert record["reasons"] == ["pose check error: RuntimeError: Could not open video: l.mp4"]
    assert _status(payload) == "in_sample_only"


def test_a_rerun_keeps_the_evidence_only_with_a_passing_record_for_the_same_file():
    sha = pose_check.file_sha256(MARKING3)
    passed = {"status": pose_check.PASSED, "calibration_sha256": sha}
    assert _status(pose_check.apply_pose_check(_payload(MARKING3), passed, sha)) == "held_out_validated"
    assert _status(pose_check.apply_pose_check(_payload(MARKING3), passed, "0" * 64)) == "in_sample_only"
    assert _status(pose_check.apply_pose_check(_payload(MARKING3), None, sha)) == "in_sample_only"
    failed = {"status": pose_check.FAILED, "calibration_sha256": sha, "reasons": ["cam1 moved"]}
    assert _status(pose_check.apply_pose_check(_payload(MARKING3), failed, sha)) == "in_sample_only"


def test_cited_calibration_files_resolve_in_the_worker_image(tmp_path, monkeypatch):
    # The worker image copies product_pipeline/ to /app, so the repo root (parents[3]) is "/" there.
    monkeypatch.setattr(calibration_evidence, "_REPO_ROOT", tmp_path)
    assert pose_check.find_grounds(MARKING3) == [GROUNDS / "prokick.yaml"]
    assert drift_gate.load_ground(GROUNDS / "prokick_qf_era.yaml")["cameras"]["cam1"]["reference_frame"].is_file()
    evidence = parse_calibration_evidence(_payload(MARKING3))
    assert build_accuracy_validation(evidence)["status"] == "held_out_validated"
    # A caller that names its own root gets exactly that root.
    assert build_accuracy_validation(evidence, repo_root=tmp_path)["status"] != "held_out_validated"


def test_run_game_withdraws_held_out_evidence_its_videos_do_not_support(tmp_path, monkeypatch):
    """The tiny sample calibration, given Marking-3's held-out block and a ground of its own: without the
    pose check it would read held_out_validated; its videos are not that ground's pose."""
    samples = PIPELINE / "samples"
    calibration = _payload(samples / "tiny_calibration_points.yaml")
    calibration["calibration_evidence"] = _payload(MARKING3)["calibration_evidence"]
    calibration_path = tmp_path / "tiny_heldout.yaml"
    calibration_path.write_text(yaml.safe_dump(calibration, sort_keys=False), encoding="utf-8")
    field_spec = CALIBRATION / "field_template.yaml"
    field = yaml.safe_load(field_spec.read_text(encoding="utf-8"))["field"]
    diagonal = math.hypot(float(field["length_m"]), float(field["width_m"]))
    unchecked = build_accuracy_validation(parse_calibration_evidence(calibration), field_diagonal_m=diagonal)
    assert unchecked["status"] == "held_out_validated"

    registry = tmp_path / "grounds"
    registry.mkdir()
    marking3_ground = yaml.safe_load((GROUNDS / "prokick.yaml").read_text(encoding="utf-8"))
    (registry / "tiny.yaml").write_text(
        yaml.safe_dump({**marking3_ground, "ground": "tiny", "reference_calibration": str(calibration_path)}),
        encoding="utf-8",
    )
    monkeypatch.setattr(pose_check, "REGISTRY", str(registry))
    out = tmp_path / "out"
    args = [
        "--left-video",
        str(samples / "tiny_left.mp4"),
        "--right-video",
        str(samples / "tiny_right.mp4"),
        "--calibration-points",
        str(calibration_path),
        "--field-spec",
        str(field_spec),
        "--right-offset-frames",
        "0",
        "--detection-mode",
        "mock",
        "--videos",
        "none",
        "--output-dir",
        str(out),
    ]
    assert main(args) == 0

    manifest = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    quality = manifest["distance_quality"]
    assert quality["calibration_pose_check"]["status"] == pose_check.FAILED
    assert quality["calibration_pose_check"]["ground_entries"] == [str(registry / "tiny.yaml")]
    assert quality["calibration_accuracy_validation"]["validated"] is False
    assert quality["calibration_evidence"]["held_out_validation"]["status"] == "unavailable"
    assert "calibration_pose_check" in manifest["timings_s"]
