"""A run keeps its calibration's held-out evidence only when its own videos still hold the ground's pose."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import product_pipeline.calibration_drift_gate as drift_gate
import product_pipeline.calibration_evidence as calibration_evidence
import pytest
import yaml
from product_pipeline.calibrate_field import solve_field_calibration_payload
from product_pipeline.calibration_evidence import build_accuracy_validation, parse_calibration_evidence
from product_pipeline.io_models import FieldSpec
from product_pipeline.metric_projection import make_image_point_transform
from product_pipeline.run_game import image_point_transforms_for, main

from product_pipeline import calibration_pose_check as pose_check

PIPELINE = Path(__file__).resolve().parents[1]
CALIBRATION = PIPELINE / "calibration"
GROUNDS = CALIBRATION / "grounds"
MARKING3 = CALIBRATION / "calibration_prokick_marking3.yaml"
QF_ERA_HELDOUT = CALIBRATION / "calibration_qf_era_heldout.yaml"
MARKING3_INTRINSICS = CALIBRATION / "camera_intrinsics_fisheye_checkerboard_runtime.json"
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


def test_a_moved_camera_too_unsteady_to_inherit_does_not_count(monkeypatch):
    # QF-2's right-camera file (cam1 in the gate): corrected, 0.57 m, but it creeps (spread p90 0.35 m).
    monkeypatch.setattr(
        drift_gate,
        "run_gate",
        _fake_gate(drift_gate.CORRECTED, max_covered_area_shift_p90_m=0.5717, within_game_spread_p90_m=0.3509),
    )
    payload, record = pose_check.check_run_pose(
        _payload(MARKING3), MARKING3, {"cam0": "l.mp4", "cam1": "r.mp4"}, image_point_transforms=_transforms()
    )

    assert record["status"] == pose_check.FAILED
    assert record["projection"] == pose_check.PROJECTION_GIVEN
    assert record["per_camera"]["cam0"]["corrected_pose_would_inherit"] is False
    assert "not_steady_within_game (spread p90 0.3509 m > 0.25 m)" in record["reasons"][0]
    assert _status(payload) == "in_sample_only"
    # The run projects with exactly the calibration it was given.
    assert {k: v for k, v in payload.items() if k != "calibration_evidence"} == {
        k: v for k, v in _payload(MARKING3).items() if k != "calibration_evidence"
    }


def test_a_corrected_pose_is_never_applied_without_the_runs_lens_model(monkeypatch):
    monkeypatch.setattr(
        drift_gate,
        "run_gate",
        _fake_gate(drift_gate.CORRECTED, max_covered_area_shift_p90_m=0.6, within_game_spread_p90_m=0.1),
    )
    payload, record = pose_check.check_run_pose(_payload(MARKING3), MARKING3, {"cam0": "l.mp4", "cam1": "r.mp4"})

    assert record["status"] == pose_check.FAILED
    assert record["projection"] == pose_check.PROJECTION_GIVEN
    assert record["per_camera"]["cam0"]["corrected_pose_would_inherit"] is True
    assert record["reasons"] == ["cam0: the run gave no lens model, so a corrected pose cannot be applied"]
    assert _status(payload) == "in_sample_only"


def _transforms(intrinsics: Path = MARKING3_INTRINSICS, calibration: Path = MARKING3) -> dict:
    """The run's own lens model, resolved exactly as run_game resolves it."""
    args = argparse.Namespace(
        calibration_points=calibration, undistort_mode="fisheye", camera_intrinsics=intrinsics, fisheye_balance=0.0
    )
    return image_point_transforms_for(args)[1]


def _tilted_raw_frame(frame, intrinsics: dict, degrees: float):
    """The raw (fisheye) frame of the same camera turned ``degrees`` about its horizontal axis."""
    transform = make_image_point_transform("fisheye", intrinsics)
    K, D, P = transform.K, transform.dist.reshape(-1, 1), transform.P
    t = np.radians(degrees)
    R = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(t), -np.sin(t)], [0.0, np.sin(t), np.cos(t)]])
    height, width = frame.shape[:2]
    u, v = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    raw = np.stack([u.ravel(), v.ravel()], axis=1).reshape(-1, 1, 2)
    # Each raw pixel of the turned camera -> its ray -> the same ray seen by the reference camera (R^T) -> raw
    # pixel there. Corner pixels outside the lens model have no ray; they stay black.
    with np.errstate(all="ignore"):
        rays = cv2.fisheye.undistortPoints(raw, K, D).reshape(-1, 2)
        rays = np.hstack([rays, np.ones((len(rays), 1))]) @ R  # row vectors: r @ R == (R^T r)^T
        normalized = rays[:, :2] / rays[:, 2:]
    normalized[~np.isfinite(normalized).all(axis=1)] = 1e3
    in_reference = cv2.fisheye.distortPoints(normalized.reshape(-1, 1, 2), K, D).reshape(-1, 2)
    in_reference[~np.isfinite(in_reference).all(axis=1)] = -1.0
    map_x = in_reference[:, 0].reshape(height, width).astype(np.float32)
    map_y = in_reference[:, 1].reshape(height, width).astype(np.float32)
    return cv2.remap(frame, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT), (
        P @ R @ np.linalg.inv(P)
    )


@pytest.fixture(scope="module")
def tilted_marking3(tmp_path_factory):
    """Marking-3 footage with cam0 turned 0.4 degrees (as a sagging mount does) and cam1 untouched."""
    directory = tmp_path_factory.mktemp("tilted")
    ground = drift_gate.load_ground(GROUNDS / "prokick.yaml")
    videos = {}
    for cam in ("cam0", "cam1"):
        frame = cv2.imread(str(ground["cameras"][cam]["reference_frame"]))
        if cam == "cam0":
            frame, true_reference_to_target = _tilted_raw_frame(frame, ground["cameras"]["cam0"]["intrinsics"], 0.4)
        videos[cam] = _video(directory / f"tilted_{cam}.mp4", frame)
    out = directory / "pc"
    payload, record = pose_check.check_run_pose(
        _payload(MARKING3), MARKING3, videos, out_dir=out, image_point_transforms=_transforms()
    )
    return {
        "videos": videos,
        "ground": ground,
        "payload": payload,
        "record": record,
        "true_reference_to_target": true_reference_to_target / true_reference_to_target[2, 2],
        "directory": directory,
    }


def test_a_moved_camera_whose_corrected_pose_qualifies_is_projected_with_it(tilted_marking3):
    payload, record = tilted_marking3["payload"], tilted_marking3["record"]

    assert record["status"] == pose_check.PASSED, record
    assert record["reasons"] == []
    assert record["projection"] == pose_check.PROJECTION_CORRECTED
    assert record["per_camera"]["cam0"]["decision"] == "corrected"
    assert record["per_camera"]["cam0"]["projected_pose"] == "corrected"
    assert record["per_camera"]["cam1"]["decision"] == "unchanged"
    assert record["per_camera"]["cam0"]["max_covered_area_shift_p90_m"] > 0.25

    # The run projects with exactly the file it wrote, so a rerun re-solving that file sees the same thing.
    written = Path(record["outputs"]["game_calibration"])
    assert payload == _payload(written)
    assert record["projection_calibration_sha256"] == pose_check.file_sha256(written)
    assert "&id" not in written.read_text(encoding="utf-8")  # no YAML anchors in a file people read
    assert payload["right_camera"] == _payload(MARKING3)["right_camera"]  # cam1 did not move
    held_out = payload["calibration_evidence"]["held_out_validation"]
    assert held_out["pose_inheritance"]["policy"] == drift_gate.INHERITANCE_POLICY
    assert _status(payload) == "held_out_validated"

    # The corrected pose is where the turned camera actually looks; the reference pose is not.
    ground_cam0 = tilted_marking3["ground"]["cameras"]["cam0"]
    support_ref = ground_cam0["support_ref"]
    support_now = drift_gate._map(support_ref, tilted_marking3["true_reference_to_target"])
    reference_h, corrected_h = (
        np.asarray(solve_field_calibration_payload(points, FIELD)["left_camera"]["homography_img_to_field"])
        for points in (_payload(MARKING3), payload)
    )
    truth = drift_gate._map(support_ref, reference_h)
    corrected_error = np.linalg.norm(drift_gate._map(support_now, corrected_h) - truth, axis=1)
    stale_error = np.linalg.norm(drift_gate._map(support_now, reference_h) - truth, axis=1)
    assert np.percentile(stale_error, 90) > 0.25
    assert np.percentile(corrected_error, 90) < 0.1


def test_a_corrected_pose_needs_the_grounds_lens_model(tilted_marking3):
    transforms = _transforms()
    left = transforms["left_camera"]
    transforms["left_camera"] = make_image_point_transform(
        "fisheye", {"fisheye_K": left.K, "fisheye_D": left.dist, "newK_P": left.P * [[1.01], [1.01], [1.0]]}
    )
    payload, record = pose_check.check_run_pose(
        _payload(MARKING3), MARKING3, tilted_marking3["videos"], image_point_transforms=transforms
    )
    assert record["status"] == pose_check.FAILED
    assert record["projection"] == pose_check.PROJECTION_GIVEN
    assert record["reasons"] == [
        "cam0: this run's lens model (fisheye) is not the ground's fisheye model, so the corrected pose does not apply"
    ]
    assert _status(payload) == "in_sample_only"


def test_a_given_corrected_game_calibration_counts_only_in_its_own_pose(tilted_marking3, tmp_path):
    game_calibration = Path(tilted_marking3["record"]["outputs"]["game_calibration"])
    assert pose_check.find_grounds(game_calibration) == [GROUNDS / "prokick.yaml"]

    # The same match (same pose): it counts, and the run projects with the file it was given.
    payload, record = pose_check.check_run_pose(
        _payload(game_calibration), game_calibration, tilted_marking3["videos"], image_point_transforms=_transforms()
    )
    assert record["status"] == pose_check.PASSED, record
    assert record["projection"] == pose_check.PROJECTION_GIVEN
    assert record["given_calibration_reaimed"] == ["cam0"]
    assert record["per_camera"]["cam0"]["given_pose_offset_p90_m"] < 0.05
    assert payload == _payload(game_calibration)
    assert _status(payload) == "held_out_validated"

    # Footage in the reference pose: the re-aimed cam0 is the wrong pose for it.
    videos = _reference_videos(tmp_path, "prokick")
    payload, record = pose_check.check_run_pose(
        _payload(game_calibration), game_calibration, videos, image_point_transforms=_transforms()
    )
    assert record["status"] == pose_check.FAILED
    assert record["per_camera"]["cam0"]["given_pose_offset_p90_m"] > 0.25
    assert record["reasons"][0].startswith("cam0: the given calibration is ")
    assert _status(payload) == "in_sample_only"

    # Re-aimed points that are not the gate's (edited by hand) bind to no ground.
    edited = _payload(game_calibration)
    edited["right_camera"]["image_points"][0][0] += 0.5
    edited_path = tmp_path / "edited_game_calibration.yaml"
    edited_path.write_text(yaml.safe_dump(edited, sort_keys=False), encoding="utf-8")
    assert pose_check.find_grounds(edited_path) == []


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


def test_run_game_projects_with_the_corrected_pose_when_it_qualifies(tilted_marking3, tmp_path, monkeypatch):
    """Whole run: players (and, with a ball model, the ball) are projected through the corrected pose."""
    import product_pipeline.run_game as run_game

    homographies: list = []
    supports: list = []
    project, support = run_game.project_detections_to_field, run_game.build_projection_support_reference

    def recording_project(detections, homography, *args, **kwargs):
        homographies.append(homography)
        return project(detections, homography, *args, **kwargs)

    def recording_support(points_payload, **kwargs):
        supports.append(points_payload)
        return support(points_payload, **kwargs)

    monkeypatch.setattr(run_game, "project_detections_to_field", recording_project)
    monkeypatch.setattr(run_game, "build_projection_support_reference", recording_support)
    out = tmp_path / "out"
    args = [
        "--left-video",
        str(tilted_marking3["videos"]["cam0"]),
        "--right-video",
        str(tilted_marking3["videos"]["cam1"]),
        "--calibration-points",
        str(MARKING3),
        "--field-spec",
        str(CALIBRATION / "field_37_25x27_75.yaml"),
        "--undistort-mode",
        "fisheye",
        "--camera-intrinsics",
        str(MARKING3_INTRINSICS),
        "--fisheye-balance",
        "0.0",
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
    record = quality["calibration_pose_check"]
    assert record["status"] == pose_check.PASSED, record
    assert record["projection"] == pose_check.PROJECTION_CORRECTED
    assert quality["calibration_accuracy_validation"]["status"] == "held_out_validated"
    assert "pose_inheritance" in quality["calibration_evidence"]["held_out_validation"]
    assert manifest["inputs"]["calibration_points"] == str(MARKING3)  # what it was given stays on record

    written = out / pose_check.RUN_SUBDIR / pose_check.GAME_CALIBRATION
    assert record["projection_calibration_sha256"] == pose_check.file_sha256(written)
    corrected = solve_field_calibration_payload(_payload(written), FIELD)
    given = solve_field_calibration_payload(_payload(MARKING3), FIELD)
    left, right = homographies[:2]  # left camera first
    assert np.allclose(left, corrected["left_camera"]["homography_img_to_field"])
    assert not np.allclose(left, given["left_camera"]["homography_img_to_field"])
    assert np.allclose(right, given["right_camera"]["homography_img_to_field"])  # cam1 did not move
    # The projection-support region comes from the same corrected calibration.
    assert supports == [_payload(written)]
