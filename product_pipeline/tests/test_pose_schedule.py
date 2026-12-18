"""Per-window pose: a camera that creeps through a game is projected with the pose measured around each frame."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import product_pipeline.calibration_drift_gate as drift_gate
import pytest
from product_pipeline.ball_tracking import annotate_ball_projection_metadata
from product_pipeline.calibrate_field import solve_field_calibration_payload
from product_pipeline.io_models import FieldSpec
from product_pipeline.metric_projection import make_image_point_transform, project_detections_to_field
from product_pipeline.pose_schedule import PoseSchedule, camera_schedule, run_pose_schedules
from test_calibration_pose_check import (  # noqa: F401  (tilted_marking3 is a fixture)
    CALIBRATION,
    FIELD,
    GROUNDS,
    MARKING3,
    MARKING3_INTRINSICS,
    _payload,
    _status,
    _tilted_raw_frame,
    _transforms,
    tilted_marking3,
)

from product_pipeline import calibration_pose_check as pose_check

WINDOW_S = 120.0
# cam0 tilts 0.06 degrees more every window: ~0.14 m between windows, ~0.35 m over the game (far touchline).
CREEP_DEG = [0.10, 0.16, 0.22, 0.28, 0.34, 0.40]


def _tilt(P: np.ndarray, degrees: float) -> np.ndarray:
    t = np.radians(degrees)
    R = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(t), -np.sin(t)], [0.0, np.sin(t), np.cos(t)]])
    H = P @ R @ np.linalg.inv(P)
    return H / H[2, 2]


@pytest.fixture(scope="module")
def creeping_marking3():
    """Marking-3 footage in which cam0 creeps steadily (CREEP_DEG, one tilt per window) and cam1 holds still."""
    ground = drift_gate.load_ground(GROUNDS / "prokick.yaml")
    frames = {"cam0": [], "cam1": []}
    reference = {cam: cv2.imread(str(ground["cameras"][cam]["reference_frame"])) for cam in ("cam0", "cam1")}
    for degrees in CREEP_DEG:
        tilted, _ = _tilted_raw_frame(reference["cam0"], ground["cameras"]["cam0"]["intrinsics"], degrees)
        frames["cam0"].append(tilted)
        frames["cam1"].append(reference["cam1"])
    return {"ground": ground, "frames": frames}


def _check(creeping, monkeypatch, tmp_path, **kwargs):
    videos = {"cam0": tmp_path / "cam0.mp4", "cam1": tmp_path / "cam1.mp4"}  # never opened: windows are faked

    def windows(video, window_s, *args, **kw):
        cam = Path(video).stem
        for index, frame in enumerate(creeping["frames"][cam]):
            yield index * window_s, frame

    monkeypatch.setattr(drift_gate, "window_backgrounds", windows)
    return pose_check.check_run_pose(
        _payload(MARKING3),
        MARKING3,
        videos,
        out_dir=tmp_path / "pc",
        window_s=WINDOW_S,
        image_point_transforms=_transforms(),
        **kwargs,
    )


def test_one_pose_per_game_cannot_follow_a_creeping_camera(creeping_marking3, monkeypatch, tmp_path):
    payload, record = _check(creeping_marking3, monkeypatch, tmp_path)

    assert record["per_window_pose"] == {
        "switched_on": False,
        "by": "ground",
        "inheritance_policy": drift_gate.INHERITANCE_POLICY,
    }
    assert record["status"] == pose_check.FAILED
    assert record["per_camera"]["cam0"]["decision"] == "corrected"
    assert record["per_camera"]["cam0"]["within_game_spread_p90_m"] > 0.25
    assert "not_steady_within_game" in record["reasons"][0]
    assert "pose_schedule" not in record
    assert _status(payload) == "in_sample_only"


def test_a_creeping_camera_qualifies_and_is_projected_per_window(creeping_marking3, monkeypatch, tmp_path):
    payload, record = _check(creeping_marking3, monkeypatch, tmp_path, per_window_pose=True)

    assert record["status"] == pose_check.PASSED, record
    assert record["per_window_pose"]["by"] == "run"
    assert record["per_window_pose"]["inheritance_policy"] == drift_gate.SCHEDULE_POLICY
    assert record["projection"] == pose_check.PROJECTION_CORRECTED
    cam0 = record["per_camera"]["cam0"]
    assert cam0["projected_pose"] == pose_check.PROJECTED_PER_WINDOW
    assert cam0["within_game_spread_p90_m"] > 0.25  # would fail one pose per game
    assert 0.1 < cam0["max_window_step_p90_m"] < 0.2  # but each window is close to the next
    assert record["per_camera"]["cam1"]["projected_pose"] == "given"  # cam1 did not move: no schedule
    assert set(record["pose_schedule"]) == {"cam0"}

    # The schedule written for audit is the one the run applies, and the evidence names the policy.
    written = json.loads(Path(record["outputs"]["pose_schedule"]).read_text(encoding="utf-8"))
    assert written == record["pose_schedule"]
    schedule = written["cam0"]
    assert [w["window_start_s"] for w in schedule["windows"]] == [i * WINDOW_S for i in range(len(CREEP_DEG))]
    assert [w["pose_time_s"] for w in schedule["windows"]] == [i * WINDOW_S + 12.0 for i in range(len(CREEP_DEG))]
    held_out = payload["calibration_evidence"]["held_out_validation"]
    assert held_out["pose_inheritance"]["policy"] == drift_gate.SCHEDULE_POLICY
    assert _status(payload) == "held_out_validated"
    game_calibration = _payload(Path(record["outputs"]["game_calibration"]))
    assert game_calibration == payload
    assert record["projection_calibration_sha256"] == pose_check.file_sha256(
        Path(record["outputs"]["game_calibration"])
    )


def test_each_frame_lands_where_the_camera_was_looking_then(creeping_marking3, monkeypatch, tmp_path):
    payload, record = _check(creeping_marking3, monkeypatch, tmp_path, per_window_pose=True)
    camera = creeping_marking3["ground"]["cameras"]["cam0"]
    P = make_image_point_transform("fisheye", dict(camera["intrinsics"])).P
    solved = solve_field_calibration_payload(payload, FIELD)
    one_pose = np.asarray(solved["left_camera"]["homography_img_to_field"])
    schedule = PoseSchedule(record["pose_schedule"]["cam0"], one_pose)
    truth = drift_gate._map(camera["support_ref"], camera["H_ref"])

    def error_p90(H, degrees):
        seen = drift_gate._map(camera["support_ref"], _tilt(P, degrees))  # where the cones are in that frame
        return float(np.percentile(np.linalg.norm(drift_gate._map(seen, H) - truth, axis=1), 90))

    # At each window, and half-way between windows (a pose the gate never measured), the schedule is within a
    # few centimetres; one pose for the game is off by up to the creep on either side of the medoid.
    times = [w["pose_time_s"] for w in record["pose_schedule"]["cam0"]["windows"]]
    for i, degrees in enumerate(CREEP_DEG):
        assert error_p90(schedule.homography_at_time(times[i]), degrees) < 0.05
        if i + 1 < len(CREEP_DEG):
            middle = (times[i] + times[i + 1]) / 2
            assert error_p90(schedule.homography_at_time(middle), (degrees + CREEP_DEG[i + 1]) / 2) < 0.05
    assert max(error_p90(one_pose, d) for d in CREEP_DEG) > 0.15
    # Before the first window and after the last, the nearest measured pose holds.
    assert np.allclose(schedule.homography_at_time(0.0), schedule.homography_at_time(times[0]))
    assert np.allclose(schedule.homography_at_time(1e6), schedule.homography_at_time(times[-1]))
    # Frames map to time with the fps the gate read; the base window's frames keep the game calibration.
    base = record["pose_schedule"]["cam0"]["base_window_start_s"] + 12.0
    fps = record["pose_schedule"]["cam0"]["fps"]
    H_base = schedule.homography_at(round(base * fps))
    assert np.allclose(H_base / H_base[2, 2], one_pose / one_pose[2, 2], atol=1e-6)


def test_a_moved_camera_that_jumps_between_windows_does_not_qualify(monkeypatch, tmp_path, creeping_marking3):
    # A knock: windows hold one pose, then jump 0.3 degrees (~0.7 m at the far touchline).
    jumped = {
        **creeping_marking3,
        "frames": {
            "cam0": creeping_marking3["frames"]["cam0"][:1] * 3 + creeping_marking3["frames"]["cam0"][-1:] * 3,
            "cam1": creeping_marking3["frames"]["cam1"],
        },
    }
    payload, record = _check(jumped, monkeypatch, tmp_path, per_window_pose=True)

    assert record["status"] == pose_check.FAILED
    assert record["per_camera"]["cam0"]["max_window_step_p90_m"] > 0.25
    assert "moved_between_windows" in record["reasons"][0]
    assert record["projection"] == pose_check.PROJECTION_GIVEN
    assert "pose_schedule" not in record
    assert _status(payload) == "in_sample_only"


def test_the_ground_entry_switches_per_window_pose(tmp_path):
    entry = tmp_path / "ground.yaml"
    entry.write_text("ground: x\n", encoding="utf-8")
    assert pose_check.ground_per_window_pose(entry) is False
    entry.write_text("ground: x\nper_window_pose: true\n", encoding="utf-8")
    assert pose_check.ground_per_window_pose(entry) is True
    entry.write_text("ground: x\nper_window_pose: yes please\n", encoding="utf-8")
    with pytest.raises(ValueError, match="per_window_pose must be true or false"):
        pose_check.ground_per_window_pose(entry)
    # No ground entry switches it on yet: the policy is proposed, not approved.
    assert not any(pose_check.ground_per_window_pose(path) for path in GROUNDS.glob("*.yaml"))


def test_eligibility_under_each_policy():
    thresholds = asdict(drift_gate.DriftGateThresholds())
    # QF-2's right-camera file: 0.57 m correction, spread 0.35 m, largest step between windows 0.17 m.
    qf2 = {
        "decision": drift_gate.CORRECTED,
        "max_covered_area_shift_p90_m": 0.5717,
        "within_game_spread_p90_m": 0.3509,
        "max_window_step_p90_m": 0.168,
    }
    assert drift_gate.inheritance_eligibility(qf2, thresholds)["eligible"] is False
    scheduled = drift_gate.inheritance_eligibility(qf2, thresholds, drift_gate.SCHEDULE_POLICY)
    assert scheduled["eligible"] is True
    assert scheduled["max_window_step_p90_m"] == 0.168
    too_far = {**qf2, "max_covered_area_shift_p90_m": 2.4}
    assert drift_gate.inheritance_eligibility(too_far, thresholds, drift_gate.SCHEDULE_POLICY)["reasons"] == [
        "correction_too_large (p90 2.4 m > 2.0 m)"
    ]
    no_steps = {key: value for key, value in qf2.items() if key != "max_window_step_p90_m"}
    assert drift_gate.inheritance_eligibility(no_steps, thresholds, drift_gate.SCHEDULE_POLICY)["eligible"] is False
    unverified = {"decision": drift_gate.NOT_VERIFIED}
    assert drift_gate.inheritance_eligibility(unverified, thresholds, drift_gate.SCHEDULE_POLICY)["reasons"] == [
        "pose_not_verified"
    ]
    with pytest.raises(ValueError, match="unknown inheritance policy"):
        drift_gate.inheritance_eligibility(qf2, thresholds, "anything goes")


def test_pose_time_is_the_middle_of_the_sampled_frames():
    assert drift_gate.pose_time_s(240.0, 3600.0) == 252.0
    assert drift_gate.pose_time_s(240.0, None) == 252.0
    assert drift_gate.pose_time_s(3480.0, 3490.1) == pytest.approx(3485.0)  # a last window shorter than 24 s


def _schedule_block(P, degrees_by_time, base_index=0, fps=30.0):
    windows = [
        {"window_start_s": t - 12.0, "pose_time_s": t, "reference_to_target": _tilt(P, d).tolist()}
        for t, d in degrees_by_time
    ]
    info = {
        "fps": fps,
        "windows": windows,
        "game_pose_window_start_s": windows[base_index]["window_start_s"],
        "game_reference_to_target": windows[base_index]["reference_to_target"],
        "max_window_step_p90_m": 0.1,
    }
    return camera_schedule(info, P)


def test_the_schedule_interpolates_the_rotation():
    P = np.array([[900.0, 0.0, 960.0], [0.0, 900.0, 540.0], [0.0, 0.0, 1.0]])
    H_ref = np.array([[0.02, 0.001, -5.0], [0.0005, 0.03, -8.0], [0.0, 0.00002, 1.0]])
    block = _schedule_block(P, [(12.0, 0.0), (132.0, 0.4), (252.0, 0.4)])
    base = H_ref @ np.linalg.inv(_tilt(P, 0.0))  # the game calibration, solved at the base window's pose
    schedule = PoseSchedule(block, base)

    def expected(degrees):
        H = H_ref @ np.linalg.inv(_tilt(P, degrees))
        return H / H[2, 2]

    assert np.allclose(schedule.homography_at_time(12.0), expected(0.0))
    assert np.allclose(schedule.homography_at_time(72.0), expected(0.2), atol=1e-9)
    assert np.allclose(schedule.homography_at_time(102.0), expected(0.3), atol=1e-9)
    assert np.allclose(schedule.homography_at_time(200.0), expected(0.4))
    assert np.allclose(schedule.homography_at(72 * 30), expected(0.2), atol=1e-9)

    # A different base window gives the same homographies: only the base solve's pose is taken out.
    rebased = PoseSchedule(
        _schedule_block(P, [(12.0, 0.0), (132.0, 0.4), (252.0, 0.4)], base_index=1),
        H_ref @ np.linalg.inv(_tilt(P, 0.4)),
    )
    for t in (0.0, 72.0, 132.0, 300.0):
        assert np.allclose(rebased.homography_at_time(t), schedule.homography_at_time(t), atol=1e-9)


def test_a_schedule_needs_every_window_measured():
    P = np.eye(3)
    with pytest.raises(ValueError, match="every window"):
        camera_schedule({"fps": 30.0, "windows": [{"window_start_s": 0.0}], "game_pose_window_start_s": 0.0}, P)
    with pytest.raises(ValueError, match="game pose window"):
        camera_schedule(
            {
                "fps": 30.0,
                "windows": [{"window_start_s": 0.0, "pose_time_s": 12.0, "reference_to_target": np.eye(3).tolist()}],
                "game_pose_window_start_s": 120.0,
                "game_reference_to_target": np.eye(3).tolist(),
            },
            P,
        )


def test_run_pose_schedules_applies_only_a_passed_scheduled_record():
    P = np.array([[900.0, 0.0, 960.0], [0.0, 900.0, 540.0], [0.0, 0.0, 1.0]])
    calibration = {
        "left_camera": {"homography_img_to_field": np.eye(3).tolist()},
        "right_camera": {"homography_img_to_field": np.eye(3).tolist()},
    }
    record = {
        "status": pose_check.PASSED,
        "projection": pose_check.PROJECTION_CORRECTED,
        "pose_schedule": {"cam1": _schedule_block(P, [(12.0, 0.0), (132.0, 0.2)])},
    }
    functions = run_pose_schedules(record, calibration)
    assert set(functions) == {"right_camera"}
    assert functions["right_camera"](0).shape == (3, 3)
    assert run_pose_schedules({**record, "status": pose_check.FAILED}, calibration) == {}
    assert run_pose_schedules({**record, "projection": pose_check.PROJECTION_GIVEN}, calibration) == {}
    assert run_pose_schedules(None, calibration) == {}


def test_projection_uses_each_frames_own_homography():
    field = FieldSpec(length_m=40.0, width_m=30.0)
    shift = {0: np.eye(3), 1: np.array([[1.0, 0.0, 2.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])}
    detections = {"frames": [{"frame_index": index, "tracks": [{"bottom_center_px": [10.0, 5.0]}]} for index in (0, 1)]}
    project_detections_to_field(detections, np.eye(3), field, homography_for_frame=shift.__getitem__)
    assert [f["tracks"][0]["field_xy_m"] for f in detections["frames"]] == [[10.0, 5.0], [12.0, 5.0]]
    project_detections_to_field(detections, np.eye(3), field)
    assert [f["tracks"][0]["field_xy_m"] for f in detections["frames"]] == [[10.0, 5.0], [10.0, 5.0]]

    ball = {
        "frames": [
            {"frame_index": index, "ball_detected": True, "projection_input_px": [10.0, 5.0]} for index in (0, 1)
        ]
    }
    annotated = annotate_ball_projection_metadata(ball, np.eye(3), field, homography_for_frame=shift.__getitem__)
    assert [f["ball_xy_m"] for f in annotated["frames"]] == [[10.0, 5.0], [12.0, 5.0]]
    assert [f["ball_xy_m"] for f in annotate_ball_projection_metadata(ball, np.eye(3), field)["frames"]] == [
        [10.0, 5.0],
        [10.0, 5.0],
    ]


def test_run_game_projects_a_moved_camera_per_window_when_asked(tilted_marking3, tmp_path, monkeypatch):  # noqa: F811
    """Whole run with --per-window-pose on: the moved camera's frames get the schedule's homographies."""
    import product_pipeline.run_game as run_game

    calls: list = []
    project = run_game.project_detections_to_field

    def recording_project(detections, homography, *args, **kwargs):
        calls.append(kwargs.get("homography_for_frame"))
        return project(detections, homography, *args, **kwargs)

    monkeypatch.setattr(run_game, "project_detections_to_field", recording_project)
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
    ]
    assert run_game.main([*args, "--per-window-pose", "on", "--output-dir", str(tmp_path / "on")]) == 0
    assert run_game.main([*args, "--output-dir", str(tmp_path / "ground")]) == 0

    on, ground = (
        json.loads((tmp_path / name / "run_manifest.json").read_text(encoding="utf-8"))["distance_quality"]
        for name in ("on", "ground")
    )
    record = on["calibration_pose_check"]
    assert record["status"] == pose_check.PASSED, record
    assert record["per_camera"]["cam0"]["projected_pose"] == pose_check.PROJECTED_PER_WINDOW
    assert set(record["pose_schedule"]) == {"cam0"}
    assert on["calibration_accuracy_validation"]["status"] == "held_out_validated"
    assert callable(calls[0]) and calls[1] is None  # left (cam0) scheduled, right (cam1) did not move
    # The ground entry leaves it off: one pose per game, exactly as before.
    assert ground["calibration_pose_check"]["per_window_pose"]["switched_on"] is False
    assert "pose_schedule" not in ground["calibration_pose_check"]
    assert calls[2] is None and calls[3] is None
    # This footage holds one pose throughout, so the schedule projects every player where one pose does.
    positions = {
        name: [
            track.get("field_xy_m")
            for frame in json.loads((tmp_path / name / "detections_left_tracks.json").read_text(encoding="utf-8"))[
                "frames"
            ]
            for track in frame.get("tracks", [])
        ]
        for name in ("on", "ground")
    }
    assert positions["on"] and np.allclose(np.asarray(positions["on"]), np.asarray(positions["ground"]), atol=1e-6)
