from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import product_pipeline.run_game as run_game_module
import pytest
from product_pipeline.associate_global import associate_global_tracks, build_alignment_plan
from product_pipeline.ball_tracking import fuse_ball_timelines
from product_pipeline.frame_alignment import build_frame_map, frame_times_payload, load_frame_times
from product_pipeline.run_game import main

FRAME_US = 33_333
ROOT = Path(__file__).resolve().parents[1]


def _times(frames: int, start_us: int = 1_000_000, interval_us: float = FRAME_US, drop=()) -> np.ndarray:
    """Sensor times of the frames a camera kept: slot k at start + k * interval, minus dropped slots."""
    slots = [k for k in range(frames + len(drop)) if k not in set(drop)]
    return np.asarray([start_us + round(k * interval_us) for k in slots], dtype=np.int64)


# ---- the frame map ----------------------------------------------------------------------------
def test_without_dropped_frames_the_pairs_are_the_constant_offset() -> None:
    # The right camera started two frames and 3 ms after the left, both kept every frame.
    left, right = _times(300), _times(300, start_us=1_000_000 + 2 * FRAME_US + 3_000)
    plan = build_alignment_plan(300, 300, 0, frame_times={"left": left, "right": right})
    constant = build_alignment_plan(300, 300, -2)
    assert (plan.left_start_frame, plan.right_start_frame, plan.aligned_frames, plan.right_offset_frames) == (
        constant.left_start_frame,
        constant.right_start_frame,
        constant.aligned_frames,
        constant.right_offset_frames,
    )
    assert [plan.right_frame(i) for i in range(plan.aligned_frames)] == [
        constant.right_frame(i) for i in range(constant.aligned_frames)
    ]
    assert all(plan.aligned_index("right", plan.right_frame(i)) == i for i in range(plan.aligned_frames))
    assert plan.pairing["max_shift_from_start_offset_frames"] == 0
    assert plan.pairing["right_frames_used_twice"] == plan.pairing["right_frames_unused"] == 0
    assert plan.pairing["max_pair_error_ms"] == pytest.approx(3.0, abs=0.01)
    assert set(constant.to_dict()) < set(plan.to_dict())  # the manifest gains only the pairing summary


def test_a_dropped_frame_shifts_only_the_pair_it_falls_in() -> None:
    left, right = _times(300), _times(295, drop=range(100, 105))  # right loses frames 100-104
    plan = build_alignment_plan(300, 295, 0, frame_times={"left": left, "right": right})
    constant = build_alignment_plan(300, 295, 0)
    assert [plan.right_frame(i) for i in range(98)] == list(range(98))
    assert [plan.right_frame(i) for i in range(105, 295)] == [i - 5 for i in range(105, 295)]
    # The constant offset pairs left frame 200 with the right frame taken five frames later.
    assert constant.right_frame(200) - plan.right_frame(200) == 5
    assert plan.pairing["max_shift_from_start_offset_frames"] == 5
    assert plan.pairing["pairs_over_half_a_frame_apart"] == 5  # left frames 100-104 have no twin
    assert plan.pairing["max_pair_error_ms"] <= 3 * FRAME_US / 1000 + 0.01


def test_frames_the_left_camera_drops_leave_right_frames_unused() -> None:
    left, right = _times(297, drop=range(50, 53)), _times(300)
    plan = build_alignment_plan(297, 300, 0, frame_times={"left": left, "right": right})
    assert plan.right_frame(49) == 49 and plan.right_frame(50) == 53
    assert plan.pairing["right_frames_unused"] == 3
    assert plan.aligned_index("left", 50) == 50 and plan.aligned_index("right", 53) == 50


def test_a_slower_sensor_clock_moves_the_pairs_without_any_dropped_frame() -> None:
    # 100 ppm slower: one frame of drift every 10,000 frames, which a constant offset never sees.
    left, right = _times(30_000), _times(30_000, interval_us=FRAME_US * 1.0001)
    frame_map = build_frame_map(left, right)
    assert frame_map.summary["offset_at_start_frames"] == 0
    assert frame_map.summary["offset_at_end_frames"] == -3
    assert frame_map.summary["max_pair_error_ms"] <= FRAME_US / 2000 + 0.01


def test_frame_times_must_describe_the_videos(tmp_path: Path) -> None:
    left, right = _times(10), _times(10)
    with pytest.raises(ValueError, match="10 frame times for 11 decoded frames"):
        build_alignment_plan(11, 10, 0, frame_times={"left": left, "right": right})
    path = tmp_path / "frame_times.json"
    path.write_text(json.dumps(frame_times_payload("cam0", left, "cam1", right[::-1])), encoding="utf-8")
    with pytest.raises(ValueError, match="do not increase"):
        load_frame_times(path)


# ---- the stages that pair the cameras ---------------------------------------------------------
def _player_frames(frame_times: np.ndarray, local_id: int) -> dict:
    """A player crossing the pitch at 6 m/s, seen at each frame's sensor time."""
    frames = []
    for index, t in enumerate(frame_times):
        x = 5.0 + 6.0 * (t - 1_000_000) / 1e6
        track = {"local_track_id": local_id, "class_name": "person", "field_xy_m": [x, 5.0], "score": 0.9}
        frames.append({"frame_index": index, "tracks": [dict(track, bbox_xyxy=[0, 0, 10, 10])]})
    return {"frames": frames, "video_meta": {"fps": 30.0}}


def test_association_matches_by_frame_times_after_a_drop() -> None:
    left_t, right_t = _times(600), _times(570, drop=range(100, 130))  # right loses a second
    left, right = _player_frames(left_t, 11), _player_frames(right_t, 21)
    constant = build_alignment_plan(600, 570, 0)
    timed = build_alignment_plan(600, 570, 0, frame_times={"left": left_t, "right": right_t})
    # Paired by frame number, the right camera's player is 6 m ahead after the drop: no match.
    by_number = associate_global_tracks(left, right, constant, distance_threshold_m=1.0, min_matches=300)
    assert by_number["left_to_global"][11] != by_number["right_to_global"][21]
    by_time = associate_global_tracks(left, right, timed, distance_threshold_m=1.0, min_matches=300)
    assert by_time["left_to_global"][11] == by_time["right_to_global"][21]
    rows = {row["aligned_frame_index"]: row for row in by_time["timeline"]["frames"]}
    assert (rows[200]["left_frame_index"], rows[200]["right_frame_index"]) == (200, 170)


def _ball(camera_id: str, frame_times: np.ndarray) -> dict:
    frames = []
    for index, t in enumerate(frame_times):
        x = 5.0 + 10.0 * (t - 1_000_000) / 1e6  # 10 m/s
        frames.append(
            {
                "frame_index": index,
                "camera_id": camera_id,
                "ball_detected": True,
                "ball_xy_m": [x, 8.0],
                "score": 0.9 if camera_id == "left" else 0.8,
                "source": "detection",
            }
        )
    return {"frames": frames}


def test_ball_fusion_is_unchanged_without_drops_and_agrees_after_one() -> None:
    left_t, right_t = _times(120), _times(120)
    plan = build_alignment_plan(120, 120, 0, frame_times={"left": left_t, "right": right_t})
    constant = build_alignment_plan(120, 120, 0)

    def fuse(left_t, right_t, alignment):
        return fuse_ball_timelines(
            _ball("left", left_t),
            _ball("right", right_t),
            alignment.left_start_frame,
            alignment.right_start_frame,
            alignment.aligned_frames,
            right_frame_map=alignment.right_frames,
        )

    assert fuse(left_t, right_t, plan) == fuse(left_t, right_t, constant)

    right_t = _times(117, drop=(40, 41, 42))
    plan = build_alignment_plan(120, 117, 0, frame_times={"left": left_t, "right": right_t})
    constant = build_alignment_plan(120, 117, 0)
    late = {row["aligned_frame_index"]: row for row in fuse(left_t, right_t, constant)}
    timed = {row["aligned_frame_index"]: row for row in fuse(left_t, right_t, plan)}
    assert late[90]["camera_agreement_distance_m"] == pytest.approx(1.0, abs=0.01)  # 3 frames at 10 m/s
    assert timed[90]["camera_agreement_distance_m"] == pytest.approx(0.0, abs=0.01)


# ---- run_game end to end ----------------------------------------------------------------------
def _run(tmp_path: Path, name: str, extra: list[str]) -> Path:
    out = tmp_path / name
    rc = main(
        [
            "--left-video",
            str(ROOT / "samples" / "tiny_left.mp4"),
            "--right-video",
            str(ROOT / "samples" / "tiny_right.mp4"),
            "--calibration-points",
            str(ROOT / "samples" / "tiny_calibration_points.yaml"),
            "--field-spec",
            str(ROOT / "calibration" / "field_template.yaml"),
            "--right-offset-frames",
            "0",
            "--detection-mode",
            "mock",
            "--skip-team-detection",
            "--ball-weights",
            str(tmp_path / "ball.pth"),
            *extra,
            "--output-dir",
            str(out),
        ]
    )
    assert rc == 0
    return out


def _fake_ball(monkeypatch) -> None:
    monkeypatch.setattr(run_game_module, "make_ball_detector", lambda model_name, weights, profile: object())

    def fake_ball_tracking(video_path, camera_id, *args, **kwargs):
        return {"camera_id": camera_id, "fps": 10.0, "total_frames": 20, "stats": {}, **_ball(camera_id, _times(20))}

    monkeypatch.setattr(run_game_module, "run_ball_tracking_single_camera", fake_ball_tracking)


RUN_IDENTITY = {
    "run_id",
    "match_id",
    "label",
    "created_at_utc",
    "generated_at_utc",
    "output_dir",
}  # from the folder name or clock


def _comparable(value, parent=None):
    """The payload without what differs between any two runs (run id, clock, output folder) and
    without the pairing summary each embedded "alignment" header gains with --frame-times."""
    if isinstance(value, dict):
        return {
            key: _comparable(item, key)
            for key, item in value.items()
            if key not in RUN_IDENTITY and not (parent == "alignment" and key == "pairing")
        }
    if isinstance(value, list):
        return [_comparable(item) for item in value]
    if isinstance(value, str) and ("/plain" in value or "/timed" in value):
        return value.replace("/timed", "/plain")
    return value


def test_run_game_with_frame_times_and_no_drops_writes_the_same_results(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "ball.pth").write_text("stub", encoding="utf-8")
    _fake_ball(monkeypatch)
    times = tmp_path / "frame_times.json"
    times.write_text(json.dumps(frame_times_payload("cam0", _times(20), "cam1", _times(20, start_us=1_000_500))))
    plain = _run(tmp_path, "plain", [])
    timed = _run(tmp_path, "timed", ["--frame-times", str(times)])
    # Every output is the same, apart from run identity and the pairing summary in "alignment" headers.
    outputs = sorted(path.name for path in plain.glob("*.json") if path.name != "run_manifest.json")
    assert {"global_tracks_timeline.json", "ball_timeline.json", "player_metrics.json"} <= set(outputs)
    for name in outputs:
        plain_bytes, timed_bytes = (plain / name).read_bytes(), (timed / name).read_bytes()
        if plain_bytes != timed_bytes:
            assert _comparable(json.loads(plain_bytes)) == _comparable(json.loads(timed_bytes)), name
    manifest = json.loads((timed / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["alignment"]["pairing"]["max_shift_from_start_offset_frames"] == 0
    assert manifest["inputs"]["frame_times"] == str(times)
    assert "pairing" not in json.loads((plain / "run_manifest.json").read_text(encoding="utf-8"))["alignment"]


def test_run_game_pairs_by_frame_times_when_the_right_camera_dropped_frames(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "ball.pth").write_text("stub", encoding="utf-8")
    _fake_ball(monkeypatch)
    times = tmp_path / "frame_times.json"
    times.write_text(json.dumps(frame_times_payload("cam0", _times(20), "cam1", _times(20, drop=(5, 6)))))
    out = _run(tmp_path, "timed", ["--frame-times", str(times)])
    manifest = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["alignment"]["pairing"]["max_shift_from_start_offset_frames"] == 2
    timeline = json.loads((out / "global_tracks_timeline.json").read_text(encoding="utf-8"))
    pairs = {row["left_frame_index"]: row["right_frame_index"] for row in timeline["frames"]}
    assert pairs[4] == 4 and pairs[10] == 8
    assert (out / "global_overlay.mp4").exists()
