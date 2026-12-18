"""A slice camera stuck on a spare ball is tracked again with the still-lock rule (ball_stuck_retry.py)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import product_pipeline.ball_stuck_retry as retry_module
import product_pipeline.gpu.match_chunks as match_chunks_module
import product_pipeline.run_game as run_game_module
import pytest
from product_pipeline.ball_stuck_retry import (
    STILL_LOCK_SETTINGS,
    judge_camera,
    retry_stuck_cameras,
    still_lock_config,
    summarize,
)
from product_pipeline.ball_track_manager_v2 import BallTrackConfig
from product_pipeline.ball_tracking import default_product_ball_track_config_path, load_ball_track_config
from product_pipeline.field_of_play import FieldOfPlayMask
from product_pipeline.gpu.live_slices import BALL_PASS_SETTINGS
from product_pipeline.gpu.match_chunks import merge_chunks
from product_pipeline.job_worker import _settings_to_cli_args

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"

# A 320 x 240 frame in 8-px cells; the pitch (with the guard's margin) is the middle, x 40-279 and y 40-199.
INSIDE = np.zeros((30, 40), dtype=bool)
INSIDE[5:25, 5:35] = True
GUARD = FieldOfPlayMask(inside=INSIDE, cell_px=8, margin_m=0.5)
OFF_PITCH = (12.0, 12.0)
ON_PITCH = (160.0, 120.0)


def _frame(index: int, xy) -> dict:
    return {
        "frame_index": index,
        "camera_id": "right",
        "ball_detected": True,
        "center_px": [float(xy[0]), float(xy[1])],
        "raw_center_px": [float(xy[0]), float(xy[1])],
    }


def _payload(start: int, end: int, at=lambda i: (60.0 + (i % 200), 100.0)) -> dict:
    """A ball sighted on every frame, by default moving across the pitch."""
    return {"camera_id": "right", "fps": 30.0, "frames": [_frame(i, at(i)) for i in range(start, end)]}


def _sitting(start: int, end: int, xy, from_frame: int, to_frame: int) -> dict:
    """A moving ball, except on frames [from_frame, to_frame), where the tracker sits on ``xy``."""
    return _payload(start, end, lambda i: xy if from_frame <= i < to_frame else (60.0 + (i % 200), 100.0))


# --- the still-lock setting --------------------------------------------------------------------------------------


def test_retry_setting_is_the_product_setting_plus_the_window_tested_still_lock_rule() -> None:
    product = load_ball_track_config(default_product_ball_track_config_path())
    tested = load_ball_track_config(
        CONFIGS
        / "ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.static_spots.field_of_play.still_lock_split.json"
    )
    assert product.static_spot_still_fraction == 0.0  # the default stays the strict rule
    assert still_lock_config(product) == tested


def test_no_retry_setting_when_it_could_change_nothing() -> None:
    assert still_lock_config(BallTrackConfig(static_spot_memory_enabled=False)) is None
    on = replace(BallTrackConfig(static_spot_memory_enabled=True), **STILL_LOCK_SETTINGS)
    assert still_lock_config(on) is None


# --- judging one camera over a slice ------------------------------------------------------------------------------


def test_a_camera_on_one_off_pitch_spot_for_40_percent_of_the_slice_is_stuck() -> None:
    start, end = 1000, 2000
    stuck = judge_camera(_sitting(900, end, OFF_PITCH, 1000, 1400), start, end, GUARD, min_frames=300)
    assert stuck["stuck"] and stuck["off_pitch"] and stuck["share"] == 0.4 and stuck["top_spot_frames"] == 400
    below = judge_camera(_sitting(900, end, OFF_PITCH, 1000, 1399), start, end, GUARD, min_frames=300)
    assert not below["stuck"] and below["share"] == 0.399


def test_the_warm_up_does_not_count_towards_the_slice() -> None:
    # 500 frames on the spot, but 200 of them in the warm-up before the slice.
    judged = judge_camera(_sitting(800, 2000, OFF_PITCH, 800, 1300), 1000, 2000, GUARD, min_frames=100)
    assert judged["top_spot_frames"] == 300 and not judged["stuck"]


def test_a_ball_resting_on_the_pitch_is_not_a_stuck_camera() -> None:
    judged = judge_camera(_sitting(0, 1000, ON_PITCH, 0, 900), 0, 1000, GUARD, min_frames=100)
    assert judged["share"] == 0.9 and not judged["off_pitch"] and not judged["stuck"]


def test_a_spot_held_for_less_than_the_rules_learning_time_is_not_retried() -> None:
    # A 40-s last slice, 67% on an off-pitch spot (the match ball resting behind the goal), but for fewer frames
    # than the still-lock rule needs to learn a spot: a retry could not change anything.
    brief = judge_camera(_sitting(240, 2400, OFF_PITCH, 1300, 2100), 1200, 2400, GUARD, min_frames=900)
    assert brief["share"] == round(800 / 1200, 4) and brief["pass_frames_on_spot"] == 800 and not brief["stuck"]
    # The same slice with 960 frames there is long enough.
    held = judge_camera(_sitting(240, 2400, OFF_PITCH, 1200, 2160), 1200, 2400, GUARD, min_frames=900)
    assert held["share"] == 0.8 and held["pass_frames_on_spot"] == 960 and held["stuck"]


def test_a_short_last_slice_counts_the_warm_up_towards_the_learning_time() -> None:
    # QF-2's 40-s tail slices: 55-68% of the slice on the spare balls, and the tracker sat there in the warm-up too.
    judged = judge_camera(_sitting(240, 2400, OFF_PITCH, 240, 1900), 1200, 2400, GUARD, min_frames=900)
    assert judged["top_spot_frames"] == 700 and judged["pass_frames_on_spot"] == 1660 and judged["stuck"]


def test_frames_dropped_on_a_learned_spot_and_empty_slices_are_not_sightings() -> None:
    payload = _sitting(0, 1000, OFF_PITCH, 0, 1000)
    for frame in payload["frames"][:700]:
        frame["ball_detected"] = False
    assert judge_camera(payload, 0, 1000, GUARD, min_frames=100)["share"] == 0.3
    empty = judge_camera({"frames": []}, 0, 1000, GUARD, min_frames=100)
    assert empty == {**empty, "top_spot_px": None, "share": 0.0, "stuck": False, "off_pitch": False}
    assert judge_camera({"frames": []}, 5, 5, GUARD, min_frames=0)["share"] == 0.0


# --- retrying the stuck cameras -----------------------------------------------------------------------------------

PRODUCT = load_ball_track_config(default_product_ball_track_config_path())
START, END = 1000, 5440


def _retry(payloads, retry_result, base=PRODUCT):
    calls = []

    def retry_job(camera, config):
        def run():
            calls.append((camera, config))
            result = retry_result(camera)
            if isinstance(result, BaseException):
                raise result
            return result

        return run

    kept, report = retry_stuck_cameras(
        payloads,
        START,
        END,
        base,
        guard_for=lambda camera, margin_m: GUARD,
        retry_job=retry_job,
        run_jobs=lambda jobs: [job() for job in jobs],
    )
    return kept, report, calls


def _stuck() -> dict:
    return _sitting(START - 960, END, OFF_PITCH, START, START + 3000)


def _free() -> dict:
    return _payload(START - 960, END)


def test_only_a_stuck_camera_is_tracked_again_and_its_retry_kept_when_it_let_go() -> None:
    first = {"left": _free(), "right": _stuck()}
    retried = _free()
    kept, report, calls = _retry(first, lambda camera: retried)
    assert [camera for camera, _ in calls] == ["right"]
    config = calls[0][1]
    assert config == replace(PRODUCT, **STILL_LOCK_SETTINGS)
    assert kept["left"] is first["left"] and kept["right"] is retried
    right = report["cameras"]["right"]
    assert right["first_pass"]["stuck"] and right["retried"] and right["kept"] == "retry"
    assert not right["retry"]["stuck"]
    assert report["cameras"]["left"] == {**report["cameras"]["left"], "retried": False, "kept": "first_pass"}
    assert "retry_s" in report and report["settings"] == STILL_LOCK_SETTINGS


def test_nothing_stuck_means_no_retry() -> None:
    first = {"left": _free(), "right": _free()}
    kept, report, calls = _retry(first, lambda camera: pytest.fail("no retry expected"))
    assert calls == [] and kept == first and "retry_s" not in report


def test_a_retry_that_is_still_stuck_is_not_kept() -> None:
    first = {"left": _free(), "right": _stuck()}
    kept, report, _ = _retry(first, lambda camera: _stuck())
    assert kept["right"] is first["right"]
    assert report["cameras"]["right"]["kept"] == "first_pass" and report["cameras"]["right"]["retry"]["stuck"]


def test_a_failed_retry_keeps_the_first_pass_and_spares_the_other_camera() -> None:
    first = {"left": _stuck(), "right": _stuck()}
    retried = _free()
    kept, report, calls = _retry(
        first, lambda camera: RuntimeError("CUDA out of memory") if camera == "left" else retried
    )
    assert [camera for camera, _ in calls] == ["left", "right"]
    assert kept["left"] is first["left"] and kept["right"] is retried
    assert "CUDA out of memory" in report["cameras"]["left"]["error"]
    assert report["cameras"]["left"]["kept"] == "first_pass" and report["cameras"]["right"]["kept"] == "retry"


def test_an_interrupt_is_not_swallowed() -> None:
    with pytest.raises(KeyboardInterrupt):
        _retry({"left": _free(), "right": _stuck()}, lambda camera: KeyboardInterrupt())


def test_no_retry_when_the_setting_could_change_nothing() -> None:
    on = replace(PRODUCT, **STILL_LOCK_SETTINGS)
    first = {"left": _free(), "right": _stuck()}
    kept, report, calls = _retry(first, lambda camera: pytest.fail("no retry expected"), base=on)
    assert calls == [] and kept == first and report["skipped"] == "the still-lock rule is on"


def test_summary_counts_each_cameras_slices() -> None:
    _, stuck_kept, _ = _retry({"left": _free(), "right": _stuck()}, lambda camera: _free())
    _, stuck_still, _ = _retry({"left": _free(), "right": _stuck()}, lambda camera: _stuck())
    _, failed, _ = _retry({"left": _free(), "right": _stuck()}, lambda camera: RuntimeError("x"))
    _, quiet, _ = _retry({"left": _free(), "right": _free()}, lambda camera: _free())
    summary = summarize(
        [stuck_kept, stuck_still, failed, quiet, None, {"error": "boom", "cameras": {}}], ["left", "right"]
    )
    assert summary["right"] == {
        "slices_judged": 4,
        "slices_stuck": 3,
        "retries_kept": 1,
        "retries_failed": 1,
        "retries_still_stuck": 1,
    }
    assert summary["left"]["slices_stuck"] == 0 and summary["chunks_failed"] == 1
    assert summarize([None, None], ["left", "right"]) is None


# --- settings: ground profile -> job -> run_game ------------------------------------------------------------------


def test_the_setting_reaches_the_slices_and_not_the_finish() -> None:
    assert _settings_to_cli_args({"ball_stuck_retry": "on"}) == ["--ball-stuck-retry", "on"]
    assert "ball_stuck_retry" in BALL_PASS_SETTINGS
    required = ["--left-video", "l", "--right-video", "r", "--calibration-points", "c", "--field-spec", "f"]
    parsed = run_game_module.build_parser().parse_args([*required, "--output-dir", "o"])
    assert parsed.ball_stuck_retry == "off"


# --- a chunk run end to end ---------------------------------------------------------------------------------------

FRAMES, SIZE = 300, (320, 240)


def _write_video(path: Path) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, SIZE)
    for _ in range(FRAMES):
        writer.write(np.zeros((SIZE[1], SIZE[0], 3), dtype=np.uint8))
    writer.release()


def _chunk_setup(tmp_path: Path):
    weights = tmp_path / "ball.pth"
    weights.write_text("stub", encoding="utf-8")
    # The product setting, with a spot learned after 60 frames so a 300-frame clip can be stuck.
    config = json.loads(default_product_ball_track_config_path().read_text(encoding="utf-8"))
    config["static_spot_min_frames"] = 60
    config_path = tmp_path / "ball_config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    videos = {}
    for camera in ("left", "right"):
        videos[camera] = tmp_path / f"{camera}.avi"
        _write_video(videos[camera])
    game = [
        "--left-video",
        str(videos["left"]),
        "--right-video",
        str(videos["right"]),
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
        str(weights),
        "--ball-config",
        str(config_path),
    ]
    return game, videos


def _off_pitch_pixel(videos, game) -> tuple:
    """A pixel the still-lock rule's guard puts off the pitch, from the test calibration itself."""
    args = run_game_module.build_parser().parse_args(game + ["--output-dir", "unused"])
    from product_pipeline.calibrate_field import load_field_spec, solve_field_calibration

    calibration = solve_field_calibration(args.calibration_points, args.field_spec)
    _config, transforms = run_game_module.image_point_transforms_for(args)
    guard = retry_module.still_guard(
        videos["right"],
        np.asarray(calibration["right_camera"]["homography_img_to_field"], dtype=np.float64),
        load_field_spec(args.field_spec),
        transforms.get("right_camera"),
        STILL_LOCK_SETTINGS["static_spot_still_off_pitch_m"],
    )
    for y in range(4, SIZE[1], 8):
        for x in range(4, SIZE[0], 8):
            if not guard.contains(x, y):
                return float(x), float(y)
    pytest.fail("the test calibration puts the whole frame on the pitch")


def _fake_ball(calls, off_pitch, fail_retry=False):
    def fake(video_path, camera_id, *args, config=None, start_frame=0, end_frame=None, **kwargs):
        retry = float(config.static_spot_still_fraction) > 0.0
        calls.append((camera_id, retry))
        if retry and fail_retry:
            raise RuntimeError("retry blew up")
        frames = range(start_frame, end_frame)
        sits = camera_id == "right" and not retry
        return {
            "camera_id": camera_id,
            "fps": 30.0,
            "total_frames": len(frames),
            "frames": [
                {
                    **_frame(i, off_pitch if sits else (100.0 + (i % 50), 120.0)),
                    "camera_id": camera_id,
                    "ball_xy_m": [10.0, 10.0],
                    "bbox_xyxy": [0.0, 0.0, 4.0, 4.0],
                    "score": 0.9,
                    "source": "detection",
                    "mode": "visible",
                }
                for i in frames
            ],
            "stats": {},
            "static_spots": [],
        }

    return fake


def _run_chunk(tmp_path: Path, game, *extra) -> dict:
    out = tmp_path / "chunks" / "chunk_0"
    argv = ["chunk", "--chunk-index", "0", "--chunks", "1", *game, *extra, "--output-dir", str(out)]
    assert match_chunks_module.main(argv) == 0
    return json.loads((out / "chunk.json").read_text(encoding="utf-8"))


def test_a_chunk_retries_its_stuck_camera_and_the_merge_counts_it(tmp_path: Path, monkeypatch) -> None:
    game, videos = _chunk_setup(tmp_path)
    off_pitch = _off_pitch_pixel(videos, game)
    calls: list = []
    monkeypatch.setattr(match_chunks_module, "run_ball_tracking_single_camera", _fake_ball(calls, off_pitch))
    meta = _run_chunk(tmp_path, game, "--ball-stuck-retry", "on")
    assert sorted(calls) == [("left", False), ("right", False), ("right", True)]
    retry = meta["ball"]["stuck_retry"]
    assert retry["cameras"]["right"]["kept"] == "retry" and retry["cameras"]["left"]["kept"] == "first_pass"
    assert "ball_stuck_retry" in meta["timings_s"]
    out = tmp_path / "chunks" / "chunk_0"
    kept = json.loads((out / "ball_right.json").read_text(encoding="utf-8"))
    first = json.loads((out / "ball_right_first_pass.json").read_text(encoding="utf-8"))
    assert kept["frames"][0]["center_px"] != list(off_pitch) and first["frames"][0]["center_px"] == list(off_pitch)
    assert not (out / "ball_left_first_pass.json").exists()
    report = merge_chunks(tmp_path / "chunks", tmp_path / "bundle")
    assert report["ball_stuck_retry"]["right"]["retries_kept"] == 1
    assert report["ball_stuck_retry"]["left"]["slices_stuck"] == 0


def test_after_a_v3_first_pass_a_stuck_camera_is_retried_with_v2s_still_lock_rule(tmp_path: Path, monkeypatch) -> None:
    """On a ground with --ball-tracker v3 the retry judges V3's pass the same way and, for a stuck camera, runs the
    V2 still-lock pass it was tested with; the slice records which tracker made the first pass."""
    game, videos = _chunk_setup(tmp_path)
    off_pitch = _off_pitch_pixel(videos, game)
    proposer = tmp_path / "proposer.pt"
    proposer.write_text("stub", encoding="utf-8")
    calls: list = []
    v2_calls: list = []
    monkeypatch.setattr(match_chunks_module, "run_ball_tracking_v3_single_camera", _fake_ball(calls, off_pitch))
    monkeypatch.setattr(match_chunks_module, "run_ball_tracking_single_camera", _fake_ball(v2_calls, off_pitch))
    meta = _run_chunk(
        tmp_path, game, "--ball-tracker", "v3", "--ball-proposer", str(proposer), "--ball-stuck-retry", "on"
    )
    assert sorted(calls) == [("left", False), ("right", False)]  # V3: the first pass on both cameras
    assert v2_calls == [("right", True)]  # V2 with the still-lock rule: the stuck camera only
    assert meta["ball"]["tracker"] == "v3"
    assert meta["ball"]["stuck_retry"]["cameras"]["right"]["kept"] == "retry"


def test_a_chunk_does_not_retry_unless_switched_on(tmp_path: Path, monkeypatch) -> None:
    game, videos = _chunk_setup(tmp_path)
    calls: list = []
    monkeypatch.setattr(match_chunks_module, "run_ball_tracking_single_camera", _fake_ball(calls, (0.0, 0.0)))
    meta = _run_chunk(tmp_path, game)
    assert sorted(calls) == [("left", False), ("right", False)]
    assert meta["ball"]["stuck_retry"] is None and "ball_stuck_retry" not in meta["timings_s"]
    assert "ball_stuck_retry" not in merge_chunks(tmp_path / "chunks", tmp_path / "bundle")


def test_a_failing_retry_never_fails_the_chunk(tmp_path: Path, monkeypatch) -> None:
    game, videos = _chunk_setup(tmp_path)
    off_pitch = _off_pitch_pixel(videos, game)
    calls: list = []
    monkeypatch.setattr(
        match_chunks_module, "run_ball_tracking_single_camera", _fake_ball(calls, off_pitch, fail_retry=True)
    )
    meta = _run_chunk(tmp_path, game, "--ball-stuck-retry", "on")
    right = meta["ball"]["stuck_retry"]["cameras"]["right"]
    assert right["kept"] == "first_pass" and "retry blew up" in right["error"]
    kept = json.loads((tmp_path / "chunks" / "chunk_0" / "ball_right.json").read_text(encoding="utf-8"))
    assert kept["frames"][0]["center_px"] == list(off_pitch)


def test_a_failure_while_judging_never_fails_the_chunk(tmp_path: Path, monkeypatch) -> None:
    game, _videos = _chunk_setup(tmp_path)
    calls: list = []
    monkeypatch.setattr(match_chunks_module, "run_ball_tracking_single_camera", _fake_ball(calls, (0.0, 0.0)))

    def broken_guard(*args, **kwargs):
        raise OSError("video went away")

    monkeypatch.setattr(retry_module, "still_guard", broken_guard)
    meta = _run_chunk(tmp_path, game, "--ball-stuck-retry", "on")
    assert "video went away" in meta["ball"]["stuck_retry"]["error"]
    assert sorted(calls) == [("left", False), ("right", False)]
    assert merge_chunks(tmp_path / "chunks", tmp_path / "bundle")["ball_stuck_retry"]["chunks_failed"] == 1


def test_switching_it_on_without_a_ball_pass_is_refused(tmp_path: Path) -> None:
    game, _videos = _chunk_setup(tmp_path)
    no_ball = game[: game.index("--ball-weights")]
    with pytest.raises(ValueError, match="needs --ball-weights"):
        run_game_module.main([*no_ball, "--ball-stuck-retry", "on", "--output-dir", str(tmp_path / "refused")])


# --- the confirmation harness (research/stuck_retry_replay.py) ----------------------------------------------------


def test_the_replay_retries_saved_slices_and_assembles_a_finishable_run(tmp_path: Path, monkeypatch) -> None:
    import product_pipeline.ball_tracking as ball_tracking_module
    from product_pipeline.research import stuck_retry_replay

    game, videos = _chunk_setup(tmp_path)
    off_pitch = _off_pitch_pixel(videos, game)
    calls: list = []
    fake = _fake_ball(calls, off_pitch)
    # A saved live run: one slice whose right camera sat on the spot, tracked with the retry off.
    monkeypatch.setattr(match_chunks_module, "run_ball_tracking_single_camera", fake)
    _run_chunk(tmp_path, game)
    run = tmp_path / "run"
    (run / "inputs").mkdir(parents=True)
    (tmp_path / "chunks").rename(run / "slices")
    for name, source in (
        ("left.mp4", videos["left"]),
        ("right.mp4", videos["right"]),
        ("calibration_points.yaml", ROOT / "samples" / "tiny_calibration_points.yaml"),
        ("field_spec.yaml", ROOT / "calibration" / "field_template.yaml"),
    ):
        (run / "inputs" / name).symlink_to(source)
    (run / "state.json").write_text(json.dumps({"finish_job": {"settings": {}}}), encoding="utf-8")

    weights = tmp_path / "ball.pth"
    monkeypatch.setattr(ball_tracking_module, "run_ball_tracking_single_camera", fake)
    monkeypatch.setattr(ball_tracking_module, "make_ball_detector", lambda *args, **kwargs: object())
    calls.clear()
    out = tmp_path / "retried"
    argv = ["retry", "--run", str(run), "--out", str(out), "--ball-weights", str(weights)]
    argv += ["--compute-profile", "standard", "--ball-config", game[game.index("--ball-config") + 1]]
    assert stuck_retry_replay.main(argv) == 0
    assert calls == [("right", True)]
    assert stuck_retry_replay.main(argv) == 0 and calls == [("right", True)]  # done chunks are not run again
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["summary"]["right"]["retries_kept"] == 1

    work = tmp_path / "work"
    assert stuck_retry_replay.main(["assemble", "--run", str(run), "--retried", str(out), "--work", str(work)]) == 0
    chunk = work / "slices" / "chunk_0"
    assert (chunk / "detections_left.json").is_symlink() and not (chunk / "ball_right.json").is_symlink()
    meta = json.loads((chunk / "chunk.json").read_text(encoding="utf-8"))
    assert meta["ball"]["stuck_retry"]["cameras"]["right"]["kept"] == "retry"
    assert merge_chunks(work / "slices", tmp_path / "bundle")["ball_stuck_retry"]["right"]["retries_kept"] == 1
    with pytest.raises(FileExistsError):
        stuck_retry_replay.assemble(run, out, work)
