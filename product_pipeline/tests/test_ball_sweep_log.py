"""The ball tracker's opt-in search log only records: on or off, the tracker decides the same."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from product_pipeline.ball_track_manager_v2 import BallTrackConfig, BallTrackManagerV2, RoiDetection
from product_pipeline.ball_tracking import run_ball_tracking_single_camera
from product_pipeline.calibrate_field import load_field_spec

# The production config's search settings (4x8 / exit gate / static spots), scaled to a 300 x 200 frame.
CONFIG = BallTrackConfig(
    global_reacquire_starts_new_track=False,
    max_prediction_gap=4,
    max_possession_gap=5,
    full_frame_fallback_enabled=True,
    full_frame_cold_start_interval=5,
    full_frame_reacquire_after_misses=1,
    full_frame_tile_rows=2,
    full_frame_tile_cols=2,
    full_frame_tile_upscale=1.0,
    full_frame_score_min=0.32,
    tile_rows=2,
    tile_cols=3,
    global_tile_upscale=1.0,
    local_roi_upscale=1.0,
    local_roi_half_w_px=40.0,
    local_roi_half_h_px=30.0,
    exit_gate_enabled=True,
    static_spot_memory_enabled=True,
    static_spot_survey_interval=5,
    static_spot_min_frames=20,
    static_spot_min_hits=3,
    static_spot_require_competitor=False,
    static_spot_retroactive_drop=True,
)


def _objects(frame_index: int):
    """A disc that never moves, a ball that is lost for a while and comes back elsewhere, and later
    an object below the global sweeps' region that only the full-frame searches see."""
    objects = [(60.0, 40.0, 0.5)]
    if 10 <= frame_index < 40:
        objects.append((80.0 + 4.0 * (frame_index - 10), 100.0, 0.7))
    if 52 <= frame_index < 80:
        objects.append((240.0 - 3.0 * (frame_index - 52), 70.0, 0.7))
    if 90 <= frame_index < 104:
        objects.append((150.0, 185.0, 0.6))
    return objects


class _ScriptedDetector:
    def __init__(self) -> None:
        self.frame_index = 0
        self.calls = 0

    def detect(self, frame_bgr, roi_xyxy, upscale, raw_threshold):
        self.calls += 1
        x0, y0, x1, y1 = [float(v) for v in roi_xyxy]
        return [
            RoiDetection(bbox_xyxy=np.asarray([cx - 4, cy - 4, cx + 4, cy + 4], np.float32), score=score)
            for cx, cy, score in _objects(self.frame_index)
            if x0 <= cx <= x1 and y0 <= cy <= y1
        ]


def _jsonable(value):
    return json.loads(json.dumps(value, default=lambda v: np.asarray(v).tolist(), sort_keys=True))


def _track(log_sweeps: bool):
    detector = _ScriptedDetector()
    manager = BallTrackManagerV2(detector, frame_width=300, frame_height=200, config=CONFIG, log_sweeps=log_sweeps)
    frame = np.zeros((200, 300, 3), np.uint8)
    steps = []
    for frame_index in range(120):
        detector.frame_index = frame_index
        observation, debug = manager.step(frame, frame_index)
        steps.append(_jsonable({"observation": None if observation is None else observation.to_dict(), **debug}))
    outputs = _jsonable({"steps": steps, "stats": manager.stats, "spots": manager.static_spot_history})
    return outputs, manager, detector


def test_the_search_log_changes_no_decision_and_is_off_by_default() -> None:
    off, off_manager, off_detector = _track(log_sweeps=False)
    on, on_manager, on_detector = _track(log_sweeps=True)
    assert on == off
    assert on_detector.calls == off_detector.calls
    assert off_manager.sweep_log is None
    assert BallTrackManagerV2(_ScriptedDetector(), 300, 200, CONFIG).sweep_log is None


def test_the_search_log_accounts_for_every_model_call_and_every_ball_taken() -> None:
    outputs, manager, detector = _track(log_sweeps=True)
    log = manager.sweep_log
    # tile by tile, each searched tile (or local ROI) is one detector call
    assert sum(record["tiles"] for record in log) == detector.calls
    triggers = Counter(record["trigger"] for record in log)
    for trigger in ("local", "idle_global", "held_lost_global", "held_full_frame", "cold_start_full_frame", "survey"):
        assert triggers[trigger] > 0, trigger
    assert triggers["pending_local"] > 0  # a full-frame candidate on probation, confirmed by a local search
    taken = [record["frame"] for record in log if record["outcome"] == "ball"]
    detected = [
        frame_index
        for frame_index, step in enumerate(outputs["steps"])
        if step["observation"] is not None and step["observation"]["source"] == "detection"
    ]
    assert taken == detected
    assert {record["outcome"] for record in log if record["trigger"] == "survey"} == {"none"}
    assert all(record["frame"] <= later["frame"] for record, later in zip(log, log[1:]))
    assert sum(record["new_static_spots"] for record in log) == manager.stats["static_spots_created"] > 0


def _write_video(path: Path) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (300, 200))
    for frame_index in range(60):
        image = np.zeros((200, 300, 3), np.uint8)
        for cx, cy, _score in _objects(frame_index):
            cv2.rectangle(image, (int(cx) - 3, int(cy) - 3), (int(cx) + 3, int(cy) + 3), (255, 255, 255), -1)
        writer.write(image)
    writer.release()


class _BrightSpotDetector:
    """Finds the white squares inside the ROI: the frame, not a frame counter, decides."""

    def detect(self, frame_bgr, roi_xyxy, upscale, raw_threshold):
        x0, y0, x1, y1 = [int(v) for v in roi_xyxy]
        gray = cv2.cvtColor(frame_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        count, _labels, boxes, _centres = cv2.connectedComponentsWithStats((gray > 128).astype(np.uint8))
        return [
            RoiDetection(bbox_xyxy=np.asarray([x0 + x, y0 + y, x0 + x + w, y0 + y + h], np.float32), score=0.7)
            for x, y, w, h, _area in boxes[1:count]
        ]


def test_the_ball_runner_returns_the_same_result_without_the_log(tmp_path: Path) -> None:
    video = tmp_path / "cam.avi"
    _write_video(video)
    field_spec = load_field_spec(Path(__file__).resolve().parents[1] / "calibration" / "field_template.yaml")
    results = {
        log_sweeps: run_ball_tracking_single_camera(
            video_path=video,
            camera_id="left",
            weights_path=Path("unused.pth"),
            model_name="rfdetr-base",
            homography_img_to_field=np.eye(3),
            field_spec=field_spec,
            config=CONFIG,
            detector=_BrightSpotDetector(),
            log_sweeps=log_sweeps,
        )
        for log_sweeps in (False, True)
    }
    assert "sweep_log" not in results[False]
    log = results[True].pop("sweep_log")
    assert json.dumps(results[True], sort_keys=True) == json.dumps(results[False], sort_keys=True)
    assert log and {record["camera"] for record in log} == {"left"}
    assert any(frame["ball_detected"] for frame in results[False]["frames"])
