"""The GPU compute profile changes how models run, not what the pipeline decides."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import supervision as sv
import torch
from product_pipeline.ball_track_manager_v2 import BallTrackConfig, BallTrackManagerV2, RoiDetection
from product_pipeline.compute_profile import ComputeProfile, resolve_compute_profile
from product_pipeline.detect_track import VideoDetectorTracker


def test_standard_profile_is_the_validated_default() -> None:
    assert resolve_compute_profile(None) == ComputeProfile()
    assert resolve_compute_profile("standard") == ComputeProfile(
        name="standard",
        player_batch_frames=1,
        batch_ball_tiles=False,
        ball_tile_batch=1,
        gpu_inference=False,
        half_precision=False,
        featurizer_device="cpu",
    )


def test_gpu_profile_needs_cuda(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="needs an NVIDIA GPU"):
        resolve_compute_profile("gpu")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    profile = resolve_compute_profile("gpu")
    assert (profile.player_batch_frames, profile.batch_ball_tiles, profile.ball_tile_batch) == (8, True, 32)
    assert profile.gpu_inference is True
    assert profile.half_precision is True
    assert profile.featurizer_device == "cuda"
    with pytest.raises(ValueError, match="must be one of"):
        resolve_compute_profile("tpu")


class _SceneDetector:
    """A ball and a decoy whose detections depend only on the searched ROI; counts model calls."""

    def __init__(self) -> None:
        self.frame_index = 0
        self.calls = 0

    def _objects(self):
        x = 40.0 + (self.frame_index * 3) % 220
        return [(x, 120.0, 0.7), (250.0, 30.0, 0.5)]

    def _detect(self, roi_xyxy):
        x0, y0, x1, y1 = [float(v) for v in roi_xyxy]
        return [
            RoiDetection(bbox_xyxy=np.asarray([cx - 4, cy - 4, cx + 4, cy + 4], np.float32), score=score)
            for cx, cy, score in self._objects()
            if x0 <= cx <= x1 and y0 <= cy <= y1
        ]

    def detect(self, frame_bgr, roi_xyxy, upscale, raw_threshold):
        self.calls += 1
        return self._detect(roi_xyxy)

    def detect_batch(self, frame_bgr, rois_xyxy, upscale, raw_threshold):
        self.calls += 1
        return [self._detect(roi) for roi in rois_xyxy]


def _run_ball(batch_tiles: bool):
    detector = _SceneDetector()
    config = BallTrackConfig(
        base_roi_x0=0.0,
        base_roi_y0=0.0,
        base_roi_x1=1.0,
        base_roi_y1=1.0,
        tile_rows=2,
        tile_cols=3,
        global_tile_upscale=1.0,
        local_roi_upscale=1.0,
        global_sweep_interval=1,
        full_frame_fallback_enabled=True,
        full_frame_tile_rows=2,
        full_frame_tile_cols=2,
        static_spot_memory_enabled=True,
        static_spot_survey_interval=5,
    )
    manager = BallTrackManagerV2(detector, frame_width=300, frame_height=200, config=config, batch_tiles=batch_tiles)
    frame = np.zeros((200, 300, 3), np.uint8)
    centres = []
    for frame_index in range(60):
        detector.frame_index = frame_index
        obs, _ = manager.step(frame, frame_index)
        centres.append(None if obs is None else tuple(round(float(v), 3) for v in obs.center_xy))
    return centres, manager.stats, detector.calls


def test_batched_ball_tiles_track_exactly_like_tile_by_tile() -> None:
    tile_by_tile, stats_a, calls_a = _run_ball(batch_tiles=False)
    batched, stats_b, calls_b = _run_ball(batch_tiles=True)
    assert batched == tile_by_tile
    assert stats_b == stats_a
    assert calls_b < calls_a


def _write_video(path: Path, frames: int = 11) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (64, 48))
    for index in range(frames):
        image = np.full((48, 64, 3), 10, np.uint8)
        x = 4 + index * 4
        cv2.rectangle(image, (x, 10), (x + 8, 30), (255, 255, 255), -1)
        writer.write(image)
    writer.release()


class _FakePlayerModel:
    """Finds the bright box in each frame; accepts one image or a list, like RF-DETR's predict."""

    def __init__(self) -> None:
        self.calls = 0

    @staticmethod
    def _one(image_rgb: np.ndarray) -> sv.Detections:
        ys, xs = np.nonzero(image_rgb[:, :, 0] > 128)
        if xs.size == 0:
            return sv.Detections.empty()
        box = np.asarray([[xs.min(), ys.min(), xs.max(), ys.max()]], np.float32)
        return sv.Detections(xyxy=box, confidence=np.asarray([0.9], np.float32), class_id=np.asarray([1]))

    def predict(self, images, threshold):
        self.calls += 1
        if isinstance(images, list):
            out = [self._one(image) for image in images]
            return out if len(out) > 1 else out[0]
        return self._one(images)


def _player_tracker(batch_frames: int) -> VideoDetectorTracker:
    tracker = VideoDetectorTracker(
        model_name="rfdetr-base",
        detection_threshold=0.3,
        class_filter=["person"],
        tracker_activation_threshold=0.5,
        tracker_high_conf_threshold=0.6,
        tracker_lost_buffer=30,
        detection_mode="mock",
        batch_frames=batch_frames,
    )
    tracker.detection_mode = "model"
    tracker._model = _FakePlayerModel()
    tracker._sv = sv
    tracker._coco_classes = {1: "person"}
    tracker._class_ids = [1]
    return tracker


def _renumbered(frames):
    """Track ids in order of first appearance: the tracker library numbers tracks process-wide."""
    first_seen: dict = {}
    out = []
    for frame in frames:
        tracks = []
        for track in frame["tracks"]:
            track = dict(track)
            track["local_track_id"] = first_seen.setdefault(track["local_track_id"], len(first_seen))
            tracks.append(track)
        out.append({**frame, "tracks": tracks})
    return out


def test_batched_player_frames_track_exactly_like_frame_by_frame(tmp_path: Path) -> None:
    video = tmp_path / "clip.avi"
    _write_video(video)
    per_frame, batched = _player_tracker(1), _player_tracker(4)
    a = per_frame.process_video(video, "left")
    b = batched.process_video(video, "left")
    assert len(a["frames"]) == len(b["frames"]) == 11
    assert _renumbered(a["frames"]) == _renumbered(b["frames"])
    assert any(frame["tracks"] for frame in a["frames"])
    assert batched._model.calls == 3 and per_frame._model.calls == 11


class _RecordingRfdetr:
    """Stands in for a traced RF-DETR: records batch sizes, finds the bright pixel in each crop."""

    def __init__(self) -> None:
        self.batch_sizes = []

    def predict(self, images, threshold):
        images = images if isinstance(images, list) else [images]
        self.batch_sizes.append(len(images))
        out = []
        for image in images:
            ys, xs = np.nonzero(image[:, :, 0] > 128)
            box = np.asarray([[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]], np.float32)
            out.append(sv.Detections(xyxy=box, confidence=np.asarray([0.8], np.float32), class_id=np.asarray([0])))
        return out if len(out) > 1 else out[0]


def test_detect_batch_pads_short_batches_and_maps_results_back() -> None:
    from product_pipeline.ball_track_manager_v2 import RFDETRRoiBallDetector

    detector = RFDETRRoiBallDetector.__new__(RFDETRRoiBallDetector)
    detector._sv, detector._on_gpu = sv, False
    detector._model, detector._batch_model, detector._batch_size = _RecordingRfdetr(), _RecordingRfdetr(), 4
    frame = np.zeros((100, 600, 3), np.uint8)
    rois = []
    for i in range(6):  # six tiles, each with one bright pixel at a known place
        frame[50, i * 100 + 20 + i, 2] = 255
        rois.append(np.asarray([i * 100, 0, i * 100 + 100, 100], np.float32))
    results = detector.detect_batch(frame, rois, upscale=1.0, raw_threshold=0.1)
    assert detector._batch_model.batch_sizes == [4, 4]  # 4 + 2 padded to the traced size
    assert [round(float(r[0].bbox_xyxy[0])) for r in results] == [i * 100 + 20 + i for i in range(6)]
    assert detector._model.batch_sizes == []
