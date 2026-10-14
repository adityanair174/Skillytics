"""The GPU compute profile changes how models run, not what the pipeline decides."""

from __future__ import annotations

import threading
import time
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import pytest
import supervision as sv
import torch
from product_pipeline.ball_track_manager_v2 import (
    BallTrackConfig,
    BallTrackManagerV2,
    RFDETRRoiBallDetector,
    RoiDetection,
)
from product_pipeline.ball_tracking import run_ball_tracking_single_camera
from product_pipeline.calibrate_field import load_field_spec
from product_pipeline.compute_profile import ComputeProfile, resolve_compute_profile
from product_pipeline.detect_track import VideoDetectorTracker, renumber_tracks_in_camera_order
from product_pipeline.parallel_cameras import run_cameras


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
        parallel_cameras=False,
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
    assert profile.parallel_cameras is True
    assert profile.ball_engine == "torchscript"
    tensorrt = resolve_compute_profile("gpu-tensorrt")
    assert tensorrt.ball_engine == "tensorrt" and tensorrt.name == "gpu-tensorrt"
    assert {**tensorrt.to_dict(), "name": "gpu", "ball_engine": "torchscript"} == profile.to_dict()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="gpu-tensorrt needs an NVIDIA GPU"):
        resolve_compute_profile("gpu-tensorrt")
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


def _player_tracker(batch_frames: int, model=None) -> VideoDetectorTracker:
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
    tracker._model = model or _FakePlayerModel()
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
    detector = RFDETRRoiBallDetector.__new__(RFDETRRoiBallDetector)
    detector._sv, detector._on_gpu, detector._predict_lock = sv, False, threading.Lock()
    detector._model, detector._batch_model, detector._batch_size = _RecordingRfdetr(), _RecordingRfdetr(), 4
    detector._tile_models = {}
    frame = np.zeros((100, 600, 3), np.uint8)
    rois = []
    for i in range(6):  # six tiles, each with one bright pixel at a known place
        frame[50, i * 100 + 20 + i, 2] = 255
        rois.append(np.asarray([i * 100, 0, i * 100 + 100, 100], np.float32))
    results = detector.detect_batch(frame, rois, upscale=1.0, raw_threshold=0.1)
    assert detector._batch_model.batch_sizes == [4, 4]  # 4 + 2 padded to the traced size
    assert [round(float(r[0].bbox_xyxy[0])) for r in results] == [i * 100 + 20 + i for i in range(6)]
    assert detector._model.batch_sizes == []


class _TinyDetr(torch.nn.Module):
    """A small fixed network with the forward of an exported RF-DETR: (boxes, logits) per query."""

    def __init__(self, queries: int = 12, classes: int = 2) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.queries, self.classes = queries, classes
        self.conv = torch.nn.Conv2d(3, 8, kernel_size=8, stride=8)
        self.head = torch.nn.Linear(8 * 4 * 4, queries * (4 + classes))

    def forward(self, x):
        features = torch.nn.functional.adaptive_avg_pool2d(self.conv(x), 4).flatten(1)
        out = self.head(features).view(x.shape[0], self.queries, 4 + self.classes)
        return out[..., :4].sigmoid(), out[..., 4:]


def _rfdetr_on_tiny_net(batch_size: int):
    """rfdetr's own RFDETRBase, `predict` included, around the tiny network as its optimised trace."""
    from types import SimpleNamespace

    from rfdetr.detr import RFDETRBase
    from rfdetr.models.lwdetr import PostProcess

    model = RFDETRBase.__new__(RFDETRBase)
    model.model = SimpleNamespace(
        device=torch.device("cpu"), resolution=64, inference_model=_TinyDetr().eval(), postprocess=PostProcess(10)
    )
    model._is_optimized_for_inference = model._has_warned_about_not_being_optimized_for_inference = True
    model._optimized_has_been_compiled, model._optimized_batch_size = True, batch_size
    model._optimized_resolution, model._optimized_dtype = 64, torch.float32
    return model


def test_gpu_path_finds_what_rfdetr_predict_finds_without_its_waits_per_image() -> None:
    """`_model_input` and `_gpu_predict` (here on the CPU) against the conversion they replace and
    rfdetr's own `predict`: the same tensors, then the same boxes and scores, image by image."""
    rng = np.random.default_rng(0)
    crops = [rng.integers(0, 256, (h, w, 3), dtype=np.uint8) for h, w in [(48, 80), (64, 64), (70, 52)]]
    model = _rfdetr_on_tiny_net(batch_size=4)
    detector = RFDETRRoiBallDetector.__new__(RFDETRRoiBallDetector)
    detector._model, detector._on_gpu, detector._predict_lock = model, True, threading.Lock()
    detector._engines = {}
    detector._use_device("cpu")
    images = [detector._model_input(crop) for crop in crops]
    before = [torch.from_numpy(crop[:, :, ::-1].copy()).permute(2, 0, 1).float().div_(255.0) for crop in crops]
    for image, old in zip(images, before):
        assert torch.equal(image, old) and image.stride() == old.stride()

    ours = detector._gpu_predict(model, images + [images[-1]], threshold=0.55)  # padded to the traced size
    theirs = model.predict(before + [before[-1]], threshold=0.55)
    assert len(ours) == len(theirs) == 4
    for (xyxy, scores), detections in zip(ours, theirs):
        np.testing.assert_array_equal(xyxy, detections.xyxy)
        np.testing.assert_array_equal(scores, detections.confidence)
    kept = [len(scores) for _, scores in ours]
    assert 0 < sum(kept) < 4 * 10  # the threshold kept some of the top 10 and dropped some


def test_gpu_predict_runs_a_tensorrt_engine_in_place_of_the_trace_for_its_batch_size() -> None:
    rng = np.random.default_rng(1)
    crops = [rng.integers(0, 256, (56, 72, 3), dtype=np.uint8) for _ in range(4)]
    model = _rfdetr_on_tiny_net(batch_size=4)
    detector = RFDETRRoiBallDetector.__new__(RFDETRRoiBallDetector)
    detector._model, detector._on_gpu, detector._predict_lock = model, True, threading.Lock()
    detector._use_device("cpu")
    images = [detector._model_input(crop) for crop in crops]
    detector._engines = {}
    with_trace = detector._gpu_predict(model, images, threshold=0.55)
    seen = []

    def engine(batch):  # stands in for TensorRT: the same network, full-precision input
        seen.append((tuple(batch.shape), batch.dtype, batch.is_contiguous()))
        return model.model.inference_model(batch)

    detector._engines = {4: engine}
    with_engine = detector._gpu_predict(model, images, threshold=0.55)
    assert seen == [((4, 3, 64, 64), torch.float32, True)]
    for (a_xyxy, a_scores), (b_xyxy, b_scores) in zip(with_trace, with_engine):
        np.testing.assert_array_equal(a_xyxy, b_xyxy)
        np.testing.assert_array_equal(a_scores, b_scores)
    detector._gpu_predict(model, images[:1], threshold=0.55)  # no engine for batch 1: the trace
    assert len(seen) == 1


def test_detect_and_detect_batch_on_the_gpu_path_use_the_smallest_trace_and_map_results_back() -> None:
    detector = RFDETRRoiBallDetector.__new__(RFDETRRoiBallDetector)
    detector._sv, detector._on_gpu, detector._predict_lock, detector._device = sv, True, threading.Lock(), "cpu"
    detector._model, detector._batch_model, detector._batch_size = "roi trace", "trace 4", 4
    detector._tile_models = {2: "trace 2", 4: "trace 4"}
    calls = []

    def bright_red_pixel(model, images, threshold):  # images are RGB CHW tensors in [0, 1]
        calls.append((model, len(images)))
        found = []
        for image in images:
            ys, xs = np.nonzero(image[0].numpy() > 0.5)
            box = np.asarray([[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]], np.float32)
            found.append((box, np.asarray([0.8], np.float32)))
        return found

    detector._gpu_predict = bright_red_pixel
    frame = np.zeros((100, 600, 3), np.uint8)
    rois = []
    for i in range(6):
        frame[50, i * 100 + 20 + i, 2] = 255  # red in BGR
        rois.append(np.asarray([i * 100, 0, i * 100 + 100, 100], np.float32))
    results = detector.detect_batch(frame, rois, upscale=1.0, raw_threshold=0.1)
    assert calls == [("trace 4", 4), ("trace 2", 2)]  # 6 tiles: 4, then 2 in the smaller trace
    assert [round(float(r[0].bbox_xyxy[0])) for r in results] == [i * 100 + 20 + i for i in range(6)]
    calls.clear()
    results = detector.detect_batch(frame, rois[:3], upscale=1.0, raw_threshold=0.1)
    assert calls == [("trace 4", 4)]  # 3 tiles, padded to the smallest trace that holds them
    assert [round(float(r[0].bbox_xyxy[0])) for r in results] == [i * 100 + 20 + i for i in range(3)]
    single = detector.detect(frame, rois[3], upscale=2.0, raw_threshold=0.1)
    assert calls[-1] == ("roi trace", 1) and round(float(single[0].bbox_xyxy[0])) == 323


def test_run_cameras_runs_the_jobs_at_once_and_keeps_camera_order() -> None:
    both_running = threading.Barrier(2, timeout=10)

    def job(camera: str) -> str:
        both_running.wait()  # passes only when the other camera's job runs at the same time
        return camera

    assert run_cameras([partial(job, "left"), partial(job, "right")], parallel=True) == ["left", "right"]
    assert run_cameras([lambda: "left", lambda: "right"], parallel=False) == ["left", "right"]


def test_renumbering_gives_the_ids_of_one_camera_after_the_other() -> None:
    def payload(ids_by_frame):
        return {"frames": [{"tracks": [{"local_track_id": i} for i in ids]} for ids in ids_by_frame]}

    # Both cameras drew from the shared counter, starting at 7: left got 7, 10, 11 and right 8, 9, 12.
    left = payload([[7, -1], [7, 10], [11]])
    right = payload([[8], [9, 8], [-1, 12]])
    renumber_tracks_in_camera_order([left, right])
    assert left == payload([[7, -1], [7, 8], [9]])
    assert right == payload([[10], [11, 10], [-1, 12]])


class _ExclusiveCalls:
    """Counts model calls and any two that overlap in time; each call waits a little, so the other
    camera's thread runs meanwhile."""

    def __init__(self) -> None:
        self.calls = 0
        self.overlaps = 0
        self._inside = 0
        self._guard = threading.Lock()

    def predict(self, images, threshold):
        with self._guard:
            self._inside += 1
            self.calls += 1
            self.overlaps += self._inside > 1
        time.sleep(0.002)
        if isinstance(images, list):
            out = [self._one(image) for image in images]
            result = out if len(out) > 1 else out[0]
        else:
            result = self._one(images)
        with self._guard:
            self._inside -= 1
        return result


class _ExclusiveBoxModel(_ExclusiveCalls):
    """Finds every bright box in a frame."""

    @staticmethod
    def _one(image_rgb: np.ndarray) -> sv.Detections:
        count, _, stats, _ = cv2.connectedComponentsWithStats((image_rgb[:, :, 0] > 128).astype(np.uint8))
        boxes = [[x, y, x + w - 1, y + h - 1] for x, y, w, h, _ in stats[1:count]]
        if not boxes:
            return sv.Detections.empty()
        n = len(boxes)
        return sv.Detections(
            xyxy=np.asarray(boxes, np.float32),
            confidence=np.full(n, 0.9, np.float32),
            class_id=np.ones(n, int),
        )


class _ExclusiveSpotModel(_ExclusiveCalls):
    """Finds the brightest spot of a crop, scored by its brightness."""

    @staticmethod
    def _one(image_rgb: np.ndarray) -> sv.Detections:
        bright = image_rgb.max(axis=2)
        y, x = np.unravel_index(int(np.argmax(bright)), bright.shape)
        return sv.Detections(
            xyxy=np.asarray([[x - 3, y - 3, x + 4, y + 4]], np.float32),
            confidence=np.asarray([float(bright[y, x]) / 255.0], np.float32),
            class_id=np.asarray([0]),
        )


def _write_boxes_video(path: Path, boxes, frames: int = 14, size=(96, 64)) -> None:
    """Bright boxes (x, y, first frame, w, h), each moving right 3 px a frame from its first frame."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, size)
    for index in range(frames):
        image = np.full((size[1], size[0], 3), 10, np.uint8)
        for x, y, first, w, h in boxes:
            if index >= first:
                x0 = x + 3 * (index - first)
                cv2.rectangle(image, (x0, y), (x0 + w, y + h), (255, 255, 255), -1)
        writer.write(image)
    writer.release()


def test_players_tracked_at_once_match_one_camera_after_the_other(tmp_path: Path) -> None:
    from trackers import ByteTrackTracker

    left, right = tmp_path / "left.avi", tmp_path / "right.avi"
    _write_boxes_video(left, [(4, 4, 0, 6, 14), (4, 40, 6, 6, 14)])
    _write_boxes_video(right, [(4, 4, 0, 6, 14), (4, 24, 0, 6, 10), (40, 44, 4, 6, 14)])
    videos = [(left, "left"), (right, "right")]
    payloads = {}
    for parallel in (False, True):
        ByteTrackTracker().reset()  # zeroes the library's process-wide track counter
        tracker = _player_tracker(4, model=_ExclusiveBoxModel())
        payloads[parallel] = tracker.process_videos(videos, parallel=parallel)
        assert tracker._model.overlaps == 0
    assert payloads[True] == payloads[False]
    left_ids, right_ids = (
        sorted({t["local_track_id"] for f in p["frames"] for t in f["tracks"]} - {-1}) for p in payloads[False]
    )
    assert left_ids == [0, 1] and right_ids == [2, 3, 4]


def _ball_detector_on_fake_model() -> RFDETRRoiBallDetector:
    detector = RFDETRRoiBallDetector.__new__(RFDETRRoiBallDetector)
    detector._sv, detector._on_gpu, detector._predict_lock = sv, False, threading.Lock()
    detector._model, detector._batch_model, detector._batch_size = _ExclusiveSpotModel(), None, 1
    detector._tile_models = {}
    return detector


def test_ball_tracked_at_once_with_one_detector_matches_one_camera_after_the_other(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    field_spec = load_field_spec(root / "calibration" / "field_template.yaml")
    left, right = tmp_path / "left.avi", tmp_path / "right.avi"
    _write_boxes_video(left, [(20, 100, 0, 7, 7)], frames=20, size=(320, 240))
    _write_boxes_video(right, [(200, 60, 3, 7, 7)], frames=20, size=(320, 240))

    def track(video: Path, camera_id: str, detector: RFDETRRoiBallDetector):
        return partial(
            run_ball_tracking_single_camera,
            video_path=video,
            camera_id=camera_id,
            weights_path=Path("unused.pth"),
            model_name="rfdetr-base",
            homography_img_to_field=np.eye(3),
            field_spec=field_spec,
            config=BallTrackConfig(),
            compute_profile=ComputeProfile(),
            detector=detector,
        )

    one_after_the_other = run_cameras(
        [
            track(left, "left", _ball_detector_on_fake_model()),
            track(right, "right", _ball_detector_on_fake_model()),
        ],
        parallel=False,
    )
    shared = _ball_detector_on_fake_model()
    at_once = run_cameras([track(left, "left", shared), track(right, "right", shared)], parallel=True)
    assert at_once == one_after_the_other
    assert shared._model.overlaps == 0 and shared._model.calls > 40
    assert all(any(f["ball_detected"] for f in result["frames"]) for result in at_once)
