"""The ball proposer: its network and runtime, and the tracker's opt-in proposal mode."""

from __future__ import annotations

import dataclasses
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from product_pipeline.ball_proposer import (
    STRIDE,
    BallProposer,
    BallProposerReference,
    Proposal,
    build_network,
    export_torchscript,
    peaks,
    stack_input,
    stack_input_tensor,
    to_working,
    to_working_bgr,
    working_size,
)
from product_pipeline.ball_track_manager_v2 import BallTrackConfig, BallTrackManagerV2, RoiDetection
from test_ball_sweep_log import CONFIG, _jsonable, _objects, _ScriptedDetector, _track

torch = pytest.importorskip("torch")


def test_the_working_frame_is_960_wide_at_every_recording_format() -> None:
    assert working_size(1920, 1080) == (960, 544, 0.5)
    assert working_size(2304, 1296)[:2] == (960, 544)
    assert working_size(4056, 3040)[:2] == (960, 720)


def test_peaks_are_local_maxima_above_the_floor_and_apart() -> None:
    hm = np.zeros((40, 60), np.float32)
    hm[10, 10], hm[10, 12], hm[30, 50], hm[5, 55] = 0.9, 0.8, 0.6, 0.01
    assert peaks(hm, 4, 0.05, 0.0) == [
        (10.0, 10.0, pytest.approx(0.9)),
        (12.0, 10.0, pytest.approx(0.8)),
        (50.0, 30.0, pytest.approx(0.6)),
    ]
    assert peaks(hm, 4, 0.05, 5.0) == [(10.0, 10.0, pytest.approx(0.9)), (50.0, 30.0, pytest.approx(0.6))]
    assert peaks(hm, 1, 0.05, 5.0) == [(10.0, 10.0, pytest.approx(0.9))]
    assert peaks(hm, 4, 0.95, 5.0) == []


def _checkpoint(tmp_path: Path) -> Path:
    torch.manual_seed(0)
    net = build_network(8)
    path = tmp_path / "proposer.pth"
    torch.save({"state_dict": net.state_dict(), "width": 8}, path)
    return path


def test_the_proposer_needs_three_frames_and_restarts_after_a_jump(tmp_path: Path) -> None:
    proposer = BallProposer(_checkpoint(tmp_path), 320, 180, device="cpu")
    frame = np.zeros((180, 320, 3), np.uint8)
    proposer.push(frame, 0)
    proposer.push(frame, 1)
    assert proposer.propose(4, 0.0) is None
    proposer.push(frame, 2)
    found = proposer.propose(4, 0.0)
    assert found is not None and 1 <= len(found) <= 4
    assert all(0 <= p.x_px <= 320 and 0 <= p.y_px <= 180 for p in found)
    assert proposer.calls == 1
    proposer.propose(2, 0.0)  # same frame: the heatmap is not computed again
    assert proposer.calls == 1
    proposer.push(frame, 10)  # a jump: the motion history starts again
    assert proposer.propose(4, 0.0) is None


def test_the_torchscript_export_gives_the_checkpoints_heatmap(tmp_path: Path) -> None:
    checkpoint = _checkpoint(tmp_path)
    script = export_torchscript(checkpoint, tmp_path / "proposer.pt", height=96, width=160)  # any size traces
    frames = [np.random.default_rng(i).integers(0, 255, (90, 160, 3), dtype=np.uint8) for i in range(3)]
    heatmaps = []
    for weights in (checkpoint, script):
        proposer = BallProposer(weights, 160, 90, device="cpu")
        for i, frame in enumerate(frames):
            proposer.push(frame, i)
        heatmaps.append(proposer.heatmap())
    assert heatmaps[0].shape == (544 // STRIDE, 960 // STRIDE)  # a 160-px frame is seen 960 px wide
    np.testing.assert_allclose(heatmaps[0], heatmaps[1], atol=1e-5)


def test_the_input_built_on_the_device_is_the_cpu_input_bit_for_bit() -> None:
    size = working_size(1920, 1080)[:2]
    frames = [np.random.default_rng(i).integers(0, 256, (1080, 1920, 3), dtype=np.uint8) for i in range(3)]
    cpu = stack_input([to_working(f, size) for f in frames])
    device = [torch.from_numpy(to_working_bgr(f, size)).flip(-1) for f in frames]
    for dtype in (torch.float32, torch.float16):
        built = stack_input_tensor(device, dtype)
        expected = torch.from_numpy(cpu)[None].to(dtype)
        assert built.dtype == dtype and built.shape == expected.shape
        assert torch.equal(built, expected)


def test_the_proposer_gives_the_reference_proposers_heatmaps_and_proposals(tmp_path: Path) -> None:
    """BallProposer (input built on the device) against the pre-2026-12-13 CPU path, on moving noise."""
    checkpoint = _checkpoint(tmp_path)
    new, old = (cls(checkpoint, 320, 180, device="cpu") for cls in (BallProposer, BallProposerReference))
    rng = np.random.default_rng(7)
    for i in range(6):
        frame = rng.integers(0, 256, (180, 320, 3), dtype=np.uint8)
        new.push(frame, i)
        old.push(frame, i)
        if i >= 2:
            assert torch.equal(new.current_input(), old.current_input())
            np.testing.assert_array_equal(new.heatmap(), old.heatmap())
            assert new.propose(6, 0.0) == old.propose(6, 0.0)


class _ScriptedProposer:
    """Proposes the scripted moving ball (never the static disc), from the third frame on."""

    def __init__(self, detector: _ScriptedDetector) -> None:
        self.detector = detector
        self.frames = 0
        self.asked = Counter()

    def push(self, frame_bgr, frame_index) -> None:
        self.frames += 1

    def propose(self, top_k, min_score):
        self.asked[self.detector.frame_index] += 1
        if self.frames < 3:
            return None
        moving = [(x, y, s) for x, y, s in _objects(self.detector.frame_index) if (x, y) != (60.0, 40.0)]
        return [Proposal(x, y, s) for x, y, s in moving][:top_k]


PROPOSER_CONFIG = dataclasses.replace(CONFIG, proposer_enabled=True, proposer_full_sweep_interval=10)


def _track_with_proposer(config: BallTrackConfig = PROPOSER_CONFIG):
    detector = _ScriptedDetector()
    proposer = _ScriptedProposer(detector)
    manager = BallTrackManagerV2(detector, 300, 200, config=config, log_sweeps=True, proposer=proposer)
    frame = np.zeros((200, 300, 3), np.uint8)
    observations = []
    for frame_index in range(120):
        detector.frame_index = frame_index
        observation, _debug = manager.step(frame, frame_index)
        observations.append(None if observation is None else _jsonable(observation.to_dict()))
    return manager, detector, proposer, observations


def test_the_proposer_is_off_by_default_and_needs_a_network_when_on() -> None:
    assert BallTrackConfig().proposer_enabled is False
    assert BallTrackManagerV2(_ScriptedDetector(), 300, 200, CONFIG, proposer=object()).proposer is None
    with pytest.raises(ValueError, match="proposer_enabled"):
        BallTrackManagerV2(_ScriptedDetector(), 300, 200, PROPOSER_CONFIG)


def test_broad_searches_run_on_proposal_crops_with_a_periodic_full_sweep() -> None:
    manager, detector, proposer, observations = _track_with_proposer()
    log = manager.sweep_log
    broad = [r for r in log if r["trigger"] not in ("local", "pending_local", "survey")]
    on_proposals = [r for r in broad if r.get("proposals")]
    full = [r for r in broad if not r.get("proposals")]
    assert on_proposals and full
    # a proposal search runs one crop per proposal (at most one scripted ball) plus the held track's crop
    assert max(r["tiles"] for r in on_proposals) <= 2
    assert manager.stats["proposal_tiles"] == sum(r["tiles"] for r in on_proposals)
    # once the proposer has three frames, every ordinary broad search is at least the interval after the
    # previous one (or in the same frame)
    full_frames = sorted({r["frame"] for r in full if r["frame"] >= 2})
    assert all(b - a >= 10 for a, b in zip(full_frames, full_frames[1:]))
    # the static-spot survey keeps its whole-frame tiles
    assert all(not r.get("proposals") for r in log if r["trigger"] == "survey")
    # the tracker still follows both scripted balls
    seen = {frame for frame, obs in enumerate(observations) if obs is not None and obs["source"] == "detection"}
    assert len(seen & set(range(14, 40))) >= 20 and len(seen & set(range(56, 80))) >= 18
    # and it costs fewer model calls than the ordinary tracker
    _outputs, _plain_manager, plain_detector = _track(log_sweeps=False)
    assert detector.calls < plain_detector.calls


class _RecordingDetector(_ScriptedDetector):
    def __init__(self) -> None:
        super().__init__()
        self.rois = []

    def detect(self, frame_bgr, roi_xyxy, upscale, raw_threshold):
        self.rois.append((self.frame_index, tuple(round(float(v), 1) for v in roi_xyxy)))
        return super().detect(frame_bgr, roi_xyxy, upscale, raw_threshold)


def _track_recording():
    detector = _RecordingDetector()
    proposer = _ScriptedProposer(detector)
    manager = BallTrackManagerV2(detector, 300, 200, config=PROPOSER_CONFIG, log_sweeps=True, proposer=proposer)
    frame = np.zeros((200, 300, 3), np.uint8)
    for frame_index in range(120):
        detector.frame_index = frame_index
        manager.step(frame, frame_index)
    return manager, detector


def test_a_frame_searches_each_proposal_crop_once() -> None:
    manager, detector = _track_recording()
    sizes = {
        (round(float(t[2] - t[0]), 1), round(float(t[3] - t[1]), 1))
        for t in (manager._build_tiles()[0][1], manager._build_full_frame_tiles()[0][1])
    }
    crops = [(f, roi) for f, roi in detector.rois if (round(roi[2] - roi[0], 1), round(roi[3] - roi[1], 1)) in sizes]
    proposal_frames = {r["frame"] for r in manager.sweep_log if r.get("proposals")}
    crops = [c for c in crops if c[0] in proposal_frames]
    assert crops and len(crops) == len(set(crops))


def test_a_proposal_below_the_global_region_waits_for_a_full_frame_search() -> None:
    manager, detector = _track_recording()
    roi_bottom = float(manager._base_roi_xyxy()[3])
    by_frame = {}
    for record in manager.sweep_log:
        by_frame.setdefault(record["frame"], []).append(record)
    # the scripted object at y = 185 (frames 90-103) lies below the global sweeps' region
    low = [f for f in range(88, 104) if any(r.get("proposals") for r in by_frame.get(f, []))]
    assert low
    for f in low:
        global_only = all(r["trigger"].endswith("global") for r in by_frame[f] if r.get("proposals"))
        if global_only:
            assert all((roi[1] + roi[3]) / 2 <= roi_bottom for g, roi in detector.rois if g == f)
    assert any(
        r["trigger"].endswith("full_frame") and r.get("proposals") and r["tiles"] for f in low for r in by_frame[f]
    )


def test_a_single_proposal_crop_uses_the_single_crop_model() -> None:
    class _BatchDetector(_ScriptedDetector):
        def __init__(self) -> None:
            super().__init__()
            self.batches = []

        def detect_batch(self, frame_bgr, rois, upscale, raw_threshold):
            self.batches.append(len(rois))
            return [self.detect(frame_bgr, roi, upscale, raw_threshold) for roi in rois]

    detector = _BatchDetector()
    proposer = _ScriptedProposer(detector)
    config = dataclasses.replace(PROPOSER_CONFIG, proposer_track_tile=False)
    manager = BallTrackManagerV2(
        detector, 300, 200, config=config, batch_tiles=True, log_sweeps=True, proposer=proposer
    )
    frame = np.zeros((200, 300, 3), np.uint8)
    for frame_index in range(60):
        detector.frame_index = frame_index
        manager.step(frame, frame_index)
    singles = [r for r in manager.sweep_log if r.get("proposals") and r["tiles"] == 1]
    assert singles
    assert 1 not in detector.batches  # one crop never goes through a padded batch trace
    assert json.dumps(manager.stats)  # stats stay serialisable


def test_a_crop_off_the_pitch_gives_its_place_to_the_next_proposal() -> None:
    class _TopHalfPitch:
        def overlaps_box(self, box) -> bool:
            return float(box[1]) < 60.0

        def contains(self, x: float, y: float) -> bool:
            return y < 60.0

    class _OffPitchFirst:
        frame_step = 1

        def push(self, frame_bgr, frame_index) -> None:
            pass

        def propose(self, top_k, min_score):
            return [Proposal(150.0, 190.0, 0.9), Proposal(60.0, 30.0, 0.5), Proposal(240.0, 30.0, 0.4)][:top_k]

    config = dataclasses.replace(
        PROPOSER_CONFIG, proposer_top_k=1, proposer_track_tile=False, field_of_play_filter_enabled=True
    )
    detector = _RecordingDetector()
    manager = BallTrackManagerV2(
        detector, 300, 200, config=config, field_of_play=_TopHalfPitch(), log_sweeps=True, proposer=_OffPitchFirst()
    )
    frame = np.zeros((200, 300, 3), np.uint8)
    for frame_index in range(3):  # frame 0: the first broad search is an ordinary sweep
        detector.frame_index = 100 + frame_index  # no scripted objects: every frame runs a broad search
        manager.step(frame, frame_index)
    searched = [roi for f, roi in detector.rois if f > 100 and roi[1] < 60.0]
    assert searched and all(roi[0] <= 60.0 <= roi[2] for roi in searched)  # the second proposal's crop
    assert all(roi[1] < 60.0 for f, roi in detector.rois if f > 100)  # never the first, off the pitch


def test_a_still_ball_found_by_a_full_sweep_is_confirmed_by_the_last_seen_crop() -> None:
    class _StillBall(_ScriptedDetector):
        def detect(self, frame_bgr, roi_xyxy, upscale, raw_threshold):
            self.calls += 1
            x0, y0, x1, y1 = [float(v) for v in roi_xyxy]
            cx, cy = 200.0, 60.0
            if x0 <= cx <= x1 and y0 <= cy <= y1:
                return [RoiDetection(bbox_xyxy=np.asarray([cx - 4, cy - 4, cx + 4, cy + 4], np.float32), score=0.7)]
            return []

    class _MotionOnly:  # a still ball never makes a proposal
        def push(self, frame_bgr, frame_index) -> None:
            pass

        def propose(self, top_k, min_score):
            return []

    def seen(track_tile: bool) -> int:
        config = dataclasses.replace(PROPOSER_CONFIG, static_spot_memory_enabled=False, proposer_track_tile=track_tile)
        detector = _StillBall()
        manager = BallTrackManagerV2(detector, 300, 200, config=config, proposer=_MotionOnly())
        frame = np.zeros((200, 300, 3), np.uint8)
        found = 0
        for frame_index in range(60):
            observation, _debug = manager.step(frame, frame_index)
            found += int(observation is not None and observation.source == "detection")
        return found

    assert seen(track_tile=True) >= 50
    assert seen(track_tile=False) < 20


def test_searches_are_priced_at_t4_trace_times() -> None:
    from product_pipeline.research.ball_proposer_cost import price, search_ms

    assert search_ms(0) == 0.0  # a proposal search with nothing to search
    assert search_ms(1) == 10.0 and search_ms(5) == 61.0 and search_ms(28) == 236.0
    assert search_ms(3, small_traces=True) < search_ms(3)
    log = [
        {"trigger": "local", "tiles": 1},
        {"trigger": "idle_global", "tiles": 28},
        {"trigger": "idle_global", "tiles": 4, "proposals": True},
        {"trigger": "survey", "tiles": 15},
    ]
    cost = price(log)
    assert cost["model_ms"] == 10.0 + 236.0 + 61.0 + 118.0
    assert cost["broad_ms"] == 236.0 + 61.0 and cost["local_ms"] == 10.0 and cost["survey_ms"] == 118.0
    assert cost["broad_searches_on_proposals"] == 1 and cost["broad_searches_full"] == 1


def test_pseudo_labels_keep_confident_moving_tracks_only() -> None:
    from product_pipeline.research.ball_proposer_data import pseudo_labels

    def det(frame, x, y, track, score=0.8, source="detection"):
        return {
            "frame_index": frame,
            "ball_detected": True,
            "source": source,
            "score": score,
            "center_px": [x, y],
            "track_id": track,
            "bbox_xyxy": [x - 4, y - 4, x + 4, y + 4],
        }

    frames = [det(f, 100 + 5 * f, 50, 1) for f in range(20)]  # a moving ball
    frames += [det(f, 300, 80, 2) for f in range(20)]  # a still object
    frames += [det(f, 400 + 5 * f, 90, 3) for f in range(5)]  # too short a track
    frames[3]["score"] = 0.2  # unsure
    frames[7]["source"] = "prediction"
    labels = pseudo_labels(frames)
    assert set(labels) == set(range(20)) - {3, 7}
    assert labels[10] == (150.0, 50.0, 8.0)


def test_gt_pack_labels_become_training_samples(tmp_path: Path) -> None:
    from product_pipeline.research.ball_proposer_data import _jobs_from_spec

    gt = tmp_path / "clip.gt.json"
    gt.write_text(
        json.dumps(
            {
                "frames": [
                    {"frame_index": 10, "visibility": "visible", "bbox_xyxy": [100, 100, 108, 108]},
                    {"frame_index": 20, "visibility": "visible"},  # no box: skipped
                    {"frame_index": 30, "visibility": "occluded"},
                    {"frame_index": 40, "visibility": "out_of_frame"},
                    {"frame_index": 3, "visibility": "visible", "bbox_xyxy": [0, 0, 8, 8]},  # too early
                ]
            }
        )
    )
    spec = {"sources": [{"kind": "gt", "video": "clip.mp4", "group": "g", "gt_json": str(gt), "repeat": 2}]}
    (job,) = _jobs_from_spec(spec, seed=0)
    kinds = sorted((s.frame, s.kind) for s in job.samples)
    assert kinds == [(10, "human"), (10, "human"), (10, "human_neg"), (40, "human_neg"), (40, "human_neg")]
    assert job.samples[0].ball_xy == (104.0, 104.0)
