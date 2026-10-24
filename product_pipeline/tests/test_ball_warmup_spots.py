"""A slice's ball tracker can start knowing the static spots (BALL_WARMUP_SPOTS_2026_10.md): learned by a
survey-only warm-up, or handed over. Either way the junk is never followed; both are off by default."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from product_pipeline.ball_track_manager_v2 import BallTrackConfig, BallTrackManagerV2, RoiDetection
from product_pipeline.ball_tracking import load_static_spots, run_ball_tracking_single_camera
from product_pipeline.calibrate_field import load_field_spec
from product_pipeline.field_of_play import FieldOfPlayMask
from product_pipeline.gpu.match_chunks import (
    BALL_SHORT_WARMUP_FRAMES,
    BALL_SURVEY_WARMUP_FRAMES,
    BALL_WARMUP_FRAMES,
    Chunk,
    ball_warm_up_frames,
)
from product_pipeline.research.ab_ball_track_v2_paired_benchmark import candidate_seed_args
from product_pipeline.research.ball_sweep_budget import compare_camera, split_warm_up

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
JUNK = (60.0, 40.0)


def _scene(frame_index: int, ball_from: int = 40):
    """A spare ball that never moves, and from frame `ball_from` the ball, rolling right."""
    objects = [(*JUNK, 0.5)]
    if ball_from <= frame_index < ball_from + 60:
        objects.append((100.0 + 2.0 * (frame_index - ball_from), 100.0, 0.7))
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
            for cx, cy, score in _scene(self.frame_index)
            if x0 <= cx <= x1 and y0 <= cy <= y1
        ]


FRAME = np.zeros((200, 300, 3), np.uint8)


def _on_junk(xy) -> bool:
    return xy is not None and float(np.hypot(xy[0] - JUNK[0], xy[1] - JUNK[1])) <= 10.0


def _track(manager: BallTrackManagerV2, detector: _ScriptedDetector, first: int, last: int):
    centres = {}
    for frame_index in range(first, last):
        detector.frame_index = frame_index
        observation, _ = manager.step(FRAME, frame_index)
        centres[frame_index] = None if observation is None else tuple(float(v) for v in observation.center_xy)
    return centres


def _survey(manager: BallTrackManagerV2, detector: _ScriptedDetector, first: int, last: int) -> None:
    for frame_index in range(first, last):
        detector.frame_index = frame_index
        manager.survey_step(FRAME, frame_index)


def test_a_cold_start_follows_the_junk_until_the_30s_rule_learns_it() -> None:
    detector = _ScriptedDetector()
    manager = BallTrackManagerV2(detector, 300, 200, CONFIG)
    centres = _track(manager, detector, 30, 100)
    assert sum(_on_junk(c) for c in centres.values()) >= 15  # what a short warm-up alone would leave
    assert manager.static_spot_history and manager.static_spot_history[0]["first"] == 30


def test_the_survey_only_warm_up_learns_the_spot_and_leaves_the_tracker_fresh() -> None:
    detector = _ScriptedDetector()
    manager = BallTrackManagerV2(detector, 300, 200, CONFIG, log_sweeps=True)
    _survey(manager, detector, 0, 30)
    # Every 5th frame, whether or not a track is held, and nothing else.
    assert manager.stats["warmup_surveys"] == 6 and manager.stats["static_spot_surveys"] == 0
    assert detector.calls == 6 * 4  # the full-frame tiles only
    assert [(s["x"], s["y"], s["first"]) for s in manager.static_spots] == [(*JUNK, 0)]
    assert manager.state is None and manager.prev_gray is None and manager.frames_since_confirmed_ball == 0
    assert manager.stats["frames_with_detection"] == 0 and manager.stats["global_sweeps"] == 0
    learned = [r for r in manager.sweep_log if r.get("new_static_spot_xy")]
    assert [(r["frame"], r["trigger"], r["new_static_spot_xy"]) for r in learned] == [
        (20, "warmup_survey", [[60.0, 40.0]])
    ]
    assert {r["trigger"] for r in manager.sweep_log} == {"warmup_survey"}

    centres = _track(manager, detector, 30, 100)
    assert not any(_on_junk(c) for c in centres.values())
    assert sum(c is not None for c in centres.values()) >= 55  # the ball, from about frame 40
    suppressed = [r for r in manager.sweep_log if r["frame"] >= 30 and r.get("suppressed_xy")]
    assert suppressed[0]["frame"] == 30 and [60.0, 40.0] in suppressed[0]["suppressed_xy"]


class _ScaleSensitiveDetector(_ScriptedDetector):
    """A small object only the global sweep's finer tiles score above their floor."""

    def detect(self, frame_bgr, roi_xyxy, upscale, raw_threshold):
        self.calls += 1
        score = 0.3 if upscale >= 2.0 else 0.1
        return [RoiDetection(bbox_xyxy=np.asarray([56, 36, 64, 44], np.float32), score=score)]


def test_the_survey_can_also_look_with_the_global_tiles() -> None:
    config = BallTrackConfig(**{**CONFIG.__dict__, "global_tile_upscale": 2.0})
    for global_tiles, spots in ((False, []), (True, [(60.0, 40.0, 0)])):
        detector = _ScaleSensitiveDetector()
        manager = BallTrackManagerV2(detector, 300, 200, config, log_sweeps=True)
        for frame_index in range(30):
            manager.survey_step(FRAME, frame_index, global_tiles=global_tiles)
        assert [(s["x"], s["y"], s["first"]) for s in manager.static_spots] == spots
        assert detector.calls == 6 * (4 + (6 if global_tiles else 0))
        assert manager.stats.get("warmup_global_surveys", 0) == (6 if global_tiles else 0)
        assert manager.state is None and manager.prev_gray is None


def test_spots_handed_over_are_known_from_the_given_frame_and_expire_unseen() -> None:
    detector = _ScriptedDetector()
    config = BallTrackConfig(**{**CONFIG.__dict__, "static_spot_ttl_frames": 40})
    manager = BallTrackManagerV2(detector, 300, 200, config)
    nowhere = {"x": 250.0, "y": 180.0}  # nothing is there any more
    assert manager.seed_static_spots([{"x": JUNK[0], "y": JUNK[1]}, nowhere, {"x": 62.0, "y": 41.0}], 30) == 2
    assert manager.stats["static_spots_seeded"] == 2
    centres = _track(manager, detector, 30, 100)
    assert not any(_on_junk(c) for c in centres.values())
    assert sum(c is not None for c in centres.values()) >= 55
    # The junk is seen again and stays known; the empty spot expires once unseen for the TTL.
    assert [(s["x"], s["y"]) for s in manager.static_spots] == [JUNK]
    assert manager.static_spots[0]["last"] > 70 and manager.stats["static_spots_expired"] == 1
    gone = [s for s in manager.static_spot_history if s["x"] == 250.0]
    assert gone == [{"x": 250.0, "y": 180.0, "first": 30, "last": 30, "seeded": True}]


def test_the_warm_ups_need_the_static_spot_memory_and_a_fresh_tracker() -> None:
    plain = BallTrackManagerV2(_ScriptedDetector(), 300, 200, BallTrackConfig())
    with pytest.raises(ValueError):
        plain.survey_step(FRAME, 0)
    with pytest.raises(ValueError):
        plain.seed_static_spots([{"x": 1.0, "y": 1.0}], 0)
    detector = _ScriptedDetector()
    manager = BallTrackManagerV2(detector, 300, 200, CONFIG)
    _track(manager, detector, 0, 1)
    with pytest.raises(ValueError):
        manager.survey_step(FRAME, 1)


def test_the_new_log_fields_change_no_decision() -> None:
    runs = []
    for log_sweeps in (False, True):
        detector = _ScriptedDetector()
        manager = BallTrackManagerV2(detector, 300, 200, CONFIG, log_sweeps=log_sweeps)
        _survey(manager, detector, 0, 30)
        runs.append((_track(manager, detector, 30, 100), manager.stats, manager.static_spot_history, detector.calls))
    assert runs[0] == runs[1]


# ---- the pitch guard: a ball resting on the pitch is not hidden ------------------------------------

RESTING = (150.0, 120.0)
# The pitch and its margin: x >= 100, y >= 80 (10-px cells); the junk at (60, 40) lies off it.
_inside = np.zeros((20, 30), bool)
_inside[8:, 10:] = True
PITCH_GUARD = FieldOfPlayMask(inside=_inside, cell_px=10, margin_m=0.5)


class _KickOffDetector(_ScriptedDetector):
    """The junk off the pitch, and the match ball resting on it until kicked at frame `kick`."""

    def __init__(self, kick: int = 45) -> None:
        super().__init__()
        self.kick = kick

    def detect(self, frame_bgr, roi_xyxy, upscale, raw_threshold):
        self.calls += 1
        x0, y0, x1, y1 = [float(v) for v in roi_xyxy]
        rolled = max(0, self.frame_index - self.kick)
        objects = [(*JUNK, 0.5), (RESTING[0] + 2.0 * rolled, RESTING[1], 0.7)]
        return [
            RoiDetection(bbox_xyxy=np.asarray([cx - 4, cy - 4, cx + 4, cy + 4], np.float32), score=score)
            for cx, cy, score in objects
            if x0 <= cx <= x1 and y0 <= cy <= y1
        ]


def _at_rest(xy) -> bool:
    return xy is not None and float(np.hypot(xy[0] - RESTING[0], xy[1] - RESTING[1])) <= 10.0


def test_the_pitch_guard_keeps_a_survey_from_hiding_a_ball_resting_for_kick_off() -> None:
    found = {}
    for guard in (None, PITCH_GUARD):
        detector = _KickOffDetector()
        manager = BallTrackManagerV2(detector, 300, 200, CONFIG, log_sweeps=True, warm_up_pitch_guard=guard)
        _survey(manager, detector, 0, 30)
        spots = sorted((s["x"], s["y"]) for s in manager.static_spots)
        centres = _track(manager, detector, 30, 100)
        found[guard is not None] = (spots, centres, manager)
    spots, centres, _ = found[False]
    assert spots == sorted([JUNK, RESTING])  # the sparse survey calls the waiting ball static ...
    assert not any(_at_rest(centres[f]) for f in range(30, 45))  # ... and hides it until it is kicked
    spots, centres, manager = found[True]
    assert spots == [JUNK]  # the junk off the pitch is still known before the first tracked frame
    assert not any(_on_junk(c) for c in centres.values())
    assert sum(_at_rest(centres[f]) for f in range(30, 45)) >= 12
    assert manager.stats["warmup_pitch_guard_ignored"] == 6  # the resting ball, once per survey
    guarded = [r for r in manager.sweep_log if r.get("pitch_guarded_xy")]
    assert len(guarded) == 6 and guarded[0]["pitch_guarded_xy"] == [list(RESTING)]


def test_the_pitch_guard_drops_spots_handed_over_on_the_pitch_and_only_guards_the_warm_up() -> None:
    detector = _KickOffDetector(kick=200)  # the ball never moves here
    manager = BallTrackManagerV2(detector, 300, 200, CONFIG, warm_up_pitch_guard=PITCH_GUARD)
    assert manager.seed_static_spots([{"x": JUNK[0], "y": JUNK[1]}, {"x": RESTING[0], "y": RESTING[1]}], 30) == 1
    assert manager.stats["static_spots_seed_pitch_guarded"] == 1 and manager.stats["static_spots_seeded"] == 1
    centres = _track(manager, detector, 30, 100)
    assert not any(_on_junk(c) for c in centres.values())
    assert _at_rest(centres[30])
    # The tracked rule still learns what rests on the pitch: the guard only limits the warm-up.
    assert RESTING in [(s["x"], s["y"]) for s in manager.static_spot_history if not s.get("seeded")]


def test_without_a_pitch_guard_nothing_changes() -> None:
    runs = []
    for kwargs in ({}, {"warm_up_pitch_guard": None}):
        detector = _KickOffDetector()
        manager = BallTrackManagerV2(detector, 300, 200, CONFIG, log_sweeps=True, **kwargs)
        _survey(manager, detector, 0, 30)
        centres = _track(manager, detector, 30, 100)
        log = [{k: v for k, v in record.items() if k != "ms"} for record in manager.sweep_log]
        runs.append((centres, manager.stats, log, detector.calls))
    assert runs[0] == runs[1]
    assert "warmup_pitch_guard_ignored" not in runs[0][1]


# ---- the confirm guard: what the warm-up learned is provisional until the tracked frames confirm it --------


def _tracked_until(manager: BallTrackManagerV2, detector: _ScriptedDetector, first: int, last: int):
    """_track, with each frame's search log split off: which frames dropped a candidate on the junk."""
    centres = _track(manager, detector, first, last)
    dropped = sorted({r["frame"] for r in manager.sweep_log or [] if r["frame"] >= first and r.get("suppressed_xy")})
    return centres, dropped


def test_the_confirm_guard_watches_a_surveyed_spot_and_confirms_it_after_its_first_tracked_frames() -> None:
    detector = _ScriptedDetector()
    manager = BallTrackManagerV2(detector, 300, 200, CONFIG, log_sweeps=True, warm_up_confirm_frames=10)
    _survey(manager, detector, 0, 30)
    assert manager.static_spots == [] and [(s["x"], s["y"], s["first"]) for s in manager.provisional_spots] == [
        (*JUNK, 0)
    ]
    learned = [(r["frame"], r["new_provisional_spot_xy"]) for r in manager.sweep_log if "new_provisional_spot_xy" in r]
    assert learned == [(20, [[60.0, 40.0]])] and not any("new_static_spot_xy" in r for r in manager.sweep_log)

    centres, dropped = _tracked_until(manager, detector, 30, 100)
    # Watched over frames 30-39: nothing dropped, so the tracker follows the junk as a cold start would ...
    assert all(_on_junk(centres[f]) for f in range(30, 40)) and dropped[0] == 40
    # ... then confirmed: dropped from frame 40, and known from its first survey sighting for the retroactive drop.
    assert not any(_on_junk(centres[f]) for f in range(45, 100))
    assert sum(c is not None for c in centres.values()) >= 55
    assert manager.warm_up_spot_checks == [
        {
            "x": 60.0,
            "y": 40.0,
            "first": 0,
            "outcome": "confirmed",
            "frame": 40,
            "tracked_sightings": 11,
            "tracked_wander_px": 0.0,
        }
    ]
    assert [(s["first"], s["confirmed"]) for s in manager.static_spot_history] == [(0, 40)]
    assert manager.stats["warmup_spots_provisional"] == 1 and manager.stats["warmup_spots_confirmed"] == 1
    assert manager.stats["static_spots_created"] == 0 and manager.provisional_spots == []


class _JitteryRestDetector(_KickOffDetector):
    """The ball resting for kick-off as the sparse survey sees it (every 5th frame, always the same place),
    but between surveys the denser searches see it shift 7 px now and then (someone touching it)."""

    def detect(self, frame_bgr, roi_xyxy, upscale, raw_threshold):
        found = super().detect(frame_bgr, roi_xyxy, upscale, raw_threshold)
        if self.frame_index < self.kick and self.frame_index % 5 and self.frame_index % 4 == 1:
            for detection in found:
                box = detection.bbox_xyxy
                if abs(float(box[0] + box[2]) / 2.0 - RESTING[0]) < 1.0:
                    detection.bbox_xyxy = box + np.asarray([7.0, 0.0, 7.0, 0.0], np.float32)
        return found


def test_the_confirm_guard_releases_a_resting_ball_whose_tracked_positions_wander() -> None:
    found = {}
    for confirm in (None, 10):
        detector = _JitteryRestDetector()
        manager = BallTrackManagerV2(detector, 300, 200, CONFIG, warm_up_confirm_frames=confirm)
        _survey(manager, detector, 0, 30)
        known = sorted((s["x"], s["y"]) for s in manager.static_spots + manager.provisional_spots)
        found[confirm] = (known, _track(manager, detector, 30, 100), manager)
    known, centres, _ = found[None]
    assert known == sorted([JUNK, RESTING])  # the sparse survey calls the waiting ball static ...
    assert not any(_at_rest(centres[f]) for f in range(30, 45))  # ... and hides it until it is kicked
    known, centres, manager = found[10]
    assert known == sorted([JUNK, RESTING])  # learned the same, but only provisionally
    assert sum(_at_rest(centres[f]) for f in range(30, 45)) >= 12
    checks = {(c["x"], c["y"]): c for c in manager.warm_up_spot_checks}
    assert checks[RESTING]["outcome"] == "released" and checks[RESTING]["frame"] == 33
    assert checks[RESTING]["tracked_wander_px"] == 7.0
    assert checks[JUNK]["outcome"] == "confirmed" and checks[JUNK]["frame"] == 40
    assert not any(_on_junk(centres[f]) for f in range(45, 100))
    # A released spot is forgotten: not reported, and no retroactive drop of the frames it was followed in.
    assert [(s["x"], s["y"]) for s in manager.static_spot_history] == [JUNK]


def test_the_confirm_guard_cannot_tell_a_ball_resting_still_from_junk() -> None:
    """Its limit: a resting ball whose tracked positions stay within the 6 px is confirmed like junk, and from
    then on hidden until it moves (anchor_jan19 rests within 0.4-1.1 px over the 120 frames before its clip)."""
    detector = _KickOffDetector(kick=70)
    manager = BallTrackManagerV2(detector, 300, 200, CONFIG, warm_up_confirm_frames=10)
    _survey(manager, detector, 0, 30)
    centres = _track(manager, detector, 30, 100)
    assert all(_at_rest(centres[f]) for f in range(30, 40))  # watched: followed
    assert not any(_at_rest(centres[f]) for f in range(50, 70))  # confirmed at 40: hidden until kicked
    assert {c["outcome"] for c in manager.warm_up_spot_checks} == {"confirmed"}


def test_spots_handed_over_are_provisional_under_the_confirm_guard_and_expire_unseen() -> None:
    detector = _ScriptedDetector()
    config = BallTrackConfig(**{**CONFIG.__dict__, "static_spot_ttl_frames": 40})
    manager = BallTrackManagerV2(detector, 300, 200, config, warm_up_confirm_frames=10)
    nowhere = {"x": 250.0, "y": 180.0}  # nothing is there any more
    assert manager.seed_static_spots([{"x": JUNK[0], "y": JUNK[1]}, nowhere], 30) == 2
    assert manager.static_spots == [] and len(manager.provisional_spots) == 2
    centres = _track(manager, detector, 30, 100)
    assert not any(_on_junk(centres[f]) for f in range(45, 100))
    outcomes = [(c["x"], c["outcome"], c["frame"], c.get("seeded")) for c in manager.warm_up_spot_checks]
    assert outcomes == [(60.0, "confirmed", 40, True), (250.0, "expired", 71, True)]
    assert [(s["x"], s["first"], s["confirmed"], s["seeded"]) for s in manager.static_spot_history] == [
        (60.0, 30, 40, True)
    ]


def test_without_the_confirm_guard_nothing_changes() -> None:
    runs = []
    for kwargs in ({}, {"warm_up_confirm_frames": None}, {"warm_up_confirm_frames": 0}):
        detector = _JitteryRestDetector()
        manager = BallTrackManagerV2(detector, 300, 200, CONFIG, log_sweeps=True, **kwargs)
        _survey(manager, detector, 0, 30)
        manager.seed_static_spots([{"x": 250.0, "y": 180.0}], 30)
        centres = _track(manager, detector, 30, 100)
        log = [{k: v for k, v in record.items() if k != "ms"} for record in manager.sweep_log]
        runs.append((centres, manager.stats, log, manager.static_spot_history, detector.calls))
    assert runs[0] == runs[1] == runs[2]
    assert not any(key.startswith("warmup_spots") for key in runs[0][1])
    with pytest.raises(ValueError):
        BallTrackManagerV2(_ScriptedDetector(), 300, 200, CONFIG, warm_up_confirm_frames=-1)


# ---- the ball runner, on a video ------------------------------------------------------------------


def _write_video(path: Path) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (300, 200))
    for frame_index in range(120):
        image = np.zeros((200, 300, 3), np.uint8)
        for cx, cy, _score in _scene(frame_index, ball_from=60):  # a cold start at 40 is alone with the junk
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


def _run(video: Path, homography: np.ndarray = np.eye(3), **kwargs):
    field_spec = load_field_spec(Path(__file__).resolve().parents[1] / "calibration" / "field_template.yaml")
    return run_ball_tracking_single_camera(
        video_path=video,
        camera_id="left",
        weights_path=Path("unused.pth"),
        model_name="rfdetr-base",
        homography_img_to_field=homography,
        field_spec=field_spec,
        config=CONFIG,
        detector=_BrightSpotDetector(),
        end_frame=110,
        **kwargs,
    )


def _junk_frames(result) -> int:
    return sum(
        1 for f in result["frames"] if _on_junk(f.get("center_px")) or _on_junk(f.get("dropped_on_static_spot_px"))
    )


def test_the_runner_surveys_before_its_first_tracked_frame_or_takes_spots_handed_over(tmp_path: Path) -> None:
    video = tmp_path / "cam.avi"
    _write_video(video)
    cold = _run(video, start_frame=40)
    assert "warm_up" not in cold and _junk_frames(cold) > 0  # followed, then dropped after the run
    # Off unless asked: a survey of no frames tracks exactly as before.
    nothing = _run(video, start_frame=40, survey_from=40)
    assert nothing.pop("warm_up")["surveys"] == 0
    assert json.dumps(nothing, sort_keys=True) == json.dumps(cold, sort_keys=True)

    surveyed = _run(video, start_frame=40, survey_from=0)
    assert [f["frame_index"] for f in surveyed["frames"]] == list(range(40, 110))
    assert surveyed["total_frames"] == 70
    assert surveyed["warm_up"] == {
        "survey_from": 0,
        "tracked_from": 40,
        "surveys": 8,
        "static_spots_seeded": None,
        "static_spots_known_at_tracked_from": 1,
    }
    assert _junk_frames(surveyed) == 0
    assert any(f["ball_detected"] for f in surveyed["frames"])
    assert surveyed["static_spots"][0]["first_frame"] == 0

    handover = tmp_path / "spots.json"
    handover.write_text(json.dumps({"left": surveyed}), encoding="utf-8")
    seeded = _run(video, start_frame=40, seed_static_spots=load_static_spots(handover, "left"))
    assert seeded["warm_up"]["static_spots_seeded"] == 1 and seeded["warm_up"]["survey_from"] is None
    assert seeded["static_spots"][0]["seeded"] is True and seeded["static_spots"][0]["first_frame"] == 40
    assert _junk_frames(seeded) == 0
    assert [f["ball_detected"] for f in seeded["frames"]] == [f["ball_detected"] for f in surveyed["frames"]]
    with pytest.raises(ValueError):
        _run(video, start_frame=40, survey_from=50)


def test_the_runner_builds_the_pitch_guard_from_the_calibration(tmp_path: Path) -> None:
    video = tmp_path / "cam.avi"
    _write_video(video)
    surveyed = _run(video, start_frame=40, survey_from=0)
    # The 50 x 30 m template pitch, one pixel a metre: the junk at (60, 40) lies 14 m off it.
    off = _run(video, start_frame=40, survey_from=0, warm_up_pitch_guard_m=0.5)
    assert off["warm_up"].pop("pitch_guard") == {
        "off_pitch_m": 0.5,
        "survey_candidates_ignored": 0,
        "static_spots_not_seeded": 0,
    }
    assert off["stats"].pop("warmup_pitch_guard_ignored") == 0
    assert json.dumps(off, sort_keys=True) == json.dumps(surveyed, sort_keys=True)
    # Half a metre a pixel: the junk at (30, 20) m is on the pitch, so the survey leaves it to the tracked rule.
    on = _run(video, np.diag([0.5, 0.5, 1.0]), start_frame=40, survey_from=0, warm_up_pitch_guard_m=0.5)
    assert on["warm_up"]["pitch_guard"]["survey_candidates_ignored"] == 8
    assert on["warm_up"]["static_spots_known_at_tracked_from"] == 0 and _junk_frames(on) > 0
    handover = tmp_path / "spots.json"
    handover.write_text(json.dumps({"left": surveyed}), encoding="utf-8")
    seeded = _run(
        video,
        np.diag([0.5, 0.5, 1.0]),
        start_frame=40,
        seed_static_spots=load_static_spots(handover, "left"),
        warm_up_pitch_guard_m=0.5,
    )
    assert seeded["warm_up"]["static_spots_seeded"] == 0
    assert seeded["warm_up"]["pitch_guard"]["static_spots_not_seeded"] == 1


def test_the_runner_reports_what_the_confirm_guard_did(tmp_path: Path) -> None:
    video = tmp_path / "cam.avi"
    _write_video(video)
    surveyed = _run(video, start_frame=40, survey_from=0)
    assert json.dumps(_run(video, start_frame=40, survey_from=0, warm_up_confirm_frames=None), sort_keys=True) == (
        json.dumps(surveyed, sort_keys=True)
    )
    guarded = _run(video, start_frame=40, survey_from=0, warm_up_confirm_frames=10)
    assert guarded["warm_up"]["static_spots_known_at_tracked_from"] == 0
    guard = guarded["warm_up"]["confirm_guard"]
    assert guard["confirm_frames"] == 10 and guard["provisional_at_tracked_from"] == 1
    assert [(s["outcome"], s["frame"]) for s in guard["spots"]] == [("confirmed", 50)]
    assert guard["still_provisional"] == []
    spot = guarded["static_spots"][0]
    assert (spot["first_frame"], spot["confirmed_frame"]) == (0, 50)
    # Followed while watched (the ball comes at 60), then dropped after the run like a learned spot's frames.
    assert any(_on_junk(f.get("dropped_on_static_spot_px")) for f in guarded["frames"])
    assert not any(f["ball_detected"] and _on_junk(f.get("center_px")) for f in guarded["frames"])
    # The ball from 61 on as after the unguarded survey (the tracker coming off the junk took it one frame sooner).
    assert [f for f in guarded["frames"] if f["frame_index"] > 60] == [
        f for f in surveyed["frames"] if f["frame_index"] > 60
    ]


def test_load_static_spots_reads_lists_results_and_per_camera_files(tmp_path: Path) -> None:
    spot = {"x_px": 1011.0, "y_px": 217.5, "first_frame": 1, "last_frame": 9}
    for payload in ([spot], {"static_spots": [spot]}, {"left": {"static_spots": [spot]}}, {"left": [spot]}):
        path = tmp_path / "spots.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        assert load_static_spots(path, "left") == [{"x": 1011.0, "y": 217.5}]


# ---- match chunks ------------------------------------------------------------------------------------


def test_chunk_ball_warm_ups() -> None:
    chunk = Chunk(2, 4560, 6840)
    assert ball_warm_up_frames(chunk) == (None, 4560 - BALL_WARMUP_FRAMES)
    assert ball_warm_up_frames(chunk, "survey") == (
        4560 - BALL_SHORT_WARMUP_FRAMES - BALL_SURVEY_WARMUP_FRAMES,
        4560 - BALL_SHORT_WARMUP_FRAMES,
    )
    assert ball_warm_up_frames(chunk, "seeded") == (None, 4440)
    assert ball_warm_up_frames(Chunk(0, 0, 2280), "survey") == (0, 0)
    assert ball_warm_up_frames(Chunk(1, 960, 2280), "survey") == (0, 840)
    # Surveys and player batches stay in step: every warm-up starts on a survey frame.
    assert all(f % 30 == 0 for f in ball_warm_up_frames(chunk, "survey"))
    with pytest.raises(ValueError):
        ball_warm_up_frames(chunk, "short")


# ---- the research comparison -----------------------------------------------------------------------


def test_split_warm_up_prices_the_warm_up_apart_and_compare_checks_the_junk() -> None:
    log = [
        {"frame": 0, "trigger": "warmup_survey", "tiles": 15, "outcome": "none", "new_static_spot_xy": []},
        {"frame": 30, "trigger": "warmup_survey", "tiles": 15, "outcome": "none", "new_static_spot_xy": [[60.0, 40.0]]},
        {"frame": 40, "trigger": "idle_global", "tiles": 28, "outcome": "none", "suppressed_xy": [[60.2, 40.1]]},
        {"frame": 41, "trigger": "local", "tiles": 1, "outcome": "ball", "xy": [100.0, 100.0]},
        {"frame": 50, "trigger": "idle_global", "tiles": 28, "outcome": "none", "suppressed_xy": [[60.0, 40.0]]},
    ]
    frames = [{"frame_index": i, "ball_detected": i in (41, 50)} for i in range(40, 52)]
    frames[10]["center_px"] = [100.0, 100.0]
    ball = {"frames": frames, "static_spots": [{"x_px": 60.0, "y_px": 40.0, "first_frame": 0, "last_frame": 50}]}
    after, stretch, warm_up = split_warm_up(log, ball, 45)
    assert [r["frame"] for r in after] == [50] and [f["frame_index"] for f in stretch["frames"]][0] == 45
    assert warm_up["surveys"] == 2 and warm_up["survey_t4_ms"] == 236  # two 16-tile traces
    assert warm_up["tracked_frames"] == 5 and warm_up["tracked_t4_ms"] == 236 + 10
    assert warm_up["tracked_frames_shown"] == 1 and warm_up["static_spots_learned"] == [
        {"frame": 30, "xy": [60.0, 40.0]}
    ]

    row = compare_camera(log, ball, {"start_frame": 45, "survey_from": 0, "tracked_from": 40}, [JUNK], 10.0)
    junk = row["junk"][0]
    assert junk["known_from_frame"] == 30 and junk["known_at_stretch_start"]
    assert junk["first_suppressed_frame"] == 50 and junk["taken_as_ball"] == {"first_960": 0, "after": 0}
    assert row["first_960"]["frames"] == 7 and row["first_960"]["frames_shown"] == 1

    # Under the confirm guard the survey's spot is provisional: known from the frame it was confirmed.
    log[1] = {**log[1], "new_provisional_spot_xy": log[1].pop("new_static_spot_xy")}
    ball["static_spots"][0]["confirmed_frame"] = 44
    assert split_warm_up(log, ball, 45)[2]["static_spots_provisional"] == [{"frame": 30, "xy": [60.0, 40.0]}]
    junk = compare_camera(log, ball, {"start_frame": 45, "survey_from": 0, "tracked_from": 40}, [JUNK], 10.0)["junk"]
    assert junk[0]["known_from_frame"] == 44 and junk[0]["known_at_stretch_start"]


def test_the_chunk_command_passes_the_warm_up_on(tmp_path: Path, monkeypatch) -> None:
    import product_pipeline.gpu.match_chunks as match_chunks_module

    calls, global_tiles, guards, confirms = [], [], [], []

    def fake_ball(video_path, camera_id, *args, start_frame=0, end_frame=None, **kwargs):
        calls.append((camera_id, start_frame, end_frame, kwargs.get("survey_from"), kwargs.get("seed_static_spots")))
        global_tiles.append(kwargs.get("survey_global_tiles"))
        guards.append(kwargs.get("warm_up_pitch_guard_m"))
        confirms.append(kwargs.get("warm_up_confirm_frames"))
        return {"camera_id": camera_id, "fps": 30.0, "total_frames": 0, "frames": [], "stats": {}, "static_spots": []}

    monkeypatch.setattr(match_chunks_module, "run_ball_tracking_single_camera", fake_ball)
    root = Path(__file__).resolve().parents[1]
    weights = tmp_path / "ball.pth"
    weights.write_text("stub", encoding="utf-8")
    game = []
    for camera in ("left", "right"):
        video = tmp_path / f"{camera}.avi"
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (96, 64))
        for _ in range(1500):
            writer.write(np.full((64, 96, 3), 10, np.uint8))
        writer.release()
        game += [f"--{camera}-video", str(video)]
        (tmp_path / f"spots_{camera}.json").write_text(
            json.dumps({"static_spots": [{"x_px": 1.0 if camera == "left" else 2.0, "y_px": 3.0}]}), encoding="utf-8"
        )
    game += [
        "--calibration-points",
        str(root / "samples" / "tiny_calibration_points.yaml"),
        "--field-spec",
        str(root / "calibration" / "field_template.yaml"),
        "--right-offset-frames",
        "0",
        "--detection-mode",
        "mock",
        "--skip-team-detection",
        "--ball-weights",
        str(weights),
    ]

    def chunk(*own):  # chunk 1 of 1500 frames in 2: frames 840-1500
        global_tiles.clear()
        guards.clear()
        confirms.clear()
        out = tmp_path / f"chunk_{len(list(tmp_path.glob('chunk_*')))}"
        assert (
            match_chunks_module.main(
                ["chunk", "--chunk-index", "1", "--chunks", "2", *own, *game, "--output-dir", str(out)]
            )
            == 0
        )
        meta = json.loads((out / "chunk.json").read_text(encoding="utf-8"))
        assert meta["chunk"] == {"index": 1, "start": 840, "end": 1500}
        found = sorted(calls)
        calls.clear()
        return found, meta

    found, meta = chunk()
    assert found == [("left", 0, 1500, None, None), ("right", 0, 1500, None, None)]  # 840 - 960, from frame 0
    assert meta["ball_from"] == 0 and "warm_up" not in meta["ball"]
    found, meta = chunk("--ball-warm-up", "survey")
    assert found == [("left", 720, 1500, 0, None), ("right", 720, 1500, 0, None)]
    assert meta["ball_from"] == 0 and meta["ball"]["warm_up"]["mode"] == "survey"
    found, meta = chunk("--ball-warm-up", "survey-global")
    assert found == [("left", 720, 1500, 0, None), ("right", 720, 1500, 0, None)] and global_tiles == [True, True]
    assert guards == [None, None] and "pitch_guard_m" not in meta["ball"]["warm_up"]
    assert confirms == [None, None] and "confirm_frames" not in meta["ball"]["warm_up"]
    found, meta = chunk("--ball-warm-up", "survey-global", "--ball-warm-up-confirm-frames", "120")
    assert found == [("left", 720, 1500, 0, None), ("right", 720, 1500, 0, None)] and confirms == [120, 120]
    assert guards == [None, None] and meta["ball"]["warm_up"]["confirm_frames"] == 120
    found, meta = chunk("--ball-warm-up", "survey-global", "--ball-warm-up-pitch-guard-m", "0.5")
    assert found == [("left", 720, 1500, 0, None), ("right", 720, 1500, 0, None)] and guards == [0.5, 0.5]
    assert meta["ball"]["warm_up"]["pitch_guard_m"] == 0.5
    found, meta = chunk("--ball-warm-up", "seeded", "--ball-static-spots", str(tmp_path / "spots_{camera}.json"))
    assert found == [
        ("left", 720, 1500, None, [{"x": 1.0, "y": 3.0}]),
        ("right", 720, 1500, None, [{"x": 2.0, "y": 3.0}]),
    ]
    assert meta["ball_from"] == 720 and meta["ball"]["warm_up"]["tracked_from"] == 720
    with pytest.raises(ValueError, match="needs static spots"):
        chunk("--ball-warm-up", "seeded")


def test_the_benchmark_hands_over_through_the_pitch_guard_or_not_at_all(tmp_path: Path) -> None:
    spots, guards = tmp_path / "spots", tmp_path / "guards"
    spots.mkdir()
    guards.mkdir()
    for clip in ("qf1_cam0", "night_cam1"):
        (spots / f"{clip}.json").write_text("[]", encoding="utf-8")
    (guards / "qf1_cam0.npz").write_bytes(b"")
    assert candidate_seed_args("qf1_cam0", spots, None) == (["--seed-static-spots", str(spots / "qf1_cam0.json")], True)
    assert candidate_seed_args("qf1_cam0", spots, guards) == (
        [
            "--seed-static-spots",
            str(spots / "qf1_cam0.json"),
            "--warm-up-pitch-guard-mask",
            str(guards / "qf1_cam0.npz"),
        ],
        "pitch guarded",
    )
    assert candidate_seed_args("night_cam1", spots, guards) == ([], "no pitch guard mask: nothing handed over")
    assert candidate_seed_args("jan19_g2_cam1", spots, guards) == ([], False)
    # The confirm guard needs no calibration: the night clip is handed its spots, provisionally.
    assert candidate_seed_args("night_cam1", spots, None, 120) == (
        ["--seed-static-spots", str(spots / "night_cam1.json"), "--warm-up-confirm-frames", "120"],
        "provisional for 120 frames",
    )
    with pytest.raises(ValueError, match="one guard"):
        candidate_seed_args("qf1_cam0", spots, guards, 120)


def test_a_live_slice_takes_the_same_warm_up_as_a_chunk(tmp_path: Path, monkeypatch) -> None:
    import product_pipeline.gpu.match_chunks as match_chunks_module
    import product_pipeline.run_game as run_game_module

    calls = []

    def fake_ball(video_path, camera_id, *args, start_frame=0, end_frame=None, **kwargs):
        calls.append(
            (camera_id, start_frame, end_frame, kwargs.get("survey_from"), kwargs.get("warm_up_confirm_frames"))
        )
        return {"camera_id": camera_id, "fps": 30.0, "total_frames": 0, "frames": [], "stats": {}, "static_spots": []}

    monkeypatch.setattr(match_chunks_module, "run_ball_tracking_single_camera", fake_ball)
    root = Path(__file__).resolve().parents[1]
    weights = tmp_path / "ball.pth"
    weights.write_text("stub", encoding="utf-8")
    game = []
    for camera in ("left", "right"):
        video = tmp_path / f"{camera}.avi"
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (96, 64))
        for _ in range(1500):
            writer.write(np.full((64, 96, 3), 10, np.uint8))
        writer.release()
        game += [f"--{camera}-video", str(video)]
    game += ["--calibration-points", str(root / "samples" / "tiny_calibration_points.yaml")]
    game += ["--field-spec", str(root / "calibration" / "field_template.yaml"), "--right-offset-frames", "0"]
    game += ["--detection-mode", "mock", "--skip-team-detection", "--ball-weights", str(weights)]

    def live(warm_up, first_frame=0):
        args = run_game_module.build_parser().parse_args([*game, "--output-dir", str(tmp_path / f"slice_{len(calls)}")])
        chunk = match_chunks_module.Chunk(1, 840, 1500)
        return match_chunks_module.run_live_slice(
            args, chunk, {"left": first_frame, "right": first_frame}, final=True, warm_up=warm_up
        )

    meta = live(match_chunks_module.BallWarmUp())
    assert sorted(calls) == [("left", 0, 1500, None, None), ("right", 0, 1500, None, None)]
    assert "warm_up" not in meta["ball"]
    calls.clear()
    meta = live(match_chunks_module.BallWarmUp(mode="survey-global", confirm_frames=120))
    assert sorted(calls) == [("left", 720, 1500, 0, 120), ("right", 720, 1500, 0, 120)]
    assert meta["ball"]["warm_up"]["mode"] == "survey-global" and meta["ball_from"] == 0
    # A slice file that starts after the survey's first frame cannot serve that warm-up.
    with pytest.raises(ValueError, match="starts at frame 120"):
        live(match_chunks_module.BallWarmUp(mode="survey"), first_frame=120)
