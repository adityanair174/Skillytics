import numpy as np
from product_pipeline.ball_track_manager_v2 import (
    BallCandidate,
    BallTrackConfig,
    BallTrackManagerV2,
    RoiDetection,
    TrackMode,
    frames_on_static_spots,
)
from product_pipeline.field_of_play import FieldOfPlayMask


class FakeDetector:
    def __init__(self, detections_by_tile):
        self.detections_by_tile = detections_by_tile
        self.calls = []

    def detect(self, frame_bgr, roi_xyxy, upscale, raw_threshold):
        key = tuple(int(round(v)) for v in roi_xyxy.tolist())
        self.calls.append(key)
        payload = self.detections_by_tile.get("__any__")
        if payload is None:
            payload = self.detections_by_tile.get(key, [])
        return [
            RoiDetection(bbox_xyxy=np.asarray(item["bbox_xyxy"], dtype=np.float32), score=float(item["score"]))
            for item in payload
        ]


def _frame():
    return np.zeros((200, 300, 3), dtype=np.uint8)


def _manager(detector, still_guard=None, **overrides):
    defaults = dict(
        base_roi_x0=0.0,
        base_roi_y0=0.0,
        base_roi_x1=1.0,
        base_roi_y1=1.0,
        tile_rows=1,
        tile_cols=1,
        tile_overlap_x=0.0,
        tile_overlap_y=0.0,
        global_tile_upscale=1.0,
        local_roi_upscale=1.0,
        local_roi_half_w_px=60.0,
        local_roi_half_h_px=60.0,
        local_roi_growth_per_miss_w_px=40.0,
        local_roi_growth_per_miss_h_px=30.0,
        local_roi_max_half_w_px=140.0,
        local_roi_max_half_h_px=120.0,
        min_confirm_hits=2,
        max_prediction_gap=1,
        max_possession_gap=3,
        global_sweep_interval=1,
    )
    defaults.update(overrides)
    config = BallTrackConfig(**defaults)
    return BallTrackManagerV2(
        detector=detector, frame_width=300, frame_height=200, config=config, still_guard=still_guard
    )


def test_track_acquires_then_transitions_to_short_occlusion_prediction():
    global_roi = (0, 0, 300, 200)
    detector = FakeDetector(
        {
            global_roi: [
                {"bbox_xyxy": [100, 60, 108, 68], "score": 0.80},
                {"bbox_xyxy": [103, 61, 111, 69], "score": 0.78},
            ]
        }
    )
    manager = _manager(detector)
    frame = _frame()

    obs0, _ = manager.step(frame, 0)
    assert obs0 is not None
    assert obs0.mode == TrackMode.VISIBLE
    assert obs0.source == "detection"

    obs1, _ = manager.step(frame, 1)
    assert obs1 is not None
    assert obs1.mode == TrackMode.VISIBLE
    assert obs1.confirmed is True

    detector.detections_by_tile.clear()
    obs2, _ = manager.step(frame, 2)
    assert obs2 is not None
    assert obs2.source == "prediction"
    assert obs2.mode == TrackMode.SHORT_OCCLUSION


def test_low_speed_track_enters_possession_candidate_after_short_occlusion():
    global_roi = (0, 0, 300, 200)
    detector = FakeDetector(
        {
            global_roi: [
                {"bbox_xyxy": [120, 70, 128, 78], "score": 0.85},
            ]
        }
    )
    manager = _manager(detector)
    frame = _frame()

    obs0, _ = manager.step(frame, 0)
    assert obs0 is not None
    obs1, _ = manager.step(frame, 1)
    assert obs1 is not None
    assert obs1.confirmed is True

    detector.detections_by_tile.clear()
    obs2, _ = manager.step(frame, 2)
    assert obs2 is not None
    assert obs2.mode == TrackMode.SHORT_OCCLUSION

    obs3, _ = manager.step(frame, 3)
    assert obs3 is not None
    assert obs3.mode == TrackMode.POSSESSION_CANDIDATE
    assert manager.stats["possession_predictions"] == 1


def test_reacquire_starts_new_track_after_large_global_jump():
    global_roi = (0, 0, 300, 200)
    detector = FakeDetector(
        {
            global_roi: [
                {"bbox_xyxy": [50, 40, 58, 48], "score": 0.88},
            ]
        }
    )
    manager = _manager(detector)
    frame = _frame()

    obs0, _ = manager.step(frame, 0)
    assert obs0 is not None
    first_track_id = obs0.track_id

    obs1, _ = manager.step(frame, 1)
    assert obs1 is not None

    detector.detections_by_tile = {
        global_roi: [
            {"bbox_xyxy": [112, 72, 120, 80], "score": 0.92},
        ]
    }
    obs2, _ = manager.step(frame, 2)
    assert obs2 is not None
    assert obs2.track_id != first_track_id


def test_short_gap_rejoin_reuses_track_id_and_reduces_reset_count():
    global_roi = (0, 0, 300, 200)
    detector = FakeDetector(
        {
            global_roi: [
                {"bbox_xyxy": [100, 60, 108, 68], "score": 0.88},
            ]
        }
    )
    manager = _manager(
        detector,
        max_prediction_gap=0,
        max_possession_gap=0,
        min_conf_for_possession=1.0,
        rejoin_max_gap_frames=3,
        rejoin_max_dist_px=40.0,
        rejoin_max_size_ratio=2.0,
    )
    frame = _frame()

    obs0, _ = manager.step(frame, 0)
    assert obs0 is not None
    first_track_id = obs0.track_id

    obs1, _ = manager.step(frame, 1)
    assert obs1 is not None
    assert obs1.confirmed is True

    detector.detections_by_tile = {}
    obs2, _ = manager.step(frame, 2)
    assert obs2 is None
    assert manager.stats["track_resets"] == 1
    assert manager.recoverable_track is not None

    detector.detections_by_tile = {
        global_roi: [
            {"bbox_xyxy": [108, 60, 116, 68], "score": 0.90},
        ]
    }
    obs3, _ = manager.step(frame, 3)
    assert obs3 is not None
    assert obs3.track_id == first_track_id
    assert manager.stats["raw_track_resets"] == 1
    assert manager.stats["net_track_resets"] == 0
    assert manager.stats["track_resets"] == 0
    assert manager.stats["track_rejoins"] == 1
    assert manager.recoverable_track is None


def test_rejoin_rejects_opposite_direction_candidate():
    global_roi = (0, 0, 300, 200)
    detector = FakeDetector(
        {
            global_roi: [
                {"bbox_xyxy": [100, 60, 108, 68], "score": 0.88},
            ]
        }
    )
    manager = _manager(
        detector,
        max_prediction_gap=0,
        max_possession_gap=0,
        min_conf_for_possession=1.0,
        rejoin_max_gap_frames=3,
        rejoin_max_dist_px=80.0,
        rejoin_max_size_ratio=2.0,
        rejoin_direction_min_speed_px=4.0,
        rejoin_direction_cos_min=0.25,
    )
    frame = _frame()

    obs0, _ = manager.step(frame, 0)
    assert obs0 is not None
    first_track_id = obs0.track_id

    detector.detections_by_tile = {
        global_roi: [
            {"bbox_xyxy": [120, 60, 128, 68], "score": 0.90},
        ]
    }
    obs1, _ = manager.step(frame, 1)
    assert obs1 is not None
    assert obs1.track_id == first_track_id

    detector.detections_by_tile = {}
    obs2, _ = manager.step(frame, 2)
    assert obs2 is None
    assert manager.recoverable_track is not None

    detector.detections_by_tile = {
        global_roi: [
            {"bbox_xyxy": [104, 60, 112, 68], "score": 0.91},
        ]
    }
    obs3, _ = manager.step(frame, 3)
    assert obs3 is not None
    assert obs3.track_id != first_track_id
    assert manager.stats["raw_track_resets"] == 1
    assert manager.stats["net_track_resets"] == 1
    assert manager.stats["track_rejoins"] == 0


def test_local_roi_expands_after_miss_and_recovers_candidate_outside_base_roi():
    global_roi = (0, 0, 300, 200)
    expanded_local_roi = (4, 0, 204, 154)
    detector = FakeDetector(
        {
            global_roi: [
                {"bbox_xyxy": [100, 60, 108, 68], "score": 0.88},
            ]
        }
    )
    manager = _manager(detector)
    frame = _frame()

    obs0, _ = manager.step(frame, 0)
    assert obs0 is not None
    obs1, _ = manager.step(frame, 1)
    assert obs1 is not None
    assert obs1.confirmed is True

    detector.detections_by_tile.clear()
    obs2, debug2 = manager.step(frame, 2)
    assert obs2 is not None
    assert obs2.mode == TrackMode.SHORT_OCCLUSION
    assert tuple(int(round(v)) for v in debug2["active_search_xyxy"]) == (44, 4, 164, 124)

    detector.detections_by_tile = {
        expanded_local_roi: [
            {"bbox_xyxy": [172, 70, 180, 78], "score": 0.82},
        ]
    }
    obs3, debug3 = manager.step(frame, 3)
    assert obs3 is not None
    assert obs3.source == "detection"
    assert obs3.search_mode == "local"
    assert obs3.search_scope == "local"
    assert tuple(int(round(v)) for v in debug3["active_search_xyxy"]) == expanded_local_roi
    assert manager.stats["expanded_local_searches"] >= 1


def test_cold_start_full_frame_fallback_acquires_ball_after_interval():
    base_roi = (0, 0, 150, 100)
    full_frame_roi = (0, 0, 300, 200)
    detector = FakeDetector(
        {
            full_frame_roi: [
                {"bbox_xyxy": [220, 120, 228, 128], "score": 0.83},
            ]
        }
    )
    manager = _manager(
        detector,
        base_roi_x1=0.5,
        base_roi_y1=0.5,
        full_frame_fallback_enabled=True,
        full_frame_cold_start_interval=2,
        full_frame_tile_rows=1,
        full_frame_tile_cols=1,
        full_frame_tile_upscale=1.0,
        full_frame_score_min=0.27,
        fallback_probation_frames=1,
    )
    frame = _frame()

    obs0, debug0 = manager.step(frame, 0)
    assert obs0 is None
    assert debug0["search_scope"] == "global_tiles_roi"
    assert tuple(int(round(v)) for v in debug0["active_search_xyxy"]) == base_roi

    obs1, _ = manager.step(frame, 1)
    assert obs1 is None

    obs2, debug2 = manager.step(frame, 2)
    assert obs2 is not None
    assert obs2.search_scope == "global_tiles_full_frame"
    assert debug2["search_scope"] == "global_tiles_full_frame"
    assert tuple(int(round(v)) for v in debug2["active_search_xyxy"]) == full_frame_roi
    assert manager.stats["full_frame_sweeps"] == 1
    assert manager.stats["cold_start_full_frame_hits"] == 1
    assert manager.stats["fallback_frames"] == 1


def test_idle_global_sweep_uses_initial_burst_before_cadence():
    detector = FakeDetector({})
    manager = _manager(
        detector,
        idle_global_sweep_interval=5,
        idle_global_sweep_burst_frames=5,
    )
    frame = _frame()

    debug_rows = []
    for frame_index in range(11):
        observation, debug = manager.step(frame, frame_index)
        assert observation is None
        debug_rows.append(debug)

    assert len(detector.calls) == 7
    assert manager.stats["global_sweeps"] == 7
    assert manager.stats["idle_global_sweep_skips"] == 4
    assert debug_rows[0]["search_scope"] == "global_tiles_roi"
    assert all(row["search_scope"] == "global_tiles_roi" for row in debug_rows[:6])
    assert all(row["search_scope"] == "idle_cadence_wait" for row in debug_rows[6:10])
    assert debug_rows[10]["search_scope"] == "global_tiles_roi"


def test_idle_global_sweep_confirms_ball_first_seen_after_burst():
    global_roi = (0, 0, 300, 200)
    detector = FakeDetector({})
    manager = _manager(
        detector,
        idle_global_sweep_interval=5,
        idle_global_sweep_burst_frames=5,
    )
    frame = _frame()

    for frame_index in range(10):
        observation, _ = manager.step(frame, frame_index)
        assert observation is None

    detector.detections_by_tile = {
        global_roi: [
            {"bbox_xyxy": [100, 60, 108, 68], "score": 0.88},
        ]
    }
    first_hit, _ = manager.step(frame, 10)
    second_hit, _ = manager.step(frame, 11)

    assert first_hit is not None
    assert first_hit.confirmed is False
    assert second_hit is not None
    assert second_hit.confirmed is True
    assert second_hit.track_id == first_hit.track_id


def test_full_frame_reacquire_recovers_same_track_after_roi_failure():
    base_roi = (0, 0, 150, 200)
    full_frame_roi = (0, 0, 300, 200)
    detector = FakeDetector(
        {
            base_roi: [
                {"bbox_xyxy": [96, 60, 104, 68], "score": 0.88},
            ]
        }
    )
    manager = _manager(
        detector,
        base_roi_x1=0.5,
        global_reacquire_starts_new_track=False,
        full_frame_fallback_enabled=True,
        full_frame_reacquire_after_misses=1,
        full_frame_tile_rows=1,
        full_frame_tile_cols=1,
        full_frame_tile_upscale=1.0,
        full_frame_score_min=0.27,
        fallback_probation_frames=1,
    )
    frame = _frame()

    obs0, _ = manager.step(frame, 0)
    assert obs0 is not None
    first_track_id = obs0.track_id

    obs1, _ = manager.step(frame, 1)
    assert obs1 is not None
    assert obs1.confirmed is True

    detector.detections_by_tile = {}
    obs2, debug2 = manager.step(frame, 2)
    assert obs2 is not None
    assert obs2.mode == TrackMode.SHORT_OCCLUSION
    assert debug2["search_scope"] == "local"

    detector.detections_by_tile = {
        full_frame_roi: [
            {"bbox_xyxy": [216, 60, 224, 68], "score": 0.90},
        ]
    }
    obs3, debug3 = manager.step(frame, 3)
    assert obs3 is not None
    assert obs3.track_id == first_track_id
    assert obs3.mode == TrackMode.REACQUIRE
    assert obs3.search_scope == "global_tiles_full_frame"
    assert debug3["search_scope"] == "global_tiles_full_frame"
    assert tuple(int(round(v)) for v in debug3["active_search_xyxy"]) == full_frame_roi
    assert manager.stats["full_frame_reacquire_successes"] == 1
    assert manager.stats["fallback_frames"] == 1


def test_cold_start_full_frame_probation_requires_second_confirmation():
    full_frame_roi = (0, 0, 300, 200)
    local_roi = (164, 64, 284, 184)
    detector = FakeDetector(
        {
            full_frame_roi: [
                {"bbox_xyxy": [220, 120, 228, 128], "score": 0.84},
            ],
            local_roi: [
                {"bbox_xyxy": [221, 121, 229, 129], "score": 0.86},
            ],
        }
    )
    manager = _manager(
        detector,
        base_roi_x1=0.5,
        base_roi_y1=0.5,
        full_frame_fallback_enabled=True,
        full_frame_cold_start_interval=2,
        full_frame_tile_rows=1,
        full_frame_tile_cols=1,
        full_frame_tile_upscale=1.0,
        full_frame_score_min=0.27,
        fallback_probation_frames=2,
        fallback_probation_max_dist_px=20.0,
    )
    frame = _frame()

    obs0, _ = manager.step(frame, 0)
    assert obs0 is None

    obs1, _ = manager.step(frame, 1)
    assert obs1 is None

    obs2, debug2 = manager.step(frame, 2)
    assert obs2 is None
    assert debug2["search_scope"] == "global_tiles_full_frame"
    assert debug2["fallback_probation_active"] is True
    assert manager.pending_fallback is not None
    assert manager.stats["cold_start_full_frame_hits"] == 0

    obs3, debug3 = manager.step(frame, 3)
    assert obs3 is not None
    assert obs3.search_scope == "local"
    assert debug3["fallback_probation_active"] is False
    assert tuple(int(round(v)) for v in debug3["active_search_xyxy"]) == local_roi
    assert manager.pending_fallback is None
    assert manager.stats["cold_start_full_frame_hits"] == 1
    assert manager.stats["full_frame_sweeps"] == 1


def test_reacquire_ranking_bias_prefers_same_track_candidate_over_far_jump():
    global_roi = (0, 0, 300, 200)
    detector = FakeDetector(
        {
            global_roi: [
                {"bbox_xyxy": [50, 40, 58, 48], "score": 0.88},
                {"bbox_xyxy": [106, 40, 114, 48], "score": 0.87},
            ]
        }
    )
    manager = _manager(
        detector,
        max_assoc_dist_px=160.0,
        reacquire_reseed_dist_px=70.0,
        reacquire_same_track_bonus=0.18,
        reacquire_new_track_penalty=0.20,
    )
    frame = _frame()

    obs0, _ = manager.step(frame, 0)
    assert obs0 is not None
    obs1, _ = manager.step(frame, 1)
    assert obs1 is not None

    predicted_center = manager._predict_center()
    assert predicted_center is not None

    near_candidate = BallCandidate(
        bbox_xyxy=np.asarray([136, 40, 144, 48], dtype=np.float32),
        score=0.55,
        center_xy=np.asarray([140, 44], dtype=np.float32),
        size_wh=np.asarray([8, 8], dtype=np.float32),
        area_px2=64.0,
        motion_score=0.0,
        source="detection",
        tile_id="r0c0",
    )
    far_candidate = BallCandidate(
        bbox_xyxy=np.asarray([236, 40, 244, 48], dtype=np.float32),
        score=0.95,
        center_xy=np.asarray([240, 44], dtype=np.float32),
        size_wh=np.asarray([8, 8], dtype=np.float32),
        area_px2=64.0,
        motion_score=0.0,
        source="detection",
        tile_id="r0c1",
    )

    selected = manager._rank_for_update(
        [far_candidate, near_candidate],
        predicted_center=predicted_center,
        misses=1,
        reacquire=True,
    )

    assert selected is not None
    assert np.allclose(selected.center_xy, near_candidate.center_xy)


def test_reacquire_ranking_prefers_directionally_consistent_candidate():
    global_roi = (0, 0, 300, 200)
    detector = FakeDetector(
        {
            global_roi: [
                {"bbox_xyxy": [100, 60, 108, 68], "score": 0.88},
            ]
        }
    )
    manager = _manager(
        detector,
        max_assoc_dist_px=160.0,
        reacquire_direction_min_speed_px=4.0,
        reacquire_direction_bonus=0.20,
        reacquire_opposite_direction_penalty=0.12,
    )
    frame = _frame()

    obs0, _ = manager.step(frame, 0)
    assert obs0 is not None

    detector.detections_by_tile = {
        global_roi: [
            {"bbox_xyxy": [120, 60, 128, 68], "score": 0.87},
        ]
    }
    obs1, _ = manager.step(frame, 1)
    assert obs1 is not None

    predicted_center = manager._predict_center()
    assert predicted_center is not None

    forward_candidate = BallCandidate(
        bbox_xyxy=np.asarray([136, 60, 144, 68], dtype=np.float32),
        score=0.55,
        center_xy=np.asarray([140, 64], dtype=np.float32),
        size_wh=np.asarray([8, 8], dtype=np.float32),
        area_px2=64.0,
        motion_score=0.0,
        source="detection",
        tile_id="r0c0",
    )
    backward_candidate = BallCandidate(
        bbox_xyxy=np.asarray([120, 60, 128, 68], dtype=np.float32),
        score=0.55,
        center_xy=np.asarray([124, 64], dtype=np.float32),
        size_wh=np.asarray([8, 8], dtype=np.float32),
        area_px2=64.0,
        motion_score=0.0,
        source="detection",
        tile_id="r0c1",
    )

    selected = manager._rank_for_update(
        [backward_candidate, forward_candidate],
        predicted_center=predicted_center,
        misses=1,
        reacquire=True,
    )

    assert selected is not None
    assert np.allclose(selected.center_xy, forward_candidate.center_xy)


def test_exit_gate_suppresses_prediction_when_track_leaves_frame_edge():
    global_roi = (0, 0, 300, 200)
    detector = FakeDetector(
        {
            global_roi: [
                {"bbox_xyxy": [260, 60, 268, 68], "score": 0.88},
            ]
        }
    )
    manager = _manager(
        detector,
        exit_gate_enabled=True,
        exit_edge_margin_px=20.0,
        exit_min_outward_speed_px=5.0,
        exit_full_frame_cooldown_frames=4,
    )
    frame = _frame()

    obs0, _ = manager.step(frame, 0)
    assert obs0 is not None

    detector.detections_by_tile = {
        global_roi: [
            {"bbox_xyxy": [285, 60, 293, 68], "score": 0.90},
        ]
    }
    obs1, _ = manager.step(frame, 1)
    assert obs1 is not None
    assert obs1.confirmed is True

    detector.detections_by_tile = {}
    obs2, _ = manager.step(frame, 2)

    assert obs2 is None
    assert manager.state is None
    assert manager.recoverable_track is None
    assert manager.stats["frame_exit_resets"] == 1
    assert manager.stats["frames_with_prediction"] == 0


def test_exit_gate_blocks_cold_start_full_frame_during_exit_cooldown():
    base_roi = (0, 0, 270, 200)
    full_frame_roi = (0, 0, 300, 200)
    detector = FakeDetector(
        {
            base_roi: [
                {"bbox_xyxy": [240, 60, 248, 68], "score": 0.88},
            ],
            full_frame_roi: [
                {"bbox_xyxy": [120, 80, 128, 88], "score": 0.92},
            ],
        }
    )
    manager = _manager(
        detector,
        base_roi_x1=0.9,
        full_frame_fallback_enabled=True,
        full_frame_cold_start_interval=1,
        full_frame_reacquire_after_misses=1,
        full_frame_tile_rows=1,
        full_frame_tile_cols=1,
        full_frame_score_min=0.27,
        fallback_probation_frames=1,
        exit_gate_enabled=True,
        exit_edge_margin_px=40.0,
        exit_min_outward_speed_px=4.0,
        exit_full_frame_cooldown_frames=3,
    )
    frame = _frame()

    obs0, _ = manager.step(frame, 0)
    assert obs0 is not None

    detector.detections_by_tile = {
        base_roi: [
            {"bbox_xyxy": [252, 60, 260, 68], "score": 0.90},
        ],
        full_frame_roi: [
            {"bbox_xyxy": [120, 80, 128, 88], "score": 0.92},
        ],
    }
    obs1, _ = manager.step(frame, 1)
    assert obs1 is not None

    detector.detections_by_tile = {
        full_frame_roi: [
            {"bbox_xyxy": [120, 80, 128, 88], "score": 0.92},
        ],
    }
    obs2, _ = manager.step(frame, 2)
    assert obs2 is None
    assert manager.stats["frame_exit_resets"] == 1

    obs3, _ = manager.step(frame, 3)
    assert obs3 is None
    assert manager.stats["frame_exit_full_frame_blocks"] >= 1
    assert manager.stats["full_frame_sweeps"] == 0


def test_strict_no_ball_gate_probates_idle_global_candidate_before_emit():
    global_roi = (0, 0, 300, 200)
    detector = FakeDetector(
        {
            global_roi: [
                {"bbox_xyxy": [100, 60, 108, 68], "score": 0.90},
            ]
        }
    )
    manager = _manager(
        detector,
        strict_no_ball_gate_enabled=True,
        global_acquire_probation_frames=3,
        candidate_probation_min_total_displacement_px=2.0,
        candidate_probation_max_frames=4,
    )
    frame = _frame()

    obs0, debug0 = manager.step(frame, 0)

    assert obs0 is None
    assert debug0["fallback_probation_active"] is True
    assert manager.pending_fallback is not None
    assert manager.stats["candidate_probation_starts"] == 1
    assert manager.stats["frames_with_detection"] == 0


def test_strict_no_ball_gate_commits_moving_global_candidate_after_confirmation():
    global_roi = (0, 0, 300, 200)
    detector = FakeDetector(
        {
            global_roi: [
                {"bbox_xyxy": [100, 60, 108, 68], "score": 0.90},
            ]
        }
    )
    manager = _manager(
        detector,
        strict_no_ball_gate_enabled=True,
        global_acquire_probation_frames=3,
        candidate_probation_min_total_displacement_px=2.0,
        candidate_probation_max_frames=5,
    )
    frame = _frame()

    obs0, _ = manager.step(frame, 0)
    assert obs0 is None

    detector.detections_by_tile = {
        global_roi: [
            {"bbox_xyxy": [101, 60, 109, 68], "score": 0.91},
        ]
    }
    obs1, _ = manager.step(frame, 1)
    assert obs1 is None

    detector.detections_by_tile = {
        global_roi: [
            {"bbox_xyxy": [104, 60, 112, 68], "score": 0.92},
        ]
    }
    obs2, debug2 = manager.step(frame, 2)

    assert obs2 is not None
    assert obs2.source == "detection"
    assert obs2.search_scope == "global_tiles_roi"
    assert obs2.confirmed is True
    assert debug2["fallback_probation_active"] is False
    assert manager.pending_fallback is None
    assert manager.state is not None
    assert manager.state.hits == 3
    assert np.allclose(manager.state.velocity_xy, np.asarray([2.0, 0.0], dtype=np.float32))
    assert manager.stats["candidate_probation_commits"] == 1


def test_strict_no_ball_gate_rejects_static_global_candidate():
    global_roi = (0, 0, 300, 200)
    detector = FakeDetector(
        {
            global_roi: [
                {"bbox_xyxy": [100, 60, 108, 68], "score": 0.90},
            ]
        }
    )
    manager = _manager(
        detector,
        strict_no_ball_gate_enabled=True,
        global_acquire_probation_frames=3,
        candidate_probation_min_total_displacement_px=2.0,
        candidate_probation_max_frames=4,
    )
    frame = _frame()

    observations = []
    for frame_index in range(4):
        detector.detections_by_tile = {
            global_roi: [
                {"bbox_xyxy": [100, 60, 108, 68], "score": 0.90},
            ]
        }
        obs, _ = manager.step(frame, frame_index)
        observations.append(obs)

    assert observations == [None, None, None, None]
    assert manager.pending_fallback is None
    assert manager.state is None
    assert manager.stats["candidate_probation_rejects"] == 1
    assert manager.stats["frames_with_detection"] == 0


def test_post_track_loss_cooldown_blocks_global_false_reacquire():
    global_roi = (0, 0, 300, 200)
    detector = FakeDetector(
        {
            global_roi: [
                {"bbox_xyxy": [100, 60, 108, 68], "score": 0.90},
            ]
        }
    )
    manager = _manager(
        detector,
        strict_no_ball_gate_enabled=True,
        max_prediction_gap=0,
        max_possession_gap=0,
        min_conf_for_possession=1.0,
        post_track_loss_broad_search_cooldown_frames=10,
        post_track_loss_broad_search_min_hits=2,
        post_track_loss_broad_search_score_min=0.97,
        post_track_loss_allow_rejoin=False,
    )
    frame = _frame()

    obs0, _ = manager.step(frame, 0)
    assert obs0 is not None
    obs1, _ = manager.step(frame, 1)
    assert obs1 is not None
    assert obs1.confirmed is True

    detector.detections_by_tile = {}
    obs2, _ = manager.step(frame, 2)
    assert obs2 is None
    assert manager.state is None
    assert manager.post_track_loss_broad_search_cooldown_until == 12

    detector.detections_by_tile = {
        global_roi: [
            {"bbox_xyxy": [150, 90, 158, 98], "score": 0.94},
        ]
    }
    obs3, _ = manager.step(frame, 3)

    assert obs3 is None
    assert manager.state is None
    assert manager.pending_fallback is None
    assert manager.stats["post_track_loss_broad_search_blocks"] >= 1


def test_post_track_loss_cooldown_allows_extreme_confidence_override_with_probation():
    global_roi = (0, 0, 300, 200)
    detector = FakeDetector(
        {
            global_roi: [
                {"bbox_xyxy": [100, 60, 108, 68], "score": 0.90},
            ]
        }
    )
    manager = _manager(
        detector,
        strict_no_ball_gate_enabled=True,
        global_acquire_probation_frames=2,
        candidate_probation_min_total_displacement_px=1.0,
        max_prediction_gap=0,
        max_possession_gap=0,
        min_conf_for_possession=1.0,
        post_track_loss_broad_search_cooldown_frames=10,
        post_track_loss_broad_search_min_hits=2,
        post_track_loss_broad_search_score_min=0.97,
        post_track_loss_allow_rejoin=False,
    )
    frame = _frame()

    obs0, _ = manager.step(frame, 0)
    assert obs0 is None
    detector.detections_by_tile = {
        global_roi: [
            {"bbox_xyxy": [102, 60, 110, 68], "score": 0.91},
        ]
    }
    obs1, _ = manager.step(frame, 1)
    assert obs1 is not None
    assert obs1.confirmed is True

    detector.detections_by_tile = {}
    obs2, _ = manager.step(frame, 2)
    assert obs2 is None

    detector.detections_by_tile = {
        global_roi: [
            {"bbox_xyxy": [150, 90, 158, 98], "score": 0.98},
        ]
    }
    obs3, _ = manager.step(frame, 3)
    assert obs3 is None
    assert manager.pending_fallback is not None

    detector.detections_by_tile = {
        global_roi: [
            {"bbox_xyxy": [152, 90, 160, 98], "score": 0.99},
        ]
    }
    obs4, _ = manager.step(frame, 4)

    assert obs4 is not None
    assert obs4.source == "detection"
    assert obs4.confirmed is True
    assert manager.state is not None
    assert manager.state.hits == 2
    assert np.allclose(manager.state.velocity_xy, np.asarray([2.0, 0.0], dtype=np.float32))
    assert manager.stats["post_track_loss_high_conf_overrides"] >= 1


def test_continuity_gate_does_not_delay_normal_track_confirmation():
    global_roi = (0, 0, 300, 200)
    detector = FakeDetector({})
    manager = _manager(
        detector,
        full_frame_fallback_enabled=False,
        continuity_confirm_gate_enabled=True,
        continuity_confirm_min_hits=3,
        continuity_confirm_min_score=0.85,
    )
    frame = _frame()

    for idx in range(2):
        x = 100 + idx * 3
        detector.detections_by_tile = {
            global_roi: [{"bbox_xyxy": [x, 60, x + 8, 68], "score": 0.70}],
        }
        obs, _ = manager.step(frame, idx)
        assert obs is not None
        assert manager.pending_fallback is None
        assert obs.confirmed is (idx == 1)

    assert manager.state is not None
    assert manager.state.hits == 2
    assert manager.state.consecutive_high_score_hits == 0


def test_continuity_gate_rejects_teleport_after_confirmation():
    detector = FakeDetector({})
    manager = _manager(
        detector,
        full_frame_fallback_enabled=False,
        continuity_confirm_gate_enabled=True,
        continuity_confirm_min_hits=3,
        continuity_confirm_min_score=0.85,
        continuity_confirm_max_jump_px=24.0,
        max_prediction_gap=2,
    )
    frame = _frame()

    for idx in range(3):
        x = 100 + idx * 3
        detector.detections_by_tile = {
            "__any__": [{"bbox_xyxy": [x, 60, x + 8, 68], "score": 0.90}],
        }
        obs, _ = manager.step(frame, idx)
        assert obs is not None

    assert manager.state is not None
    assert manager.state.consecutive_high_score_hits == 3

    detector.detections_by_tile = {
        "__any__": [{"bbox_xyxy": [220, 60, 228, 68], "score": 0.92}],
    }
    obs_jump, _ = manager.step(frame, 3)
    assert manager.stats["continuity_jump_rejects"] >= 1
    assert obs_jump is not None
    assert obs_jump.source == "prediction"
    assert obs_jump.center_xy[0] < 150.0


def test_continuity_gate_low_score_resets_high_score_streak():
    detector = FakeDetector({})
    manager = _manager(
        detector,
        full_frame_fallback_enabled=False,
        continuity_confirm_gate_enabled=True,
        continuity_confirm_min_hits=3,
        continuity_confirm_min_score=0.85,
    )
    frame = _frame()

    for idx in range(3):
        x = 100 + idx * 3
        detector.detections_by_tile = {
            "__any__": [{"bbox_xyxy": [x, 60, x + 8, 68], "score": 0.90}],
        }
        manager.step(frame, idx)
    assert manager.state.consecutive_high_score_hits == 3

    detector.detections_by_tile = {
        "__any__": [{"bbox_xyxy": [112, 62, 120, 70], "score": 0.70}],
    }
    obs, _ = manager.step(frame, 3)
    assert obs is not None
    assert obs.source == "detection"
    assert obs.confirmed is True
    assert manager.state.consecutive_high_score_hits == 0
    assert manager.stats["continuity_score_streak_resets"] == 1


class ScriptedSceneDetector:
    """Returns every scripted object whose centre lies inside the searched ROI (absolute boxes)."""

    def __init__(self, objects_at):
        self.objects_at = objects_at
        self.frame_index = 0

    def detect(self, frame_bgr, roi_xyxy, upscale, raw_threshold):
        x0, y0, x1, y1 = [float(v) for v in roi_xyxy]
        out = []
        for cx, cy, score in self.objects_at(self.frame_index):
            if x0 <= cx <= x1 and y0 <= cy <= y1:
                out.append(
                    RoiDetection(bbox_xyxy=np.asarray([cx - 4, cy - 4, cx + 4, cy + 4], np.float32), score=score)
                )
        return out


def _disc_then_ball(frame_index):
    """A marker disc that never moves (always confident) and, from frame 10, a ball rolling to and fro."""
    objects = [(60.0, 60.0, 0.92)]
    if frame_index >= 10:
        phase = (frame_index - 10) % 120
        x = 160.0 + (phase if phase < 60 else 120 - phase) * 2.0
        objects.append((x, 150.0, 0.6))
    return objects


def _run(detector, manager, frames):
    centres = []
    for frame_index in range(frames):
        detector.frame_index = frame_index
        obs, _ = manager.step(_frame(), frame_index)
        centres.append(None if obs is None else (float(obs.center_xy[0]), float(obs.center_xy[1])))
    return centres


def _static_manager(detector, **overrides):
    return _manager(
        detector,
        local_roi_half_w_px=30.0,
        local_roi_half_h_px=30.0,
        global_sweep_interval=1000,
        full_frame_fallback_enabled=True,
        full_frame_reacquire_after_misses=1,
        full_frame_tile_rows=1,
        full_frame_tile_cols=1,
        full_frame_tile_upscale=1.0,
        full_frame_score_min=0.27,
        fallback_probation_frames=1,
        static_spot_survey_interval=5,
        static_spot_min_frames=30,
        static_spot_min_hits=3,
        static_spot_competitor_window_frames=15,
        **overrides,
    )


def test_confident_static_disc_locks_the_tracker_without_static_spot_memory():
    detector = ScriptedSceneDetector(_disc_then_ball)
    centres = _run(detector, _static_manager(detector), 200)
    tail = [c for c in centres[100:] if c is not None]
    assert tail and all(abs(x - 60.0) < 5 and abs(y - 60.0) < 5 for x, y in tail)


def test_static_spot_memory_releases_the_disc_and_follows_the_moving_ball():
    detector = ScriptedSceneDetector(_disc_then_ball)
    manager = _static_manager(detector, static_spot_memory_enabled=True)
    centres = _run(detector, manager, 200)
    tail = [c for c in centres[100:] if c is not None]
    assert len(tail) >= 80
    assert all(abs(y - 150.0) < 5 for _x, y in tail), "after release the tracker must follow the rolling ball"
    assert manager.stats["static_spots_created"] >= 1
    assert manager.stats["static_spot_suppressed_candidates"] > 0


def test_static_spot_memory_keeps_a_ball_resting_alone():
    detector = ScriptedSceneDetector(lambda frame_index: [(60.0, 60.0, 0.92)])
    manager = _static_manager(detector, static_spot_memory_enabled=True)
    centres = _run(detector, manager, 200)
    assert sum(c is not None for c in centres[100:]) >= 95
    assert manager.stats["static_spot_suppressed_candidates"] == 0


def test_static_spots_can_be_dropped_without_a_competitor():
    detector = ScriptedSceneDetector(lambda frame_index: [(60.0, 60.0, 0.92)])
    manager = _static_manager(detector, static_spot_memory_enabled=True, static_spot_require_competitor=False)
    centres = _run(detector, manager, 200)
    assert sum(c is not None for c in centres[100:]) <= 5, "a spot static for min_frames is never the ball"
    assert manager.stats["static_spot_suppressed_candidates"] > 0


def _jittery_disc_then_ball(frame_index):
    """As _disc_then_ball, but one disc sighting in fifteen lands 9 px off (more than static_spot_max_wander_px),
    never on a survey frame."""
    objects = _disc_then_ball(frame_index)
    if frame_index % 15 == 7:
        objects[0] = (69.0, 60.0, 0.92)
    return objects


def test_one_stray_sighting_in_fifteen_keeps_the_strict_rule_from_learning_the_disc():
    detector = ScriptedSceneDetector(_jittery_disc_then_ball)
    manager = _static_manager(detector, static_spot_memory_enabled=True)
    centres = _run(detector, manager, 200)
    tail = [c for c in centres[100:] if c is not None]
    assert tail and all(abs(y - 60.0) < 5 for _x, y in tail), "the strict rule never sees the disc still for long"
    assert manager.stats["static_spots_created"] == 0


def test_mostly_still_rule_learns_a_jittery_disc_and_follows_the_moving_ball():
    detector = ScriptedSceneDetector(_jittery_disc_then_ball)
    manager = _static_manager(detector, static_spot_memory_enabled=True, static_spot_still_fraction=0.85)
    centres = _run(detector, manager, 200)
    tail = [c for c in centres[100:] if c is not None]
    assert len(tail) >= 80
    assert all(abs(y - 150.0) < 5 for _x, y in tail), "after release the tracker must follow the rolling ball"
    assert manager.stats["static_spots_created"] >= 1


def test_off_pitch_guard_keeps_the_strict_rule_on_the_pitch():
    still = dict(static_spot_memory_enabled=True, static_spot_still_fraction=0.85, static_spot_still_off_pitch_m=0.5)
    on_pitch = ScriptedSceneDetector(_jittery_disc_then_ball)
    manager = _static_manager(on_pitch, still_guard=_pitch_from_row(0), **still)  # the disc is on the pitch
    tail = [c for c in _run(on_pitch, manager, 200)[100:] if c is not None]
    assert tail and all(abs(y - 60.0) < 5 for _x, y in tail)
    assert manager.stats["static_spots_created"] == 0

    off_pitch = ScriptedSceneDetector(_jittery_disc_then_ball)
    # The disc (y = 60) is off the pitch, the ball (y = 150) on it.
    manager = _static_manager(off_pitch, still_guard=_pitch_from_row(100), **still)
    tail = [c for c in _run(off_pitch, manager, 200)[100:] if c is not None]
    assert len(tail) >= 80 and all(abs(y - 150.0) < 5 for _x, y in tail)


def _two_spare_balls_then_ball(frame_index):
    """As _disc_then_ball, with a second still ball 10.3 px from the first (outside a learned spot's 10 px, inside
    a place's 12 px), sighted in one frame of four: QF-2's right camera, two spare balls side by side behind the
    goal line."""
    objects = _disc_then_ball(frame_index)
    if frame_index % 4 == 1:
        objects.append((69.0, 55.0, 0.9))
    return objects


def test_two_still_balls_in_one_place_keep_the_mostly_still_rule_from_learning_either():
    still = dict(static_spot_memory_enabled=True, static_spot_still_fraction=0.9, static_spot_still_off_pitch_m=0.5)
    detector = ScriptedSceneDetector(_two_spare_balls_then_ball)
    manager = _static_manager(detector, still_guard=_pitch_from_row(100), **still)
    tail = [c for c in _run(detector, manager, 200)[100:] if c is not None]
    assert tail and all(abs(y - 60.0) < 8 for _x, y in tail), "the lock stays on the spare balls"
    assert manager.stats["static_spots_created"] == 0


def test_split_neighbours_learns_both_still_balls_off_the_pitch_and_follows_the_moving_ball():
    still = dict(
        static_spot_memory_enabled=True,
        static_spot_still_fraction=0.9,
        static_spot_still_off_pitch_m=0.5,
        static_spot_split_neighbours=True,
    )
    detector = ScriptedSceneDetector(_two_spare_balls_then_ball)
    manager = _static_manager(detector, still_guard=_pitch_from_row(100), **still)
    tail = [c for c in _run(detector, manager, 200)[100:] if c is not None]
    assert len(tail) >= 80 and all(abs(y - 150.0) < 5 for _x, y in tail), "after release it follows the ball"
    spots = sorted((round(s["x"]), round(s["y"])) for s in manager.static_spot_history)
    assert spots == [(60, 60), (69, 55)], "both spare balls, and nothing on the pitch"
    assert manager.stats["static_spot_neighbour_splits"] >= 1

    # On the pitch nothing changes: the strict rule, so a jittery resting ball is not learned.
    on_pitch = ScriptedSceneDetector(_jittery_disc_then_ball)
    manager = _static_manager(on_pitch, still_guard=_pitch_from_row(0), **still)
    tail = [c for c in _run(on_pitch, manager, 200)[100:] if c is not None]
    assert tail and all(abs(y - 60.0) < 5 for _x, y in tail)
    assert manager.stats["static_spots_created"] == 0
    assert "static_spot_neighbour_splits" not in manager.stats


def test_off_pitch_guard_needs_a_mask():
    config = BallTrackConfig(
        static_spot_memory_enabled=True, static_spot_still_fraction=0.9, static_spot_still_off_pitch_m=0.5
    )
    try:
        BallTrackManagerV2(detector=None, frame_width=300, frame_height=200, config=config)
    except ValueError as exc:
        assert "still_guard" in str(exc)
    else:
        raise AssertionError("a guarded mostly-still rule without a mask must be refused")


class RecordingSceneDetector(ScriptedSceneDetector):
    def __init__(self, objects_at):
        super().__init__(objects_at)
        self.rois = []

    def detect(self, frame_bgr, roi_xyxy, upscale, raw_threshold):
        self.rois.append([float(v) for v in roi_xyxy])
        return super().detect(frame_bgr, roi_xyxy, upscale, raw_threshold)


def _pitch_from_row(y_px, cell_px=8):
    """A 300 x 200 frame whose pitch starts at y_px; everything above it is the next ground over."""
    inside = np.zeros((int(np.ceil(200 / cell_px)), int(np.ceil(300 / cell_px))), dtype=bool)
    inside[int(y_px // cell_px) :, :] = True
    return FieldOfPlayMask(inside=inside, cell_px=cell_px, margin_m=3.0)


def _two_games(frame_index):
    """The next ground's ball (confident) above the fence and ours (less so) on the pitch, both moving."""
    sway = 40.0 * np.sin(frame_index / 8.0)
    return [(150.0 + sway, 20.0, 0.9), (150.0 - sway, 130.0, 0.6)]


def _fop_manager(detector, field_of_play=None, **overrides):
    config = BallTrackConfig(
        base_roi_x0=0.0,
        base_roi_y0=0.0,
        base_roi_x1=1.0,
        base_roi_y1=1.0,
        tile_rows=4,
        tile_cols=1,
        tile_overlap_x=0.0,
        tile_overlap_y=0.0,
        global_tile_upscale=1.0,
        local_roi_upscale=1.0,
        local_roi_half_w_px=60.0,
        local_roi_half_h_px=40.0,
        min_confirm_hits=2,
        global_sweep_interval=1,
        **overrides,
    )
    return BallTrackManagerV2(
        detector=detector, frame_width=300, frame_height=200, config=config, field_of_play=field_of_play
    )


def test_without_the_field_of_play_filter_the_next_grounds_ball_wins():
    detector = RecordingSceneDetector(_two_games)
    centres = _run(detector, _fop_manager(detector), 120)
    tail = [c for c in centres[60:] if c is not None]
    assert tail and all(y < 30 for _x, y in tail)


def test_field_of_play_filter_follows_our_ball_and_never_searches_the_next_ground():
    detector = RecordingSceneDetector(_two_games)
    manager = _fop_manager(detector, _pitch_from_row(56), field_of_play_filter_enabled=True)
    centres = _run(detector, manager, 120)
    tail = [c for c in centres[60:] if c is not None]
    assert len(tail) >= 55 and all(abs(y - 130.0) < 5 for _x, y in tail)
    assert not any(roi[3] <= 50 for roi in detector.rois), "the tile above the fence must be skipped"
    assert manager.stats["field_of_play_tiles_skipped"] > 0


def test_field_of_play_filter_keeps_a_ball_in_the_air_above_the_fence():
    def lofted(frame_index):  # rises from the pitch to above the fence line, still followed locally
        return [(150.0, max(20.0, 150.0 - 3.0 * frame_index), 0.8)]

    detector = RecordingSceneDetector(lofted)
    manager = _fop_manager(detector, _pitch_from_row(56), field_of_play_filter_enabled=True)
    centres = _run(detector, manager, 80)
    assert all(c is not None and c[1] < 30 for c in centres[50:80])


def test_field_of_play_filter_needs_a_mask():
    try:
        _fop_manager(ScriptedSceneDetector(_two_games), field_of_play_filter_enabled=True)
    except ValueError as exc:
        assert "FieldOfPlayMask" in str(exc)
    else:
        raise AssertionError("enabling the filter without a mask must fail")


def test_frames_on_static_spots_respects_radius_and_lifetime():
    spots = [{"x": 100.0, "y": 100.0, "first": 10, "last": 50}]
    centres = {5: (100.0, 100.0), 20: (104.0, 103.0), 30: (120.0, 100.0), 60: (100.0, 100.0)}
    assert frames_on_static_spots(centres, spots, 10.0) == [20]


def test_a_learned_spot_also_drops_what_was_reported_there_before_it_was_learned():
    detector = ScriptedSceneDetector(_disc_then_ball)
    manager = _static_manager(detector, static_spot_memory_enabled=True)
    centres = _run(detector, manager, 200)
    reported = {i: c for i, c in enumerate(centres) if c is not None}
    on_disc = [i for i, (x, y) in reported.items() if abs(x - 60.0) < 5 and abs(y - 60.0) < 5]
    assert on_disc, "the tracker sat on the disc before it learned the disc was static"
    dropped = frames_on_static_spots(reported, manager.static_spot_history, manager.config.static_spot_radius_px)
    assert set(on_disc) <= set(dropped)
    assert all(abs(reported[i][1] - 150.0) > 5 for i in dropped), "the rolling ball is never dropped"
