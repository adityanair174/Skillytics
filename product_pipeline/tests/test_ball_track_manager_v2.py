import numpy as np

from product_pipeline.ball_track_manager_v2 import (
    BallTrackConfig,
    BallTrackManagerV2,
    RoiDetection,
    TrackMode,
)


class FakeDetector:
    def __init__(self, detections_by_tile):
        self.detections_by_tile = detections_by_tile
        self.calls = []

    def detect(self, frame_bgr, roi_xyxy, upscale, raw_threshold):
        key = tuple(int(round(v)) for v in roi_xyxy.tolist())
        self.calls.append(key)
        payload = self.detections_by_tile.get(key, [])
        return [
            RoiDetection(bbox_xyxy=np.asarray(item["bbox_xyxy"], dtype=np.float32), score=float(item["score"]))
            for item in payload
        ]


def _frame():
    return np.zeros((200, 300, 3), dtype=np.uint8)


def _manager(detector):
    config = BallTrackConfig(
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
        min_confirm_hits=2,
        max_prediction_gap=1,
        max_possession_gap=3,
        global_sweep_interval=1,
    )
    return BallTrackManagerV2(detector=detector, frame_width=300, frame_height=200, config=config)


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
