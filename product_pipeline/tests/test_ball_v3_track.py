"""Ball tracker V3's camera entry point (ball_v3/track.py) and the --ball-tracker switch."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import product_pipeline.ball_proposer as ball_proposer_module
import pytest
from product_pipeline.ball_track_manager_v2 import RoiDetection
from product_pipeline.ball_tracking import _observation_to_frame_entry, load_ball_track_config
from product_pipeline.ball_v3.track import run_ball_tracking_v3_single_camera
from product_pipeline.calibrate_field import load_field_spec
from product_pipeline.gpu.live_slices import finish_job
from product_pipeline.job_worker import _settings_to_cli_args
from product_pipeline.run_game import _validate_inputs, build_parser

ROOT = Path(__file__).resolve().parents[1]
FRAMES, SPARE = 300, (40, 170)
CONFIG = replace(load_ball_track_config(), field_of_play_filter_enabled=False)


def ball_at(f: int):
    return (60 + 0.7 * f, 40 + 0.3 * f)


def _video(path: Path) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (300, 200))
    for f in range(FRAMES):
        image = np.zeros((200, 300, 3), np.uint8)
        for cx, cy in (SPARE, ball_at(f)):
            cv2.rectangle(image, (int(cx) - 3, int(cy) - 3), (int(cx) + 3, int(cy) + 3), (255, 255, 255), -1)
        writer.write(image)
    writer.release()


class _BrightSpots:
    """Finds the white squares inside each crop: the pixels decide, not the frame number."""

    def detect_batch(self, frame_bgr, rois, upscale, raw_threshold):
        out = []
        for roi in rois:
            x0, y0, x1, y1 = [int(v) for v in roi]
            gray = cv2.cvtColor(frame_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
            n, _labels, boxes, _ = cv2.connectedComponentsWithStats((gray > 128).astype(np.uint8))
            out.append(
                [
                    RoiDetection(np.asarray([x0 + x, y0 + y, x0 + x + w, y0 + y + h], np.float32), 0.7)
                    for x, y, w, h, _ in boxes[1:n]
                ]
            )
        return out


class _MotionProposer:
    """The moving square, found by frame differencing, as the real proposer would find it."""

    def __init__(self, *args, **kwargs) -> None:
        self.prev, self.cur = None, None

    def push(self, frame_bgr, frame_index) -> None:
        self.prev, self.cur = self.cur, cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

    def propose(self, top_k, min_score):
        if self.prev is None:
            return None
        diff = cv2.absdiff(self.cur, self.prev)
        y, x = np.unravel_index(int(np.argmax(diff)), diff.shape)
        return [SimpleNamespace(x_px=float(x), y_px=float(y), score=0.9)] if diff.max() > 0 else []


@pytest.fixture
def tracked(tmp_path, monkeypatch):
    monkeypatch.setattr(ball_proposer_module, "BallProposer", _MotionProposer)
    video = tmp_path / "cam.avi"
    _video(video)
    return run_ball_tracking_v3_single_camera(
        video_path=video,
        camera_id="left",
        weights_path=Path("unused.pth"),
        model_name="rfdetr-base",
        homography_img_to_field=np.eye(3),
        field_spec=load_field_spec(ROOT / "calibration" / "field_template.yaml"),
        config=CONFIG,
        detector=_BrightSpots(),
        proposer_weights=Path("unused.pt"),
        candidates_out=tmp_path / "candidates.json.gz",
    )


def test_v3_follows_the_moving_ball_and_never_reports_the_spare_one(tracked, tmp_path) -> None:
    frames = tracked["frames"]
    assert [row["frame_index"] for row in frames] == list(range(FRAMES))
    seen = [row for row in frames if row["ball_detected"]]
    assert len(seen) >= 0.9 * FRAMES
    for row in seen:
        bx, by = ball_at(row["frame_index"])
        assert np.hypot(row["center_px"][0] - bx, row["center_px"][1] - by) < 3.0
    assert any(abs(s["x_px"] - SPARE[0]) < 3 and abs(s["y_px"] - SPARE[1]) < 3 for s in tracked["static_spots"])
    assert tracked["stats"]["tracker"] == "v3" and (tmp_path / "candidates.json.gz").exists()


def test_v3_rows_are_v2_rows(tracked) -> None:
    v2_like = _observation_to_frame_entry(
        observation=SimpleNamespace(
            confirmed=True,
            center_xy=np.array([1.0, 2.0]),
            score=0.5,
            source="detection",
            mode=SimpleNamespace(value="visible"),
            track_id=7,
            bbox_xyxy=np.array([0.0, 1.0, 2.0, 3.0]),
            size_wh=np.array([2.0, 2.0]),
        ),
        frame_index=0,
        camera_id="left",
        homography=np.eye(3),
        field_spec=load_field_spec(ROOT / "calibration" / "field_template.yaml"),
    )
    detected = [row for row in tracked["frames"] if row["ball_detected"]]
    assert {frozenset(row) for row in detected} == {frozenset(v2_like)}
    assert {row["mode"] for row in detected} <= {"visible", "short_occlusion"}
    assert set(tracked) >= {"camera_id", "fps", "total_frames", "frames", "stats", "field_of_play", "static_spots"}


def _args(tmp_path: Path, *extra: str):
    return build_parser().parse_args(
        [
            "--left-video",
            str(ROOT / "samples" / "tiny_left.mp4"),
            "--right-video",
            str(ROOT / "samples" / "tiny_right.mp4"),
            "--calibration-points",
            str(ROOT / "samples" / "tiny_calibration_points.yaml"),
            "--field-spec",
            str(ROOT / "calibration" / "field_template.yaml"),
            "--output-dir",
            str(tmp_path / "out"),
            *extra,
        ]
    )


def test_v2_stays_the_default_and_v3_needs_the_proposer(tmp_path: Path) -> None:
    assert _args(tmp_path).ball_tracker == "v2"
    weights = tmp_path / "ball.pth"
    weights.write_bytes(b"x")
    args = _args(tmp_path, "--ball-weights", str(weights), "--ball-tracker", "v3")
    with pytest.raises(ValueError, match="needs the motion proposer"):
        _validate_inputs(args)


def test_cloud_jobs_pass_the_switch_to_slices_but_not_to_the_finish() -> None:
    assert _settings_to_cli_args({"ball_tracker": "v3"}) == ["--ball-tracker", "v3"]
    state = {"ground_id": "g", "match_id": "m", "slices": [{"index": 0, "final": True}]}
    settings = {"ball_tracker": "v3", "ball_weights": "/models/b.pth", "ball_proposer": "/models/p.pt"}
    job = finish_job(state, "bucket", "matches/g/m", {}, settings, "jobs")
    assert "ball_tracker" not in job["settings"] and "ball_weights" not in job["settings"]
