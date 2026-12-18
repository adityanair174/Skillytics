"""A match split into time chunks and stitched back gives what one whole-video run gives."""

from __future__ import annotations

import json
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import product_pipeline.gpu.match_chunks as match_chunks_module
import product_pipeline.run_game as run_game_module
import pytest
import supervision as sv
from product_pipeline.ball_track_manager_v2 import BallTrackConfig
from product_pipeline.compute_profile import ComputeProfile
from product_pipeline.detect_track import VideoDetectorTracker
from product_pipeline.gpu.match_chunks import (
    BALL_WARMUP_FRAMES,
    CHUNK_ALIGN_FRAMES,
    PLAYER_WARMUP_FRAMES,
    Chunk,
    join_ball_tracks,
    merge_chunks,
    plan_chunks,
    stitch_player_tracks,
)


def test_plan_covers_every_frame_on_aligned_boundaries() -> None:
    plan = plan_chunks(8806, 4)
    assert [(c.start, c.end) for c in plan] == [(0, 2280), (2280, 4560), (4560, 6840), (6840, 8806)]
    assert all(c.start % CHUNK_ALIGN_FRAMES == 0 for c in plan)
    assert [c.player_from for c in plan] == [0, 2280 - PLAYER_WARMUP_FRAMES, 4560 - 120, 6840 - 120]
    assert [c.ball_from for c in plan] == [0, 2280 - BALL_WARMUP_FRAMES, 4560 - 960, 6840 - 960]
    assert len(plan_chunks(500, 4)) == 3  # a short video makes fewer chunks than asked for
    assert plan_chunks(100, 1) == [Chunk(0, 0, 100)]
    with pytest.raises(ValueError):
        plan_chunks(0, 3)


def _payload(frames):
    """frames: {frame_index: [(track_id, x), ...]} -> a detections payload with 10x20 boxes at x."""
    return {
        "camera_id": "left",
        "video_meta": {"num_frames": 99},
        "frames": [
            {
                "frame_index": index,
                "timestamp_s": index / 30.0,
                "tracks": [
                    {"local_track_id": tid, "class_name": "person", "bbox_xyxy": [x, 0.0, x + 10.0, 20.0]}
                    for tid, x in rows
                ],
            }
            for index, rows in sorted(frames.items())
        ],
    }


def test_stitching_links_tracks_through_the_shared_warmup_frames() -> None:
    chunks = [Chunk(0, 0, 6), Chunk(1, 6, 10)]  # chunk 1 warms up from frame 0 (PLAYER_WARMUP_FRAMES)
    # Chunk 0 (raw ids 5 and 9): a player at x=1+f and one at x=50 from frame 2.
    first = _payload({f: [(5, 1.0 + f)] + ([(9, 50.0)] if f >= 2 else []) for f in range(6)})
    # Chunk 1 saw the same detections in its warm-up under its own ids (0 and 1), then a new player.
    second = _payload(
        {f: [(0, 1.0 + f)] + ([(1, 50.0)] if f >= 2 else []) + ([(2, 80.0)] if f >= 8 else []) for f in range(10)}
    )
    second["frames"][3]["tracks"].append({"local_track_id": -1, "class_name": "person", "bbox_xyxy": [9, 9, 9, 9]})
    stitched, boundaries = stitch_player_tracks([first, second], chunks)
    ids = {f["frame_index"]: [t["local_track_id"] for t in f["tracks"]] for f in stitched["frames"]}
    assert [f["frame_index"] for f in stitched["frames"]] == list(range(10))
    assert ids[0] == [0] and ids[2] == [0, 1]  # numbered in order of first appearance
    assert ids[7] == [0, 1] and ids[9] == [0, 1, 2]  # continued across the boundary; the new player is 2
    assert boundaries == [{"frame": 6, "linked_tracks": 2, "new_tracks": 1}]


def test_tracks_sharing_too_few_warmup_frames_are_not_linked() -> None:
    chunks = [Chunk(0, 0, 6), Chunk(1, 6, 8)]
    first = _payload({f: [(4, 1.0 + f)] for f in range(6)})
    # Chunk 1's track matches chunk 0's boxes in only two warm-up frames.
    second = _payload({f: [(0, 1.0 + f if f >= 4 else 200.0 + f)] for f in range(8)})
    stitched, boundaries = stitch_player_tracks([first, second], chunks)
    assert {t["local_track_id"] for f in stitched["frames"] if f["frame_index"] >= 6 for t in f["tracks"]} == {1}
    assert boundaries == [{"frame": 6, "linked_tracks": 0, "new_tracks": 1}]


def test_ball_join_keeps_each_chunks_frames_and_drops_static_spots_across_chunks() -> None:
    chunks = [Chunk(0, 0, 4), Chunk(1, 4, 8)]

    def ball(frames, spots):
        return {
            "camera_id": "left",
            "fps": 30.0,
            "frames": [
                {"frame_index": i, "camera_id": "left", "ball_detected": True, "center_px": [x, 5.0]} for i, x in frames
            ],
            "stats": {"steps": len(frames), "mode": "x"},
            "field_of_play": None,
            "static_spots": spots,
        }

    # Chunk 1 learned a static spot at x=100 whose life began in chunk 0's frames.
    first = ball([(0, 10.0), (1, 100.0), (2, 100.0), (3, 30.0)], [])
    second = ball(
        [(i, 100.0 if i < 6 else 60.0) for i in range(8)],
        [{"x_px": 100.0, "y_px": 5.0, "first_frame": 1, "last_frame": 5}],
    )
    second["frames"][7]["track_id"] = 3
    joined, dropped = join_ball_tracks(
        [first, second], chunks, {"retroactive_drop": True, "static_spot_radius_px": 6.0}
    )
    assert [f["frame_index"] for f in joined["frames"]] == list(range(8))
    assert [f["ball_detected"] for f in joined["frames"]] == [True, False, False, True, False, False, True, True]
    assert dropped == 4 and joined["total_frames"] == 8
    assert joined["stats"]["steps"] == 12  # counters summed over the chunks' frames, warm-ups included
    assert joined["static_spots"][0]["chunk"] == 1
    assert joined["frames"][7]["track_id"] == 10_000_003  # chunk 1's ball track numbers, kept unique


def _write_boxes_video(path: Path, frames: int, boxes, size=(96, 64)) -> None:
    """Bright boxes (x, y, first, last) moving right 1 px a frame between their first and last frame."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, size)
    for index in range(frames):
        image = np.full((size[1], size[0], 3), 10, np.uint8)
        for x, y, first, last in boxes:
            if first <= index <= last:
                x0 = x + (index - first) % 60
                cv2.rectangle(image, (x0, y), (x0 + 6, y + 14), (255, 255, 255), -1)
        writer.write(image)
    writer.release()


class _BoxModel:
    """Finds every bright box in a frame (a stand-in for RF-DETR's predict)."""

    @staticmethod
    def _one(image_rgb: np.ndarray) -> sv.Detections:
        count, _, stats, _ = cv2.connectedComponentsWithStats((image_rgb[:, :, 0] > 128).astype(np.uint8))
        boxes = [[x, y, x + w - 1, y + h - 1] for x, y, w, h, _ in stats[1:count]]
        if not boxes:
            return sv.Detections.empty()
        n = len(boxes)
        return sv.Detections(
            xyxy=np.asarray(boxes, np.float32), confidence=np.full(n, 0.9, np.float32), class_id=np.ones(n, int)
        )

    def predict(self, images, threshold):
        if isinstance(images, list):
            out = [self._one(image) for image in images]
            return out if len(out) > 1 else out[0]
        return self._one(images)


def _player_tracker() -> VideoDetectorTracker:
    tracker = VideoDetectorTracker(
        model_name="rfdetr-base",
        detection_threshold=0.3,
        class_filter=["person"],
        tracker_activation_threshold=0.5,
        tracker_high_conf_threshold=0.6,
        tracker_lost_buffer=30,
        detection_mode="mock",
        batch_frames=8,
    )
    tracker.detection_mode = "model"
    tracker._model, tracker._sv = _BoxModel(), sv
    tracker._coco_classes, tracker._class_ids = {1: "person"}, [1]
    return tracker


def test_players_tracked_in_chunks_stitch_back_to_the_whole_video_run(tmp_path: Path) -> None:
    from trackers import ByteTrackTracker

    video = tmp_path / "left.avi"
    # Players coming and going, some across the chunk boundaries at frames 120 and 240.
    _write_boxes_video(video, 330, [(2, 2, 0, 329), (2, 24, 40, 200), (40, 44, 100, 300), (60, 4, 230, 260)])
    ByteTrackTracker().reset()  # zeroes the library's process-wide track counter
    whole = _player_tracker().process_video(video, "left")
    plan = plan_chunks(330, 3)
    assert [(c.start, c.end) for c in plan] == [(0, 120), (120, 240), (240, 330)]
    pieces = []
    for chunk in plan:
        ByteTrackTracker().reset()  # each chunk runs in its own process
        pieces.append(_player_tracker().process_video(video, "left", chunk.player_from, chunk.end))
    stitched, boundaries = stitch_player_tracks(pieces, plan)
    assert stitched["frames"] == whole["frames"]  # every frame, track ids included
    assert all(b["linked_tracks"] > 0 for b in boundaries)


def test_ball_tracked_in_chunks_joins_back_to_the_whole_video_run(tmp_path: Path) -> None:
    from product_pipeline.ball_track_manager_v2 import RFDETRRoiBallDetector
    from product_pipeline.ball_tracking import run_ball_tracking_single_camera
    from product_pipeline.calibrate_field import load_field_spec

    class SpotModel:
        def predict(self, images, threshold):
            bright = images.max(axis=2)
            y, x = np.unravel_index(int(np.argmax(bright)), bright.shape)
            return sv.Detections(
                xyxy=np.asarray([[x - 3, y - 3, x + 4, y + 4]], np.float32),
                confidence=np.asarray([float(bright[y, x]) / 255.0], np.float32),
                class_id=np.asarray([0]),
            )

    def detector():
        d = RFDETRRoiBallDetector.__new__(RFDETRRoiBallDetector)
        d._sv, d._on_gpu, d._model, d._batch_model, d._batch_size = sv, False, SpotModel(), None, 1
        import threading

        d._predict_lock = threading.Lock()
        return d

    root = Path(__file__).resolve().parents[1]
    video = tmp_path / "ball.avi"
    _write_boxes_video(video, 300, [(20, 100, 0, 299)], size=(320, 240))
    track = partial(
        run_ball_tracking_single_camera,
        video_path=video,
        camera_id="left",
        weights_path=Path("unused.pth"),
        model_name="rfdetr-base",
        homography_img_to_field=np.eye(3),
        field_spec=load_field_spec(root / "calibration" / "field_template.yaml"),
        config=BallTrackConfig(),
    )
    whole = track(detector=detector())
    plan = plan_chunks(300, 3)
    pieces = [track(detector=detector(), start_frame=c.ball_from, end_frame=c.end) for c in plan]
    assert all(c.ball_from == 0 for c in plan)  # the ball warm-up is longer than this video
    joined, dropped = join_ball_tracks(pieces, plan, None)

    def without_track_numbers(frames):
        return [{k: v for k, v in f.items() if k != "track_id"} for f in frames]

    assert without_track_numbers(joined["frames"]) == without_track_numbers(whole["frames"]) and dropped == 0
    for chunk in plan:  # each chunk's track numbers moved to their own range
        numbers = {f["track_id"] for f in joined["frames"][chunk.start : chunk.end] if f.get("track_id", -1) >= 0}
        assert numbers and all(n // 10_000_000 == chunk.index for n in numbers)
    assert any(f["ball_detected"] for f in joined["frames"])


def test_chunk_and_merge_commands_feed_run_game(tmp_path: Path, monkeypatch) -> None:
    root = Path(__file__).resolve().parents[1]
    weights = tmp_path / "ball.pth"
    weights.write_text("stub", encoding="utf-8")
    videos = {}
    for camera in ("left", "right"):
        videos[camera] = tmp_path / f"{camera}.avi"
        _write_boxes_video(videos[camera], 300, [(20, 100, 0, 299)], size=(320, 240))
    ball_ranges = []

    def fake_ball(video_path, camera_id, *args, start_frame=0, end_frame=None, **kwargs):
        ball_ranges.append((camera_id, start_frame, end_frame))
        frames = range(start_frame, end_frame if end_frame is not None else 300)
        return {
            "camera_id": camera_id,
            "fps": 30.0,
            "total_frames": len(frames),
            "frames": [
                {
                    "frame_index": i,
                    "camera_id": camera_id,
                    "ball_detected": True,
                    "ball_xy_m": [10.0 + i * 0.01, 10.0],
                    "center_px": [100.0, 100.0],
                    "raw_center_px": [100.0, 100.0],
                    "bbox_xyxy": [95.0, 95.0, 105.0, 105.0],
                    "score": 0.9,
                    "source": "detection",
                    "mode": "visible",
                }
                for i in frames
            ],
            "stats": {},
            "static_spots": [],
        }

    monkeypatch.setattr(match_chunks_module, "run_ball_tracking_single_camera", fake_ball)
    game = [
        "--left-video",
        str(videos["left"]),
        "--right-video",
        str(videos["right"]),
        "--calibration-points",
        str(root / "samples" / "tiny_calibration_points.yaml"),
        "--field-spec",
        str(root / "calibration" / "field_template.yaml"),
        "--right-offset-frames",
        "0",
        "--detection-mode",
        "mock",
        "--skip-team-detection",
    ]
    for index in range(3):
        rc = match_chunks_module.main(
            ["chunk", "--chunk-index", str(index), "--chunks", "3", *game, "--ball-weights", str(weights)]
            + ["--output-dir", str(tmp_path / "chunks" / f"chunk_{index}")]
        )
        assert rc == 0
    assert sorted(ball_ranges) == [
        ("left", 0, 120),
        ("left", 0, 240),
        ("left", 0, 300),
        ("right", 0, 120),
        ("right", 0, 240),
        ("right", 0, 300),
    ]
    report = merge_chunks(tmp_path / "chunks", tmp_path / "bundle")
    assert [b["linked_tracks"] for b in report["players"]["left"]["boundaries"]] == [2, 2]
    assert report["ball"]["left"]["detected_frames"] == 300

    whole = tmp_path / "whole"
    assert run_game_module.main([*game, "--output-dir", str(whole)]) == 0
    chunked = tmp_path / "chunked"
    assert (
        run_game_module.main([*game, "--reuse-detections-from", str(tmp_path / "bundle"), "--output-dir", str(chunked)])
        == 0
    )

    def person_rows(path: Path):
        """Rows with ids numbered by first appearance (mock detection uses fixed ids, not the tracker's)."""
        payload = json.loads(path.read_text(encoding="utf-8"))
        first_seen: dict = {}
        return [
            (f["frame_index"], first_seen.setdefault(t["local_track_id"], len(first_seen)), tuple(t["bbox_xyxy"]))
            for f in payload["frames"]
            for t in f["tracks"]
        ]

    for camera in ("left", "right"):
        name = f"detections_{camera}_tracks.json"
        assert person_rows(chunked / name) == person_rows(whole / name)
    manifest = json.loads((chunked / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["ball_tracking"]["post_filter"]["input_source"] == "reused_raw_audit"

    # Asking for a fresh ball run on a stitched bundle would track the whole match again.
    with pytest.raises(ValueError, match="Omit --ball-weights"):
        run_game_module.main(
            [*game, "--reuse-detections-from", str(tmp_path / "bundle"), "--ball-weights", str(weights)]
            + ["--output-dir", str(tmp_path / "refused")]
        )


def test_chunked_identity_features_give_the_whole_run_identity(tmp_path: Path) -> None:
    import yaml

    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "configs" / "pipeline.default.yaml").read_text(encoding="utf-8"))
    config["identity"].update({"split_feature": "torso", "merge_feature": "torso"})  # no OSNet download in tests
    config_path = tmp_path / "pipeline.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    videos = {}
    for camera in ("left", "right"):
        videos[camera] = tmp_path / f"{camera}.avi"
        _write_boxes_video(videos[camera], 300, [(20, 100, 0, 299), (150, 60, 50, 280)], size=(320, 240))
    game = [
        "--left-video",
        str(videos["left"]),
        "--right-video",
        str(videos["right"]),
        "--calibration-points",
        str(root / "samples" / "tiny_calibration_points.yaml"),
        "--field-spec",
        str(root / "calibration" / "field_template.yaml"),
        "--right-offset-frames",
        "0",
        "--detection-mode",
        "mock",
        "--skip-team-detection",
        "--identity-mode",
        "reid",
        "--config",
        str(config_path),
    ]
    for index in range(3):
        out = tmp_path / "chunks" / f"chunk_{index}"
        assert (
            match_chunks_module.main(
                ["chunk", "--chunk-index", str(index), "--chunks", "3", *game, "--output-dir", str(out)]
            )
            == 0
        )
        assert (out / "identity_left" / "store.json").exists()
    report = merge_chunks(tmp_path / "chunks", tmp_path / "bundle")
    assert report["identity"]["left"]["feature"] == "torso" and report["identity"]["left"]["rows"] == 300

    whole, chunked = tmp_path / "whole", tmp_path / "chunked"
    assert run_game_module.main([*game, "--output-dir", str(whole)]) == 0
    assert (
        run_game_module.main([*game, "--reuse-detections-from", str(tmp_path / "bundle"), "--output-dir", str(chunked)])
        == 0
    )

    def identity_rows(path: Path):
        """(frame, box, global id numbered by first appearance) for every person row."""
        payload = json.loads(path.read_text(encoding="utf-8"))
        first_seen: dict = {}
        return [
            (f["frame_index"], tuple(t["bbox_xyxy"]), first_seen.setdefault(t.get("global_player_id"), len(first_seen)))
            for f in payload["frames"]
            for t in f["tracks"]
            if t["class_name"] == "person"
        ]

    for camera in ("left", "right"):
        name = f"detections_{camera}_tracks.json"
        assert identity_rows(chunked / name) == identity_rows(whole / name)
    whole_metrics = json.loads((whole / "player_metrics.json").read_text(encoding="utf-8"))
    chunked_metrics = json.loads((chunked / "player_metrics.json").read_text(encoding="utf-8"))
    assert [round(p["distance_m"], 6) for p in chunked_metrics] == [round(p["distance_m"], 6) for p in whole_metrics]
    summary = json.loads((chunked / "run_manifest.json").read_text(encoding="utf-8"))["identity"]
    assert summary["feature_passes_from_match_chunks"] == 2


def _write_boxes_video_range(path: Path, start: int, stop: int, boxes, size=(96, 64)) -> None:
    """Frames `start` to `stop` of the video `_write_boxes_video` draws: a later part of one recording."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, size)
    for index in range(start, stop):
        image = np.full((size[1], size[0], 3), 10, np.uint8)
        for x, y, first, last in boxes:
            if first <= index <= last:
                x0 = x + (index - first) % 60
                cv2.rectangle(image, (x0, y), (x0 + 6, y + 14), (255, 255, 255), -1)
        writer.write(image)
    writer.release()


def test_frame_reader_reads_a_file_that_starts_later_by_the_recordings_frame_numbers(tmp_path: Path) -> None:
    from product_pipeline.video_frames import frame_reader, set_first_frame

    boxes = [(2, 2, 0, 299)]
    whole, part = tmp_path / "whole.avi", tmp_path / "part.avi"
    _write_boxes_video(whole, 300, boxes)
    _write_boxes_video_range(part, 90, 300, boxes)
    set_first_frame(part, 90)
    cap_whole, cap_part = cv2.VideoCapture(str(whole)), cv2.VideoCapture(str(part))
    read_whole, read_part = frame_reader(cap_whole, whole, 150, 160), frame_reader(cap_part, part, 150, 160)
    for _ in range(10):
        (ok_a, a), (ok_b, b) = read_whole(), read_part()
        assert ok_a and ok_b and np.array_equal(a, b)
    assert read_part() == (False, None)
    with pytest.raises(ValueError, match="starts at frame 90"):
        frame_reader(cv2.VideoCapture(str(part)), part, 60, 100)


def test_live_slices_must_cover_the_match_end_to_end() -> None:
    from product_pipeline.gpu.match_chunks import check_live_slices

    check_live_slices([Chunk(0, 0, 240), Chunk(1, 240, 300)], [False, True])
    for chunks, finals, message in (
        ([Chunk(0, 0, 240), Chunk(1, 360, 400)], [False, True], "does not follow"),
        ([Chunk(0, 0, 250), Chunk(1, 250, 300)], [False, True], "not a multiple"),
        ([Chunk(0, 0, 240), Chunk(1, 240, 300)], [False, False], "not marked"),
        ([Chunk(0, 0, 240), Chunk(1, 240, 300)], [True, True], "marked"),
    ):
        with pytest.raises(ValueError, match=message):
            check_live_slices(chunks, finals)


def test_live_slices_on_partial_files_stitch_back_to_the_whole_video_run(tmp_path: Path) -> None:
    from product_pipeline.video_frames import set_first_frame
    from trackers import ByteTrackTracker

    boxes = [(2, 2, 0, 329), (2, 24, 40, 200), (40, 44, 100, 300), (60, 4, 230, 260)]
    video = tmp_path / "whole.avi"
    _write_boxes_video(video, 330, boxes)
    ByteTrackTracker().reset()
    whole = _player_tracker().process_video(video, "left")
    slices = [Chunk(0, 0, 120), Chunk(1, 120, 240), Chunk(2, 240, 330)]
    pieces = []
    for chunk in slices:
        # Each slice gets only the "segments" it needs: a file starting before its warm-up.
        first = max(0, chunk.player_from - 37)
        part = tmp_path / f"slice_{chunk.index}.avi"
        _write_boxes_video_range(part, first, chunk.end, boxes)
        set_first_frame(part, first)
        ByteTrackTracker().reset()
        pieces.append(_player_tracker().process_video(part, "left", chunk.player_from, chunk.end))
    stitched, _ = stitch_player_tracks(pieces, slices)
    assert stitched["frames"] == whole["frames"]


def test_slice_command_on_partial_files_feeds_merge_and_run_game(tmp_path: Path, monkeypatch) -> None:
    root = Path(__file__).resolve().parents[1]
    weights = tmp_path / "ball.pth"
    weights.write_text("stub", encoding="utf-8")
    boxes = [(20, 100, 0, 299)]
    frames_total = 300
    whole_videos = {}
    for camera in ("left", "right"):
        whole_videos[camera] = tmp_path / f"{camera}.avi"
        _write_boxes_video(whole_videos[camera], frames_total, boxes, size=(320, 240))
    ball_ranges = []

    def fake_ball(video_path, camera_id, *args, start_frame=0, end_frame=None, **kwargs):
        ball_ranges.append((camera_id, start_frame, end_frame))
        frames = range(start_frame, end_frame)
        return {
            "camera_id": camera_id,
            "fps": 30.0,
            "total_frames": len(frames),
            "frames": [
                {
                    "frame_index": i,
                    "camera_id": camera_id,
                    "ball_detected": True,
                    "ball_xy_m": [10.0 + i * 0.01, 10.0],
                    "center_px": [100.0, 100.0],
                    "raw_center_px": [100.0, 100.0],
                    "bbox_xyxy": [95.0, 95.0, 105.0, 105.0],
                    "score": 0.9,
                    "source": "detection",
                    "mode": "visible",
                }
                for i in frames
            ],
            "stats": {},
            "static_spots": [],
        }

    monkeypatch.setattr(match_chunks_module, "run_ball_tracking_single_camera", fake_ball)
    inputs = [
        "--calibration-points",
        str(root / "samples" / "tiny_calibration_points.yaml"),
        "--field-spec",
        str(root / "calibration" / "field_template.yaml"),
        "--right-offset-frames",
        "0",
        "--detection-mode",
        "mock",
        "--skip-team-detection",
    ]
    for index, (start, end) in enumerate(((0, 120), (120, 240), (240, frames_total))):
        chunk = Chunk(index, start, end)
        first = max(0, chunk.ball_from - 13)  # files start at a segment boundary before the warm-up
        parts = {}
        for camera in ("left", "right"):
            parts[camera] = tmp_path / "parts" / f"{camera}_{index}.avi"
            parts[camera].parent.mkdir(exist_ok=True)
            _write_boxes_video_range(parts[camera], first, end, boxes, size=(320, 240))
        argv = ["slice", "--slice-index", str(index), "--start-frame", str(start), "--end-frame", str(end)]
        argv += ["--left-first-frame", str(first), "--right-first-frame", str(first)]
        argv += ["--final"] if end == frames_total else []
        argv += ["--left-video", str(parts["left"]), "--right-video", str(parts["right"]), *inputs]
        argv += ["--ball-weights", str(weights), "--output-dir", str(tmp_path / "slices" / f"chunk_{index}")]
        assert match_chunks_module.main(argv) == 0
    assert sorted(set(ball_ranges)) == [("left", 0, 120), ("left", 0, 240), ("left", 0, 300)] + [
        ("right", 0, 120),
        ("right", 0, 240),
        ("right", 0, 300),
    ]
    report = merge_chunks(tmp_path / "slices", tmp_path / "bundle")
    assert report["plan"] == "live" and report["frame_count"] == frames_total
    assert report["ball"]["left"]["detected_frames"] == frames_total
    stitched = json.loads((tmp_path / "bundle" / "detections_left_tracks.json").read_text(encoding="utf-8"))
    assert stitched["video_meta"]["num_frames"] == frames_total

    game = ["--left-video", str(whole_videos["left"]), "--right-video", str(whole_videos["right"]), *inputs]
    whole, live = tmp_path / "whole", tmp_path / "live"
    assert run_game_module.main([*game, "--output-dir", str(whole)]) == 0
    assert (
        run_game_module.main([*game, "--reuse-detections-from", str(tmp_path / "bundle"), "--output-dir", str(live)])
        == 0
    )

    def person_rows(path: Path):
        payload = json.loads(path.read_text(encoding="utf-8"))
        first_seen: dict = {}
        return [
            (f["frame_index"], first_seen.setdefault(t["local_track_id"], len(first_seen)), tuple(t["bbox_xyxy"]))
            for f in payload["frames"]
            for t in f["tracks"]
        ]

    for camera in ("left", "right"):
        name = f"detections_{camera}_tracks.json"
        assert person_rows(live / name) == person_rows(whole / name)

    # A missing middle slice, or a last slice not marked final, is refused.
    import shutil

    shutil.rmtree(tmp_path / "slices" / "chunk_1")
    with pytest.raises(ValueError, match="does not follow"):
        merge_chunks(tmp_path / "slices", tmp_path / "bundle_gap")


def test_a_slice_ball_pass_with_v3_runs_the_v3_tracker_with_the_proposer(tmp_path: Path, monkeypatch) -> None:
    """track_chunk_ball (the slice's ball pass, also used by research/ball_v3_match_replay) routes --ball-tracker v3
    to V3's entry point with the proposer weights, from the slice's warm-up; v2 stays on V2's."""
    root = Path(__file__).resolve().parents[1]
    weights, proposer = tmp_path / "ball.pth", tmp_path / "proposer.pt"
    for path in (weights, proposer):
        path.write_text("stub", encoding="utf-8")
    calls = []

    def fake(name):
        def track(video_path, camera_id, *args, start_frame=0, end_frame=None, **kwargs):
            calls.append((name, camera_id, start_frame, end_frame, kwargs.get("proposer_weights")))
            return {"camera_id": camera_id, "frames": []}

        return track

    monkeypatch.setattr(match_chunks_module, "run_ball_tracking_single_camera", fake("v2"))
    monkeypatch.setattr(match_chunks_module, "run_ball_tracking_v3_single_camera", fake("v3"))
    base = ["--left-video", "l.mp4", "--right-video", "r.mp4", "--output-dir", str(tmp_path / "out")]
    base += ["--calibration-points", str(root / "samples" / "tiny_calibration_points.yaml")]
    base += ["--field-spec", str(root / "calibration" / "field_template.yaml"), "--ball-weights", str(weights)]
    videos = [(Path("l.mp4"), "left"), (Path("r.mp4"), "right")]
    chunk = Chunk(index=2, start=2400, end=3600)
    for tracker in ("v3", "v2"):
        argv = [*base, "--ball-tracker", tracker] + (["--ball-proposer", str(proposer)] if tracker == "v3" else [])
        args = run_game_module.build_parser().parse_args(argv)
        result = match_chunks_module.track_chunk_ball(args, chunk, videos, ComputeProfile())
        assert [p["camera_id"] for p in result.payloads.values()] == ["left", "right"]
        assert result.ball["tracker"] == tracker and result.ball["stuck_retry"] is None
    assert calls == [
        ("v3", "left", 2400 - 960, 3600, proposer),
        ("v3", "right", 2400 - 960, 3600, proposer),
        ("v2", "left", 2400 - 960, 3600, None),
        ("v2", "right", 2400 - 960, 3600, None),
    ]
