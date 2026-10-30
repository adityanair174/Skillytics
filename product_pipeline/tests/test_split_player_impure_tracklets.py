import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from product_pipeline.split_player_impure_tracklets import split_clip

RED = (0, 0, 255)
BLUE = (255, 0, 0)

TRACK1 = [10, 10, 50, 78]  # swaps color mid-sequence
TRACK2 = [70, 10, 110, 78]  # uniform color throughout


def _write_video(path: Path, n_frames: int = 20) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(path), fourcc, 10.0, (120, 90))
    if not writer.isOpened():
        raise RuntimeError("Could not create unit test video")
    try:
        for index in range(n_frames):
            frame = np.zeros((90, 120, 3), dtype=np.uint8)
            # track1: red for the first half, blue for the second half (an appearance swap).
            color1 = RED if index < n_frames // 2 else BLUE
            cv2.rectangle(frame, (TRACK1[0], TRACK1[1]), (TRACK1[2], TRACK1[3]), color1, -1)
            # track2: constant red.
            cv2.rectangle(frame, (TRACK2[0], TRACK2[1]), (TRACK2[2], TRACK2[3]), RED, -1)
            writer.write(frame)
    finally:
        writer.release()


def _detections(path: Path, video_path: Path, n_frames: int = 20) -> None:
    frames = []
    for index in range(n_frames):
        frames.append(
            {
                "frame_index": index,
                "tracks": [
                    {
                        "local_track_id": 1,
                        "global_player_id": 1,
                        "class_name": "person",
                        "score": 0.9,
                        "bbox_xyxy": TRACK1,
                    },
                    {
                        "local_track_id": 2,
                        "global_player_id": 2,
                        "class_name": "person",
                        "score": 0.9,
                        "bbox_xyxy": TRACK2,
                    },
                ],
            }
        )
    payload = {
        "video_meta": {"source_path": str(video_path), "fps": 10.0, "width": 120, "height": 90},
        "frames": frames,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_splits_track_at_appearance_change(tmp_path: Path):
    video = tmp_path / "clip.avi"
    det = tmp_path / "det.json"
    out = tmp_path / "split.json"
    _write_video(video)
    _detections(det, video)

    report = split_clip(
        det,
        out_json=out,
        video=video,
        repo_root=tmp_path,
        stride=1,
        change_threshold=0.35,
        persistence=2,
        window=8,
        min_valid_fraction=0.10,
    )

    # track1 (red -> blue) splits into two; track2 (constant red) stays whole.
    assert report["tracks_split_count"] == 1
    assert report["input_local_track_count"] == 2
    assert report["output_local_track_count"] == 3
    split = report["splits"][0]
    assert split["original_local_track_id"] == 1
    assert split["segment_count"] == 2
    # boundary should land near the actual color change at frame 10.
    assert abs(split["boundary_frame_indices"][0] - 10) <= 2

    # The written detections carry the new, de-crossed local ids.
    payload = json.loads(out.read_text())
    track1_ids = set()
    for frame in payload["frames"]:
        for track in frame["tracks"]:
            if track["source_local_track_id"] == 1:
                track1_ids.add(track["local_track_id"])
    assert len(track1_ids) == 2


def test_no_split_on_uniform_appearance(tmp_path: Path):
    # A track that is one solid color throughout must not be split.
    video = tmp_path / "clip.avi"
    det = tmp_path / "det.json"
    out = tmp_path / "split.json"

    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(video), fourcc, 10.0, (120, 90))
    try:
        for _ in range(20):
            frame = np.zeros((90, 120, 3), dtype=np.uint8)
            cv2.rectangle(frame, (TRACK2[0], TRACK2[1]), (TRACK2[2], TRACK2[3]), RED, -1)
            writer.write(frame)
    finally:
        writer.release()

    frames = [
        {
            "frame_index": index,
            "tracks": [
                {
                    "local_track_id": 5,
                    "global_player_id": 5,
                    "class_name": "person",
                    "score": 0.9,
                    "bbox_xyxy": TRACK2,
                }
            ],
        }
        for index in range(20)
    ]
    det.write_text(
        json.dumps({"video_meta": {"source_path": str(video)}, "frames": frames}),
        encoding="utf-8",
    )

    report = split_clip(
        det,
        out_json=out,
        video=video,
        repo_root=tmp_path,
        stride=1,
        change_threshold=0.35,
        persistence=2,
        window=8,
        min_valid_fraction=0.10,
    )
    assert report["tracks_split_count"] == 0
    assert report["output_local_track_count"] == 1


def test_cnn_featurizer_embeds_normalizes_and_gates_tiny_crops():
    # Verifies the learned-embedding feature provider directly: normalized vectors of a
    # consistent dim for valid crops, distinct crops produce distinct embeddings, and a
    # too-small crop is marked invalid. (Does not assert flat-color splitting — ImageNet
    # CNNs key on texture/structure, so that is validated on real footage, not synthetics.)
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from product_pipeline.split_player_impure_tracklets import _make_featurizer
    from product_pipeline.stitch_player_tracklets import _feature_distance

    try:
        featurizer = _make_featurizer("cnn", cnn_backbone="mobilenet_v3_small", num_threads=2)
    except Exception as exc:  # pragma: no cover - offline / weights unavailable
        pytest.skip(f"cnn weights unavailable: {exc}")

    solid = np.zeros((120, 60, 3), dtype=np.uint8)
    solid[:] = (0, 0, 200)
    checker = ((np.indices((120, 60)).sum(axis=0) % 2) * 255).astype(np.uint8)
    checker = np.stack([checker] * 3, axis=-1)
    tiny = np.zeros((4, 4, 3), dtype=np.uint8)

    (vec0, valid0), (vec1, valid1), (vec2, valid2) = featurizer([solid, checker, tiny])

    assert valid0 == 1.0 and valid1 == 1.0
    assert valid2 == 0.0  # too small -> invalid, filtered before change-point detection
    assert vec0.shape == vec1.shape and vec0.shape[0] > 1
    assert abs(float(np.linalg.norm(vec0)) - 1.0) < 1e-4
    assert _feature_distance(vec0, vec1) > 0.0


def test_osnet_featurizer_reuses_validated_merge_embedding(monkeypatch):
    """The splitter and merger must use the same OSNet implementation and defaults."""
    import product_pipeline.merge_player_tracklets_reid as merge_reid
    from product_pipeline.split_player_impure_tracklets import _make_featurizer

    sentinel = object()
    calls = []

    def fake_osnet(*, num_threads, device):
        calls.append((num_threads, device))
        return sentinel

    monkeypatch.setattr(merge_reid, "_OsnetFeaturizer", fake_osnet)

    assert _make_featurizer("osnet", cnn_backbone="mobilenet_v3_small", num_threads=3) is sentinel
    assert _make_featurizer("osnet", cnn_backbone="mobilenet_v3_small", num_threads=3, device="cuda") is sentinel
    assert calls == [(3, "cpu"), (3, "cuda")]  # CPU unless the GPU compute profile asks for CUDA
