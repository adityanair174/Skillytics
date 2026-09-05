import json
from pathlib import Path

import cv2
import numpy as np
from product_pipeline.research.cache_player_detection_candidates import cache_player_detection_candidates


def _write_video(path: Path, frame_count: int = 3) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (80, 60))
    assert writer.isOpened()
    for idx in range(frame_count):
        frame = np.full((60, 80, 3), (20 + idx * 10, 40, 80), dtype=np.uint8)
        writer.write(frame)
    writer.release()


def test_cache_player_detection_candidates_mock_writes_detection_payload(tmp_path: Path):
    video_path = tmp_path / "source.avi"
    out_json = tmp_path / "candidates.json"
    _write_video(video_path)

    payload = cache_player_detection_candidates(
        video_path=video_path,
        camera_id="left",
        out_json=out_json,
        detection_mode="mock",
        class_filter=["person"],
    )

    assert out_json.exists()
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded == payload
    assert loaded["detector_settings"]["detection_mode"] == "mock"
    assert len(loaded["frames"]) == 3
    assert loaded["frames"][0]["detections"][0]["class_name"] == "person"
    assert "local_track_id" not in loaded["frames"][0]["detections"][0]
