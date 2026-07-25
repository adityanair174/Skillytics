from __future__ import annotations

import cv2
import numpy as np

from product_pipeline.overlay_export import _draw_tracks


def test_generic_sports_ball_overlay_is_labeled_as_candidate(monkeypatch) -> None:
    labels: list[str] = []

    def capture_put_text(image, text, *args, **kwargs):
        del args, kwargs
        labels.append(str(text))
        return image

    monkeypatch.setattr(cv2, "putText", capture_put_text)
    frame = np.zeros((120, 160, 3), dtype=np.uint8)

    _draw_tracks(
        frame,
        [
            {
                "bbox_xyxy": [20, 30, 32, 42],
                "class_name": "sports ball",
                "local_track_id": 7,
            }
        ],
        "LEFT detections frame=10",
    )

    assert labels == [
        "LEFT detections frame=10",
        "BALL CANDIDATE L:7",
    ]
