"""Reading a stretch of a video: the frames of one match chunk."""

from __future__ import annotations

from pathlib import Path

import cv2


def frame_reader(cap: cv2.VideoCapture, video_path: Path, start_frame: int, end_frame: int | None):
    """`cap.read`, starting at `start_frame` (seeked to) and stopping before `end_frame`.

    OpenCV seeks frame-exactly on the pipeline's MP4s (checked 2026-10-13 against a straight read at
    four points of both Pro Kick practice videos); a seek that lands elsewhere raises.
    """
    if start_frame:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(start_frame))
        if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != int(start_frame):
            raise RuntimeError(f"Could not seek {video_path} to frame {start_frame}")
    if end_frame is None:
        return cap.read
    left = max(0, int(end_frame) - int(start_frame))

    def read():
        nonlocal left
        if left <= 0:
            return False, None
        left -= 1
        return cap.read()

    return read
