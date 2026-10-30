"""Reading a stretch of a video: the frames of one match chunk."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import cv2

# Videos that hold only part of a recording: a live slice assembles just the segments it needs
# (gpu/live_slices.py), so the file's frame 0 is a later frame of the match.
_FIRST_FRAME: Dict[str, int] = {}


def set_first_frame(video_path: Path, first_frame: int) -> None:
    """Declare that `video_path` starts at frame `first_frame` of the recording it was cut from.

    Readers keep using the whole recording's frame numbers; `frame_reader` translates them.
    """
    if int(first_frame) < 0:
        raise ValueError(f"first frame must be >= 0, got {first_frame}")
    _FIRST_FRAME[str(Path(video_path))] = int(first_frame)


def first_frame(video_path: Path) -> int:
    return _FIRST_FRAME.get(str(Path(video_path)), 0)


def frame_reader(cap: cv2.VideoCapture, video_path: Path, start_frame: int, end_frame: int | None):
    """`cap.read`, starting at `start_frame` (seeked to) and stopping before `end_frame`.

    Frame numbers are the whole recording's, also for a video that starts later (`set_first_frame`).
    OpenCV seeks frame-exactly on the pipeline's MP4s (checked 2026-10-13 against a straight read at
    four points of both Pro Kick practice videos); a seek that lands elsewhere raises.
    """
    offset = first_frame(video_path)
    if int(start_frame) < offset:
        raise ValueError(f"{video_path} starts at frame {offset}; frame {start_frame} is not in it")
    local_start = int(start_frame) - offset
    if local_start:
        cap.set(cv2.CAP_PROP_POS_FRAMES, local_start)
        if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != local_start:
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
