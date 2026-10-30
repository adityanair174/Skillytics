"""Pieces of the app's footage, encoded by live slices from partial files and joined, hold every frame once."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import product_pipeline.gpu.app_replay as app_replay
import pytest
from product_pipeline.gpu.app_replay import count_frames, encode_piece, join_pieces
from product_pipeline.ground_ingest import tag_mp4

pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="needs ffmpeg and ffprobe"
)


def _frame(index: int, size=(320, 180)) -> np.ndarray:
    """A frame whose white bar sits at a column that encodes its frame number."""
    image = np.full((size[1], size[0], 3), 30, np.uint8)
    x = 4 + (index % 75) * 4
    cv2.rectangle(image, (x, 20), (x + 3, size[1] - 20), (255, 255, 255), -1)
    return image


def _write(path: Path, start: int, stop: int) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (320, 180))
    for index in range(start, stop):
        writer.write(_frame(index))
    writer.release()


def _bar_columns(path: Path) -> list:
    cap = cv2.VideoCapture(str(path))
    columns = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        profile = frame.mean(axis=(0, 2))
        columns.append(int(np.argmax(profile) * 320 / frame.shape[1]))
    cap.release()
    return columns


def test_pieces_from_partial_files_join_into_every_frame_in_order(tmp_path: Path) -> None:
    slices = [(0, 120), (120, 240), (240, 300)]
    pieces = []
    for index, (start, end) in enumerate(slices):
        first = max(0, start - 70)  # a slice's file starts at an earlier segment boundary
        source = tmp_path / f"part_{index}.avi"
        _write(source, first, end)
        piece = tmp_path / f"piece_{index}.mp4"
        encode_piece(source, first, start, end, piece, width=320)
        assert count_frames(piece) == end - start
        pieces.append(piece)
    joined = tmp_path / "left.mp4"
    join_pieces(pieces, joined)
    assert count_frames(joined) == 300
    expected = [4 + (i % 75) * 4 for i in range(300)]
    seen = _bar_columns(joined)
    assert len(seen) == 300
    assert all(abs(a - b) <= 4 for a, b in zip(seen, expected))  # same frames, same order, nothing doubled


def test_a_piece_outside_its_file_is_refused(tmp_path: Path) -> None:
    source = tmp_path / "part.avi"
    _write(source, 100, 200)
    with pytest.raises(ValueError, match="has no frames"):
        encode_piece(source, 100, 60, 150, tmp_path / "piece.mp4")


def _framemd5(path: Path) -> list:
    """Each decoded frame's MD5, in order."""
    result = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(path), "-map", "0:v", "-f", "framemd5", "-"],
        capture_output=True,
        text=True,
        check=True,
    )
    return [line.rsplit(",", 1)[1].strip() for line in result.stdout.splitlines() if line and not line.startswith("#")]


@pytest.mark.parametrize("fps", ["30.000", "15.012"])
def test_a_piece_seeks_past_the_warmup_and_keeps_the_same_frames(tmp_path: Path, monkeypatch, fps: str) -> None:
    """A slice's file, as the slice job makes it (a Pi-style H.264 stream, a keyframe every 30 frames,
    tagged at the measured rate): the piece starts mid-GOP, well after the file's first frame."""
    raw = tmp_path / "part.h264"
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=30"]
        + ["-t", "20", "-c:v", "libx264", "-profile:v", "baseline", "-preset", "ultrafast", "-g", "30"]
        + ["-keyint_min", "30", "-sc_threshold", "0", "-pix_fmt", "yuv420p", "-f", "h264", str(raw)],
        check=True,
    )
    source = tmp_path / "part.mp4"
    tag_mp4(raw, source, float(fps))
    first_frame, start, end = 1800, 1800 + 437, 1800 + 557  # the file starts at frame 1800 of the match

    # The old way: decode every frame from the file's start and keep the wanted ones.
    reference = tmp_path / "reference.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(source), "-vf"]
        + [f"trim=start_frame={start - first_frame}:end_frame={end - first_frame},setpts=PTS-STARTPTS,scale=320:-2"]
        + ["-c:v", "libx264", "-preset", "medium", "-crf", "26", "-g", "15", "-keyint_min", "15"]
        + ["-sc_threshold", "0", "-pix_fmt", "yuv420p", "-an", "-fps_mode", "passthrough", str(reference)],
        check=True,
    )
    commands = []
    real_run = app_replay._run
    monkeypatch.setattr(app_replay, "_run", lambda command: (commands.append(list(command)), real_run(command)))
    piece = tmp_path / "piece.mp4"
    encode_piece(source, first_frame, start, end, piece, width=320)

    command = commands[0]
    assert command.index("-ss") < command.index("-i")  # an input seek: the warm-up is not decoded
    assert count_frames(piece) == end - start == count_frames(reference)
    assert _framemd5(piece) == _framemd5(reference)
    # And the piece's first frame is frame `start`: the source decoded in full, frame for frame.
    decoded = tmp_path / "decoded.mkv"
    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(source), "-vf"]
        + [f"trim=start_frame={start - first_frame}:end_frame={end - first_frame},setpts=PTS-STARTPTS"]
        + ["-c:v", "ffv1", "-fps_mode", "passthrough", str(decoded)],
        check=True,
    )
    seeked = tmp_path / "seeked.mkv"
    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-ss", command[command.index("-ss") + 1]]
        + ["-i", str(source), "-vf", f"trim=end_frame={end - start},setpts=PTS-STARTPTS"]
        + ["-c:v", "ffv1", "-fps_mode", "passthrough", str(seeked)],
        check=True,
    )
    assert _framemd5(seeked) == _framemd5(decoded)


def test_a_piece_from_a_files_first_frame_does_not_seek(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "part.avi"
    _write(source, 100, 200)
    commands = []
    real_run = app_replay._run
    monkeypatch.setattr(app_replay, "_run", lambda command: (commands.append(list(command)), real_run(command)))
    encode_piece(source, 100, 100, 160, tmp_path / "piece.mp4", width=320)
    assert "-ss" not in commands[0] and count_frames(tmp_path / "piece.mp4") == 60
