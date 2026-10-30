"""Pieces of the app's footage, encoded by live slices from partial files and joined, hold every frame once."""

from __future__ import annotations

import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest
from product_pipeline.gpu.app_replay import count_frames, encode_piece, join_pieces

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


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
