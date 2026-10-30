"""The player app's footage: each camera re-encoded for the web, made in pieces by live slices.

The app plays the original footage and draws its own overlays from the timelines; it never uses
the review videos run_game draws (`--videos`). `player-app/scripts/export_replay.py` makes these
files from a whole video after a run. In production a live slice encodes its own stretch of each
camera while the match is still being recorded, and the finish joins the pieces without encoding
again, so the footage costs the finish seconds instead of minutes.
"""

from __future__ import annotations

import functools
import subprocess
import tempfile
from pathlib import Path
from typing import Sequence

# player-app/scripts/export_replay.py: 1280 px wide, H.264 CRF 26, a keyframe every half second
# (scrubbing stays quick), no audio.
WIDTH = 1280
CRF = 26
KEYFRAME_FRAMES = 15


@functools.lru_cache(maxsize=None)
def _passthrough(ffmpeg: str) -> tuple:
    """Keep every frame's own timestamp: `-fps_mode passthrough` from FFmpeg 5.1 on, `-vsync
    passthrough` before it. The GPU image's base (Ubuntu 22.04) ships FFmpeg 4.4, which refuses
    -fps_mode, while a MacBook's Homebrew FFmpeg is newer (first AWS run, 2026-10-30)."""
    result = subprocess.run([ffmpeg, "-hide_banner", "-h", "full"], capture_output=True, text=True)
    return ("-fps_mode", "passthrough") if "-fps_mode" in result.stdout else ("-vsync", "passthrough")


def _run(command: Sequence[str]) -> None:
    result = subprocess.run(list(command), capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"{command[0]} failed: {result.stderr.strip()[-800:]}")


def encode_piece(
    source: Path,
    source_first_frame: int,
    start_frame: int,
    end_frame: int,
    out: Path,
    *,
    width: int = WIDTH,
    crf: int = CRF,
    ffmpeg: str = "ffmpeg",
) -> None:
    """Frames `start_frame` to `end_frame` (exclusive, the recording's numbers) of `source`, a file
    that starts at frame `source_first_frame`, encoded for the app."""
    first, last = int(start_frame) - int(source_first_frame), int(end_frame) - int(source_first_frame)
    if first < 0 or last <= first:
        raise ValueError(f"{source} (from frame {source_first_frame}) has no frames {start_frame}-{end_frame}")
    out.parent.mkdir(parents=True, exist_ok=True)
    video_filter = f"trim=start_frame={first}:end_frame={last},setpts=PTS-STARTPTS,scale={width}:-2"
    _run(
        [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", str(source), "-vf", video_filter]
        + ["-c:v", "libx264", "-preset", "medium", "-crf", str(crf)]
        + ["-g", str(KEYFRAME_FRAMES), "-keyint_min", str(KEYFRAME_FRAMES), "-sc_threshold", "0"]
        + ["-pix_fmt", "yuv420p", "-an", *_passthrough(ffmpeg), str(out)]
    )


def join_pieces(pieces: Sequence[Path], out: Path, *, ffmpeg: str = "ffmpeg") -> None:
    """Join one camera's pieces, in order, without encoding again."""
    if not pieces:
        raise ValueError("no pieces to join")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as listing:
        for piece in pieces:
            listing.write("file '" + str(Path(piece).resolve()).replace("'", "'\\''") + "'\n")
    try:
        _run(
            [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", listing.name]
            + ["-c", "copy", "-movflags", "+faststart", str(out)]
        )
    finally:
        Path(listing.name).unlink(missing_ok=True)


def count_frames(path: Path, *, ffprobe: str = "ffprobe") -> int:
    result = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0", "-count_packets"]
        + ["-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(path)],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {path}: {result.stderr.strip()[-300:]}")
    return int(result.stdout.strip().split(",")[0])
