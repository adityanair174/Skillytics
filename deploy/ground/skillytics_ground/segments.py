"""Write one camera's H.264 stream as a run of segment files that can be uploaded while recording.

`SegmentedOutput` is a drop-in replacement for picamera2's `FileOutput`:

    picam.start_recording(encoder, SegmentedOutput(match.camera_dir("cam0"), "cam0", encoder=encoder))

It writes exactly the bytes `FileOutput` would write (both drop frames until the first keyframe),
but starts a new file at the first keyframe after every `segment_seconds`. On a Pi 5 the encoder
(picamera2's software `LibavH264Encoder`) puts a keyframe every 30 frames and repeats the stream
headers before each one, so every segment plays on its own and the segments joined end to end are
byte-identical to the single .h264 file the recorder used to make.

Each closed segment gets a JSON sidecar with its size, SHA-256 and every frame's timestamp. The
timestamps are microseconds from the camera's first frame on the sensor clock; `sensor_origin_us`
(the encoder's `firsttimestamp`) puts both cameras of one Pi on the same clock, so the cloud can
sync them exactly and see dropped frames.
"""

from __future__ import annotations

import hashlib
import logging
import os
import queue
import statistics
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

from .spool import (
    PART_SUFFIX,
    SEGMENT_SCHEMA,
    fsync_dir,
    segment_name,
    sidecar_name,
    utc_now_iso,
    validate_id,
    write_json_atomic,
)

LOG = logging.getLogger("skillytics_ground.segments")

OriginSource = Union[int, Callable[[], Optional[int]], None]


@dataclass
class _Segment:
    index: int
    part: Path
    handle: Any
    first_pts_us: int
    pts_source: str
    gap_before_us: Optional[int]
    sha256: Any = field(default_factory=hashlib.sha256)
    bytes: int = 0
    pts_us: List[int] = field(default_factory=list)


def interval_stats(pts_us: List[int]) -> Dict[str, Any]:
    """Median and largest frame interval, and how many intervals exceed 1.5x the median
    (a dropped frame shows up as a double interval)."""
    diffs = [b - a for a, b in zip(pts_us, pts_us[1:])]
    if not diffs:
        return {"median_interval_us": None, "max_interval_us": None, "long_intervals": 0}
    median = statistics.median(diffs)
    return {
        "median_interval_us": int(round(median)),
        "max_interval_us": int(max(diffs)),
        "long_intervals": int(sum(1 for d in diffs if d > 1.5 * median)),
    }


class _Finisher:
    """Closes finished segments on a background thread: flushing a minute of video to an SD
    card can take long enough to stall the encoder if done inline."""

    def __init__(self) -> None:
        self._jobs: "queue.Queue[Optional[Callable[[], None]]]" = queue.Queue()
        self._thread: Optional[threading.Thread] = None
        self.errors: List[BaseException] = []

    def submit(self, job: Callable[[], None]) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="segment-finisher", daemon=True)
            self._thread.start()
        self._jobs.put(job)

    def _run(self) -> None:
        while True:
            job = self._jobs.get()
            if job is None:
                return
            try:
                job()
            except BaseException as exc:  # keep finishing later segments
                LOG.error("could not close a segment: %s", exc)
                self.errors.append(exc)

    def join(self) -> None:
        if self._thread is not None:
            self._jobs.put(None)
            self._thread.join()
            self._thread = None


class SegmentWriter:
    """The recording logic, independent of picamera2 (so it can be tested anywhere)."""

    def __init__(
        self,
        camera_dir: Path,
        camera: str,
        segment_seconds: float = 60.0,
        origin_us: OriginSource = None,
    ) -> None:
        if segment_seconds <= 0:
            raise ValueError("segment_seconds must be positive")
        self.camera_dir = Path(camera_dir)
        self.camera_dir.mkdir(parents=True, exist_ok=True)
        self.camera = validate_id(camera, "camera")
        self.segment_us = int(round(segment_seconds * 1_000_000))
        # Sensor timestamps put 60 s of frames a few microseconds either side of 60 s; without a
        # little slack a segment would sometimes run one keyframe interval long.
        self._rotate_after_us = self.segment_us - min(50_000, self.segment_us // 100)
        self._origin_source = origin_us
        self._sensor_origin_us: Optional[int] = None
        self._lock = threading.Lock()
        self._finisher = _Finisher()
        self._segment: Optional[_Segment] = None
        self._next_index = 0
        self._last_pts_us: Optional[int] = None
        self._wall_t0_us: Optional[int] = None
        self._closed = False
        self.dropped_before_first_keyframe = 0
        self.frames_written = 0
        self.dead = False
        self.error: Optional[BaseException] = None

    def write(self, frame: bytes, keyframe: bool, pts_us: Optional[int]) -> None:
        with self._lock:
            if self._closed or self.dead:
                return
            pts_source = "encoder"
            if pts_us is None:
                now = time.monotonic_ns() // 1000
                if self._wall_t0_us is None:
                    self._wall_t0_us = now
                pts_us, pts_source = now - self._wall_t0_us, "wall_clock"
            pts_us = int(pts_us)
            segment = self._segment
            if segment is None:
                if not keyframe:
                    self.dropped_before_first_keyframe += 1
                    return
                segment = self._open(pts_us, pts_source)
            elif keyframe and pts_us - segment.first_pts_us >= self._rotate_after_us:
                self._hand_off(segment, final=False)
                segment = self._open(pts_us, pts_source)
            if segment is None:
                return
            try:
                segment.handle.write(frame)
                segment.handle.flush()
            except OSError as exc:
                self._fail(exc)
                return
            segment.sha256.update(frame)
            segment.bytes += len(frame)
            segment.pts_us.append(pts_us)
            self._last_pts_us = pts_us
            self.frames_written += 1

    def drain(self) -> None:
        """Wait until every segment closed so far has its sidecar on disk (recording goes on)."""
        self._finisher.join()

    def close(self) -> None:
        """Close the last segment and wait until every segment's sidecar is on disk."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._segment is not None:
                self._hand_off(self._segment, final=True)
        self._finisher.join()
        if self._finisher.errors and self.error is None:
            self.error = self._finisher.errors[0]

    def _resolve_origin(self) -> Optional[int]:
        source = self._origin_source
        value = source() if callable(source) else source
        return int(value) if value is not None else None

    def _open(self, pts_us: int, pts_source: str) -> Optional[_Segment]:
        if self._next_index == 0:
            self._sensor_origin_us = self._resolve_origin()
        index = self._next_index
        part = self.camera_dir / (segment_name(index) + PART_SUFFIX)
        try:
            handle = part.open("xb")  # never overwrite an existing recording
        except OSError as exc:
            self._fail(exc)
            return None
        gap = None if self._last_pts_us is None else pts_us - self._last_pts_us
        self._segment = _Segment(
            index=index,
            part=part,
            handle=handle,
            first_pts_us=pts_us,
            pts_source=pts_source,
            gap_before_us=gap,
        )
        self._next_index += 1
        return self._segment

    def _hand_off(self, segment: _Segment, final: bool) -> None:
        self._segment = None
        video = self.camera_dir / segment_name(segment.index)
        sidecar_path = self.camera_dir / sidecar_name(segment.index)
        sidecar: Dict[str, Any] = {
            "schema": SEGMENT_SCHEMA,
            "camera": self.camera,
            "index": segment.index,
            "file": video.name,
            "bytes": segment.bytes,
            "sha256": segment.sha256.hexdigest(),
            "frames": len(segment.pts_us),
            "first_pts_us": segment.pts_us[0] if segment.pts_us else None,
            "last_pts_us": segment.pts_us[-1] if segment.pts_us else None,
            "gap_before_us": segment.gap_before_us,
            "pts_source": segment.pts_source,
            "sensor_origin_us": self._sensor_origin_us,
            "final": final,
            **interval_stats(segment.pts_us),
            "pts_us": segment.pts_us,
        }
        if segment.index == 0:
            sidecar["dropped_before_first_keyframe"] = self.dropped_before_first_keyframe
        handle, part = segment.handle, segment.part

        def finish() -> None:
            try:
                handle.flush()
                os.fsync(handle.fileno())
            finally:
                handle.close()
            os.replace(part, video)
            fsync_dir(video.parent)
            sidecar["closed_at_utc"] = utc_now_iso()
            write_json_atomic(sidecar_path, sidecar)

        self._finisher.submit(finish)

    def _fail(self, exc: BaseException) -> None:
        self.dead = True
        self.error = exc
        LOG.error("%s: recording to %s stopped: %s", self.camera, self.camera_dir, exc)
        if self._segment is not None:
            try:
                self._segment.handle.close()
            except OSError:
                pass
            self._segment = None


try:  # on the Pi
    from picamera2.outputs import Output as _OutputBase
except Exception:  # anywhere else: the same small interface, for tests

    class _OutputBase:  # type: ignore[no-redef]
        def __init__(self, pts: Any = None) -> None:
            self.recording = False

        def start(self) -> None:
            self.recording = True

        def stop(self) -> None:
            self.recording = False


class SegmentedOutput(_OutputBase):
    """picamera2 output that records into segments. Pass the encoder so the segments carry the
    sensor clock time of the first frame (needed to sync two cameras exactly)."""

    def __init__(self, camera_dir: Path, camera: str, segment_seconds: float = 60.0, encoder: Any = None) -> None:
        super().__init__()
        origin = (lambda: getattr(encoder, "firsttimestamp", None)) if encoder is not None else None
        self.writer = SegmentWriter(camera_dir, camera, segment_seconds=segment_seconds, origin_us=origin)

    def outputframe(self, frame, keyframe=True, timestamp=None, packet=None, audio=False):
        if audio:
            raise RuntimeError("SegmentedOutput records video only")
        if self.recording:
            self.writer.write(frame, bool(keyframe), timestamp)

    def stop(self) -> None:
        super().stop()
        self.writer.close()

    @property
    def failed(self) -> bool:
        """True if writing stopped (card full or removed); the recorder should warn loudly."""
        return self.writer.dead
