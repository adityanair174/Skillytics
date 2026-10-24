"""The on-disk contract between the recorder and the uplink (the "spool").

    <spool>/<match_id>/
        match.json                   the recorder writes this when recording starts
        cam0/seg_00000.h264.part     the segment being written
        cam0/seg_00000.h264          a closed segment
        cam0/seg_00000.json          its sidecar, written after the segment is closed: the
                                     "ready to upload" signal (bytes, sha256, frame timestamps)
        cam0/seg_00000.h264.uploaded the uplink writes this once S3 has the segment and sidecar
        cam1/...
        match_complete.json          the recorder writes this when recording stops: no more
                                     segments will appear
        manifest.uploaded            the uplink writes this once S3 has the match manifest

Every JSON file is written to a temporary name, flushed to the card and then renamed, so a
reader never sees half a file, even after a power cut.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import socket
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

MATCH_SCHEMA = "skillytics.ground.match/1"
SEGMENT_SCHEMA = "skillytics.ground.segment/1"
COMPLETE_SCHEMA = "skillytics.ground.match_complete/1"
MANIFEST_SCHEMA = "skillytics.ground.manifest/1"

MATCH_FILE = "match.json"
COMPLETE_FILE = "match_complete.json"
MANIFEST_MARKER = "manifest.uploaded"
SEGMENT_SUFFIX = ".h264"
PART_SUFFIX = ".part"
UPLOADED_SUFFIX = ".uploaded"
SESSION_TYPES = ("match", "practice")

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SEGMENT_RE = re.compile(r"^seg_(\d{5})\.h264$")


def validate_id(value: str, what: str) -> str:
    """Ground, camera and match ids become S3 key parts, so keep them to a safe alphabet."""
    text = str(value or "").strip()
    if not _ID_RE.match(text):
        raise ValueError(f"{what} must be letters, digits, '.', '_' or '-' (got {value!r})")
    return text


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_match_id(now: Optional[datetime] = None) -> str:
    """Local start time like the old cam0_<time>.mp4 names, plus a random suffix: a Pi without
    a working clock can repeat a start time, and two matches must never share an id."""
    stamp = (now or datetime.now()).strftime("%Y-%m-%d_%H-%M-%S")
    return f"{stamp}_{secrets.token_hex(3)}"


def segment_name(index: int) -> str:
    return f"seg_{index:05d}{SEGMENT_SUFFIX}"


def sidecar_name(index: int) -> str:
    return f"seg_{index:05d}.json"


def segment_index(name: str) -> Optional[int]:
    match = _SEGMENT_RE.match(name)
    return int(match.group(1)) if match else None


def fsync_dir(path: Path) -> None:
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    path = Path(path)
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    fsync_dir(path.parent)


def read_json(path: Path) -> Dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} is not a JSON object")
    return data


def file_sha256(path: Path, chunk_size: int = 4 * 1024 * 1024) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


@dataclass(frozen=True)
class MatchDir:
    path: Path

    @property
    def match_id(self) -> str:
        return self.path.name

    def camera_dir(self, camera: str) -> Path:
        out = self.path / validate_id(camera, "camera")
        out.mkdir(parents=True, exist_ok=True)
        return out

    def camera_names(self) -> List[str]:
        return sorted(p.name for p in self.path.iterdir() if p.is_dir() and not p.name.startswith("."))

    @property
    def match_file(self) -> Path:
        return self.path / MATCH_FILE

    @property
    def complete_file(self) -> Path:
        return self.path / COMPLETE_FILE

    @property
    def manifest_marker(self) -> Path:
        return self.path / MANIFEST_MARKER

    def is_complete(self) -> bool:
        return self.complete_file.exists()


@dataclass(frozen=True)
class ReadySegment:
    match: MatchDir
    camera: str
    index: int
    video: Path
    sidecar: Path

    @property
    def marker(self) -> Path:
        return self.video.with_name(self.video.name + UPLOADED_SUFFIX)

    def is_uploaded(self) -> bool:
        return self.marker.exists()


def start_match(
    spool_root: Path,
    ground_id: str,
    cameras: Dict[str, Dict[str, Any]],
    session_type: str = "match",
    match_id: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> MatchDir:
    """Create the match folder and write match.json. `cameras` maps a camera name (cam0, cam1)
    to its recording settings (resolution, target fps, bitrate...)."""
    if session_type not in SESSION_TYPES:
        raise ValueError(f"session_type must be one of {SESSION_TYPES}")
    match_id = validate_id(match_id or new_match_id(), "match_id")
    match = MatchDir(Path(spool_root) / match_id)
    match.path.mkdir(parents=True, exist_ok=False)
    for camera in cameras:
        match.camera_dir(camera)
    payload: Dict[str, Any] = {
        "schema": MATCH_SCHEMA,
        "match_id": match_id,
        "ground_id": validate_id(ground_id, "ground_id"),
        "rig_id": socket.gethostname(),
        "session_type": session_type,
        "started_at_utc": utc_now_iso(),
        "clock_synchronized": clock_synchronized(),
        "cameras": {validate_id(name, "camera"): dict(settings) for name, settings in cameras.items()},
    }
    if extra:
        payload["extra"] = dict(extra)
    write_json_atomic(match.match_file, payload)
    return match


def ready_segments(match: MatchDir, camera: str) -> List[ReadySegment]:
    """Closed segments whose sidecar exists, in order."""
    cam_dir = match.path / camera
    if not cam_dir.is_dir():
        return []
    out = []
    for video in cam_dir.iterdir():
        index = segment_index(video.name)
        if index is None:
            continue
        sidecar = cam_dir / sidecar_name(index)
        if sidecar.exists():
            out.append(ReadySegment(match=match, camera=camera, index=index, video=video, sidecar=sidecar))
    return sorted(out, key=lambda seg: seg.index)


def finish_match(match: MatchDir, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Write match_complete.json once every camera's output has been stopped (so its last
    segment's sidecar is on disk). The segment counts tell the uplink when the match is done."""
    segments = {camera: len(ready_segments(match, camera)) for camera in match.camera_names()}
    parts = sorted(str(p.relative_to(match.path)) for p in match.path.glob(f"*/*{PART_SUFFIX}"))
    payload: Dict[str, Any] = {
        "schema": COMPLETE_SCHEMA,
        "match_id": match.match_id,
        "stopped_at_utc": utc_now_iso(),
        "segments": segments,
    }
    if parts:
        payload["unclosed_parts"] = parts
    if extra:
        payload["extra"] = dict(extra)
    write_json_atomic(match.complete_file, payload)
    return payload


def list_matches(spool_root: Path) -> List[MatchDir]:
    root = Path(spool_root)
    if not root.is_dir():
        return []
    return [MatchDir(p) for p in sorted(root.iterdir()) if p.is_dir() and (p / MATCH_FILE).exists()]


def clock_synchronized() -> Optional[bool]:
    """True once systemd-timesyncd has set the clock from the network this boot. S3 rejects
    requests signed with a clock more than 15 minutes off, and match ids use the local time."""
    if Path("/run/systemd/timesync/synchronized").exists():
        return True
    if Path("/run/systemd").is_dir():
        return False
    return None
