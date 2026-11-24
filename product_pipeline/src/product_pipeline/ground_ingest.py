"""Cloud side of the ground uplink: turn a match uploaded from the ground into a pipeline job.

The Raspberry Pi at the ground uploads each camera's recording as H.264 segments while the match
is played, then a manifest (deploy/ground/README.md). S3 sends an event for every manifest to the
ingest queue, and this worker:

1. reads the manifest and the ground's published profile (calibration, field, camera roles);
2. downloads each camera's segments, checks each against its SHA-256 and joins them;
3. tags the joined stream as an MP4 at the frame rate measured from the sensor timestamps, the
   same remux the recorder used to run on the Pi (`ffmpeg -fflags +genpts -r <fps> -c copy`);
4. syncs the cameras from the Pi's shared sensor clock (`right_offset_frames`); a ground published
   with `--pair-frames-by frame_times` also gets each frame's sensor time from the segment sidecars
   (video/frame_times.json), so run_game pairs the cameras' frames by time (`--frame-times`);
5. queues a standard run_game job for job_worker (ADR-0002: run_game stays the only engine).

A ground published with `--processing live` is processed while the match is recorded instead
(gpu/live_slices.py): every segment sidecar's event records the segment and queues the slices it
completes; the manifest queues the last slices and the finish, which joins the slices and runs the
whole-match stages. The S3 event rule then sends every .json under ingest/, not only manifests,
and every live slice's failed.json: a slice that failed on every attempt marks the match stalled.

`run` joins whole videos on threads of their own (IngestConsumer), so a long join does not hold
up other grounds' segment events; one consumer still owns every match's state.

    product-ground-ingest run --queue-url <ingest queue> --pipeline-queue-url <jobs queue> \\
        [--finish-queue-url <finish jobs queue>]
    product-ground-ingest dispatch s3://<bucket>/ingest/<ground>/<match>/manifest.json --pipeline-queue-url <q>
    product-ground-ingest publish-ground product_pipeline/calibration/grounds/prokick.yaml \\
        --bucket <bucket> --field-spec product_pipeline/calibration/field_37_25x27_75.yaml
    product-ground-ingest assemble <match folder copied from the Pi> --out <dir>

`assemble` works offline on a match folder copied off the Pi's card, for a ground with no internet.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import shutil
import statistics
import subprocess
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
from urllib.parse import unquote_plus

import yaml

from .api_service import (
    ApiSettings,
    _read_json_object,
    build_queue_payload,
    enqueue_job,
    job_prefix,
    status_s3_uri,
    write_queued_status,
)
from .frame_alignment import frame_times_payload
from .job_worker import _keep_message_visible, parse_s3_uri

LOG = logging.getLogger("product_pipeline.ground_ingest")

MANIFEST_SCHEMA = "skillytics.ground.manifest/1"
PROFILE_SCHEMA = "skillytics.ground.profile/1"
MANIFEST_NAME = "manifest.json"
SESSION_TYPES = ("match", "practice")
# Both cameras hang off one Pi and start within milliseconds; a bigger gap means a broken clock.
MAX_SYNC_OFFSET_S = 2.0
# Frames one camera may fall behind the other over a match before the pairing of their frames (one
# start offset for the whole match) is flagged: about a tenth of a second at 30 fps.
MAX_ALIGNMENT_DRIFT_FRAMES = 3
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class IngestError(Exception):
    """A match that cannot be turned into a job. `permanent` errors (bad manifest, checksum
    mismatch, unknown ground) will not fix themselves on retry; the others might."""

    def __init__(self, message: str, permanent: bool = True) -> None:
        super().__init__(message)
        self.permanent = permanent


@dataclass(frozen=True)
class Segment:
    index: int
    key: str
    bytes: int
    sha256: str
    frames: Optional[int] = None
    first_pts_us: Optional[int] = None
    last_pts_us: Optional[int] = None
    long_intervals: int = 0
    max_interval_us: Optional[int] = None
    integrity: str = "ok"
    median_interval_us: Optional[int] = None


@dataclass(frozen=True)
class Camera:
    name: str
    segments: Tuple[Segment, ...]
    sensor_origin_us: Optional[int] = None
    target_fps: Optional[float] = None


@dataclass(frozen=True)
class GroundMatch:
    ground_id: str
    match_id: str
    session_type: str
    cameras: Dict[str, Camera]


@dataclass(frozen=True)
class IngestConfig:
    pipeline_queue_url: str
    region: str = "ap-south-1"
    work_root: Path = Path("/tmp/skillytics_ingest")
    grounds_prefix: str = "grounds"
    matches_prefix: str = "matches"
    jobs_prefix: str = "jobs"
    # Where live finish jobs go: a queue served by a machine with the memory (gpu/live_slices.py).
    # Empty: the pipeline jobs queue, like the slices.
    finish_queue_url: str = ""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _valid_id(value: Any, what: str) -> str:
    text = str(value or "").strip()
    if not _ID_RE.match(text):
        raise IngestError(f"{what} is not a valid id: {value!r}")
    return text


def _opt_int(value: Any) -> Optional[int]:
    return None if value is None else int(value)


def _sha256_file(path: Path) -> Tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


# ---- manifest ---------------------------------------------------------------------------------
def parse_manifest(payload: Dict[str, Any]) -> GroundMatch:
    if payload.get("schema") != MANIFEST_SCHEMA:
        raise IngestError(f"unsupported manifest schema {payload.get('schema')!r}")
    session = str(payload.get("session_type") or "match")
    if session not in SESSION_TYPES:
        raise IngestError(f"unknown session_type {session!r}")
    cameras_raw = payload.get("cameras")
    if not isinstance(cameras_raw, dict) or not cameras_raw:
        raise IngestError("the manifest lists no cameras")
    cameras: Dict[str, Camera] = {}
    for raw_name, camera in cameras_raw.items():
        name = _valid_id(raw_name, "camera")
        rows = sorted(camera.get("segments") or [], key=lambda row: int(row.get("index", -1)))
        if not rows:
            raise IngestError(f"{name} has no segments")
        segments = []
        for expected, row in enumerate(rows):
            if int(row.get("index", -1)) != expected:
                raise IngestError(f"{name}: segment {expected} is missing from the manifest")
            key = str(row.get("key") or "")
            sha = str(row.get("sha256") or "").lower()
            if not key or len(sha) != 64:
                raise IngestError(f"{name} segment {expected}: key and sha256 are required")
            segments.append(
                Segment(
                    index=expected,
                    key=key,
                    bytes=int(row["bytes"]),
                    sha256=sha,
                    frames=_opt_int(row.get("frames")),
                    first_pts_us=_opt_int(row.get("first_pts_us")),
                    last_pts_us=_opt_int(row.get("last_pts_us")),
                    long_intervals=int(row.get("long_intervals") or 0),
                    max_interval_us=_opt_int(row.get("max_interval_us")),
                    integrity=str(row.get("integrity") or "ok"),
                    median_interval_us=_opt_int(row.get("median_interval_us")),
                )
            )
        target = (camera.get("settings") or {}).get("target_fps")
        cameras[name] = Camera(
            name=name,
            segments=tuple(segments),
            sensor_origin_us=_opt_int(camera.get("sensor_origin_us")),
            target_fps=float(target) if target else None,
        )
    return GroundMatch(
        ground_id=_valid_id(payload.get("ground_id"), "ground_id"),
        match_id=_valid_id(payload.get("match_id"), "match_id"),
        session_type=session,
        cameras=cameras,
    )


def manifest_from_spool_dir(match_dir: Path) -> Dict[str, Any]:
    """Build a manifest from a match folder copied off the Pi (segment keys are local paths)."""
    info = json.loads((match_dir / "match.json").read_text(encoding="utf-8"))
    cameras: Dict[str, Any] = {}
    for cam_dir in sorted(p for p in match_dir.iterdir() if p.is_dir() and not p.name.startswith(".")):
        rows = []
        origin = None
        for sidecar_path in sorted(cam_dir.glob("seg_*.json")):
            sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
            if sidecar.get("index") == 0:
                origin = sidecar.get("sensor_origin_us")
            rows.append(dict(sidecar, key=f"{cam_dir.name}/{sidecar['file']}"))
        if rows:
            settings = (info.get("cameras") or {}).get(cam_dir.name, {})
            cameras[cam_dir.name] = {"sensor_origin_us": origin, "settings": settings, "segments": rows}
    return {
        "schema": MANIFEST_SCHEMA,
        "ground_id": info.get("ground_id"),
        "match_id": info.get("match_id"),
        "session_type": info.get("session_type", "match"),
        "cameras": cameras,
    }


# ---- timing -----------------------------------------------------------------------------------
def measured_fps(camera: Camera) -> Tuple[float, str]:
    """Frames over time from the sensor timestamps, pooled across segments (recovered segments
    without timestamps are left out). Falls back to the recorder's target rate."""
    intervals = 0
    span_us = 0
    for seg in camera.segments:
        if seg.frames and seg.frames >= 2 and seg.first_pts_us is not None and seg.last_pts_us is not None:
            if seg.last_pts_us > seg.first_pts_us:
                intervals += seg.frames - 1
                span_us += seg.last_pts_us - seg.first_pts_us
    if intervals and span_us:
        return intervals * 1_000_000 / span_us, "sensor_timestamps"
    if camera.target_fps:
        return float(camera.target_fps), "target_fps"
    raise IngestError(f"{camera.name}: no frame timestamps and no target frame rate to tag the video with")


# The rate the pipeline's identity timing (the identity settings' fps) and the tracker's frame counts
# assume; deploy/ground/record_match.py records it by default. A Pi that drops a few frames (29.x)
# passes; a 15 or 25 fps recording does not: it would run, and give wrong numbers.
PIPELINE_FPS = 30.0
PIPELINE_FPS_TOLERANCE = 0.10


def check_pipeline_fps(camera: str, fps: float, source: str) -> None:
    """Refuse a camera recorded far from PIPELINE_FPS, before any slice or job is queued."""
    if abs(float(fps) - PIPELINE_FPS) > PIPELINE_FPS_TOLERANCE * PIPELINE_FPS:
        raise IngestError(
            f"{camera}: recorded at {float(fps):.2f} fps ({source}), but the pipeline assumes "
            f"{PIPELINE_FPS:g} fps (identity timing, tracker frame counts); record at 30 fps, "
            "deploy/ground/record_match.py's default"
        )


def first_frame_sensor_us(camera: Camera) -> Optional[int]:
    first = camera.segments[0]
    if camera.sensor_origin_us is None or first.first_pts_us is None:
        return None
    return camera.sensor_origin_us + first.first_pts_us


def sync_offset_frames(left: Camera, right: Camera, fps: float) -> Tuple[Optional[int], str]:
    """`right_offset_frames` as associate_global.build_alignment_plan reads it: positive when the
    right camera started first (its frame N lines up with the left camera's frame 0)."""
    t_left, t_right = first_frame_sensor_us(left), first_frame_sensor_us(right)
    if t_left is None or t_right is None:
        return None, "no sensor clock in the manifest"
    delta_s = (t_left - t_right) / 1_000_000
    if abs(delta_s) > MAX_SYNC_OFFSET_S:
        return None, f"camera starts {abs(delta_s):.3f} s apart is implausible for one Pi"
    after_ms = (t_right - t_left) / 1000
    return int(round(delta_s * fps)), f"sensor clock: right camera started {after_ms:+.1f} ms after the left"


def dropped_frames(camera: Camera) -> Optional[int]:
    """Frames the sensor clock says the camera lost: the frame slots between its first and last frame
    at its median frame interval, minus the frames it recorded. None without frame timestamps."""
    segments = camera.segments
    if not segments or any(
        seg.frames is None or seg.first_pts_us is None or seg.last_pts_us is None for seg in segments
    ):
        return None
    medians = [seg.median_interval_us for seg in segments if seg.median_interval_us]
    if not medians:
        return None
    span_us = int(segments[-1].last_pts_us) - int(segments[0].first_pts_us)
    slots = int(round(span_us / statistics.median(medians))) + 1
    return max(0, slots - sum(int(seg.frames) for seg in segments))


def camera_alignment(left: Camera, right: Camera) -> Dict[str, Any]:
    """How far the two cameras drift apart over the match. The pipeline pairs left frame N with right
    frame N + offset, with one offset for the whole match, so every frame one camera drops and the
    other keeps shifts all later pairs by a frame. A drift above MAX_ALIGNMENT_DRIFT_FRAMES is
    reported, so cross-camera results (ball fusion, identity) are not trusted silently."""
    lost_left, lost_right = dropped_frames(left), dropped_frames(right)
    drift = None if lost_left is None or lost_right is None else abs(lost_left - lost_right)
    return {
        "dropped_frames": {left.name: lost_left, right.name: lost_right},
        "drift_frames": drift,
        "max_drift_frames": MAX_ALIGNMENT_DRIFT_FRAMES,
        "reliable": None if drift is None else drift <= MAX_ALIGNMENT_DRIFT_FRAMES,
    }


def _untimed(entry: Dict[str, Any], camera: str) -> Optional[str]:
    """Why a camera's manifest entry cannot give frame times on the shared sensor clock, or None if
    it can: wall-clock fallbacks are per camera, not one clock. Reads the manifest only."""
    if entry.get("sensor_origin_us") is None:
        return f"{camera} has no sensor clock origin"
    if not entry.get("segments"):
        return f"{camera} has no segments"
    for row in entry["segments"]:
        source = row.get("pts_source", "encoder")
        if source != "encoder":
            return f"{camera} segment {row.get('index')} is timed by {source}, not the encoder"
    return None


def _camera_frame_times(
    entry: Dict[str, Any], camera: str, load_pts: Optional[Callable[[Dict[str, Any]], Any]] = None
) -> Tuple[Optional[List[int]], Optional[str]]:
    """(times, None) or (None, why not). `load_pts` supplies a row's `pts_us` when the row lacks it."""
    why = _untimed(entry, camera)
    if why:
        return None, why
    origin = int(entry["sensor_origin_us"])
    times: List[int] = []
    for row in sorted(entry["segments"], key=lambda r: int(r.get("index", -1))):
        pts = row.get("pts_us")
        if pts is None and load_pts is not None:
            pts = load_pts(row)
        if not pts:
            return None, f"{camera} segment {row.get('index')} has no per-frame timestamps"
        if len(pts) != int(row.get("frames") or -1):
            return (
                None,
                f"{camera} segment {row.get('index')} has {len(pts)} frame times for {row.get('frames')} frames",
            )
        times.extend(origin + int(t) for t in pts)
    return times, None


def frame_times_from_manifest(payload: Dict[str, Any], camera: str) -> Optional[List[int]]:
    """Each recorded frame's time on the Pi's sensor clock, in the joined video's order, from the
    segment sidecars' per-frame `pts_us` (frame_alignment.py pairs the cameras with them). None unless
    every segment carries encoder timestamps for all its frames. Manifests built from a match folder
    (`assemble`) carry the sidecars whole; for the uplink's S3 manifest, see fetch_frame_times."""
    return _camera_frame_times((payload.get("cameras") or {}).get(camera) or {}, camera)[0]


def fetch_frame_times(
    s3: Any, bucket: str, payload: Dict[str, Any], cameras: Tuple[str, str]
) -> Tuple[Optional[Dict[str, List[int]]], Optional[str]]:
    """Each camera's frame times for the uplink's S3 manifest, whose rows name each segment's sidecar
    (`sidecar_key`) but leave out its per-frame `pts_us`: every sidecar is fetched. (None, why not)
    when a segment lacks encoder timestamps; nothing is fetched if the manifest already shows that."""
    entries = {name: (payload.get("cameras") or {}).get(name) or {} for name in cameras}
    for name, entry in entries.items():
        why = _untimed(entry, name)
        if why:
            return None, why

    def load_pts(row: Dict[str, Any]) -> Any:
        key = row.get("sidecar_key")
        sidecar = _read_json_object(s3, bucket, str(key)) if key else None
        # The uploaded sidecar describes the uploaded bytes (uplink.uploaded_sidecar), as the row does.
        if sidecar is None or str(sidecar.get("sha256") or "").lower() != str(row.get("sha256") or "").lower():
            LOG.warning("s3://%s/%s is missing or is not the sidecar of its segment", bucket, key)
            return None
        return sidecar.get("pts_us")

    times: Dict[str, List[int]] = {}
    for name, entry in entries.items():
        camera_times, why = _camera_frame_times(entry, name, load_pts)
        if camera_times is None:
            return None, why
        times[name] = camera_times
    return times, None


def upload_frame_times(
    s3: Any,
    bucket: str,
    base: str,
    payload: Dict[str, Any],
    cameras: Tuple[str, str],
    video_frames: Dict[str, Optional[int]],
) -> Tuple[Optional[str], Optional[str]]:
    """Write video/frame_times.json for `run_game --frame-times` next to the joined videos: (its URI,
    None), or (None, why not). Refused when a camera's times do not count its video's frames or do
    not increase, which run_game would only find after tracking the whole match."""
    times, why = fetch_frame_times(s3, bucket, payload, cameras)
    if times is None:
        return None, why
    for name in cameras:
        frames = video_frames.get(name)
        if frames is not None and int(frames) != len(times[name]):
            return None, f"{name} has {len(times[name])} frame times for the {frames} frames in its video"
        if any(later <= earlier for earlier, later in zip(times[name], times[name][1:])):
            return None, f"{name}'s frame times do not increase"
    left, right = cameras
    key = f"{base}/video/frame_times.json"
    body = json.dumps(frame_times_payload(left, times[left], right, times[right])) + "\n"
    s3.put_object(Bucket=bucket, Key=key, Body=body.encode("utf-8"), ContentType="application/json")
    return f"s3://{bucket}/{key}", None


def alignment_warning(alignment: Dict[str, Any]) -> Optional[str]:
    drift = alignment.get("drift_frames")
    if drift is None:
        return "camera alignment: no frame timestamps, so drift between the cameras is unknown"
    if drift > MAX_ALIGNMENT_DRIFT_FRAMES:
        lost = ", ".join(f"{name} {count}" for name, count in alignment["dropped_frames"].items())
        return (
            f"camera alignment: the cameras drift {drift} frames apart over the match (dropped frames: {lost}); "
            "cross-camera results pair frames up to that far apart"
        )
    return None


def frame_gap_summary(camera: Camera) -> Dict[str, Any]:
    timed = [seg for seg in camera.segments if seg.max_interval_us is not None]
    return {
        "long_intervals": sum(seg.long_intervals for seg in camera.segments),
        "max_interval_us": max((seg.max_interval_us for seg in timed), default=None),
        "segments_without_timestamps": len(camera.segments) - len(timed),
    }


# ---- assembly ---------------------------------------------------------------------------------
Fetch = Callable[[Segment, Path], None]


def join_segments(camera: Camera, fetch: Fetch, work_dir: Path) -> Path:
    """Fetch every segment, check it against the manifest, and append it to one .h264 stream."""
    work_dir.mkdir(parents=True, exist_ok=True)
    raw = work_dir / f"{camera.name}.h264"
    with raw.open("wb") as out:
        for seg in camera.segments:
            part = work_dir / f".{camera.name}_{seg.index:05d}.h264"
            fetch(seg, part)
            digest, size = _sha256_file(part)
            if size != seg.bytes or digest != seg.sha256:
                part.unlink()
                raise IngestError(
                    f"{camera.name} segment {seg.index} does not match the manifest "
                    f"({size} bytes vs {seg.bytes}, or a different SHA-256)"
                )
            with part.open("rb") as fh:
                shutil.copyfileobj(fh, out, 8 * 1024 * 1024)
            part.unlink()
    return raw


def tag_mp4(raw: Path, mp4: Path, fps: float, ffmpeg: str = "ffmpeg") -> None:
    """The remux the Pi recorder ran after every match: same flags, same 3-decimal rate."""
    cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-fflags", "+genpts", "-r", f"{fps:.3f}"]
    cmd += ["-i", str(raw), "-c", "copy", str(mp4)]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True)
    except OSError as exc:
        raise IngestError(f"cannot run ffmpeg: {exc}", permanent=False) from exc
    if result.returncode != 0:
        raise IngestError(f"ffmpeg could not tag {raw.name}: {result.stderr.strip()[-500:]}", permanent=False)


def count_video_packets(path: Path, ffprobe: str = "ffprobe") -> Optional[int]:
    cmd = [ffprobe, "-v", "error", "-select_streams", "v:0", "-count_packets"]
    cmd += ["-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(path)]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    except (OSError, subprocess.TimeoutExpired):
        return None
    found = re.search(r"\d+", result.stdout)
    return int(found.group(0)) if result.returncode == 0 and found else None


def build_camera_video(camera: Camera, fetch: Fetch, work_dir: Path, out_mp4: Path) -> Dict[str, Any]:
    fps, fps_source = measured_fps(camera)
    raw = join_segments(camera, fetch, work_dir)
    try:
        tag_mp4(raw, out_mp4, fps)
    finally:
        raw.unlink(missing_ok=True)
    warnings = []
    if fps_source != "sensor_timestamps":
        warnings.append(f"{camera.name}: no frame timestamps; tagged at the target {fps:.3f} fps")
    expected = None if any(seg.frames is None for seg in camera.segments) else sum(s.frames for s in camera.segments)
    packets = count_video_packets(out_mp4)
    if expected is not None and packets is not None and packets != expected:
        warnings.append(f"{camera.name}: the MP4 has {packets} frames, the recorder wrote {expected}")
    changed = [seg.index for seg in camera.segments if seg.integrity != "ok"]
    if changed:
        warnings.append(f"{camera.name}: segments {changed} changed on the Pi's card after recording")
    return {
        "fps": round(fps, 3),
        "fps_source": fps_source,
        "frames": packets if packets is not None else expected,
        "frame_gaps": frame_gap_summary(camera),
        "warnings": warnings,
    }


# ---- ground profiles --------------------------------------------------------------------------
def ground_profile_key(prefix: str, ground_id: str) -> str:
    return f"{prefix.rstrip('/')}/{ground_id}/ground.json"


def load_ground_profile(s3: Any, bucket: str, ground_id: str, prefix: str = "grounds") -> Dict[str, Any]:
    key = ground_profile_key(prefix, ground_id)
    profile = _read_json_object(s3, bucket, key)
    if profile is None:
        raise IngestError(f"ground {ground_id!r} has no published profile at s3://{bucket}/{key} (publish-ground)")
    if profile.get("schema") != PROFILE_SCHEMA:
        raise IngestError(f"s3://{bucket}/{key}: unsupported profile schema {profile.get('schema')!r}")
    inputs = profile.get("inputs") or {}
    for name in ("calibration_points_s3_uri", "field_spec_s3_uri"):
        if not inputs.get(name):
            raise IngestError(f"s3://{bucket}/{key} has no {name}")
    return profile


def _git_commit(repo_root: Path) -> Optional[str]:
    try:
        out = subprocess.run(["git", "-C", str(repo_root), "rev-parse", "HEAD"], capture_output=True, text=True)
    except OSError:
        return None
    return out.stdout.strip() or None


def app_settings(entry: Dict[str, Any], ground_id: str) -> Dict[str, Any]:
    """Whether this ground's finished matches go into the player app by themselves (app_publish.py).
    They show frames, crops and footage of real players, so `publish: true` needs `consent`: who
    agreed (the ground, the players or their guardians) and when. Without it, nothing is published."""
    app = entry.get("app") or {}
    if not isinstance(app, dict):
        raise IngestError("app must be a mapping (publish, consent)")
    publish = app.get("publish", False)
    if not isinstance(publish, bool):
        raise IngestError("app.publish must be true or false")
    consent = str(app.get("consent") or "").strip()
    if publish and not consent:
        raise IngestError(
            "app.publish needs app.consent: who agreed to the app showing this ground's matches, and when"
        )
    return {"publish": publish, "consent": consent or None, "venue": entry.get("display_name") or ground_id}


def publish_ground(
    s3: Any,
    bucket: str,
    ground_yaml: Path,
    field_spec: Path,
    repo_root: Path,
    settings: Optional[Dict[str, Any]] = None,
    cameras: Tuple[str, str] = ("cam0", "cam1"),
    right_offset_frames: int = 0,
    prefix: str = "grounds",
    processing: str = "whole",
    pair_frames_by: str = "offset",
) -> Dict[str, Any]:
    """Copy a ground registry entry's calibration (product_pipeline/calibration/grounds/) to S3,
    with the run settings its calibration needs. The repo stays the source of truth; S3 holds the
    copy the cloud uses, with each file's SHA-256 and the commit it came from."""
    entry = yaml.safe_load(Path(ground_yaml).read_text(encoding="utf-8")) or {}
    ground_id = _valid_id(entry.get("ground"), "ground")

    def resolve(path: Any) -> Path:
        candidate = Path(str(path))
        return candidate if candidate.is_absolute() else repo_root / candidate

    def relative(path: Path) -> str:
        try:
            return str(path.resolve().relative_to(repo_root.resolve()))
        except ValueError:
            return str(path)

    calibration = resolve(entry["reference_calibration"])
    files = {
        "calibration_points": (calibration, "calibration_points.yaml"),
        "field_spec": (Path(field_spec), "field_spec.yaml"),
    }
    if entry.get("camera_intrinsics"):
        files["camera_intrinsics"] = (resolve(entry["camera_intrinsics"]), "camera_intrinsics.json")
    inputs: Dict[str, str] = {}
    sources: Dict[str, Any] = {}
    for label, (path, name) in files.items():
        if not path.exists():
            raise IngestError(f"{label} file not found: {path}")
        key = f"{prefix.rstrip('/')}/{ground_id}/{name}"
        s3.upload_file(str(path), bucket, key)
        inputs[f"{label}_s3_uri"] = f"s3://{bucket}/{key}"
        sources[label] = {"source": relative(path), "sha256": _sha256_file(path)[0]}

    calib = yaml.safe_load(calibration.read_text(encoding="utf-8")) or {}
    run_settings: Dict[str, Any] = {}
    if calib.get("undistort_mode"):
        run_settings["undistort_mode"] = str(calib["undistort_mode"])
    if calib.get("fisheye_balance") is not None:
        run_settings["fisheye_balance"] = float(calib["fisheye_balance"])
    run_settings.update(settings or {})

    profile = {
        "schema": PROFILE_SCHEMA,
        "ground_id": ground_id,
        "display_name": entry.get("display_name"),
        "cameras": {"left": _valid_id(cameras[0], "camera"), "right": _valid_id(cameras[1], "camera")},
        "inputs": inputs,
        "settings": run_settings,
        "app": app_settings(entry, ground_id),
        "right_offset_frames": int(right_offset_frames),
        "pair_frames_by": _pair_frames_by(pair_frames_by),
        "processing": {"mode": _processing_mode(processing)},
        "published_at_utc": _utc_now(),
        "source": {"registry": relative(Path(ground_yaml)), "files": sources, "git_commit": _git_commit(repo_root)},
    }
    s3.put_object(
        Bucket=bucket,
        Key=ground_profile_key(prefix, ground_id),
        Body=json.dumps(profile, indent=2, sort_keys=True).encode("utf-8"),
        ContentType="application/json",
    )
    return profile


# ---- dispatch ---------------------------------------------------------------------------------
def job_settings(profile: Dict[str, Any], match: GroundMatch) -> Dict[str, Any]:
    return run_settings(profile, match.session_type)


def run_settings(profile: Dict[str, Any], session_type: str) -> Dict[str, Any]:
    """The run settings for a match of this session type. Every job of a match (the whole-match job,
    each live slice, the finish) takes its settings from here, so all of them run alike."""
    settings = dict(profile.get("settings") or {})
    settings["session_type"] = session_type
    # The player app draws its own overlays on the original footage, so production draws no review
    # videos (about 80% of the finishing time on a full match) unless the ground's profile asks.
    settings.setdefault("videos", "none")
    if session_type == "match" and settings.get("team_seeds") != "auto":
        # A team-coloured run needs a person to pick seeds from this discovery pass
        # (root README, "Running a match"), unless the ground lets the kits be split
        # automatically ("team_seeds": "auto"); practice sessions need none.
        settings["skip_team_detection"] = True
    return settings


def _put_json(s3: Any, bucket: str, key: str, payload: Dict[str, Any]) -> None:
    s3.put_object(
        Bucket=bucket,
        Key=key,
        Body=json.dumps(payload, indent=2, sort_keys=True).encode("utf-8"),
        ContentType="application/json",
    )


PROCESSING_MODES = ("whole", "live")


def _processing_mode(value: Any) -> str:
    mode = str(value or "whole")
    if mode not in PROCESSING_MODES:
        raise IngestError(f"unknown processing mode {mode!r} (one of {', '.join(PROCESSING_MODES)})")
    return mode


def processing_mode(profile: Dict[str, Any]) -> str:
    return _processing_mode((profile.get("processing") or {}).get("mode"))


# How a ground's jobs pair the two cameras' frames: one start offset for the whole match, or each
# frame's sensor time (run_game --frame-times, CAMERA_DRIFT_2026_10.md). Offset by default until the
# recording-format test picks a format; a ground opts in with publish-ground --pair-frames-by.
PAIR_FRAMES_BY = ("offset", "frame_times")


def _pair_frames_by(value: Any) -> str:
    how = str(value or "offset")
    if how not in PAIR_FRAMES_BY:
        raise IngestError(f"unknown pair_frames_by {how!r} (one of {', '.join(PAIR_FRAMES_BY)})")
    return how


def pair_frames_by(profile: Dict[str, Any]) -> str:
    return _pair_frames_by(profile.get("pair_frames_by"))


def _live_plan(profile: Dict[str, Any]):
    from .gpu.live_slices import LivePlan

    return LivePlan(**((profile.get("processing") or {}).get("plan") or {}))


_LOCKS: Dict[str, threading.RLock] = {}
_LOCKS_GUARD = threading.Lock()


def _lock(name: str) -> threading.RLock:
    """One lock per name for the life of the process. The ingest handles events on one thread and
    joins whole videos on others (IngestConsumer): a match's `<base>/state` lock covers every
    read-and-rewrite of its state.json and ingest_status.json, its `<base>/join` lock the join."""
    with _LOCKS_GUARD:
        return _LOCKS.setdefault(name, threading.RLock())


def _status_key(base: str) -> str:
    return f"{base}/ingest_status.json"


def _failed_slices(state: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows = (state or {}).get("slices") or []
    return [
        {"index": row["index"], "job_id": row.get("job_id"), "start": row["start"], "end": row["end"], **row["failed"]}
        for row in rows
        if row.get("failed")
    ]


def _apply_live_failures(status: Dict[str, Any], state: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """A live match whose slice failed on every attempt is stalled: the finish waits for every slice,
    so it is not queued until the slice's message is redriven from the dead-letter queue and succeeds."""
    failed = _failed_slices(state)
    status["stalled"] = bool(failed)
    if failed:
        status["failed_slices"] = failed
    else:
        status.pop("failed_slices", None)
    return status


def _write_status(s3: Any, bucket: str, base: str, status: Dict[str, Any], live: bool) -> None:
    """ingest_status.json. A live match's also says whether it is stalled, from state.json."""
    from .gpu import live_slices

    with _lock(f"{base}/state"):
        if live:
            _apply_live_failures(status, _read_json_object(s3, bucket, live_slices.state_key(base)))
        _put_json(s3, bucket, _status_key(base), status)


SLICE_FAILURE_RE = re.compile(
    r"^(?P<base>.+/(?P<ground>[^/]+)/(?P<match>[^/]+))/live/slices/slice_(?P<index>\d{4})/failed\.json$"
)


def process_slice_failure(s3: Any, bucket: str, failed_key: str, config: IngestConfig) -> Optional[Dict[str, Any]]:
    """A live slice job wrote failed.json (live_slices.record_failure). Once the slice has failed on
    every attempt, SQS has moved it to the dead-letter queue: mark it failed in state.json and the
    match stalled in ingest_status.json. A slice redriven and done since (RECOVERED) is cleared."""
    from .gpu import live_slices

    found = SLICE_FAILURE_RE.match(failed_key)
    if not found or not found["base"].startswith(config.matches_prefix.rstrip("/") + "/"):
        raise IngestError(f"{failed_key} is not a live slice's failure record")
    base, index = found["base"], int(found["index"])
    record = _read_json_object(s3, bucket, failed_key)
    if record is None or not (record.get("gave_up") or record.get("status") == "RECOVERED"):
        return None  # an attempt failed and SQS will retry it
    with _lock(f"{base}/state"):
        state = _read_json_object(s3, bucket, live_slices.state_key(base))
        row = next((r for r in (state or {}).get("slices", []) if int(r["index"]) == index), None)
        if row is None:
            raise IngestError(f"{failed_key}: {base} has no slice {index}")
        if record.get("gave_up"):
            row["failed"] = {
                "attempts": record.get("attempt"),
                "error": record.get("error"),
                "failed_at_utc": record.get("updated_at_utc"),
            }
            LOG.error(
                "%s: slice %s failed on every attempt; the match is stalled: %s", base, index, record.get("error")
            )
        else:
            row.pop("failed", None)
            LOG.info("%s: slice %s recovered", base, index)
        state["updated_at_utc"] = _utc_now()
        _put_json(s3, bucket, live_slices.state_key(base), state)
        status = _read_json_object(s3, bucket, _status_key(base)) or {
            "status": "RECORDING",
            "ground_id": found["ground"],
            "match_id": found["match"],
        }
        status["updated_at_utc"] = _utc_now()
        _put_json(s3, bucket, _status_key(base), _apply_live_failures(status, state))
    return state


SEGMENT_SIDECAR_RE = re.compile(
    r"^(?P<prefix>.+)/(?P<ground>[^/]+)/(?P<match>[^/]+)/(?P<camera>[^/]+)/seg_\d{5}\.json$"
)


def process_segment(s3: Any, sqs: Any, bucket: str, sidecar_key: str, config: IngestConfig) -> Optional[Dict[str, Any]]:
    """A segment's sidecar landed: record it and queue the live slices it completes. Grounds not
    published for live processing are left to the manifest."""
    from .gpu import live_slices

    found = SEGMENT_SIDECAR_RE.match(sidecar_key)
    if not found:
        raise IngestError(f"{sidecar_key} is not a segment sidecar")
    ground_id = _valid_id(found["ground"], "ground_id")
    match_id = _valid_id(found["match"], "match_id")
    camera = _valid_id(found["camera"], "camera")
    profile = load_ground_profile(s3, bucket, ground_id, config.grounds_prefix)
    if processing_mode(profile) != "live":
        return None
    base = f"{config.matches_prefix.rstrip('/')}/{ground_id}/{match_id}"
    sidecar = _read_json_object(s3, bucket, sidecar_key)
    if sidecar is None:
        raise IngestError(f"s3://{bucket}/{sidecar_key} does not exist", permanent=False)
    roles = profile.get("cameras") or {}
    with _lock(f"{base}/state"):
        state = _read_json_object(s3, bucket, live_slices.state_key(base)) or live_slices.new_state(
            ground_id,
            match_id,
            {"left": str(roles.get("left", "cam0")), "right": str(roles.get("right", "cam1"))},
            _live_plan(profile),
        )
        if not state.get("session_type"):
            # The uplink copies the match's session type into every sidecar, so slices queued before
            # the manifest run with the same settings as the ones queued after it.
            session = str(sidecar.get("session_type") or "match")
            if session not in SESSION_TYPES:
                raise IngestError(f"{sidecar_key}: unknown session_type {session!r}")
            state["session_type"] = session
        video_key = sidecar_key.rsplit("/", 1)[0] + "/" + str(sidecar.get("file") or "")
        if not live_slices.record_segment(state, camera, sidecar, video_key):
            return state
        fps = live_slices.measured_fps(state["segments"][camera], fallback=0.0)
        if fps > 0:
            # Before any slice is queued, so a match recorded at the wrong rate starts no GPU.
            check_pipeline_fps(camera, fps, "sensor_timestamps")
        queued = live_slices.queue_ready_slices(
            state, bucket, base, profile["inputs"], _live_settings(profile, state), _sender(sqs, config)
        )
        state["updated_at_utc"] = _utc_now()
        _put_json(s3, bucket, live_slices.state_key(base), state)
    for job in queued:
        LOG.info("%s: queued %s (frames %s-%s)", match_id, job["job_id"], job["slice"]["start"], job["slice"]["end"])
    return state


def _live_settings(profile: Dict[str, Any], state: Dict[str, Any]) -> Dict[str, Any]:
    return run_settings(profile, str(state.get("session_type") or "match"))


def _sender(sqs: Any, config: IngestConfig) -> Callable[..., str]:
    def send(job: Dict[str, Any], queue_url: Optional[str] = None) -> str:
        return str(enqueue_job(sqs, queue_url or config.pipeline_queue_url, job))

    return send


def _queue_live_tail(
    s3: Any, sqs: Any, bucket: str, base: str, match: GroundMatch, profile: Dict[str, Any], config: IngestConfig
) -> List[str]:
    """The manifest landed for a live match: record every segment it lists (an event can be lost)
    and queue the rest of the match as its last slices. Runs before the whole videos are joined,
    so the last slices start right away."""
    from .gpu import live_slices

    roles = profile.get("cameras") or {}
    left, right = str(roles.get("left", "cam0")), str(roles.get("right", "cam1"))
    with _lock(f"{base}/state"):
        state = _read_json_object(s3, bucket, live_slices.state_key(base)) or live_slices.new_state(
            match.ground_id, match.match_id, {"left": left, "right": right}, _live_plan(profile)
        )
        state["session_type"] = match.session_type
        for name in (left, right):
            for seg in match.cameras[name].segments:
                if seg.frames is None:
                    raise IngestError(f"{name} segment {seg.index} has no frame count; live slicing needs one")
                sidecar = {
                    "index": seg.index,
                    "sha256": seg.sha256,
                    "bytes": seg.bytes,
                    "frames": seg.frames,
                    "first_pts_us": seg.first_pts_us,
                    "last_pts_us": seg.last_pts_us,
                }
                live_slices.record_segment(state, name, sidecar, seg.key)
        state["final_total"] = max(
            live_slices.available_frames(state["segments"][left]),
            live_slices.available_frames(state["segments"][right]),
        )
        queued = live_slices.queue_ready_slices(
            state, bucket, base, profile["inputs"], job_settings(profile, match), _sender(sqs, config)
        )
        state["updated_at_utc"] = _utc_now()
        _put_json(s3, bucket, live_slices.state_key(base), state)
    return [job["job_id"] for job in queued]


def _record_live_finish(
    s3: Any,
    sqs: Any,
    bucket: str,
    base: str,
    match: GroundMatch,
    profile: Dict[str, Any],
    videos: Dict[str, str],
    offset: int,
    config: IngestConfig,
    frame_times_uri: Optional[str] = None,
) -> Dict[str, Any]:
    """The whole videos are in S3: record the finish job and queue it if every slice is done."""
    from .gpu import live_slices

    with _lock(f"{base}/state"):
        state = _read_json_object(s3, bucket, live_slices.state_key(base))
        if state is None:
            raise IngestError(f"{base}: no live state to finish", permanent=False)
        roles = state["roles"]
        inputs = dict(profile["inputs"])
        inputs.update(
            left_video_s3_uri=videos[roles["left"]],
            right_video_s3_uri=videos[roles["right"]],
            right_offset_frames=offset,
        )
        if frame_times_uri:
            inputs["frame_times_s3_uri"] = frame_times_uri
        state["finish_job"] = live_slices.finish_job(
            state, bucket, base, inputs, job_settings(profile, match), config.jobs_prefix, app=profile.get("app")
        )
        # Recorded with the job, so the slice that queues the finish sends it to the same queue.
        state["finish_queue_url"] = config.finish_queue_url or None
        state["updated_at_utc"] = _utc_now()
        _put_json(s3, bucket, live_slices.state_key(base), state)
    finish_message = live_slices.maybe_queue_finish(s3, bucket, base, _sender(sqs, config))
    return {
        "mode": "live",
        "slices": len(state["slices"]),
        "finish_job_id": state["finish_job"]["job_id"],
        "finish_queued": finish_message is not None,
    }


@dataclass(frozen=True)
class ManifestWork:
    """A manifest the ingest has checked (and, for a live match, queued the last slices of), waiting
    for its whole videos to be joined (assemble_manifest)."""

    bucket: str
    manifest_key: str
    manifest_sha: str
    match: GroundMatch
    profile: Dict[str, Any]
    base: str
    live_tail: Optional[List[str]]
    rerun: bool = False
    raw_manifest: Dict[str, Any] = field(default_factory=dict)


def _new_status(match: GroundMatch, manifest_uri: str, manifest_sha: str) -> Dict[str, Any]:
    return {
        "status": "ASSEMBLING",
        "ground_id": match.ground_id,
        "match_id": match.match_id,
        "session_type": match.session_type,
        "manifest_s3_uri": manifest_uri,
        "manifest_sha256": manifest_sha,
        "updated_at_utc": _utc_now(),
    }


def _already_dispatched(previous: Optional[Dict[str, Any]], manifest_sha: str, rerun: bool) -> bool:
    return bool(
        not rerun
        and previous
        and previous.get("status") == "DISPATCHED"
        and previous.get("manifest_sha256") == manifest_sha
    )


def _fail_status(s3: Any, bucket: str, base: str, status: Dict[str, Any], exc: Exception, live: bool) -> None:
    permanent = exc.permanent if isinstance(exc, IngestError) else False
    status.update(status="FAILED", error=str(exc), permanent=permanent, updated_at_utc=_utc_now())
    try:
        _write_status(s3, bucket, base, status, live)
    except Exception:
        LOG.exception("could not write %s", _status_key(base))


def accept_manifest(
    s3: Any, sqs: Any, bucket: str, manifest_key: str, config: IngestConfig, rerun: bool = False
) -> Union[ManifestWork, Dict[str, Any]]:
    """The quick part of a manifest: check it and its ground, and for a live match queue the rest of
    the match as its last slices at once. Returns the work left (assemble_manifest), or the status
    if this manifest was dispatched already (S3 can deliver an event twice)."""
    manifest_uri = f"s3://{bucket}/{manifest_key}"
    raw_manifest = _read_json_object(s3, bucket, manifest_key)
    if raw_manifest is None:
        raise IngestError(f"{manifest_uri} does not exist")
    manifest_sha = hashlib.sha256(json.dumps(raw_manifest, sort_keys=True).encode("utf-8")).hexdigest()
    match = parse_manifest(raw_manifest)
    if manifest_key.split("/")[-3:-1] != [match.ground_id, match.match_id]:
        raise IngestError(f"{manifest_uri} is not under .../{match.ground_id}/{match.match_id}/")

    base = f"{config.matches_prefix.rstrip('/')}/{match.ground_id}/{match.match_id}"
    previous = _read_json_object(s3, bucket, _status_key(base))
    if _already_dispatched(previous, manifest_sha, rerun):
        LOG.info("%s already dispatched as %s", manifest_uri, previous.get("job_id"))
        return previous
    live = False
    try:
        profile = load_ground_profile(s3, bucket, match.ground_id, config.grounds_prefix)
        roles = profile.get("cameras") or {}
        for name in (str(roles.get("left", "cam0")), str(roles.get("right", "cam1"))):
            if name not in match.cameras:
                raise IngestError(f"the manifest has no {name} (cameras: {sorted(match.cameras)})")
            check_pipeline_fps(name, *measured_fps(match.cameras[name]))
        live_tail = None
        pair_frames_by(profile)  # an unknown pairing fails the match now, not after the join
        if processing_mode(profile) == "live":
            live = True
            live_tail = _queue_live_tail(s3, sqs, bucket, base, match, profile, config)
    except Exception as exc:
        _fail_status(s3, bucket, base, _new_status(match, manifest_uri, manifest_sha), exc, live)
        raise
    return ManifestWork(bucket, manifest_key, manifest_sha, match, profile, base, live_tail, rerun, raw_manifest)


def assemble_manifest(s3: Any, sqs: Any, work: ManifestWork, config: IngestConfig) -> Dict[str, Any]:
    """The slow part of a manifest: join each camera's whole video (minutes for a full match), sync
    the cameras, then queue the match's job (or, live, record the finish). One match's manifests are
    assembled one at a time, so a manifest delivered twice is dispatched once."""
    bucket, match, base = work.bucket, work.match, work.base
    manifest_uri = f"s3://{bucket}/{work.manifest_key}"
    live = work.live_tail is not None
    with _lock(f"{base}/join"):
        previous = _read_json_object(s3, bucket, _status_key(base))
        if _already_dispatched(previous, work.manifest_sha, work.rerun):
            LOG.info("%s already dispatched as %s", manifest_uri, previous.get("job_id"))
            return previous
        status = _new_status(match, manifest_uri, work.manifest_sha)
        try:
            return _assemble(s3, sqs, work, config, status, live)
        except Exception as exc:
            _fail_status(s3, bucket, base, status, exc, live)
            raise


def _assemble(
    s3: Any, sqs: Any, work: ManifestWork, config: IngestConfig, status: Dict[str, Any], live: bool
) -> Dict[str, Any]:
    bucket, match, profile, base = work.bucket, work.match, work.profile, work.base
    manifest_uri = f"s3://{bucket}/{work.manifest_key}"
    roles = profile.get("cameras") or {}
    left_name, right_name = str(roles.get("left", "cam0")), str(roles.get("right", "cam1"))
    work_dir = config.work_root / match.ground_id / match.match_id
    _write_status(s3, bucket, base, status, live)
    shutil.rmtree(work_dir, ignore_errors=True)

    def fetch(seg: Segment, dest: Path) -> None:
        s3.download_file(bucket, seg.key, str(dest))

    videos: Dict[str, str] = {}
    cameras: Dict[str, Any] = {}
    warnings: List[str] = []
    started = time.time()
    for name in (left_name, right_name):
        mp4 = work_dir / f"{name}.mp4"
        summary = build_camera_video(match.cameras[name], fetch, work_dir, mp4)
        video_key = f"{base}/video/{name}.mp4"
        extra = {"ContentType": "video/mp4", "Metadata": {"fps": f"{summary['fps']:.3f}"}}
        s3.upload_file(str(mp4), bucket, video_key, ExtraArgs=extra)
        mp4.unlink()
        videos[name] = f"s3://{bucket}/{video_key}"
        warnings.extend(summary.pop("warnings"))
        cameras[name] = summary

    offset, sync_note = sync_offset_frames(
        match.cameras[left_name], match.cameras[right_name], cameras[left_name]["fps"]
    )
    if offset is None:
        offset = int(profile.get("right_offset_frames", 0))
        warnings.append(f"camera sync: {sync_note}; used the ground's default offset {offset}")
    alignment = camera_alignment(match.cameras[left_name], match.cameras[right_name])
    frame_times_uri = None
    if pair_frames_by(profile) == "frame_times":
        frame_times_uri, why = upload_frame_times(
            s3,
            bucket,
            base,
            work.raw_manifest,
            (left_name, right_name),
            {name: cameras[name]["frames"] for name in (left_name, right_name)},
        )
        if why:
            warnings.append(f"frame times: {why}; frames are paired by the start offset {offset}")
    drift_warning = alignment_warning(alignment)
    if drift_warning and frame_times_uri is None:  # paired by time, drift shifts no pair
        warnings.append(drift_warning)
    paired_by = {
        "pair_frames_by": "frame_times" if frame_times_uri else "offset",
        "frame_times_s3_uri": frame_times_uri,
    }

    if live:
        live_summary = _record_live_finish(
            s3, sqs, bucket, base, match, profile, videos, offset, config, frame_times_uri=frame_times_uri
        )
        live_summary["queued_at_manifest"] = work.live_tail
        status.update(
            status="DISPATCHED",
            job_id=live_summary["finish_job_id"],
            videos=videos,
            cameras=cameras,
            right_offset_frames=offset,
            **paired_by,
            sync=sync_note,
            camera_alignment=alignment,
            warnings=warnings,
            assembly_seconds=round(time.time() - started, 1),
            live=live_summary,
            updated_at_utc=_utc_now(),
        )
        _write_status(s3, bucket, base, status, live)
        shutil.rmtree(work_dir, ignore_errors=True)
        LOG.info(
            "%s -> live finish %s (%s slices)", manifest_uri, live_summary["finish_job_id"], live_summary["slices"]
        )
        return status

    job_id = f"{match.ground_id}_{match.match_id}"
    if work.rerun:
        job_id += datetime.now(timezone.utc).strftime("_r%Y%m%d%H%M%S")
    api = ApiSettings(
        queue_url=config.pipeline_queue_url, bucket=bucket, region=config.region, jobs_prefix=config.jobs_prefix
    )
    inputs = dict(profile["inputs"])
    inputs.update(
        left_video_s3_uri=videos[left_name], right_video_s3_uri=videos[right_name], right_offset_frames=offset
    )
    if frame_times_uri:
        inputs["frame_times_s3_uri"] = frame_times_uri
    payload = build_queue_payload(api, job_id, inputs, job_settings(profile, match))
    payload["source"] = {"ground_manifest_s3_uri": manifest_uri, "camera_alignment": alignment}

    message_id = None
    if _read_json_object(s3, bucket, f"{job_prefix(api, job_id)}/job_status.json") is not None:
        warnings.append(f"job {job_id} already exists; not queued again (use --rerun for a fresh run)")
    else:
        message_id = enqueue_job(sqs, config.pipeline_queue_url, payload)
        write_queued_status(
            s3, api, job_id, detail={"source": "ground_ingest", "manifest": manifest_uri, "message_id": message_id}
        )
    status.update(
        status="DISPATCHED",
        job_id=job_id,
        job_status_s3_uri=status_s3_uri(api, job_id),
        queue_message_id=message_id,
        videos=videos,
        cameras=cameras,
        right_offset_frames=offset,
        **paired_by,
        sync=sync_note,
        camera_alignment=alignment,
        warnings=warnings,
        assembly_seconds=round(time.time() - started, 1),
        job=payload,
        updated_at_utc=_utc_now(),
    )
    _write_status(s3, bucket, base, status, live)
    shutil.rmtree(work_dir, ignore_errors=True)
    for warning in warnings:
        LOG.warning("%s: %s", match.match_id, warning)
    LOG.info("%s -> job %s (offset %s, %s)", manifest_uri, job_id, offset, sync_note)
    return status


def process_manifest(s3: Any, sqs: Any, bucket: str, manifest_key: str, config: IngestConfig, rerun: bool = False):
    """A manifest landed: check it, queue a live match's last slices, join the whole videos and queue
    the match's job. The ingest loop runs the join on a thread of its own (IngestConsumer)."""
    accepted = accept_manifest(s3, sqs, bucket, manifest_key, config, rerun=rerun)
    if not isinstance(accepted, ManifestWork):
        return accepted
    return assemble_manifest(s3, sqs, accepted, config)


def manifest_locations(body: str) -> List[Tuple[str, str]]:
    """(bucket, key) of every manifest an S3 event message announces. Also accepts
    {"manifest_s3_uri": "s3://..."} to re-run one by hand; ignores S3's test event."""
    try:
        payload = json.loads(body)
    except ValueError as exc:
        raise IngestError("the message is not JSON") from exc
    if not isinstance(payload, dict):
        raise IngestError("the message is not a JSON object")
    if payload.get("Event") == "s3:TestEvent":
        return []
    if payload.get("manifest_s3_uri"):
        try:
            return [parse_s3_uri(str(payload["manifest_s3_uri"]))]
        except ValueError as exc:
            raise IngestError(str(exc)) from exc
    records = payload.get("Records")
    if not isinstance(records, list):
        raise IngestError("the message is neither an S3 event nor {'manifest_s3_uri': ...}")
    out = []
    for record in records:
        if record.get("eventSource") != "aws:s3" or not str(record.get("eventName", "")).startswith("ObjectCreated"):
            continue
        s3_info = record.get("s3") or {}
        bucket = str((s3_info.get("bucket") or {}).get("name") or "")
        key = unquote_plus(str((s3_info.get("object") or {}).get("key") or ""))
        if bucket and key.endswith("/" + MANIFEST_NAME):
            out.append((bucket, key))
    return out


def event_locations(body: str) -> List[Tuple[str, str, str]]:
    """(bucket, key, kind) for every manifest, segment sidecar or live slice failure an event
    announces; kind is "manifest", "segment" or "slice_failure". Other files are ignored."""
    try:
        payload = json.loads(body)
    except ValueError as exc:
        raise IngestError("the message is not JSON") from exc
    if isinstance(payload, dict) and isinstance(payload.get("Records"), list):
        out = []
        for record in payload["Records"]:
            if record.get("eventSource") != "aws:s3" or not str(record.get("eventName", "")).startswith(
                "ObjectCreated"
            ):
                continue
            s3_info = record.get("s3") or {}
            bucket = str((s3_info.get("bucket") or {}).get("name") or "")
            key = unquote_plus(str((s3_info.get("object") or {}).get("key") or ""))
            if not bucket:
                continue
            if key.endswith("/" + MANIFEST_NAME):
                out.append((bucket, key, "manifest"))
            elif SEGMENT_SIDECAR_RE.match(key):
                out.append((bucket, key, "segment"))
            elif SLICE_FAILURE_RE.match(key):
                out.append((bucket, key, "slice_failure"))
        return out
    return [(bucket, key, "manifest") for bucket, key in manifest_locations(body)]


class IngestConsumer:
    """Handles the ingest queue's messages. Segment sidecars, slice failures and a manifest's quick
    part (its checks and a live match's last slices) are handled at once, in order. A manifest's whole
    videos are joined on a thread of their own (`join_workers` at a time), so one match's join (minutes
    for a full match) never holds up other grounds' segments, and with them their slices.

    One consumer still owns every match's state: its threads take the match's locks (_lock), and a
    manifest's message stays on the queue, its visibility extended, until the join is done, so a
    crash mid-join hands the manifest to the next run as before. Run one consumer per queue."""

    def __init__(
        self,
        s3: Any,
        sqs: Any,
        queue_url: str,
        config: IngestConfig,
        visibility_timeout_seconds: int = 3600,
        join_workers: int = 2,
    ) -> None:
        self.s3, self.sqs, self.queue_url, self.config = s3, sqs, queue_url, config
        self.visibility_timeout_seconds = int(visibility_timeout_seconds)
        self.pool = ThreadPoolExecutor(max_workers=max(1, int(join_workers)), thread_name_prefix="ingest-join")
        self.joins: List[Future] = []

    def handle(self, message: Dict[str, Any]) -> None:
        self.joins = [future for future in self.joins if not future.done()]
        receipt = message["ReceiptHandle"]
        accepted: List[ManifestWork] = []
        try:
            for bucket, key, kind in event_locations(message.get("Body", "")):
                if kind == "segment":
                    process_segment(self.s3, self.sqs, bucket, key, self.config)
                elif kind == "slice_failure":
                    process_slice_failure(self.s3, bucket, key, self.config)
                else:
                    work = accept_manifest(self.s3, self.sqs, bucket, key, self.config)
                    if isinstance(work, ManifestWork):
                        accepted.append(work)
        except IngestError as exc:
            if not exc.permanent:
                LOG.warning("will retry: %s", exc)
                return
            LOG.error("cannot ingest (not retried): %s", exc)
        except Exception:
            LOG.exception("ingest failed; the message goes back on the queue")
            return
        if accepted:
            self.joins.append(self.pool.submit(self._join, accepted, receipt))
            return
        self._delete(receipt)

    def _join(self, accepted: List[ManifestWork], receipt: str) -> None:
        try:
            with _keep_message_visible(self.sqs, self.queue_url, receipt, self.visibility_timeout_seconds):
                for work in accepted:
                    assemble_manifest(self.s3, self.sqs, work, self.config)
        except IngestError as exc:
            if not exc.permanent:
                LOG.warning("will retry: %s", exc)
                return
            LOG.error("cannot ingest (not retried): %s", exc)
        except Exception:
            LOG.exception("joining failed; the manifest goes back on the queue")
            return
        self._delete(receipt)

    def _delete(self, receipt: str) -> None:
        self.sqs.delete_message(QueueUrl=self.queue_url, ReceiptHandle=receipt)

    def drain(self) -> None:
        """Wait for every join in flight."""
        for future in list(self.joins):
            future.result()
        self.joins = []


def run_ingest_loop(
    queue_url: str,
    config: IngestConfig,
    wait_time_seconds: int = 20,
    visibility_timeout_seconds: int = 3600,
    once: bool = False,
    join_workers: int = 2,
) -> int:
    import boto3

    sqs = boto3.client("sqs", region_name=config.region)
    s3 = boto3.client("s3", region_name=config.region)
    config.work_root.mkdir(parents=True, exist_ok=True)
    consumer = IngestConsumer(s3, sqs, queue_url, config, visibility_timeout_seconds, join_workers)
    while True:
        response = sqs.receive_message(
            QueueUrl=queue_url,
            MaxNumberOfMessages=1,
            WaitTimeSeconds=wait_time_seconds,
            VisibilityTimeout=visibility_timeout_seconds,
        )
        for message in response.get("Messages", []):
            consumer.handle(message)
        if once:
            consumer.drain()
            return 0


def assemble_local(match_dir: Path, out_dir: Path, cameras: Tuple[str, str] = ("cam0", "cam1")) -> Dict[str, Any]:
    manifest = manifest_from_spool_dir(match_dir)
    match = parse_manifest(manifest)
    out_dir.mkdir(parents=True, exist_ok=True)

    def fetch(seg: Segment, dest: Path) -> None:
        shutil.copyfile(match_dir / seg.key, dest)

    summary: Dict[str, Any] = {"ground_id": match.ground_id, "match_id": match.match_id, "cameras": {}}
    for name in cameras:
        if name not in match.cameras:
            raise IngestError(f"{match_dir} has no {name} segments")
        summary["cameras"][name] = build_camera_video(
            match.cameras[name], fetch, out_dir / ".work", out_dir / f"{name}.mp4"
        )
    shutil.rmtree(out_dir / ".work", ignore_errors=True)
    offset, note = sync_offset_frames(
        match.cameras[cameras[0]], match.cameras[cameras[1]], summary["cameras"][cameras[0]]["fps"]
    )
    alignment = camera_alignment(match.cameras[cameras[0]], match.cameras[cameras[1]])
    summary.update(left=cameras[0], right=cameras[1], right_offset_frames=offset, sync=note, camera_alignment=alignment)
    # For `run_game --frame-times`: pairs the cameras' frames by sensor time instead of one offset.
    times = [frame_times_from_manifest(manifest, name) for name in cameras]
    summary["frame_times"] = None
    if all(times):
        payload = frame_times_payload(cameras[0], times[0], cameras[1], times[1])
        (out_dir / "frame_times.json").write_text(json.dumps(payload) + "\n", encoding="utf-8")
        summary["frame_times"] = "frame_times.json"
    (out_dir / "assembly.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    region = os.getenv("AWS_REGION", os.getenv("AWS_DEFAULT_REGION", "ap-south-1"))
    parser = argparse.ArgumentParser(description="Ground uplink manifests -> run_game jobs")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="consume S3 manifest events from the ingest queue")
    run.add_argument("--queue-url", required=True, help="ingest queue (S3 events)")
    run.add_argument("--pipeline-queue-url", required=True, help="queue job_worker reads")
    finish_help = "queue for live finish jobs, served by a machine with the memory (default: the pipeline queue)"
    run.add_argument("--finish-queue-url", default="", help=finish_help)
    run.add_argument("--region", default=region)
    run.add_argument("--work-root", type=Path, default=Path("/tmp/skillytics_ingest"))
    run.add_argument("--wait-time-seconds", type=int, default=20)
    run.add_argument("--visibility-timeout-seconds", type=int, default=3600)
    run.add_argument(
        "--join-workers",
        type=int,
        default=2,
        help="whole-video joins at once, off the event thread (each needs about two camera recordings of disk)",
    )
    run.add_argument("--once", action="store_true")

    dispatch = sub.add_parser("dispatch", help="ingest one manifest by hand")
    dispatch.add_argument("manifest_s3_uri")
    dispatch.add_argument("--pipeline-queue-url", required=True)
    dispatch.add_argument("--finish-queue-url", default="", help=finish_help)
    dispatch.add_argument("--region", default=region)
    dispatch.add_argument("--work-root", type=Path, default=Path("/tmp/skillytics_ingest"))
    dispatch.add_argument("--rerun", action="store_true", help="queue a fresh job even if one exists")

    publish = sub.add_parser("publish-ground", help="copy a ground's calibration to S3 for the cloud")
    publish.add_argument("ground_yaml", type=Path, help="e.g. product_pipeline/calibration/grounds/prokick.yaml")
    publish.add_argument("--bucket", required=True)
    publish.add_argument("--field-spec", type=Path, required=True)
    publish.add_argument("--settings-json", default="{}", help='run settings, e.g. {"compute_profile": "gpu"}')
    publish.add_argument("--cameras", default="cam0,cam1", help="left,right camera names")
    publish.add_argument("--right-offset-frames", type=int, default=0, help="used only without sensor sync")
    publish.add_argument(
        "--processing",
        choices=PROCESSING_MODES,
        default="whole",
        help="live: track the match in slices on several GPUs while it is recorded (gpu/live_slices.py)",
    )
    publish.add_argument(
        "--pair-frames-by",
        choices=PAIR_FRAMES_BY,
        default="offset",
        help="frame_times: pair the cameras' frames by sensor time (run_game --frame-times), so frames one "
        "camera drops do not shift later pairs; offset: one start offset for the whole match",
    )
    publish.add_argument("--region", default=region)
    publish.add_argument("--repo-root", type=Path, default=Path.cwd())

    assemble = sub.add_parser("assemble", help="build the MP4s from a match folder copied off the Pi")
    assemble.add_argument("match_dir", type=Path)
    assemble.add_argument("--out", type=Path, required=True)
    assemble.add_argument("--cameras", default="cam0,cam1", help="left,right camera names")
    return parser


def _pair(text: str) -> Tuple[str, str]:
    names = [part.strip() for part in text.split(",") if part.strip()]
    if len(names) != 2:
        raise SystemExit("--cameras takes two names: left,right")
    return names[0], names[1]


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.command == "assemble":
        print(json.dumps(assemble_local(args.match_dir, args.out, _pair(args.cameras)), indent=2))
        return 0

    import boto3

    if args.command == "publish-ground":
        s3 = boto3.client("s3", region_name=args.region)
        profile = publish_ground(
            s3,
            args.bucket,
            args.ground_yaml,
            args.field_spec,
            args.repo_root,
            settings=json.loads(args.settings_json),
            cameras=_pair(args.cameras),
            right_offset_frames=args.right_offset_frames,
            processing=args.processing,
            pair_frames_by=args.pair_frames_by,
        )
        print(json.dumps(profile, indent=2))
        return 0
    if args.command == "dispatch":
        bucket, key = parse_s3_uri(args.manifest_s3_uri)
        config = IngestConfig(
            args.pipeline_queue_url,
            region=args.region,
            work_root=args.work_root,
            finish_queue_url=args.finish_queue_url,
        )
        s3 = boto3.client("s3", region_name=args.region)
        sqs = boto3.client("sqs", region_name=args.region)
        status = process_manifest(s3, sqs, bucket, key, config, rerun=args.rerun)
        print(json.dumps({k: v for k, v in status.items() if k != "job"}, indent=2))
        return 0
    config = IngestConfig(
        args.pipeline_queue_url, region=args.region, work_root=args.work_root, finish_queue_url=args.finish_queue_url
    )
    return run_ingest_loop(
        args.queue_url, config, args.wait_time_seconds, args.visibility_timeout_seconds, args.once, args.join_workers
    )


if __name__ == "__main__":
    raise SystemExit(main())
