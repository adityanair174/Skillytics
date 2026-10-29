"""Upload matches to S3 while they are being recorded, and announce each one when it is complete.

    python -m skillytics_ground.uplink run                 # the service (systemd runs this)
    python -m skillytics_ground.uplink once                # one pass, then exit
    python -m skillytics_ground.uplink status              # what is uploaded and what is waiting
    python -m skillytics_ground.uplink finalize <match_id> # after a crash or a flat battery

Configuration comes from the environment (the systemd unit reads /etc/skillytics/uplink.env):

    SKILLYTICS_BUCKET      S3 bucket (required)
    SKILLYTICS_GROUND_ID   this ground, e.g. prokick (required)
    SKILLYTICS_SPOOL       where the recorder writes matches (default ~/skillytics/spool)
    SKILLYTICS_S3_PREFIX   key prefix (default ingest)
    SKILLYTICS_STATUS_PREFIX  where the heartbeat goes (default rigs), outside the prefix that starts processing
    AWS_REGION             default ap-south-1
    AWS_PROFILE            credentials profile in ~/.aws/credentials (optional)

S3 layout:

    <prefix>/<ground_id>/<match_id>/cam0/seg_00000.h264   one segment, uploaded once it is closed
    <prefix>/<ground_id>/<match_id>/cam0/seg_00000.json   its sidecar (size, SHA-256, frame times)
    <prefix>/<ground_id>/<match_id>/manifest.json         uploaded last; its arrival starts processing
    rigs/<ground_id>/status.json                          heartbeat: backlog, last speed, last error

The heartbeat is rewritten every minute, so it is kept out of <prefix>/: S3 sends the cloud an event
for every .json there (sidecars and manifests start processing), and would send one a minute for it.

Nothing on the card is ever deleted: segments stay where the recorder wrote them, and a
`.uploaded` file next to each one records that S3 has it. A segment whose upload was cut off is
uploaded again from the start on the next pass, so losing the network costs nothing but time.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import shutil
import signal
import socket
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from . import __version__
from .spool import (
    COMPLETE_FILE,
    MANIFEST_SCHEMA,
    PART_SUFFIX,
    SEGMENT_SCHEMA,
    MatchDir,
    ReadySegment,
    file_sha256,
    finish_match,
    list_matches,
    read_json,
    ready_segments,
    segment_index,
    sidecar_name,
    utc_now_iso,
    validate_id,
    write_json_atomic,
)

LOG = logging.getLogger("skillytics_ground.uplink")

MIB = 1024 * 1024
MAX_BACKOFF_S = 60.0
LOCAL_STATUS_FILE = ".uplink_status.json"
OFFLINE_ERRORS = {
    "EndpointConnectionError",
    "ConnectTimeoutError",
    "ReadTimeoutError",
    "ConnectionClosedError",
    "ConnectionError",
    "gaierror",
    "timeout",
}


@dataclass(frozen=True)
class Settings:
    bucket: str
    ground_id: str
    spool: Path
    prefix: str = "ingest"
    status_prefix: str = "rigs"
    region: str = "ap-south-1"
    profile: Optional[str] = None
    poll_seconds: float = 3.0
    heartbeat_seconds: float = 60.0

    @classmethod
    def from_env(cls, env: Mapping[str, str] = os.environ) -> "Settings":
        bucket = env.get("SKILLYTICS_BUCKET", "").strip()
        ground = env.get("SKILLYTICS_GROUND_ID", "").strip()
        if not bucket or not ground:
            raise SystemExit("Set SKILLYTICS_BUCKET and SKILLYTICS_GROUND_ID (see /etc/skillytics/uplink.env)")
        return cls(
            bucket=bucket,
            ground_id=validate_id(ground, "SKILLYTICS_GROUND_ID"),
            spool=Path(env.get("SKILLYTICS_SPOOL", "~/skillytics/spool")).expanduser(),
            prefix=env.get("SKILLYTICS_S3_PREFIX", "ingest").strip().strip("/") or "ingest",
            status_prefix=env.get("SKILLYTICS_STATUS_PREFIX", "rigs").strip().strip("/") or "rigs",
            region=env.get("AWS_REGION", env.get("AWS_DEFAULT_REGION", "ap-south-1")).strip() or "ap-south-1",
            profile=env.get("AWS_PROFILE", "").strip() or None,
            poll_seconds=float(env.get("SKILLYTICS_POLL_SECONDS", "3")),
            heartbeat_seconds=float(env.get("SKILLYTICS_HEARTBEAT_SECONDS", "60")),
        )


def describe_error(exc: BaseException) -> Tuple[str, str]:
    """A short kind and a plain message, so the log says what to do rather than dumping a trace."""
    name = type(exc).__name__
    if name in OFFLINE_ERRORS or isinstance(exc, (ConnectionError, socket.gaierror, socket.timeout)):
        return "offline", "no connection to S3; will keep retrying"
    if name in {"NoCredentialsError", "PartialCredentialsError"}:
        return "credentials", "no AWS credentials found for the uplink (see deploy/ground/README.md)"
    code = ""
    response = getattr(exc, "response", None)
    if isinstance(response, dict):
        code = str((response.get("Error") or {}).get("Code") or "")
    if code in {"RequestTimeTooSkewed", "RequestExpired"}:
        return "clock", "the Pi's clock is wrong and S3 rejects it; check `timedatectl` (an RTC battery keeps time)"
    if code in {"AccessDenied", "InvalidAccessKeyId", "SignatureDoesNotMatch", "ExpiredToken"}:
        return "credentials", f"S3 refused the uplink's credentials ({code}); check the key and its policy"
    if code in {"NoSuchBucket", "PermanentRedirect", "AuthorizationHeaderMalformed"}:
        return "config", f"S3 bucket or region is wrong ({code}); check SKILLYTICS_BUCKET and AWS_REGION"
    if code:
        return "s3", f"S3 error {code}: {exc}"
    return "error", f"{name}: {exc}"


def make_s3_client(settings: Settings) -> Any:
    import boto3
    from botocore.config import Config

    session = boto3.session.Session(profile_name=settings.profile, region_name=settings.region)
    config = Config(connect_timeout=10, read_timeout=60, retries={"max_attempts": 5, "mode": "standard"})
    return session.client("s3", config=config)


def make_transfer_config() -> Any:
    from boto3.s3.transfer import TransferConfig

    # 16 MiB parts, four at a time: keeps a high-latency mobile link busy without much memory.
    return TransferConfig(
        multipart_threshold=16 * MIB, multipart_chunksize=16 * MIB, max_concurrency=4, use_threads=True
    )


class Uplink:
    def __init__(
        self,
        s3: Any,
        settings: Settings,
        transfer_config: Any = None,
        clock: Callable[[], float] = time.monotonic,
        stop_event: Optional[threading.Event] = None,
    ) -> None:
        self.s3 = s3
        self.settings = settings
        self.transfer_config = transfer_config
        self.clock = clock
        self.stop_event = stop_event or threading.Event()
        self.last_error: Optional[Tuple[str, str]] = None
        self.last_rate_mbps: Optional[float] = None
        self._noted: set[str] = set()
        self._last_heartbeat: Optional[float] = None

    # ---- keys -------------------------------------------------------------------------------
    def key(self, match_id: str, relpath: str) -> str:
        return f"{self.settings.prefix}/{self.settings.ground_id}/{match_id}/{relpath}"

    def _note_once(self, tag: str, message: str, level: int = logging.WARNING) -> None:
        if tag not in self._noted:
            self._noted.add(tag)
            LOG.log(level, message)

    # ---- what to do -------------------------------------------------------------------------
    def _belongs_here(self, match: MatchDir) -> bool:
        try:
            ground = read_json(match.match_file).get("ground_id")
        except (OSError, ValueError) as exc:
            self._note_once(f"badmatch:{match.path}", f"{match.match_id}: unreadable match.json ({exc}); skipped")
            return False
        if ground != self.settings.ground_id:
            self._note_once(
                f"ground:{match.path}",
                f"{match.match_id} was recorded for ground {ground!r}, but this uplink uploads for "
                f"{self.settings.ground_id!r}; skipped",
            )
            return False
        return True

    def matches(self) -> List[MatchDir]:
        return [m for m in list_matches(self.settings.spool) if self._belongs_here(m)]

    def pending_segments(self) -> List[ReadySegment]:
        out: List[ReadySegment] = []
        for match in self.matches():
            if match.manifest_marker.exists():
                continue
            for camera in match.camera_names():
                out.extend(seg for seg in ready_segments(match, camera) if not seg.is_uploaded())
        # Oldest match first, then by time, both cameras side by side: the cloud gets matching
        # stretches of both cameras, the order a slice-by-slice run would need them.
        return sorted(out, key=lambda seg: (seg.match.match_id, seg.index, seg.camera))

    def manifest_due(self, match: MatchDir) -> bool:
        if match.manifest_marker.exists() or not match.is_complete():
            return False
        complete = read_json(match.complete_file)
        for camera, count in (complete.get("segments") or {}).items():
            segments = {seg.index: seg for seg in ready_segments(match, camera)}
            missing = [i for i in range(int(count)) if i not in segments]
            if missing:
                self._note_once(
                    f"missing:{match.path}:{camera}",
                    f"{match.match_id}: {camera} segments {missing[:5]} are missing, so the match cannot be "
                    "announced; see `finalize` in deploy/ground/README.md",
                    logging.ERROR,
                )
                return False
            if not all(segments[i].is_uploaded() for i in range(int(count))):
                return False
        return True

    # ---- uploading --------------------------------------------------------------------------
    def _put_file(self, path: Path, key: str, content_type: str, metadata: Dict[str, str]) -> None:
        kwargs: Dict[str, Any] = {"ExtraArgs": {"ContentType": content_type, "Metadata": metadata}}
        if self.transfer_config is not None:
            kwargs["Config"] = self.transfer_config
        self.s3.upload_file(str(path), self.settings.bucket, key, **kwargs)

    def _put_bytes(self, data: bytes, key: str, content_type: str) -> None:
        self.s3.put_object(Bucket=self.settings.bucket, Key=key, Body=data, ContentType=content_type)

    def uploaded_sidecar(
        self, seg: ReadySegment, sidecar: Dict[str, Any], sha: str, size: int, integrity: str
    ) -> Dict[str, Any]:
        """The sidecar as S3 gets it: its size and SHA-256 describe the bytes actually uploaded (the
        cloud checks each segment against them), the capture-time ones are kept when they differ,
        and it carries the session type, which live processing needs before the manifest exists."""
        out = dict(sidecar)
        out["integrity"] = integrity
        if integrity != "ok":
            out["capture_sha256"], out["capture_bytes"] = sidecar.get("sha256"), sidecar.get("bytes")
            out["sha256"], out["bytes"] = sha, size
        try:
            out["session_type"] = str(read_json(seg.match.match_file).get("session_type") or "match")
        except (OSError, ValueError):
            pass
        return out

    def upload_segment(self, seg: ReadySegment) -> Dict[str, Any]:
        sidecar = read_json(seg.sidecar)
        sha, size = file_sha256(seg.video)
        integrity = "ok"
        if size != sidecar.get("bytes") or sha != sidecar.get("sha256"):
            integrity = "changed_on_disk"
            LOG.error(
                "%s %s seg %d changed on the card since it was recorded (SHA-256 differs); uploading it as it is now",
                seg.match.match_id,
                seg.camera,
                seg.index,
            )
        key = self.key(seg.match.match_id, f"{seg.camera}/{seg.video.name}")
        sidecar_key = self.key(seg.match.match_id, f"{seg.camera}/{seg.sidecar.name}")
        started = self.clock()
        self._put_file(
            seg.video,
            key,
            "video/h264",
            {"sha256": sha, "capture-sha256": str(sidecar.get("sha256")), "camera": seg.camera},
        )
        seconds = max(self.clock() - started, 1e-6)
        self._put_bytes(
            json.dumps(self.uploaded_sidecar(seg, sidecar, sha, size, integrity), indent=2).encode("utf-8"),
            sidecar_key,
            "application/json",
        )
        rate = size * 8 / seconds / 1e6
        self.last_rate_mbps = rate
        marker = {
            "key": key,
            "sidecar_key": sidecar_key,
            "sha256": sha,
            "bytes": size,
            "integrity": integrity,
            "uploaded_at_utc": utc_now_iso(),
            "upload_seconds": round(seconds, 3),
            "mbit_per_s": round(rate, 2),
        }
        write_json_atomic(seg.marker, marker)
        LOG.info(
            "%s %s seg %05d: %.1f MB in %.1f s (%.1f Mbit/s)",
            seg.match.match_id,
            seg.camera,
            seg.index,
            size / 1e6,
            seconds,
            rate,
        )
        return marker

    def build_manifest(self, match: MatchDir) -> Dict[str, Any]:
        info = read_json(match.match_file)
        complete = read_json(match.complete_file)
        cameras: Dict[str, Any] = {}
        for camera, count in sorted((complete.get("segments") or {}).items()):
            rows = []
            first_sidecar: Dict[str, Any] = {}
            for seg in ready_segments(match, camera)[: int(count)]:
                sidecar = read_json(seg.sidecar)
                marker = read_json(seg.marker)
                if seg.index == 0:
                    first_sidecar = sidecar
                rows.append(
                    {
                        "index": seg.index,
                        "key": marker["key"],
                        "sidecar_key": marker["sidecar_key"],
                        "bytes": marker["bytes"],
                        "sha256": marker["sha256"],
                        "integrity": marker["integrity"],
                        **{
                            name: sidecar.get(name)
                            for name in (
                                "frames",
                                "first_pts_us",
                                "last_pts_us",
                                "gap_before_us",
                                "median_interval_us",
                                "max_interval_us",
                                "long_intervals",
                                "pts_source",
                                "final",
                                "recovered",
                            )
                        },
                    }
                )
            cameras[camera] = {
                "sensor_origin_us": first_sidecar.get("sensor_origin_us"),
                "dropped_before_first_keyframe": first_sidecar.get("dropped_before_first_keyframe"),
                "settings": (info.get("cameras") or {}).get(camera, {}),
                "segments": rows,
                "bytes": sum(int(row["bytes"]) for row in rows),
                "frames": sum(int(row["frames"] or 0) for row in rows),
            }
        return {
            "schema": MANIFEST_SCHEMA,
            "ground_id": info["ground_id"],
            "match_id": match.match_id,
            "rig_id": info.get("rig_id"),
            "session_type": info.get("session_type", "match"),
            "started_at_utc": info.get("started_at_utc"),
            "stopped_at_utc": complete.get("stopped_at_utc"),
            "cameras": cameras,
            "match": info,
            "complete": complete,
            "uploaded_at_utc": utc_now_iso(),
            "uplink_version": __version__,
        }

    def upload_manifest(self, match: MatchDir) -> str:
        manifest = self.build_manifest(match)
        local = match.path / "manifest.json"
        write_json_atomic(local, manifest)
        key = self.key(match.match_id, "manifest.json")
        self._put_bytes(local.read_bytes(), key, "application/json")
        write_json_atomic(match.manifest_marker, {"key": key, "uploaded_at_utc": utc_now_iso()})
        total = sum(cam["bytes"] for cam in manifest["cameras"].values())
        LOG.info("%s complete: manifest uploaded (%.2f GB); the cloud takes it from here", match.match_id, total / 1e9)
        return key

    # ---- passes and the service loop ----------------------------------------------------------
    def run_once(self) -> int:
        """Upload everything that is ready. Raises on an S3/network error (the caller backs off);
        a broken local file is logged and skipped so it cannot hold up the rest."""
        done = 0
        for seg in self.pending_segments():
            if self.stop_event.is_set():
                return done
            try:
                read_json(seg.sidecar)
            except (OSError, ValueError) as exc:
                self._note_once(f"sidecar:{seg.sidecar}", f"{seg.sidecar}: unreadable ({exc}); skipped", logging.ERROR)
                continue
            self.upload_segment(seg)
            done += 1
        for match in self.matches():
            if self.stop_event.is_set():
                return done
            try:
                due = self.manifest_due(match)
            except (OSError, ValueError) as exc:
                self._note_once(f"complete:{match.path}", f"{match.match_id}: {COMPLETE_FILE} unreadable ({exc})")
                continue
            if due:
                self.upload_manifest(match)
                done += 1
        return done

    def status(self) -> Dict[str, Any]:
        pending = self.pending_segments()
        backlog_bytes = sum(seg.video.stat().st_size for seg in pending if seg.video.exists())
        disk = shutil.disk_usage(self.settings.spool) if self.settings.spool.exists() else None
        recording = [m.match_id for m in self.matches() if not m.is_complete()]
        return {
            "rig_id": socket.gethostname(),
            "ground_id": self.settings.ground_id,
            "updated_at_utc": utc_now_iso(),
            "uplink_version": __version__,
            "recording": recording,
            "backlog_segments": len(pending),
            "backlog_bytes": backlog_bytes,
            "backlog_clears_in_s": (
                round(backlog_bytes * 8 / (self.last_rate_mbps * 1e6)) if self.last_rate_mbps and pending else 0
            ),
            "last_upload_mbit_per_s": round(self.last_rate_mbps, 2) if self.last_rate_mbps else None,
            "last_error": {"kind": self.last_error[0], "message": self.last_error[1]} if self.last_error else None,
            "disk_free_gb": round(disk.free / 1e9, 1) if disk else None,
        }

    def status_key(self) -> str:
        return f"{self.settings.status_prefix}/{self.settings.ground_id}/status.json"

    def heartbeat(self, force: bool = False) -> None:
        now = self.clock()
        if not force and self._last_heartbeat is not None:
            if now - self._last_heartbeat < self.settings.heartbeat_seconds:
                return
        self._last_heartbeat = now
        status = self.status()
        try:
            write_json_atomic(self.settings.spool / LOCAL_STATUS_FILE, status)
        except OSError:
            pass
        try:
            key = self.status_key()
            self._put_bytes(json.dumps(status, indent=2).encode("utf-8"), key, "application/json")
        except Exception:  # the heartbeat is best effort; upload errors are reported by the loop
            pass

    def run_forever(self, sleep: Optional[Callable[[float], None]] = None) -> None:
        s = self.settings
        LOG.info("uplink %s: %s -> s3://%s/%s/%s/", __version__, s.spool, s.bucket, s.prefix, s.ground_id)
        s.spool.mkdir(parents=True, exist_ok=True)
        backoff = 0.0
        while not self.stop_event.is_set():
            try:
                self.run_once()
                if self.last_error is not None:
                    LOG.info("uploading again (after: %s)", self.last_error[1])
                self.last_error = None
                backoff = 0.0
            except Exception as exc:
                described = describe_error(exc)
                if described != self.last_error:
                    LOG.warning("%s", described[1])
                self.last_error = described
                backoff = min(MAX_BACKOFF_S, max(2.0, backoff * 2))
            try:
                self.heartbeat()
            except OSError as exc:
                self._note_once(f"heartbeat:{exc}", f"status could not be written: {exc}")
            wait = backoff + random.uniform(0, backoff / 4) if backoff else s.poll_seconds
            if sleep is None:
                self.stop_event.wait(wait)
            else:
                sleep(wait)


def finalize(spool: Path, match_id: str, force: bool = False, quiet_seconds: float = 30.0) -> Dict[str, Any]:
    """Close a match whose recorder died (flat battery, crash): turn each leftover .part file into
    a segment with a sidecar, then write match_complete.json so the uplink can announce it.
    Recovered segments have no frame timestamps; the cloud rebuilds them from the others."""
    match = MatchDir(Path(spool) / validate_id(match_id, "match_id"))
    if not match.match_file.exists():
        raise SystemExit(f"No match {match_id} in {spool}")
    if match.is_complete():
        raise SystemExit(f"{match_id} is already complete")
    parts = sorted(match.path.glob(f"*/seg_*.h264{PART_SUFFIX}"))
    recent = [p for p in parts if time.time() - p.stat().st_mtime < quiet_seconds]
    if recent and not force:
        raise SystemExit(f"{recent[0]} was written in the last {quiet_seconds:.0f} s: is the recorder still running?")
    for part in parts:
        camera = part.parent.name
        video = part.with_name(part.name[: -len(PART_SUFFIX)])
        index = segment_index(video.name)
        if index is None:
            continue
        sha, size = file_sha256(part)
        os.replace(part, video)
        origin = None
        if index > 0 and (part.parent / sidecar_name(0)).exists():
            origin = read_json(part.parent / sidecar_name(0)).get("sensor_origin_us")
        write_json_atomic(
            part.parent / sidecar_name(index),
            {
                "schema": SEGMENT_SCHEMA,
                "camera": camera,
                "index": index,
                "file": video.name,
                "bytes": size,
                "sha256": sha,
                "frames": None,
                "first_pts_us": None,
                "last_pts_us": None,
                "gap_before_us": None,
                "pts_source": "unknown",
                "sensor_origin_us": origin,
                "final": True,
                "recovered": True,
                "pts_us": [],
                "closed_at_utc": utc_now_iso(),
            },
        )
        LOG.info("recovered %s/%s (%.1f MB)", camera, video.name, size / 1e6)
    return finish_match(match, extra={"recovered": True, "recovered_parts": len(parts)})


def _print_status(uplink: Uplink) -> None:
    status = uplink.status()
    print(json.dumps(status, indent=2))
    for match in uplink.matches():
        cams = []
        for camera in match.camera_names():
            segs = ready_segments(match, camera)
            cams.append(f"{camera} {sum(s.is_uploaded() for s in segs)}/{len(segs)}")
        state = (
            "announced (safe to clear from the card once processed)"
            if match.manifest_marker.exists()
            else ("complete, uploading" if match.is_complete() else "recording or interrupted")
        )
        print(f"{match.match_id}: {', '.join(cams) or 'no segments'} uploaded; {state}")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Skillytics ground uplink: recorded segments -> S3")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("run", help="upload continuously (the service)")
    sub.add_parser("once", help="upload what is ready, then exit")
    sub.add_parser("status", help="show uploaded and waiting segments")
    fin = sub.add_parser("finalize", help="close a match whose recorder stopped without finishing it")
    fin.add_argument("match_id")
    fin.add_argument("--force", action="store_true", help="even if a segment was written in the last 30 s")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)
    settings = Settings.from_env()

    if args.command == "finalize":
        print(json.dumps(finalize(settings.spool, args.match_id, force=args.force), indent=2))
        return 0

    stop = threading.Event()
    uplink = Uplink(make_s3_client(settings), settings, make_transfer_config(), stop_event=stop)
    if args.command == "status":
        _print_status(uplink)
        return 0
    if args.command == "once":
        try:
            uplink.run_once()
        except Exception as exc:
            LOG.error("%s", describe_error(exc)[1])
            return 1
        finally:
            uplink.heartbeat(force=True)
        return 0

    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    uplink.run_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
