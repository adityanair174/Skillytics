"""Start and stop the ground's two-camera recorder from a phone.

The Pi serves one small page and a JSON API on 127.0.0.1. A Cloudflare tunnel publishes them as
https://record.<domain>, and Cloudflare Access puts its email sign-in in front, so only the emails
on the Access policy (the ground owner and the team captains) get through. The Pi also checks
Access's signed token on every request itself (signature, issuer, audience, expiry, email), so a
request that did not come through Access is refused even if the tunnel or the policy is wrong.

    python -m skillytics_ground.control serve              # the service (systemd: skillytics-recorder)
    python -m skillytics_ground.control serve --no-auth    # testing on the Pi only: no sign-in check

Recording goes through record_match.py's own start_recording() and stop_recording(): the same
camera settings, AE/AWB lock, segments and spool as the command line, so the uplink sends a match
started from the page exactly like one started from the keyboard. The page adds who pressed what,
live frame rates, upload progress, and a way to finish a recording that a power cut left open.

Settings (environment; the service reads /etc/skillytics/uplink.env, then recorder.env):
    SKILLYTICS_GROUND_ID, SKILLYTICS_SPOOL    as for the uplink
    SKILLYTICS_CONTROL_TEAM_DOMAIN            the Access team, e.g. nameless-brook-47cf.cloudflareaccess.com
    SKILLYTICS_CONTROL_AUD                    the Access application's AUD tag (comma-separate several)
    SKILLYTICS_CONTROL_ALLOWED_EMAILS         optional: only these emails, on top of the Access policy
    SKILLYTICS_CONTROL_PORT                   default 8090 (always bound to 127.0.0.1)
    SKILLYTICS_MAX_RECORDING_MIN              default 120: a recording nobody stops ends by itself then
                                              (0 = no limit)
"""

from __future__ import annotations

import argparse
import base64
import collections
import hashlib
import hmac
import io
import json
import logging
import math
import os
import shutil
import signal
import sys
import threading
import time
import urllib.request
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Mapping, Optional, Sequence, Tuple

from .spool import MatchDir, list_matches, read_json, ready_segments, validate_id
from .uplink import LOCAL_STATUS_FILE, finalize

LOG = logging.getLogger("skillytics_ground.control")

DEFAULT_PORT = 8090
PAGE_FILE = Path(__file__).with_name("control_page.html")
# Kept in the spool, next to the uplink's .uplink_status.json (the uplink ignores loose files),
# so a test run with --spool keeps its own log.
ACTIVITY_FILE = ".control_activity.jsonl"
ACTIVITY_SHOWN = 20
MAX_BODY_BYTES = 4096
CSRF_HEADER = "X-Skillytics-Control"

# Health thresholds for the page (the cloud refuses a match more than 10% off 30 fps).
FPS_WARN_BELOW = 28.0
FPS_SETTLE_S = 6.0
LOW_DISK_GB = 15.0
UPLINK_STALE_S = 180.0
# Both cameras at 1080p30 and 10 Mbit/s each write about 2.4 MB/s (measured on the Pi, Nov 2026).
RECORD_GB_PER_HOUR = 8.6
# A forgotten Stop would record until the disk fills (about 20 h), upload all of it and come back
# as one very long match. So a recording ends by itself after this long; the page warns first.
DEFAULT_MAX_RECORDING_MIN = 120.0
LIMIT_WARN_S = 10 * 60
AUTO_STOP = "auto-stop"  # who stopped it, in the activity log, when the time limit did


# ---------------------------------------------------------------------------------------------
# Cloudflare Access: verify the token Access adds to every request (Cf-Access-Jwt-Assertion)
# ---------------------------------------------------------------------------------------------

# DER prefix of a SHA-256 DigestInfo (RFC 8017, section 9.2, note 1).
_SHA256_DIGEST_INFO = bytes.fromhex("3031300d060960864801650304020105000420")
MIN_RSA_BYTES = 256  # 2048-bit keys or larger


class AccessError(Exception):
    """The request carries no valid Access sign-in."""


class AccessUnavailable(AccessError):
    """The Pi could not fetch Access's signing keys (no internet), so it cannot check anyone."""


def b64url_decode(text: str) -> bytes:
    text = str(text).strip()
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def rs256_verify(n: int, e: int, signing_input: bytes, signature: bytes) -> bool:
    """RSASSA-PKCS1-v1_5 with SHA-256 (RFC 8017, 8.2.2): rebuild the encoded message the signature
    must decrypt to and compare every byte. Nothing in the decrypted block is parsed."""
    k = (n.bit_length() + 7) // 8
    if k < MIN_RSA_BYTES or len(signature) != k:
        return False
    s = int.from_bytes(signature, "big")
    if s >= n:
        return False
    encoded = pow(s, e, n).to_bytes(k, "big")
    t = _SHA256_DIGEST_INFO + hashlib.sha256(signing_input).digest()
    expected = b"\x00\x01" + b"\xff" * (k - len(t) - 3) + b"\x00" + t
    return hmac.compare_digest(encoded, expected)


def team_origin(team_domain: str) -> str:
    """'nameless-brook-47cf.cloudflareaccess.com' or 'https://...' -> 'https://...' (the token's iss)."""
    text = str(team_domain or "").strip().rstrip("/")
    if not text:
        return ""
    if not text.startswith("https://"):
        text = "https://" + text.removeprefix("http://")
    return text


def parse_jwks(document: Mapping[str, Any]) -> Dict[str, Tuple[int, int]]:
    keys: Dict[str, Tuple[int, int]] = {}
    for jwk in document.get("keys") or []:
        if not isinstance(jwk, dict) or jwk.get("kty") != "RSA" or not jwk.get("kid"):
            continue
        try:
            n = int.from_bytes(b64url_decode(jwk["n"]), "big")
            e = int.from_bytes(b64url_decode(jwk["e"]), "big")
        except (KeyError, ValueError, TypeError):
            continue
        keys[str(jwk["kid"])] = (n, e)
    return keys


def fetch_json(url: str, timeout: float = 10.0) -> Dict[str, Any]:
    request = urllib.request.Request(url, headers={"User-Agent": "skillytics-recorder"})
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 (fixed https URL)
        return json.loads(response.read().decode("utf-8"))


class AccessVerifier:
    """Checks an Access token like the player app does (player-app/edge/access.ts): RS256 against
    the team's published keys, issuer = the team, audience = this application, not expired, and an
    email (service tokens carry none and are refused)."""

    def __init__(
        self,
        team_domain: str,
        audiences: Sequence[str],
        fetch: Callable[[str], Dict[str, Any]] = fetch_json,
        clock: Callable[[], float] = time.time,
        leeway_s: float = 60.0,
        cache_s: float = 3600.0,
        refetch_every_s: float = 30.0,
    ) -> None:
        self.issuer = team_origin(team_domain)
        self.audiences = [aud.strip() for aud in audiences if aud and aud.strip()]
        if not self.issuer or not self.audiences:
            raise ValueError("set SKILLYTICS_CONTROL_TEAM_DOMAIN and SKILLYTICS_CONTROL_AUD")
        self._fetch = fetch
        self._clock = clock
        self._leeway = leeway_s
        self._cache_s = cache_s
        self._refetch_every_s = refetch_every_s
        self._keys: Dict[str, Tuple[int, int]] = {}
        self._fetched_at: Optional[float] = None
        self._lock = threading.Lock()

    @property
    def certs_url(self) -> str:
        return f"{self.issuer}/cdn-cgi/access/certs"

    def _key(self, kid: str) -> Optional[Tuple[int, int]]:
        with self._lock:
            now = self._clock()
            age = None if self._fetched_at is None else now - self._fetched_at
            stale = age is None or age > self._cache_s
            unknown = kid not in self._keys
            if stale or (unknown and age >= self._refetch_every_s):
                try:
                    keys = parse_jwks(self._fetch(self.certs_url))
                except Exception as exc:  # network, DNS, bad JSON
                    if stale and not self._keys:
                        raise AccessUnavailable(f"could not fetch the Access keys: {exc}") from exc
                    LOG.warning("could not refresh the Access keys: %s", exc)
                else:
                    self._keys = keys
                    self._fetched_at = now
            return self._keys.get(kid)

    def verify(self, token: str) -> str:
        """Return the signed-in email, lower-cased, or raise AccessError."""
        parts = str(token or "").strip().split(".")
        if len(parts) != 3 or not all(parts):
            raise AccessError("malformed token")
        try:
            header = json.loads(b64url_decode(parts[0]))
            claims = json.loads(b64url_decode(parts[1]))
            signature = b64url_decode(parts[2])
        except ValueError as exc:
            raise AccessError("malformed token") from exc
        if not isinstance(header, dict) or not isinstance(claims, dict):
            raise AccessError("malformed token")
        if header.get("alg") != "RS256":
            raise AccessError("unexpected signing algorithm")
        key = self._key(str(header.get("kid") or ""))
        if key is None:
            raise AccessError("token signed by an unknown key")
        if not rs256_verify(key[0], key[1], f"{parts[0]}.{parts[1]}".encode("ascii"), signature):
            raise AccessError("bad signature")
        if claims.get("iss") != self.issuer:
            raise AccessError("token from another Access team")
        audience = claims.get("aud")
        audience = [audience] if isinstance(audience, str) else list(audience or [])
        if not any(aud in self.audiences for aud in audience):
            raise AccessError("token for another application")
        now = self._clock()
        exp = claims.get("exp")
        if not isinstance(exp, (int, float)) or now > exp + self._leeway:
            raise AccessError("sign-in expired")
        nbf = claims.get("nbf")
        if isinstance(nbf, (int, float)) and now + self._leeway < nbf:
            raise AccessError("token not valid yet")
        email = claims.get("email")
        if not isinstance(email, str) or "@" not in email:
            raise AccessError("the token has no email")
        return email.strip().lower()


# ---------------------------------------------------------------------------------------------
# The recorder: record_match.py's own functions, driven from the page instead of the keyboard
# ---------------------------------------------------------------------------------------------


class RecorderError(Exception):
    """The cameras did not start or stop as asked."""


class LogTail(io.TextIOBase):
    """Stands in for sys.stdout: everything still reaches the journal, and the recorder's last
    lines are kept so the page can show why a start failed."""

    def __init__(self, stream: Any, maxlen: int = 400) -> None:
        super().__init__()
        self.stream = stream
        self._lines: Deque[Tuple[int, str]] = collections.deque(maxlen=maxlen)
        self._count = 0
        self._partial = ""
        self._lock = threading.Lock()

    def writable(self) -> bool:
        return True

    def write(self, text: str) -> int:
        self.stream.write(text)
        if "\n" in text:  # the journal is a pipe: without this, lines arrive in 8 KB blocks
            self.stream.flush()
        with self._lock:
            self._partial += text
            while "\n" in self._partial:
                line, self._partial = self._partial.split("\n", 1)
                self._lines.append((self._count, line.rstrip()))
                self._count += 1
        return len(text)

    def flush(self) -> None:
        self.stream.flush()

    def mark(self) -> int:
        with self._lock:
            return self._count

    def since(self, mark: int) -> List[str]:
        with self._lock:
            return [line for index, line in self._lines if index >= mark]


def recorder_error_line(lines: Sequence[str]) -> Optional[str]:
    for line in reversed(lines):
        if "[ERR]" in line:
            text = line.split("[ERR]", 1)[1].strip()
            if "busy" in text.lower() or "did not complete" in text.lower():
                return f"The cameras are busy: is another recorder running on the Pi? ({text})"
            return text
    return None


class PiRecorder:
    """record_match.py's start_recording()/stop_recording() with the page's settings."""

    def __init__(self, ground_id: str, spool: Path, log: LogTail, session_type: str = "match") -> None:
        import record_match  # deploy/ground/record_match.py (the service runs from that folder)

        self.rm = record_match
        self.ground_id = ground_id
        self.spool = Path(spool)
        self.session_type = session_type
        self.log = log

    @property
    def recording(self) -> bool:
        return bool(self.rm.recording)

    def start(self, floodlights: bool) -> Dict[str, Any]:
        rm = self.rm
        argv = ["--ground", self.ground_id, "--spool", str(self.spool), "--session", self.session_type]
        if floodlights:
            argv.append("--floodlights")
        rm.apply_args(rm.build_parser().parse_args(argv))
        # No screen on the service: skip the QTGL preview (Qt can abort the process without a display).
        rm.Preview = None
        mark = self.log.mark()
        try:
            rm.start_recording()
        except Exception as exc:  # start_recording() only raises without picamera2
            raise RecorderError(str(exc)) from exc
        if not rm.recording or rm.match is None:
            reason = recorder_error_line(self.log.since(mark)) or "the cameras did not start"
            raise RecorderError(reason)
        lock = dict(rm.lock_controls_used or {})
        gain = float(lock.get("AnalogueGain") or 0.0)
        return {
            "match_id": rm.match.match_id,
            "max_shutter_us": rm.MAX_SHUTTER_US,
            "gain": round(gain, 2),
            "exposure_us": lock.get("ExposureTime"),
            "dark": rm.MAX_SHUTTER_US is not None and gain >= rm.MAX_GAIN - 0.01,
        }

    def frames(self) -> Tuple[int, int]:
        return int(self.rm.count0[0]), int(self.rm.count1[0])

    def writer_problems(self) -> List[str]:
        problems = []
        for cam, out in (("cam0", self.rm.out0), ("cam1", self.rm.out1)):
            if out is not None and getattr(out, "failed", False):
                error = getattr(getattr(out, "writer", None), "error", None)
                problems.append(f"{cam} stopped writing: {error}")
        return problems

    def stop(self) -> Dict[str, Any]:
        rm = self.rm
        match = rm.match
        try:
            rm.stop_recording()
        except Exception as exc:
            # stop_recording() clears `recording` only at its end: release the cameras so the next
            # start works, and leave the match open for Finish (uplink.finalize) to close.
            rm.recording = False
            for cam in (rm.picam0, rm.picam1):
                try:
                    cam.close()
                except Exception:
                    pass
            raise RecorderError(f"{exc}. The recording was cut short: use Finish to send it.") from exc
        if rm.recording:
            raise RecorderError("the recorder did not stop")
        complete = read_json(match.complete_file) if match is not None and match.complete_file.exists() else {}
        return {"match_id": match.match_id if match is not None else None, "complete": complete}


# ---------------------------------------------------------------------------------------------
# The controller: one start or stop at a time, who did what, and the status the page shows
# ---------------------------------------------------------------------------------------------


def iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).isoformat(timespec="seconds")


class Controller:
    IDLE, STARTING, RECORDING, STOPPING, ERROR = "idle", "starting", "recording", "stopping", "error"

    def __init__(
        self,
        recorder: Any,
        spool: Path,
        ground_id: str,
        activity_path: Optional[Path] = None,
        clock: Callable[[], float] = time.time,
        sample_every_s: float = 2.0,
        max_recording_s: Optional[float] = None,
    ) -> None:
        self.recorder = recorder
        self.spool = Path(spool)
        self.ground_id = ground_id
        self.clock = clock
        self.max_recording_s = float(max_recording_s) if max_recording_s else None
        self.activity_path = activity_path or self.spool / ACTIVITY_FILE
        self.state = self.IDLE
        self.message: Optional[str] = None
        self.current: Optional[Dict[str, Any]] = None
        self.last: Optional[Dict[str, Any]] = None
        self._lock = threading.RLock()
        self._busy = threading.Event()
        self._samples: Deque[Tuple[float, int, int]] = collections.deque(maxlen=6)
        self._activity: Deque[Dict[str, Any]] = collections.deque(self._load_activity(), maxlen=ACTIVITY_SHOWN)
        self.last = self._latest_complete()
        self._stop = threading.Event()
        self._sample_every_s = sample_every_s
        self._sampler = threading.Thread(target=self._sample_loop, name="fps-sampler", daemon=True)
        self._sampler.start()

    # -- activity log ----------------------------------------------------------------------
    def _load_activity(self) -> List[Dict[str, Any]]:
        try:
            lines = self.activity_path.read_text(encoding="utf-8").splitlines()[-ACTIVITY_SHOWN:]
        except OSError:
            return []
        out = []
        for line in lines:
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            if isinstance(entry, dict):
                out.append(entry)
        return out

    def _latest_complete(self) -> Optional[Dict[str, Any]]:
        """After a restart, show the newest finished recording (and its upload) again."""
        for match in reversed(list_matches(self.spool)):  # match ids start with the local start time
            if not match.is_complete():
                continue
            try:
                info, complete = read_json(match.match_file), read_json(match.complete_file)
            except (OSError, ValueError):
                continue
            if info.get("ground_id") != self.ground_id:
                continue
            extra = complete.get("extra") or {}
            return {
                "match_id": match.match_id,
                "started_by": None,
                "stopped_by": None,
                "stopped_at": complete.get("stopped_at_utc"),
                "duration_s": extra.get("duration_s"),
                "cameras": extra.get("cameras") or {},
                "segments": complete.get("segments") or {},
                "floodlights": None,
            }
        return None

    def _record(self, email: str, action: str, ok: bool, **detail: Any) -> None:
        entry = {"at": iso(self.clock()), "email": email, "action": action, "ok": ok}
        entry.update({k: v for k, v in detail.items() if v is not None})
        with self._lock:
            self._activity.append(entry)
        try:
            self.activity_path.parent.mkdir(parents=True, exist_ok=True)
            with self.activity_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, sort_keys=True) + "\n")
        except OSError as exc:
            LOG.warning("could not write the activity log: %s", exc)
        LOG.info("%s %s%s %s", email, action, "" if ok else " FAILED", json.dumps(detail, sort_keys=True))

    # -- actions ---------------------------------------------------------------------------
    def start(self, email: str, floodlights: bool) -> Tuple[bool, str]:
        with self._lock:
            if self.state in (self.STARTING, self.RECORDING, self.STOPPING):
                return False, f"The camera is already {self.state}."
            if self.recorder.recording:
                return False, "The camera is already recording."
            self.state, self.message = self.STARTING, None
            self.current = {"started_by": email, "floodlights": bool(floodlights), "requested_at": self.clock()}
            self._busy.set()
        threading.Thread(target=self._run_start, args=(email, bool(floodlights)), daemon=True).start()
        return True, "Starting the cameras."

    def _run_start(self, email: str, floodlights: bool) -> None:
        try:
            info = self.recorder.start(floodlights=floodlights)
        except Exception as exc:
            message = str(exc) or exc.__class__.__name__
            with self._lock:
                self.state, self.message, self.current = self.ERROR, f"Could not start: {message}", None
            self._record(email, "start", False, floodlights=floodlights, error=message)
        else:
            started = self.clock()
            with self._lock:
                self.current = {
                    "started_by": email,
                    "floodlights": floodlights,
                    "started_at": started,
                    "match_id": info.get("match_id"),
                    "dark": bool(info.get("dark")),
                    "gain": info.get("gain"),
                }
                self._samples.clear()
                self.state = self.RECORDING
            self._record(email, "start", True, floodlights=floodlights, match_id=info.get("match_id"))
        finally:
            self._busy.clear()

    def stop(self, email: str) -> Tuple[bool, str]:
        with self._lock:
            if self.state != self.RECORDING:
                return False, "The camera is not recording."
            self.state, self.message = self.STOPPING, None
            self._busy.set()
            current = dict(self.current or {})
        threading.Thread(target=self._run_stop, args=(email, current), daemon=True).start()
        return True, "Stopping."

    def _run_stop(self, email: str, current: Dict[str, Any]) -> None:
        try:
            result = self.recorder.stop()
        except Exception as exc:
            message = str(exc) or exc.__class__.__name__
            with self._lock:
                still = bool(self.recorder.recording)
                self.state = self.RECORDING if still else self.ERROR
                self.message = f"Could not stop cleanly: {message}"
                if not still:
                    self.current = None
            self._record(
                email, "stop", False, match_id=current.get("match_id"), error=message, auto=email == AUTO_STOP or None
            )
        else:
            stopped = self.clock()
            complete = result.get("complete") or {}
            extra = complete.get("extra") or {}
            with self._lock:
                self.last = {
                    "match_id": result.get("match_id") or current.get("match_id"),
                    "started_by": current.get("started_by"),
                    "stopped_by": email,
                    "stopped_at": iso(stopped),
                    "duration_s": extra.get("duration_s")
                    or round(stopped - float(current.get("started_at") or stopped), 1),
                    "cameras": extra.get("cameras") or {},
                    "segments": complete.get("segments") or {},
                    "floodlights": current.get("floodlights"),
                }
                self.state, self.current = self.IDLE, None
            self._record(
                email,
                "stop",
                True,
                match_id=self.last["match_id"],
                duration_s=self.last["duration_s"],
                auto=email == AUTO_STOP or None,
            )
        finally:
            self._busy.clear()

    def finish(self, email: str, match_id: str) -> Tuple[bool, str]:
        """Close a recording a power cut or crash left open, so the uplink sends it."""
        try:
            match_id = validate_id(match_id, "match_id")
        except ValueError:
            return False, "Unknown recording."
        with self._lock:
            if self.state in (self.STARTING, self.RECORDING, self.STOPPING):
                return False, "Stop the current recording first."
            if match_id not in self.interrupted():
                return False, "That recording is not open."
            try:
                finalize(self.spool, match_id)
            except SystemExit as exc:  # finalize() refuses with a message (e.g. still being written)
                self._record(email, "finish", False, match_id=match_id, error=str(exc))
                return False, str(exc)
            except Exception as exc:
                self._record(email, "finish", False, match_id=match_id, error=str(exc))
                return False, f"Could not finish it: {exc}"
        self._record(email, "finish", True, match_id=match_id)
        return True, "Finished: it will upload now."

    def wait_idle(self, timeout: float = 10.0) -> bool:
        deadline = time.monotonic() + timeout
        while self._busy.is_set():
            if time.monotonic() > deadline:
                return False
            time.sleep(0.01)
        return True

    def close(self) -> None:
        self._stop.set()

    # -- status ----------------------------------------------------------------------------
    def _sample_loop(self) -> None:
        while not self._stop.wait(self._sample_every_s):
            self.sample()
            self.check_limit()

    def check_limit(self) -> bool:
        """Stops a recording that has run for the whole time limit (a forgotten Stop). True if it did."""
        if not self.max_recording_s:
            return False
        with self._lock:
            if self.state != self.RECORDING or not self.current:
                return False
            now = self.clock()
            elapsed = now - float(self.current.get("started_at") or now)
        if elapsed < self.max_recording_s:
            return False
        LOG.warning("stopping %s: it has recorded for the %.0f-min limit", self.current_id(), self.max_recording_s / 60)
        ok, _ = self.stop(AUTO_STOP)
        return ok

    def current_id(self) -> Optional[str]:
        with self._lock:
            return (self.current or {}).get("match_id")

    def sample(self) -> None:
        with self._lock:
            if self.state != self.RECORDING:
                return
        try:
            c0, c1 = self.recorder.frames()
        except Exception:
            return
        with self._lock:
            self._samples.append((self.clock(), c0, c1))

    def fps(self) -> Optional[Dict[str, float]]:
        with self._lock:
            samples = list(self._samples)
        if len(samples) < 2 or samples[-1][0] - samples[0][0] <= 0:
            return None
        dt = samples[-1][0] - samples[0][0]
        return {
            "cam0": round((samples[-1][1] - samples[0][1]) / dt, 1),
            "cam1": round((samples[-1][2] - samples[0][2]) / dt, 1),
        }

    def interrupted(self) -> List[str]:
        """Matches with no match_complete.json that this service is not recording."""
        recording_id = (self.current or {}).get("match_id") if self.state in (self.RECORDING, self.STOPPING) else None
        out = []
        for match in list_matches(self.spool):
            if match.match_id == recording_id or match.is_complete():
                continue
            try:
                ground = read_json(match.match_file).get("ground_id")
            except (OSError, ValueError):
                continue
            if ground == self.ground_id:
                out.append(match.match_id)
        return out

    def upload_status(self, match_ids: Sequence[str]) -> Dict[str, Any]:
        matches = []
        for match_id in match_ids:
            match = MatchDir(self.spool / match_id)
            if not match.match_file.exists():
                continue
            total = sent = 0
            for camera in match.camera_names():
                segments = ready_segments(match, camera)
                total += len(segments)
                sent += sum(seg.is_uploaded() for seg in segments)
            matches.append(
                {
                    "match_id": match_id,
                    "segments": total,
                    "uploaded": sent,
                    "complete": match.is_complete(),
                    "announced": match.manifest_marker.exists(),
                }
            )
        uplink: Dict[str, Any] = {}
        try:
            data = read_json(self.spool / LOCAL_STATUS_FILE)
            updated = datetime.fromisoformat(str(data.get("updated_at_utc"))).timestamp()
            uplink = {
                "age_s": round(max(0.0, self.clock() - updated)),
                "last_mbit_per_s": data.get("last_upload_mbit_per_s"),
                "last_error": (data.get("last_error") or {}).get("message"),
                "backlog_segments": data.get("backlog_segments"),
            }
        except (OSError, ValueError, TypeError):
            uplink = {"age_s": None}
        return {"matches": matches, "uplink": uplink}

    def status(self) -> Dict[str, Any]:
        now = self.clock()
        with self._lock:
            state, message = self.state, self.message
            current = dict(self.current) if self.current else None
            last = dict(self.last) if self.last else None
            activity = list(self._activity)[::-1]
        warnings: List[str] = []
        recording = None
        if current and state in (self.RECORDING, self.STOPPING):
            fps = self.fps()
            elapsed = now - float(current.get("started_at") or now)
            recording = {
                "match_id": current.get("match_id"),
                "started_by": current.get("started_by"),
                "started_at": iso(float(current.get("started_at") or now)),
                "elapsed_s": round(elapsed, 1),
                "floodlights": current.get("floodlights"),
                "fps": fps,
                "dark": current.get("dark"),
            }
            if self.max_recording_s:
                recording["stops_at"] = iso(float(current.get("started_at") or now) + self.max_recording_s)
                left = self.max_recording_s - elapsed
                if state == self.RECORDING and left <= LIMIT_WARN_S:
                    warnings.append(
                        f"It stops by itself in {max(1, math.ceil(left / 60))} min, "
                        f"at the {self.max_recording_s / 60:.0f}-minute limit."
                    )
            if fps and elapsed >= FPS_SETTLE_S:
                for cam, value in fps.items():
                    if value <= 0.5:
                        warnings.append(f"{cam} is not delivering frames.")
                    elif value < FPS_WARN_BELOW:
                        warnings.append(f"{cam} is only managing {value:.0f} fps (needs 30).")
            if current.get("dark"):
                warnings.append(
                    "The picture is dark."
                    + ("" if current.get("floodlights") else " For games under lights, start with Floodlights on.")
                )
            problems = getattr(self.recorder, "writer_problems", None)
            if callable(problems):
                warnings.extend(problems())
        elif current and state == self.STARTING:
            recording = {"started_by": current.get("started_by"), "floodlights": current.get("floodlights")}

        ids = [m for m in ((current or {}).get("match_id"), (last or {}).get("match_id")) if m]
        upload = self.upload_status(ids)
        uplink = upload["uplink"]
        if uplink.get("age_s") is None or uplink["age_s"] > UPLINK_STALE_S:
            warnings.append("The uploader has not reported in for a while: is skillytics-uplink running?")
        elif uplink.get("last_error"):
            warnings.append(f"Uploads are waiting: {uplink['last_error']}")

        disk_path = self.spool if self.spool.exists() else self.spool.parent
        free_gb = None
        try:
            free_gb = round(shutil.disk_usage(disk_path).free / 1e9, 1)
        except OSError:
            pass
        if free_gb is not None and free_gb < LOW_DISK_GB:
            warnings.append(f"Only {free_gb:.0f} GB free on the Pi.")

        return {
            "ground_id": self.ground_id,
            "state": state,
            "message": message,
            "recording": recording,
            "last": last,
            "upload": upload,
            "interrupted": self.interrupted() if state not in (self.STARTING, self.STOPPING) else [],
            "disk_free_gb": free_gb,
            "record_hours_left": round(free_gb / RECORD_GB_PER_HOUR, 1) if free_gb is not None else None,
            "warnings": warnings,
            "activity": activity,
            "server_time": iso(now),
        }


# ---------------------------------------------------------------------------------------------
# HTTP: the page and its API, on 127.0.0.1 only (the Cloudflare tunnel is the way in)
# ---------------------------------------------------------------------------------------------

SECURITY_HEADERS = {
    "Cache-Control": "no-store",
    "X-Frame-Options": "DENY",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
    ),
}


class ControlServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        address: Tuple[str, int],
        controller: Controller,
        verifier: Optional[AccessVerifier],
        allowed_emails: Sequence[str] = (),
        page_html: Optional[str] = None,
    ) -> None:
        super().__init__(address, ControlHandler)
        self.controller = controller
        self.verifier = verifier
        self.allowed = {email.strip().lower() for email in allowed_emails if email and email.strip()}
        self.page_html = page_html if page_html is not None else PAGE_FILE.read_text(encoding="utf-8")


class ControlHandler(BaseHTTPRequestHandler):
    server: ControlServer
    server_version = "SkillyticsRecorder/1"
    sys_version = ""

    # -- plumbing --------------------------------------------------------------------------
    def log_message(self, fmt: str, *args: Any) -> None:  # requests go to the journal, never tokens
        LOG.debug("%s %s", self.address_string(), fmt % args)

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        for name, value in SECURITY_HEADERS.items():
            self.send_header(name, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, status: int, payload: Dict[str, Any]) -> None:
        self._send(status, json.dumps(payload).encode("utf-8"), "application/json")

    def _refuse(self, status: int, message: str) -> None:
        if self.path.startswith("/api/"):
            self._json(status, {"error": message})
            return
        page = (
            "<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>"
            "<title>Skillytics camera</title><body style='font:16px system-ui;background:#0b1220;color:#e8eef7;"
            "padding:32px 20px;max-width:520px;margin:auto'><h1 style='font-size:22px'>Skillytics camera</h1>"
            f"<p>{_html_escape(message)}</p><p><a style='color:#7cc4ff' href='/cdn-cgi/access/logout'>Sign out</a>"
            "</p></body>"
        )
        self._send(status, page.encode("utf-8"), "text/html; charset=utf-8")

    def _user(self) -> Optional[str]:
        verifier = self.server.verifier
        if verifier is None:  # serve --no-auth (testing on the Pi only)
            return "local-test"
        token = self.headers.get("Cf-Access-Jwt-Assertion")
        if not token:
            self._refuse(HTTPStatus.UNAUTHORIZED, "Open this page through its sign-in link to use the camera.")
            return None
        try:
            email = verifier.verify(token)
        except AccessUnavailable:
            self._refuse(HTTPStatus.SERVICE_UNAVAILABLE, "The camera can't check sign-ins right now (no internet?).")
            return None
        except AccessError as exc:
            LOG.info("refused a request: %s", exc)
            self._refuse(HTTPStatus.FORBIDDEN, "Your sign-in could not be checked. Sign out and sign in again.")
            return None
        if self.server.allowed and email not in self.server.allowed:
            LOG.info("refused %s: not on SKILLYTICS_CONTROL_ALLOWED_EMAILS", email)
            self._refuse(HTTPStatus.FORBIDDEN, f"{email} is not on this ground's list. Ask the ground owner.")
            return None
        return email

    def _body(self) -> Optional[Dict[str, Any]]:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if length < 0 or length > MAX_BODY_BYTES:
            self._json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "request too large"})
            return None
        raw = self.rfile.read(length) if length else b"{}"
        try:
            body = json.loads(raw.decode("utf-8") or "{}")
        except ValueError:
            self._json(HTTPStatus.BAD_REQUEST, {"error": "send JSON"})
            return None
        if not isinstance(body, dict):
            self._json(HTTPStatus.BAD_REQUEST, {"error": "send a JSON object"})
            return None
        return body

    def _same_origin(self) -> bool:
        """Cross-site requests can't add a custom header without a CORS preflight, which this
        server never answers, so the header proves the request came from the page itself.
        (Host isn't compared with Origin: the tunnel may rewrite Host.)"""
        if self.headers.get(CSRF_HEADER) != "1":
            return False
        return self.headers.get("Sec-Fetch-Site", "same-origin") in ("same-origin", "none")

    # -- routes ----------------------------------------------------------------------------
    def do_HEAD(self) -> None:
        self.do_GET()

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path not in ("/", "/index.html", "/api/status"):
            self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            return
        user = self._user()
        if user is None:
            return
        if path == "/api/status":
            status = self.server.controller.status()
            status["you"] = user
            self._json(HTTPStatus.OK, status)
            return
        self._send(HTTPStatus.OK, self.server.page_html.encode("utf-8"), "text/html; charset=utf-8")

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        if path not in ("/api/start", "/api/stop", "/api/finish"):
            self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            return
        user = self._user()
        if user is None:
            return
        if not self._same_origin():
            self._json(HTTPStatus.FORBIDDEN, {"error": "refused: not sent by the camera page"})
            return
        body = self._body()
        if body is None:
            return
        controller = self.server.controller
        if path == "/api/start":
            ok, message = controller.start(user, floodlights=bool(body.get("floodlights")))
        elif path == "/api/stop":
            ok, message = controller.stop(user)
        else:
            ok, message = controller.finish(user, str(body.get("match_id") or ""))
        self._json(HTTPStatus.ACCEPTED if ok else HTTPStatus.CONFLICT, {"ok": ok, "message": message})


def _html_escape(text: str) -> str:
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


# ---------------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------------


def settings_from_env(env: Mapping[str, str] = os.environ) -> Dict[str, Any]:
    ground = env.get("SKILLYTICS_GROUND_ID", "").strip()
    if not ground:
        raise SystemExit("Set SKILLYTICS_GROUND_ID (see /etc/skillytics/uplink.env)")
    return {
        "ground_id": validate_id(ground, "SKILLYTICS_GROUND_ID"),
        "spool": Path(env.get("SKILLYTICS_SPOOL", "~/skillytics/spool")).expanduser(),
        "team_domain": env.get("SKILLYTICS_CONTROL_TEAM_DOMAIN", "").strip(),
        "audiences": [a.strip() for a in env.get("SKILLYTICS_CONTROL_AUD", "").split(",") if a.strip()],
        "allowed": [
            e.strip().lower() for e in env.get("SKILLYTICS_CONTROL_ALLOWED_EMAILS", "").split(",") if e.strip()
        ],
        "port": int(env.get("SKILLYTICS_CONTROL_PORT", str(DEFAULT_PORT))),
        "max_recording_min": max_recording_minutes(env.get("SKILLYTICS_MAX_RECORDING_MIN", "")),
    }


def max_recording_minutes(raw: str) -> float:
    """SKILLYTICS_MAX_RECORDING_MIN: empty for the default, 0 for no limit."""
    raw = raw.strip()
    if not raw:
        return DEFAULT_MAX_RECORDING_MIN
    try:
        minutes = float(raw)
    except ValueError:
        minutes = -1.0
    if not math.isfinite(minutes) or minutes < 0:
        raise SystemExit(f"SKILLYTICS_MAX_RECORDING_MIN must be a number of minutes (0 = no limit), not {raw!r}")
    return minutes


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Skillytics recorder control: start/stop from a phone")
    sub = parser.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve", help="serve the page and API on 127.0.0.1 (the service)")
    serve.add_argument("--port", type=int, default=None)
    serve.add_argument("--spool", default=None, help="record here instead of SKILLYTICS_SPOOL (tests)")
    serve.add_argument(
        "--no-auth",
        action="store_true",
        help="skip the Access check: for testing on the Pi only, never behind the tunnel",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stderr)
    settings = settings_from_env()
    if args.spool:
        settings["spool"] = Path(args.spool).expanduser()
    port = args.port or settings["port"]

    verifier = None
    if args.no_auth:
        LOG.warning("NO SIGN-IN CHECK (--no-auth): testing only. Never run this behind the tunnel.")
    else:
        try:
            verifier = AccessVerifier(settings["team_domain"], settings["audiences"])
        except ValueError as exc:
            raise SystemExit(f"{exc} (see /etc/skillytics/recorder.env)") from exc

    log = LogTail(sys.stdout)
    sys.stdout = log
    recorder = PiRecorder(settings["ground_id"], settings["spool"], log)
    limit_min = settings["max_recording_min"]
    controller = Controller(
        recorder, settings["spool"], settings["ground_id"], max_recording_s=limit_min * 60 if limit_min else None
    )
    server = ControlServer(("127.0.0.1", port), controller, verifier, settings["allowed"])
    LOG.info(
        "recorder control on http://127.0.0.1:%d for ground %s, recording to %s (%s, %s)",
        port,
        settings["ground_id"],
        settings["spool"],
        "no sign-in check" if verifier is None else f"Access {verifier.issuer}",
        f"recordings stop by themselves after {limit_min:.0f} min" if limit_min else "no time limit",
    )
    # systemd stops (and restarts) the service with SIGTERM: leave serve_forever() so a recording
    # in progress is stopped properly (last segment closed, match_complete.json written).
    signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=server.shutdown, daemon=True).start())
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if controller.state == Controller.RECORDING:
            LOG.warning("shutting down while recording: stopping the recording first")
            controller.stop("service-shutdown")
            controller.wait_idle(timeout=30)
        controller.close()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
