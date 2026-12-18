"""The ground's recorder control page (deploy/ground/skillytics_ground/control.py): the Access
sign-in check, start/stop through the controller, cut-off recordings, upload progress, and the
HTTP API's refusals. No camera or network: a fake recorder and an in-test RSA key."""

from __future__ import annotations

import base64
import hashlib
import http.client
import importlib
import json
import os
import random
import sys
import threading
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
GROUND_DIR = REPO / "deploy" / "ground"
if str(GROUND_DIR) not in sys.path:
    sys.path.insert(0, str(GROUND_DIR))
spool = importlib.import_module("skillytics_ground.spool")
control = importlib.import_module("skillytics_ground.control")

TEAM = "nameless-brook-47cf.cloudflareaccess.com"
ISSUER = f"https://{TEAM}"
AUD = "a" * 64


# ---------------------------------------------------------------------------------------------
# A 2048-bit RSA key made here (deterministic), and Access-style tokens signed with it
# ---------------------------------------------------------------------------------------------


def _is_probable_prime(n: int, rng: random.Random, rounds: int = 24) -> bool:
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97):
        if n % p == 0:
            return n == p
    d, r = n - 1, 0
    while d % 2 == 0:
        d //= 2
        r += 1
    for _ in range(rounds):
        x = pow(rng.randrange(2, n - 2), d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                break
        else:
            return False
    return True


def _prime(bits: int, rng: random.Random, e: int) -> int:
    while True:
        candidate = rng.getrandbits(bits) | (3 << (bits - 2)) | 1
        if (candidate - 1) % e and _is_probable_prime(candidate, rng):
            return candidate


class RsaKey:
    def __init__(self, seed: int, bits: int = 2048) -> None:
        rng = random.Random(seed)
        self.e = 65537
        p = _prime(bits // 2, rng, self.e)
        q = _prime(bits // 2, rng, self.e)
        while q == p:
            q = _prime(bits // 2, rng, self.e)
        self.n = p * q
        self.d = pow(self.e, -1, (p - 1) * (q - 1))
        self.k = (self.n.bit_length() + 7) // 8

    def sign(self, message: bytes) -> bytes:
        t = control._SHA256_DIGEST_INFO + hashlib.sha256(message).digest()
        encoded = b"\x00\x01" + b"\xff" * (self.k - len(t) - 3) + b"\x00" + t
        return pow(int.from_bytes(encoded, "big"), self.d, self.n).to_bytes(self.k, "big")

    def jwk(self, kid: str) -> dict:
        def b64(value: int) -> str:
            raw = value.to_bytes((value.bit_length() + 7) // 8, "big")
            return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()

        return {"kid": kid, "kty": "RSA", "alg": "RS256", "use": "sig", "n": b64(self.n), "e": b64(self.e)}


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def make_token(key: RsaKey, kid: str = "k1", alg: str = "RS256", **overrides) -> str:
    now = time.time()
    claims = {"iss": ISSUER, "aud": [AUD], "email": "Captain@Example.com", "exp": now + 3600, "iat": now, "nbf": now}
    claims.update(overrides)
    claims = {k: v for k, v in claims.items() if v is not None}
    head = _b64(json.dumps({"alg": alg, "kid": kid, "typ": "JWT"}).encode())
    body = _b64(json.dumps(claims).encode())
    signature = key.sign(f"{head}.{body}".encode())
    return f"{head}.{body}.{_b64(signature)}"


@pytest.fixture(scope="module")
def key() -> RsaKey:
    return RsaKey(seed=20261127)


@pytest.fixture(scope="module")
def other_key() -> RsaKey:
    return RsaKey(seed=1)


def make_verifier(key: RsaKey, **kwargs) -> control.AccessVerifier:
    fetch = kwargs.pop("fetch", None) or (lambda url: {"keys": [key.jwk("k1")]})
    return control.AccessVerifier(TEAM, [AUD], fetch=fetch, **kwargs)


# ---------------------------------------------------------------------------------------------
# Access token checks
# ---------------------------------------------------------------------------------------------


def test_rs256_verify_accepts_its_own_signature_and_nothing_else(key):
    signature = key.sign(b"hello")
    assert control.rs256_verify(key.n, key.e, b"hello", signature)
    assert not control.rs256_verify(key.n, key.e, b"hellO", signature)
    assert not control.rs256_verify(key.n, key.e, b"hello", signature[:-1])
    assert not control.rs256_verify(key.n, key.e, b"hello", b"\x00" * key.k)


def test_rs256_verify_refuses_short_keys():
    small = RsaKey(seed=3, bits=1024)
    assert not control.rs256_verify(small.n, small.e, b"hello", small.sign(b"hello"))


def test_team_origin_normalises_the_team_domain():
    assert control.team_origin(TEAM) == ISSUER
    assert control.team_origin(f"https://{TEAM}/") == ISSUER
    assert control.team_origin(f"http://{TEAM}") == ISSUER
    assert control.team_origin("  ") == ""


def test_valid_token_gives_the_lower_cased_email(key):
    verifier = make_verifier(key)
    assert verifier.verify(make_token(key)) == "captain@example.com"
    assert verifier.certs_url == f"{ISSUER}/cdn-cgi/access/certs"


@pytest.mark.parametrize(
    "overrides, reason",
    [
        ({"aud": ["b" * 64]}, "another application"),
        ({"iss": "https://someone-else.cloudflareaccess.com"}, "another Access team"),
        ({"exp": time.time() - 3600}, "expired"),
        ({"nbf": time.time() + 3600}, "not valid yet"),
        ({"email": None}, "no email"),
        ({"email": "not-an-email"}, "no email"),
    ],
)
def test_tokens_with_wrong_claims_are_refused(key, overrides, reason):
    with pytest.raises(control.AccessError, match=reason):
        make_verifier(key).verify(make_token(key, **overrides))


def test_audience_may_be_a_single_string(key):
    assert make_verifier(key).verify(make_token(key, aud=AUD)) == "captain@example.com"


def test_clock_leeway_of_a_minute(key):
    assert make_verifier(key).verify(make_token(key, exp=time.time() - 30))
    with pytest.raises(control.AccessError):
        make_verifier(key).verify(make_token(key, exp=time.time() - 90))


def test_token_signed_by_another_key_is_refused(key, other_key):
    forged = make_token(other_key)  # same kid, wrong key
    with pytest.raises(control.AccessError, match="bad signature"):
        make_verifier(key).verify(forged)


def test_tampered_claims_are_refused(key):
    head, body, sig = make_token(key, email="captain@example.com").split(".")
    claims = json.loads(base64.urlsafe_b64decode(body + "=="))
    claims["email"] = "owner@example.com"
    with pytest.raises(control.AccessError, match="bad signature"):
        make_verifier(key).verify(f"{head}.{_b64(json.dumps(claims).encode())}.{sig}")


@pytest.mark.parametrize("token", ["", "abc", "a.b", "a..c", "!!.!!.!!"])
def test_malformed_tokens_are_refused(key, token):
    with pytest.raises(control.AccessError):
        make_verifier(key).verify(token)


def test_only_rs256_is_accepted(key):
    with pytest.raises(control.AccessError, match="algorithm"):
        make_verifier(key).verify(make_token(key, alg="none"))


def test_unknown_key_refetches_the_team_keys_once_rotated(key, other_key):
    calls = []
    clock = [1000.0]

    def fetch(url):
        calls.append(url)
        keys = [key.jwk("k1")] if len(calls) == 1 else [key.jwk("k1"), other_key.jwk("k2")]
        return {"keys": keys}

    verifier = make_verifier(key, fetch=fetch, clock=lambda: clock[0], refetch_every_s=30.0)
    # exp/nbf are checked against the fake clock too
    verifier.verify(make_token(key, exp=clock[0] + 3600, nbf=None))  # first fetch
    rotated = make_token(other_key, kid="k2")
    with pytest.raises(control.AccessError, match="unknown key"):
        verifier.verify(rotated)  # too soon to fetch again
    clock[0] += 31
    assert verifier.verify(make_token(other_key, kid="k2", exp=clock[0] + 3600, nbf=None)) == "captain@example.com"
    assert len(calls) == 2


def test_no_keys_and_no_internet_means_unavailable(key):
    def fetch(url):
        raise OSError("network is unreachable")

    with pytest.raises(control.AccessUnavailable):
        make_verifier(key, fetch=fetch).verify(make_token(key))


def test_verifier_needs_team_and_audience():
    with pytest.raises(ValueError):
        control.AccessVerifier("", [AUD])
    with pytest.raises(ValueError):
        control.AccessVerifier(TEAM, [" "])


# ---------------------------------------------------------------------------------------------
# Controller with a fake recorder
# ---------------------------------------------------------------------------------------------


class FakeRecorder:
    def __init__(self, spool_dir: Path, fail_start: str = "", fail_stop: str = "", dark: bool = False) -> None:
        self.spool_dir = spool_dir
        self.fail_start = fail_start
        self.fail_stop = fail_stop
        self.dark = dark
        self.recording = False
        self.match = None
        self.counts = [0, 0]
        self.floodlights = None

    def start(self, floodlights: bool) -> dict:
        if self.fail_start:
            raise control.RecorderError(self.fail_start)
        self.match = spool.start_match(self.spool_dir, ground_id="prokick", cameras={"cam0": {}, "cam1": {}})
        self.recording = True
        self.floodlights = floodlights
        return {"match_id": self.match.match_id, "dark": self.dark, "gain": 16.0 if self.dark else 2.0}

    def frames(self):
        return tuple(self.counts)

    def stop(self) -> dict:
        if self.fail_stop:
            self.recording = False
            raise control.RecorderError(self.fail_stop)
        complete = spool.finish_match(
            self.match,
            extra={"duration_s": 12.5, "cameras": {"cam0": {"measured_fps": 30.0}, "cam1": {"measured_fps": 29.9}}},
        )
        self.recording = False
        return {"match_id": self.match.match_id, "complete": complete}


@pytest.fixture
def spool_dir(tmp_path) -> Path:
    path = tmp_path / "skillytics" / "spool"
    path.mkdir(parents=True)
    return path


@pytest.fixture
def make_controller(spool_dir):
    made = []

    def build(recorder=None, **kwargs):
        recorder = recorder or FakeRecorder(spool_dir)
        ctl = control.Controller(recorder, spool_dir, "prokick", **kwargs)
        made.append(ctl)
        return ctl

    yield build
    for ctl in made:
        ctl.close()


def write_uplink_status(spool_dir: Path, age_s: float = 5.0, error: str | None = None, mbps: float | None = 22.4):
    updated = time.time() - age_s
    spool.write_json_atomic(
        spool_dir / control.LOCAL_STATUS_FILE,
        {
            "updated_at_utc": control.iso(updated),
            "last_upload_mbit_per_s": mbps,
            "last_error": {"kind": "offline", "message": error} if error else None,
            "backlog_segments": 0,
        },
    )


def test_start_then_stop_records_who_did_what(make_controller, spool_dir):
    ctl = make_controller()
    ok, _ = ctl.start("captain@example.com", floodlights=True)
    assert ok and ctl.state == "starting"
    assert ctl.wait_idle()
    assert ctl.state == "recording"
    assert ctl.recorder.floodlights is True
    rec = ctl.status()["recording"]
    assert rec["started_by"] == "captain@example.com" and rec["floodlights"] is True
    assert rec["match_id"] == ctl.recorder.match.match_id

    again, message = ctl.start("owner@example.com", floodlights=False)
    assert not again and "already" in message

    ok, _ = ctl.stop("owner@example.com")
    assert ok and ctl.wait_idle()
    status = ctl.status()
    assert status["state"] == "idle" and status["recording"] is None
    assert status["last"]["stopped_by"] == "owner@example.com"
    assert status["last"]["started_by"] == "captain@example.com"
    assert status["last"]["duration_s"] == 12.5
    assert [a["action"] for a in status["activity"]] == ["stop", "start"]  # newest first
    lines = (spool_dir / control.ACTIVITY_FILE).read_text().splitlines()
    assert [json.loads(line)["email"] for line in lines] == ["captain@example.com", "owner@example.com"]


def test_failed_start_shows_why(make_controller, spool_dir):
    ctl = make_controller(FakeRecorder(spool_dir, fail_start="The cameras are busy"))
    ctl.start("captain@example.com", floodlights=False)
    assert ctl.wait_idle()
    status = ctl.status()
    assert status["state"] == "error"
    assert "The cameras are busy" in status["message"]
    assert status["activity"][0] == {**status["activity"][0], "action": "start", "ok": False}
    ok, _ = ctl.start("captain@example.com", floodlights=False)  # can try again after an error
    assert ok


def test_failed_stop_leaves_the_match_open_for_finish(make_controller, spool_dir):
    ctl = make_controller(FakeRecorder(spool_dir, fail_stop="encoder died"))
    ctl.start("captain@example.com", floodlights=False)
    ctl.wait_idle()
    match_id = ctl.recorder.match.match_id
    ctl.stop("captain@example.com")
    ctl.wait_idle()
    status = ctl.status()
    assert status["state"] == "error" and "encoder died" in status["message"]
    assert status["interrupted"] == [match_id]


def test_stop_when_not_recording_is_refused(make_controller):
    ok, message = make_controller().stop("captain@example.com")
    assert not ok and "not recording" in message


def test_frame_rates_and_camera_warnings(make_controller, spool_dir):
    clock = [1000.0]
    ctl = make_controller(clock=lambda: clock[0], sample_every_s=3600)
    ctl.start("captain@example.com", floodlights=False)
    ctl.wait_idle()
    write_uplink_status(spool_dir, age_s=0)
    ctl.sample()
    clock[0] += 10
    ctl.recorder.counts = [300, 150]
    ctl.sample()
    status = ctl.status()
    assert status["recording"]["fps"] == {"cam0": 30.0, "cam1": 15.0}
    assert status["recording"]["elapsed_s"] == 10.0
    assert any("cam1 is only managing 15 fps" in w for w in status["warnings"])
    assert not any("cam0" in w for w in status["warnings"])
    for _ in range(6):  # cam1 stalls: once the sample window holds only the stall, it reads 0 fps
        clock[0] += 2
        ctl.recorder.counts = [ctl.recorder.counts[0] + 60, 150]
        ctl.sample()
    warnings = ctl.status()["warnings"]
    assert any("cam1 is not delivering frames" in w for w in warnings)
    assert not any("cam0" in w for w in warnings)


def test_dark_picture_warning_suggests_floodlights(make_controller, spool_dir):
    ctl = make_controller(FakeRecorder(spool_dir, dark=True))
    ctl.start("captain@example.com", floodlights=False)
    ctl.wait_idle()
    assert any("picture is dark" in w and "Floodlights" in w for w in ctl.status()["warnings"])


def test_upload_progress_and_uplink_health(make_controller, spool_dir):
    ctl = make_controller()
    ctl.start("captain@example.com", floodlights=False)
    ctl.wait_idle()
    match = ctl.recorder.match
    for camera in ("cam0", "cam1"):
        for index in range(3):
            (match.path / camera / spool.segment_name(index)).write_bytes(b"x")
            (match.path / camera / spool.sidecar_name(index)).write_text("{}")
        (match.path / camera / (spool.segment_name(0) + spool.UPLOADED_SUFFIX)).write_text("")
    write_uplink_status(spool_dir, age_s=5, mbps=22.4)
    upload = ctl.status()["upload"]
    assert upload["matches"] == [
        {"match_id": match.match_id, "segments": 6, "uploaded": 2, "complete": False, "announced": False}
    ]
    assert upload["uplink"]["last_mbit_per_s"] == 22.4 and upload["uplink"]["age_s"] <= 6

    write_uplink_status(spool_dir, age_s=5, error="no internet")
    assert any("Uploads are waiting: no internet" in w for w in ctl.status()["warnings"])
    write_uplink_status(spool_dir, age_s=600)
    assert any("has not reported in" in w for w in ctl.status()["warnings"])


def test_cut_off_recording_can_be_finished(make_controller, spool_dir):
    cut = spool.start_match(spool_dir, ground_id="prokick", cameras={"cam0": {}, "cam1": {}})
    part = cut.path / "cam0" / (spool.segment_name(0) + spool.PART_SUFFIX)
    part.write_bytes(b"\x00\x00\x00\x01" * 64)
    old = time.time() - 120
    os.utime(part, (old, old))
    other_ground = spool.start_match(spool_dir, ground_id="elsewhere", cameras={"cam0": {}})

    ctl = make_controller()
    assert ctl.status()["interrupted"] == [cut.match_id]
    assert other_ground.match_id not in ctl.status()["interrupted"]

    ok, message = ctl.finish("owner@example.com", "../etc")
    assert not ok
    ok, message = ctl.finish("owner@example.com", cut.match_id)
    assert ok, message
    assert cut.is_complete()
    assert ctl.status()["interrupted"] == []
    assert ctl.status()["activity"][0]["action"] == "finish"


def test_finish_refuses_while_recording_and_while_still_written(make_controller, spool_dir):
    cut = spool.start_match(spool_dir, ground_id="prokick", cameras={"cam0": {}})
    (cut.path / "cam0" / (spool.segment_name(0) + spool.PART_SUFFIX)).write_bytes(b"x")  # written just now
    ctl = make_controller()
    ok, message = ctl.finish("owner@example.com", cut.match_id)
    assert not ok and "is the recorder still running" in message
    ctl.start("captain@example.com", floodlights=False)
    ctl.wait_idle()
    ok, message = ctl.finish("owner@example.com", cut.match_id)
    assert not ok and "Stop the current recording first" in message


def test_restart_shows_the_last_recording_and_activity_again(make_controller, spool_dir):
    first = make_controller()
    first.start("captain@example.com", floodlights=False)
    first.wait_idle()
    first.stop("captain@example.com")
    first.wait_idle()
    match_id = first.status()["last"]["match_id"]

    again = make_controller()
    status = again.status()
    assert status["last"]["match_id"] == match_id
    assert status["last"]["duration_s"] == 12.5
    assert [a["action"] for a in status["activity"]] == ["stop", "start"]


def test_a_forgotten_stop_ends_at_the_time_limit(make_controller, spool_dir):
    clock = [1000.0]
    ctl = make_controller(clock=lambda: clock[0], sample_every_s=3600, max_recording_s=120 * 60)
    ctl.start("captain@example.com", floodlights=False)
    ctl.wait_idle()
    write_uplink_status(spool_dir, age_s=0)
    assert ctl.status()["recording"]["stops_at"] == control.iso(1000.0 + 120 * 60)

    clock[0] += 60 * 60  # an hour in: no warning yet
    assert not ctl.check_limit()
    assert not any("stops by itself" in w for w in ctl.status()["warnings"])

    clock[0] += 50 * 60 + 30  # 9.5 minutes left
    assert not ctl.check_limit()
    assert any("stops by itself in 10 min, at the 120-minute limit" in w for w in ctl.status()["warnings"])

    clock[0] += 9.5 * 60
    assert ctl.check_limit()
    assert ctl.wait_idle()
    status = ctl.status()
    assert status["state"] == "idle" and status["recording"] is None
    assert status["last"]["stopped_by"] == control.AUTO_STOP
    assert status["activity"][0] == {**status["activity"][0], "action": "stop", "ok": True, "auto": True}
    assert not ctl.check_limit()  # nothing left to stop


def test_no_time_limit_unless_set(make_controller):
    clock = [1000.0]
    ctl = make_controller(clock=lambda: clock[0], sample_every_s=3600)
    ctl.start("captain@example.com", floodlights=False)
    ctl.wait_idle()
    clock[0] += 24 * 3600
    assert not ctl.check_limit()
    assert ctl.state == "recording"
    assert "stops_at" not in ctl.status()["recording"]


def test_a_stop_by_someone_is_never_marked_as_the_time_limit(make_controller):
    ctl = make_controller(max_recording_s=120 * 60)
    ctl.start("captain@example.com", floodlights=False)
    ctl.wait_idle()
    ctl.stop("owner@example.com")
    ctl.wait_idle()
    assert "auto" not in ctl.status()["activity"][0]


def test_the_sampler_applies_the_time_limit(make_controller):
    clock = [1000.0]
    ctl = make_controller(clock=lambda: clock[0], sample_every_s=0.01, max_recording_s=60)
    ctl.start("captain@example.com", floodlights=False)
    ctl.wait_idle()
    clock[0] += 61
    deadline = time.monotonic() + 5
    while ctl.state != "idle" and time.monotonic() < deadline:
        time.sleep(0.01)
    assert ctl.state == "idle"
    assert ctl.status()["last"]["stopped_by"] == control.AUTO_STOP


@pytest.mark.parametrize("raw, minutes", [("", 120.0), ("  ", 120.0), ("90", 90.0), ("0", 0.0), ("45.5", 45.5)])
def test_time_limit_setting(raw, minutes):
    settings = control.settings_from_env({"SKILLYTICS_GROUND_ID": "prokick", "SKILLYTICS_MAX_RECORDING_MIN": raw})
    assert settings["max_recording_min"] == minutes
    assert control.settings_from_env({"SKILLYTICS_GROUND_ID": "prokick"})["max_recording_min"] == 120.0


@pytest.mark.parametrize("raw", ["-5", "two hours", "nan", "inf"])
def test_time_limit_setting_refuses_nonsense(raw):
    with pytest.raises(SystemExit, match="SKILLYTICS_MAX_RECORDING_MIN"):
        control.max_recording_minutes(raw)


def test_disk_and_hours_left(make_controller):
    status = make_controller().status()
    assert status["disk_free_gb"] > 0
    assert status["record_hours_left"] == round(status["disk_free_gb"] / control.RECORD_GB_PER_HOUR, 1)


# ---------------------------------------------------------------------------------------------
# PiRecorder plumbing (record_match.py's real settings, cameras faked)
# ---------------------------------------------------------------------------------------------


def test_pi_recorder_passes_the_page_settings_to_record_match(monkeypatch, spool_dir):
    rm = importlib.import_module("record_match")
    for name in ("GROUND_ID", "SESSION_TYPE", "SPOOL_DIR", "SEGMENT_SECONDS", "RESOLUTION", "TARGET_FPS"):
        monkeypatch.setattr(rm, name, getattr(rm, name))
    for name in ("FRAME_US", "BITRATE", "MAX_SHUTTER_US", "Preview", "recording", "match", "lock_controls_used"):
        monkeypatch.setattr(rm, name, getattr(rm, name))

    def fake_start():
        rm.match = spool.start_match(rm.SPOOL_DIR, ground_id=rm.GROUND_ID, cameras={"cam0": {}, "cam1": {}})
        rm.lock_controls_used = {"ExposureTime": 10000, "AnalogueGain": 16.0}
        rm.recording = True

    monkeypatch.setattr(rm, "start_recording", fake_start)
    log = control.LogTail(open(os.devnull, "w"))
    recorder = control.PiRecorder("prokick", spool_dir, log)
    info = recorder.start(floodlights=True)
    assert rm.MAX_SHUTTER_US == rm.FLOODLIGHTS_SHUTTER_US
    assert rm.SPOOL_DIR == str(spool_dir) and rm.GROUND_ID == "prokick" and rm.SESSION_TYPE == "match"
    assert rm.Preview is None  # no QTGL preview on the service
    assert info["match_id"] == rm.match.match_id and info["dark"] is True

    monkeypatch.setattr(rm, "recording", False)
    recorder.start(floodlights=False)
    assert rm.MAX_SHUTTER_US == rm.DAYLIGHT_SHUTTER_US


def test_pi_recorder_reports_why_the_cameras_did_not_start(monkeypatch, spool_dir):
    rm = importlib.import_module("record_match")
    for name in ("GROUND_ID", "SPOOL_DIR", "MAX_SHUTTER_US", "Preview", "recording"):
        monkeypatch.setattr(rm, name, getattr(rm, name))
    log = control.LogTail(open(os.devnull, "w"))

    def failing_start():
        print("[ERR] Failed to start recording: Device or resource busy")

    monkeypatch.setattr(rm, "start_recording", failing_start)
    monkeypatch.setattr(sys, "stdout", log)
    with pytest.raises(control.RecorderError, match="cameras are busy"):
        control.PiRecorder("prokick", spool_dir, log).start(floodlights=False)


def test_pi_recorder_without_picamera2_fails_cleanly(monkeypatch, spool_dir):
    rm = importlib.import_module("record_match")
    if rm.Picamera2 is not None:
        pytest.skip("picamera2 is installed here")
    for name in ("GROUND_ID", "SPOOL_DIR", "MAX_SHUTTER_US", "Preview", "recording"):
        monkeypatch.setattr(rm, name, getattr(rm, name))
    log = control.LogTail(open(os.devnull, "w"))
    with pytest.raises(control.RecorderError, match="picamera2"):
        control.PiRecorder("prokick", spool_dir, log).start(floodlights=False)


def test_log_tail_keeps_lines_and_passes_them_on():
    class Sink:
        def __init__(self):
            self.text = ""

        def write(self, s):
            self.text += s

        def flush(self):
            pass

    sink = Sink()
    log = control.LogTail(sink)
    mark = log.mark()
    log.write("one\ntw")
    log.write("o\n[ERR] Failed to start recording: boom\n")
    assert sink.text == "one\ntwo\n[ERR] Failed to start recording: boom\n"
    assert log.since(mark) == ["one", "two", "[ERR] Failed to start recording: boom"]
    assert control.recorder_error_line(log.since(mark)) == "Failed to start recording: boom"


# ---------------------------------------------------------------------------------------------
# HTTP API
# ---------------------------------------------------------------------------------------------


@pytest.fixture
def serve(make_controller):
    servers = []

    def start(verifier, allowed=(), controller=None):
        controller = controller or make_controller()
        server = control.ControlServer(("127.0.0.1", 0), controller, verifier, allowed, page_html="<h1>camera</h1>")
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        servers.append(server)
        return server

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def request(server, method, path, token=None, body=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=10)
    all_headers = dict(headers or {})
    if token:
        all_headers["Cf-Access-Jwt-Assertion"] = token
    payload = None
    if body is not None:
        payload = body if isinstance(body, bytes) else json.dumps(body).encode()
        all_headers.setdefault("Content-Type", "application/json")
    conn.request(method, path, body=payload, headers=all_headers)
    response = conn.getresponse()
    data = response.read()
    conn.close()
    return response, data


PAGE = {"X-Skillytics-Control": "1", "Sec-Fetch-Site": "same-origin"}


def test_page_and_status_need_a_valid_sign_in(serve, key):
    server = serve(make_verifier(key))
    response, data = request(server, "GET", "/")
    assert response.status == 401 and b"sign-in link" in data
    response, data = request(server, "GET", "/api/status", token="nonsense")
    assert response.status == 403 and json.loads(data)["error"]
    response, data = request(server, "GET", "/", token=make_token(key))
    assert response.status == 200 and data == b"<h1>camera</h1>"
    assert response.getheader("X-Frame-Options") == "DENY"
    assert "frame-ancestors 'none'" in response.getheader("Content-Security-Policy")
    assert response.getheader("Cache-Control") == "no-store"
    response, data = request(server, "GET", "/api/status", token=make_token(key))
    status = json.loads(data)
    assert response.status == 200 and status["you"] == "captain@example.com" and status["state"] == "idle"


def test_start_and_stop_over_http(serve, key):
    server = serve(make_verifier(key))
    token = make_token(key)
    response, data = request(server, "POST", "/api/start", token, {"floodlights": True}, PAGE)
    assert response.status == 202 and json.loads(data)["ok"]
    assert server.controller.wait_idle()
    assert server.controller.state == "recording"
    response, data = request(server, "POST", "/api/start", token, {}, PAGE)
    assert response.status == 409
    response, data = request(server, "POST", "/api/stop", token, {}, PAGE)
    assert response.status == 202
    assert server.controller.wait_idle()
    assert server.controller.status()["last"]["stopped_by"] == "captain@example.com"


@pytest.mark.parametrize(
    "headers",
    [{}, {"X-Skillytics-Control": "0"}, {"X-Skillytics-Control": "1", "Sec-Fetch-Site": "cross-site"}],
)
def test_posts_not_sent_by_the_page_are_refused(serve, key, headers):
    server = serve(make_verifier(key))
    response, data = request(server, "POST", "/api/start", make_token(key), {}, headers)
    assert response.status == 403
    assert server.controller.state == "idle"


def test_posts_need_a_sign_in_too(serve, key):
    server = serve(make_verifier(key))
    response, _ = request(server, "POST", "/api/start", None, {}, PAGE)
    assert response.status == 401
    assert server.controller.state == "idle"


def test_allowed_emails_narrow_the_access_policy(serve, key):
    server = serve(make_verifier(key), allowed=["owner@example.com"])
    response, data = request(server, "GET", "/api/status", token=make_token(key))
    assert response.status == 403 and "not on this ground's list" in json.loads(data)["error"]
    response, _ = request(server, "GET", "/api/status", token=make_token(key, email="Owner@example.com"))
    assert response.status == 200


def test_no_internet_for_the_keys_is_a_503(serve, key):
    def fetch(url):
        raise OSError("down")

    server = serve(make_verifier(key, fetch=fetch))
    response, _ = request(server, "GET", "/api/status", token=make_token(key))
    assert response.status == 503


def test_bad_requests(serve, key):
    server = serve(make_verifier(key))
    token = make_token(key)
    assert request(server, "GET", "/etc/passwd", token)[0].status == 404
    assert request(server, "POST", "/api/start", token, b"x" * 5000, PAGE)[0].status == 413
    assert request(server, "POST", "/api/start", token, b"not json", PAGE)[0].status == 400
    assert request(server, "POST", "/api/start", token, b"[1]", PAGE)[0].status == 400
    assert request(server, "POST", "/api/finish", token, {"match_id": "nope"}, PAGE)[0].status == 409


def test_no_auth_mode_is_for_testing_on_the_pi(serve):
    server = serve(None)
    response, data = request(server, "GET", "/api/status")
    assert response.status == 200 and json.loads(data)["you"] == "local-test"


def test_settings_from_env():
    settings = control.settings_from_env(
        {
            "SKILLYTICS_GROUND_ID": "prokick",
            "SKILLYTICS_SPOOL": "/home/pi/skillytics/spool",
            "SKILLYTICS_CONTROL_TEAM_DOMAIN": TEAM,
            "SKILLYTICS_CONTROL_AUD": f"{AUD}, {'b' * 64}",
            "SKILLYTICS_CONTROL_ALLOWED_EMAILS": "",
        }
    )
    assert settings["ground_id"] == "prokick" and settings["port"] == control.DEFAULT_PORT
    assert settings["audiences"] == [AUD, "b" * 64]
    assert settings["allowed"] == []
    with pytest.raises(SystemExit):
        control.settings_from_env({})


def test_page_file_ships_with_the_module():
    html = control.PAGE_FILE.read_text(encoding="utf-8")
    assert "X-Skillytics-Control" in html and "/api/status" in html and "/cdn-cgi/access/logout" in html
