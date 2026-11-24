"""Ground uplink: segmented recording and upload on the Pi (deploy/ground/skillytics_ground) and the
cloud ingest that turns an uploaded match into a run_game job (product_pipeline.ground_ingest)."""

from __future__ import annotations

import importlib
import io
import json
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import pytest
from product_pipeline.associate_global import build_alignment_plan
from product_pipeline.frame_alignment import load_frame_times
from product_pipeline.job_worker import build_run_game_argv, parse_job_message

from product_pipeline import ground_ingest

REPO = Path(__file__).resolve().parents[2]
GROUND_DIR = REPO / "deploy" / "ground"
if str(GROUND_DIR) not in sys.path:
    sys.path.insert(0, str(GROUND_DIR))
spool = importlib.import_module("skillytics_ground.spool")
segments = importlib.import_module("skillytics_ground.segments")
uplink = importlib.import_module("skillytics_ground.uplink")

BUCKET = "skillytics-test"
FRAME_US = 33_333  # 30 fps
HAVE_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


class EndpointConnectionError(Exception):
    """Named like botocore's, which is how the uplink recognises a lost connection."""


class FakeClientError(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.response = {"Error": {"Code": code}}


class FakeS3:
    def __init__(self) -> None:
        self.objects: dict[str, dict] = {}
        self.order: list[str] = []
        self.reads: list[str] = []
        self.fail_next_uploads = 0

    def _store(self, bucket: str, key: str, body: bytes, **extra) -> None:
        self.objects[f"{bucket}/{key}"] = {"Body": bytes(body), **extra}
        self.order.append(key)

    def upload_file(self, Filename, Bucket, Key, ExtraArgs=None, Config=None):
        if self.fail_next_uploads:
            self.fail_next_uploads -= 1
            raise EndpointConnectionError("Could not connect to the endpoint URL")
        self._store(Bucket, Key, Path(Filename).read_bytes(), **(ExtraArgs or {}))

    def put_object(self, Bucket, Key, Body, ContentType=None, **kwargs):
        self._store(Bucket, Key, Body, ContentType=ContentType)

    def get_object(self, Bucket, Key):
        self.reads.append(Key)
        if f"{Bucket}/{Key}" not in self.objects:
            raise FakeClientError("NoSuchKey")
        return {"Body": io.BytesIO(self.objects[f"{Bucket}/{Key}"]["Body"])}

    def download_file(self, Bucket, Key, Filename):
        Path(Filename).write_bytes(self.objects[f"{Bucket}/{Key}"]["Body"])

    def body(self, key: str) -> bytes:
        return self.objects[f"{BUCKET}/{key}"]["Body"]

    def json(self, key: str) -> dict:
        return json.loads(self.body(key))


class FakeSqs:
    def __init__(self) -> None:
        self.messages: list[dict] = []

    def send_message(self, QueueUrl, MessageBody):
        self.messages.append({"QueueUrl": QueueUrl, "Body": json.loads(MessageBody)})
        return {"MessageId": f"m-{len(self.messages)}"}


def synthetic_frames(count: int, gop: int = 30, lead_non_key: int = 0):
    """(bytes, keyframe, pts) like an encoder hands to an output; frames differ in size and content."""
    out = []
    for i in range(lead_non_key):
        out.append((b"P-before-key-%d" % i, False, i * FRAME_US))
    for i in range(count):
        n = i + lead_non_key
        key = i % gop == 0
        out.append(((b"KEY" if key else b"P") + bytes([n % 251]) * (50 + n % 7), key, n * FRAME_US))
    return out


def record(match, camera: str, frames, segment_seconds: float = 1.0, origin_us: int | None = 5_000_000):
    writer = segments.SegmentWriter(match.camera_dir(camera), camera, segment_seconds, origin_us=origin_us)
    for data, key, pts in frames:
        writer.write(data, key, pts)
    writer.close()
    return writer


def new_match(tmp_path: Path, ground: str = "prokick", session: str = "match"):
    cameras = {"cam0": {"target_fps": 30}, "cam1": {"target_fps": 30}}
    return spool.start_match(
        tmp_path / "spool", ground, cameras, session_type=session, match_id="2026-10-13_18-00-00_abc123"
    )


def make_uplink(tmp_path: Path, s3: FakeS3, ground: str = "prokick"):
    settings = uplink.Settings(bucket=BUCKET, ground_id=ground, spool=tmp_path / "spool")
    return uplink.Uplink(s3, settings)


# ---- segments ---------------------------------------------------------------------------------
def test_segments_join_back_into_the_single_file_stream(tmp_path: Path) -> None:
    match = new_match(tmp_path)
    frames = synthetic_frames(95, lead_non_key=2)
    writer = record(match, "cam0", frames)

    files = sorted((match.path / "cam0").glob("seg_*.h264"))
    assert [f.name for f in files] == ["seg_00000.h264", "seg_00001.h264", "seg_00002.h264", "seg_00003.h264"]
    # FileOutput drops frames before the first keyframe, then writes every frame.
    assert b"".join(f.read_bytes() for f in files) == b"".join(data for data, _, _ in frames[2:])
    assert not list((match.path / "cam0").glob("*.part"))

    sidecars = [spool.read_json(match.path / "cam0" / spool.sidecar_name(i)) for i in range(4)]
    assert [s["frames"] for s in sidecars] == [30, 30, 30, 5]
    assert sidecars[0]["dropped_before_first_keyframe"] == 2
    assert [s["final"] for s in sidecars] == [False, False, False, True]
    assert all(s["sensor_origin_us"] == 5_000_000 for s in sidecars)
    assert sidecars[1]["first_pts_us"] == 32 * FRAME_US and sidecars[1]["gap_before_us"] == FRAME_US
    assert sidecars[0]["long_intervals"] == 0
    for path, sidecar in zip(files, sidecars):
        assert spool.file_sha256(path) == (sidecar["sha256"], sidecar["bytes"])
    assert writer.frames_written == 95


def test_segments_split_only_at_keyframes_and_flag_dropped_frames(tmp_path: Path) -> None:
    match = new_match(tmp_path)
    frames = synthetic_frames(120, gop=60)  # a keyframe every 2 s, segments asked for every 1 s
    del frames[70]  # one frame lost inside the second segment
    record(match, "cam0", frames)
    sidecars = [spool.read_json(p) for p in sorted((match.path / "cam0").glob("seg_*.json"))]
    assert [s["frames"] for s in sidecars] == [60, 59]
    assert sidecars[1]["long_intervals"] == 1 and sidecars[1]["max_interval_us"] == 2 * FRAME_US


def test_segmented_output_is_a_picamera2_output(tmp_path: Path) -> None:
    class Encoder:
        firsttimestamp = 123_456

    match = new_match(tmp_path)
    out = segments.SegmentedOutput(match.camera_dir("cam1"), "cam1", 1.0, encoder=Encoder())
    out.outputframe(b"ignored before start", True, 0)
    out.start()
    for data, key, pts in synthetic_frames(31):
        out.outputframe(data, key, pts, packet=None, audio=False)
    with pytest.raises(RuntimeError):
        out.outputframe(b"audio", True, 0, audio=True)
    out.stop()
    out.stop()  # picamera2 may stop an output twice
    sidecars = sorted((match.path / "cam1").glob("seg_*.json"))
    assert len(sidecars) == 2 and spool.read_json(sidecars[0])["sensor_origin_us"] == 123_456
    assert not out.failed


# ---- uplink -----------------------------------------------------------------------------------
def test_uplink_sends_segments_while_recording_and_the_manifest_last(tmp_path: Path) -> None:
    s3 = FakeS3()
    up = make_uplink(tmp_path, s3)
    match = new_match(tmp_path)
    # While "recording": the closed segments of both cameras go up; nothing announces the match.
    writer0 = segments.SegmentWriter(match.camera_dir("cam0"), "cam0", 1.0, origin_us=5_000_000)
    writer1 = segments.SegmentWriter(match.camera_dir("cam1"), "cam1", 1.0, origin_us=5_000_000)
    for data, key, pts in synthetic_frames(61):
        writer0.write(data, key, pts)
        writer1.write(data, key, pts)
    writer0.drain()
    writer1.drain()
    assert up.run_once() == 4  # two closed segments per camera; the third is still open
    assert all("manifest" not in key for key in s3.order)

    writer0.close()
    writer1.close()
    spool.finish_match(match)
    assert up.run_once() == 3  # the last segment of each camera, then the manifest
    assert s3.order[-1] == f"ingest/prokick/{match.match_id}/manifest.json"
    assert up.run_once() == 0

    manifest = s3.json(f"ingest/prokick/{match.match_id}/manifest.json")
    assert manifest["schema"] == spool.MANIFEST_SCHEMA and manifest["session_type"] == "match"
    rows = manifest["cameras"]["cam0"]["segments"]
    assert [row["index"] for row in rows] == [0, 1, 2] and manifest["cameras"]["cam0"]["frames"] == 61
    assert s3.body(rows[1]["key"]) == (match.path / "cam0" / "seg_00001.h264").read_bytes()
    assert (match.path / "manifest.uploaded").exists()
    # The cloud reads exactly what the Pi wrote.
    parsed = ground_ingest.parse_manifest(manifest)
    assert sorted(parsed.cameras) == ["cam0", "cam1"] and len(parsed.cameras["cam1"].segments) == 3


def test_uplink_survives_a_lost_connection(tmp_path: Path) -> None:
    s3 = FakeS3()
    up = make_uplink(tmp_path, s3)
    match = new_match(tmp_path)
    record(match, "cam0", synthetic_frames(61))
    record(match, "cam1", synthetic_frames(61))
    spool.finish_match(match)

    s3.fail_next_uploads = 1
    with pytest.raises(EndpointConnectionError) as failure:
        up.run_once()
    assert uplink.describe_error(failure.value)[0] == "offline"
    assert not any(key.endswith("manifest.json") for key in s3.order)
    assert up.run_once() == 7  # six segments and the manifest, nothing lost
    assert len([key for key in s3.order if key.endswith(".h264")]) == 6


def test_uplink_waits_for_missing_segments_and_skips_other_grounds(tmp_path: Path) -> None:
    s3 = FakeS3()
    match = new_match(tmp_path)
    record(match, "cam0", synthetic_frames(61))
    record(match, "cam1", synthetic_frames(61))
    spool.finish_match(match)
    (match.path / "cam1" / spool.sidecar_name(2)).unlink()  # a segment the card lost

    up = make_uplink(tmp_path, s3)
    up.run_once()
    assert not any(key.endswith("manifest.json") for key in s3.order)

    other = make_uplink(tmp_path, FakeS3(), ground="another-ground")
    assert other.run_once() == 0


def test_the_heartbeat_is_written_outside_the_prefix_that_starts_processing(tmp_path: Path) -> None:
    """S3 sends the ingest an event for every .json under ingest/; the heartbeat, rewritten every minute,
    must not be one of them (deploy/ground/aws: the event filter and the rig's upload policy)."""
    s3 = FakeS3()
    up = make_uplink(tmp_path, s3)
    up.heartbeat(force=True)
    assert s3.order == ["rigs/prokick/status.json"] and up.status_key() == "rigs/prokick/status.json"
    assert s3.json("rigs/prokick/status.json")["ground_id"] == "prokick"
    env = {"SKILLYTICS_BUCKET": BUCKET, "SKILLYTICS_GROUND_ID": "prokick", "SKILLYTICS_STATUS_PREFIX": "/hb/"}
    assert uplink.Settings.from_env(env).status_prefix == "hb"


def test_uplink_reports_a_segment_changed_on_the_card(tmp_path: Path) -> None:
    s3 = FakeS3()
    match = new_match(tmp_path)
    record(match, "cam0", synthetic_frames(10))
    record(match, "cam1", synthetic_frames(10))
    spool.finish_match(match)
    video = match.path / "cam0" / "seg_00000.h264"
    captured = spool.read_json(match.path / "cam0" / spool.sidecar_name(0))["sha256"]
    video.write_bytes(video.read_bytes()[:-1] + b"\x00")
    make_uplink(tmp_path, s3).run_once()
    row = s3.json(f"ingest/prokick/{match.match_id}/manifest.json")["cameras"]["cam0"]["segments"][0]
    assert row["integrity"] == "changed_on_disk" and row["sha256"] == spool.file_sha256(video)[0]
    # The sidecar live processing reads describes the uploaded bytes, so a slice can check them.
    uploaded = s3.json(f"ingest/prokick/{match.match_id}/cam0/{spool.sidecar_name(0)}")
    assert uploaded["sha256"] == row["sha256"] and uploaded["bytes"] == len(s3.body(row["key"]))
    assert uploaded["capture_sha256"] == captured and uploaded["integrity"] == "changed_on_disk"
    assert uploaded["session_type"] == "match"
    # An unchanged segment keeps its capture hash.
    other = s3.json(f"ingest/prokick/{match.match_id}/cam1/{spool.sidecar_name(0)}")
    assert other["integrity"] == "ok" and "capture_sha256" not in other


def test_finalize_recovers_a_match_cut_off_by_a_flat_battery(tmp_path: Path) -> None:
    match = new_match(tmp_path)
    for camera in ("cam0", "cam1"):
        record(match, camera, synthetic_frames(30))
        (match.path / camera / ("seg_00001.h264" + spool.PART_SUFFIX)).write_bytes(b"KEYtail of the match")
    complete = uplink.finalize(tmp_path / "spool", match.match_id, quiet_seconds=0)
    assert complete["segments"] == {"cam0": 2, "cam1": 2} and complete["extra"]["recovered"] is True

    s3 = FakeS3()
    make_uplink(tmp_path, s3).run_once()
    manifest = s3.json(f"ingest/prokick/{match.match_id}/manifest.json")
    last = manifest["cameras"]["cam1"]["segments"][1]
    assert last["recovered"] is True and last["frames"] is None
    fps, source = ground_ingest.measured_fps(ground_ingest.parse_manifest(manifest).cameras["cam1"])
    assert source == "sensor_timestamps" and fps == pytest.approx(1e6 / FRAME_US)


def test_describe_error_gives_the_operator_a_hint() -> None:
    assert uplink.describe_error(FakeClientError("RequestTimeTooSkewed"))[0] == "clock"
    assert uplink.describe_error(FakeClientError("AccessDenied"))[0] == "credentials"
    assert uplink.describe_error(FakeClientError("NoSuchBucket"))[0] == "config"
    assert uplink.describe_error(EndpointConnectionError("down"))[0] == "offline"


# ---- cloud ingest -----------------------------------------------------------------------------
def test_manifest_locations_reads_s3_events() -> None:
    event = {
        "Records": [
            {
                "eventSource": "aws:s3",
                "eventName": "ObjectCreated:Put",
                "s3": {"bucket": {"name": BUCKET}, "object": {"key": "ingest/prokick/m%2B1/manifest.json"}},
            },
            {
                "eventSource": "aws:s3",
                "eventName": "ObjectCreated:Put",
                "s3": {"bucket": {"name": BUCKET}, "object": {"key": "ingest/prokick/m1/cam0/seg_00000.h264"}},
            },
        ]
    }
    assert ground_ingest.manifest_locations(json.dumps(event)) == [(BUCKET, "ingest/prokick/m+1/manifest.json")]
    assert ground_ingest.manifest_locations(json.dumps({"Event": "s3:TestEvent"})) == []
    assert ground_ingest.manifest_locations(json.dumps({"manifest_s3_uri": f"s3://{BUCKET}/a/b/manifest.json"})) == [
        (BUCKET, "a/b/manifest.json")
    ]
    with pytest.raises(ground_ingest.IngestError):
        ground_ingest.manifest_locations("not json")


def test_parse_manifest_rejects_gaps_and_unknown_schemas() -> None:
    row = {"index": 0, "key": "k0", "bytes": 1, "sha256": "a" * 64}
    good = {
        "schema": ground_ingest.MANIFEST_SCHEMA,
        "ground_id": "prokick",
        "match_id": "m1",
        "cameras": {"cam0": {"segments": [row, dict(row, index=1, key="k1")]}},
    }
    assert len(ground_ingest.parse_manifest(good).cameras["cam0"].segments) == 2
    with pytest.raises(ground_ingest.IngestError, match="segment 1 is missing"):
        ground_ingest.parse_manifest(dict(good, cameras={"cam0": {"segments": [row, dict(row, index=2)]}}))
    with pytest.raises(ground_ingest.IngestError, match="schema"):
        ground_ingest.parse_manifest(dict(good, schema="something/else"))
    with pytest.raises(ground_ingest.IngestError, match="not a valid id"):
        ground_ingest.parse_manifest(dict(good, ground_id="../other"))


def test_sync_offset_uses_the_pipeline_sign_convention() -> None:
    def camera(origin: int) -> ground_ingest.Camera:
        seg = ground_ingest.Segment(0, "k", 1, "a" * 64, frames=300, first_pts_us=0, last_pts_us=299 * FRAME_US)
        return ground_ingest.Camera("c", (seg,), sensor_origin_us=origin)

    left, right = camera(1_000_000), camera(1_000_000 + 2 * FRAME_US)  # right started two frames later
    fps, source = ground_ingest.measured_fps(left)
    assert source == "sensor_timestamps" and fps == pytest.approx(30.0, abs=0.001)
    offset, _ = ground_ingest.sync_offset_frames(left, right, fps)
    assert offset == -2
    plan = build_alignment_plan(left_frame_count=300, right_frame_count=300, right_offset_frames=offset)
    assert (plan.left_start_frame, plan.right_start_frame) == (2, 0)  # left frame 2 = right frame 0
    assert ground_ingest.sync_offset_frames(left, camera(1_000_000 + 5_000_000), fps)[0] is None
    assert ground_ingest.sync_offset_frames(left, camera(None), fps)[0] is None


def test_camera_alignment_flags_cameras_that_drift_apart(tmp_path: Path) -> None:
    s3 = FakeS3()
    match = new_match(tmp_path)
    record(match, "cam0", synthetic_frames(90))
    lossy = synthetic_frames(90)
    del lossy[40:45]  # cam1 loses five frames mid-match; cam0 keeps them
    record(match, "cam1", lossy)
    spool.finish_match(match)
    make_uplink(tmp_path, s3).run_once()
    parsed = ground_ingest.parse_manifest(s3.json(f"ingest/prokick/{match.match_id}/manifest.json"))

    assert ground_ingest.dropped_frames(parsed.cameras["cam0"]) == 0
    assert ground_ingest.dropped_frames(parsed.cameras["cam1"]) == 5
    alignment = ground_ingest.camera_alignment(parsed.cameras["cam0"], parsed.cameras["cam1"])
    assert alignment["drift_frames"] == 5 and alignment["reliable"] is False
    assert "drift 5 frames" in ground_ingest.alignment_warning(alignment)

    steady = ground_ingest.camera_alignment(parsed.cameras["cam0"], parsed.cameras["cam0"])
    assert steady["drift_frames"] == 0 and steady["reliable"] is True
    assert ground_ingest.alignment_warning(steady) is None
    untimed = ground_ingest.Camera("c", (ground_ingest.Segment(0, "k", 1, "a" * 64),))
    assert ground_ingest.camera_alignment(untimed, untimed)["drift_frames"] is None


def test_job_settings_run_a_discovery_pass_for_matches_only() -> None:
    profile = {"settings": {"compute_profile": "gpu", "undistort_mode": "fisheye"}}
    match = ground_ingest.GroundMatch("prokick", "m1", "match", {})
    practice = ground_ingest.GroundMatch("prokick", "m1", "practice", {})
    assert ground_ingest.job_settings(profile, match)["skip_team_detection"] is True
    assert "skip_team_detection" not in ground_ingest.job_settings(profile, practice)
    assert ground_ingest.job_settings(profile, practice)["session_type"] == "practice"
    assert ground_ingest.job_settings(profile, match)["videos"] == "none"
    review = {"settings": dict(profile["settings"], videos="all")}
    assert ground_ingest.job_settings(review, match)["videos"] == "all"


def test_publish_ground_copies_the_registered_calibration_tuple() -> None:
    s3 = FakeS3()
    profile = ground_ingest.publish_ground(
        s3,
        BUCKET,
        REPO / "product_pipeline/calibration/grounds/prokick.yaml",
        REPO / "product_pipeline/calibration/field_37_25x27_75.yaml",
        REPO,
        settings={"compute_profile": "gpu"},
    )
    assert profile["settings"] == {"undistort_mode": "fisheye", "fisheye_balance": 0.0, "compute_profile": "gpu"}
    assert profile["inputs"]["camera_intrinsics_s3_uri"] == f"s3://{BUCKET}/grounds/prokick/camera_intrinsics.json"
    calibration = (REPO / "product_pipeline/calibration/calibration_prokick_marking3.yaml").read_bytes()
    assert s3.body("grounds/prokick/calibration_points.yaml") == calibration
    stored = s3.json("grounds/prokick/ground.json")
    assert stored["source"]["files"]["calibration_points"]["source"].endswith("calibration_prokick_marking3.yaml")
    assert ground_ingest.load_ground_profile(s3, BUCKET, "prokick")["cameras"] == {"left": "cam0", "right": "cam1"}
    assert stored["pair_frames_by"] == "offset" and ground_ingest.pair_frames_by(stored) == "offset"


def test_pairing_by_frame_times_is_opt_in_per_ground() -> None:
    s3 = FakeS3()
    profile = ground_ingest.publish_ground(
        s3,
        BUCKET,
        REPO / "product_pipeline/calibration/grounds/prokick.yaml",
        REPO / "product_pipeline/calibration/field_37_25x27_75.yaml",
        REPO,
        pair_frames_by="frame_times",
    )
    assert ground_ingest.pair_frames_by(profile) == "frame_times"
    assert ground_ingest.pair_frames_by({}) == "offset"  # profiles published before the setting
    with pytest.raises(ground_ingest.IngestError, match="pair_frames_by"):
        ground_ingest.pair_frames_by({"pair_frames_by": "nearest"})
    args = ground_ingest.build_parser().parse_args(["publish-ground", "g.yaml", "--bucket", "b", "--field-spec", "f"])
    assert args.pair_frames_by == "offset"


def _publish_test_ground(s3: FakeS3, **extra) -> None:
    s3.put_object(
        Bucket=BUCKET,
        Key="grounds/prokick/ground.json",
        Body=json.dumps(
            {
                **extra,
                "schema": ground_ingest.PROFILE_SCHEMA,
                "ground_id": "prokick",
                "cameras": {"left": "cam0", "right": "cam1"},
                "inputs": {
                    "calibration_points_s3_uri": f"s3://{BUCKET}/grounds/prokick/calibration_points.yaml",
                    "field_spec_s3_uri": f"s3://{BUCKET}/grounds/prokick/field_spec.yaml",
                    "camera_intrinsics_s3_uri": f"s3://{BUCKET}/grounds/prokick/camera_intrinsics.json",
                },
                "settings": {"undistort_mode": "fisheye", "fisheye_balance": 0.0, "compute_profile": "gpu"},
                "right_offset_frames": 0,
            }
        ).encode(),
    )


def _encode_h264(path: Path, pattern: str, seconds: int = 3) -> bytes:
    """A real stream shaped like the Pi's: baseline, a keyframe every 30 frames, headers in-band."""
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi"]
    cmd += ["-i", f"{pattern}=size=320x240:rate=30", "-t", str(seconds), "-c:v", "libx264", "-profile:v", "baseline"]
    cmd += ["-preset", "ultrafast", "-g", "30", "-keyint_min", "30", "-sc_threshold", "0", "-pix_fmt", "yuv420p"]
    subprocess.run(cmd + ["-f", "h264", str(path)], check=True)
    return path.read_bytes()


def _access_units(stream: bytes) -> list[tuple[bytes, bool]]:
    """Split an x264 Annex B stream (one slice per picture) into encoder packets: parameter sets
    and SEI travel with the next picture, as in picamera2's LibavH264Encoder output."""
    starts = [m.start() for m in re.finditer(b"\x00\x00\x01", stream)]
    begins = [s - 1 if s and stream[s - 1] == 0 else s for s in starts]
    units, pending, key = [], b"", False
    for i, start in enumerate(starts):
        nal = stream[begins[i] : begins[i + 1] if i + 1 < len(begins) else len(stream)]
        nal_type = stream[start + 3] & 0x1F
        pending += nal
        key = key or nal_type == 5
        if nal_type in (1, 5):
            units.append((pending, key))
            pending, key = b"", False
    assert b"".join(unit for unit, _ in units) == stream
    return units


@pytest.mark.skipif(not HAVE_FFMPEG, reason="needs ffmpeg and ffprobe")
def test_recorded_match_becomes_a_pipeline_job_with_identical_video(tmp_path: Path) -> None:
    """Pi segments -> uplink -> S3 -> ingest -> job: the cloud's MP4 is byte-identical to the one the
    recorder used to make on the Pi from a single .h264 file, and the job is a valid worker job."""
    match = new_match(tmp_path, session="practice")
    streams = {}
    for camera, pattern, origin in (("cam0", "testsrc", 7_000_000), ("cam1", "testsrc2", 7_000_000 + 2 * FRAME_US)):
        streams[camera] = _encode_h264(tmp_path / f"{camera}_full.h264", pattern)
        units = _access_units(streams[camera])
        frames = [(data, key, i * FRAME_US) for i, (data, key) in enumerate(units)]
        record(match, camera, frames, segment_seconds=1.0, origin_us=origin)
    spool.finish_match(match)

    s3, sqs = FakeS3(), FakeSqs()
    make_uplink(tmp_path, s3).run_once()
    _publish_test_ground(s3)
    config = ground_ingest.IngestConfig(pipeline_queue_url="https://sqs/jobs", work_root=tmp_path / "work")
    manifest_key = f"ingest/prokick/{match.match_id}/manifest.json"
    status = ground_ingest.process_manifest(s3, sqs, BUCKET, manifest_key, config)

    assert status["status"] == "DISPATCHED" and status["warnings"] == []
    assert status["right_offset_frames"] == -2  # cam1 (right) started two frames after cam0 (left)
    # A ground that has not opted in pairs frames by that offset: no frame times are fetched or written.
    assert status["pair_frames_by"] == "offset" and status["frame_times_s3_uri"] is None
    assert f"{BUCKET}/matches/prokick/{match.match_id}/video/frame_times.json" not in s3.objects
    assert status["cameras"]["cam0"]["fps"] == pytest.approx(30.0, abs=0.001)
    assert status["cameras"]["cam0"]["frames"] == 90
    for camera in ("cam0", "cam1"):
        reference = tmp_path / f"{camera}_old_recorder.mp4"
        old = ["ffmpeg", "-y", "-fflags", "+genpts", "-r", "30.000", "-i", str(tmp_path / f"{camera}_full.h264")]
        subprocess.run(old + ["-c", "copy", str(reference)], check=True, capture_output=True)
        assembled = s3.body(f"matches/prokick/{match.match_id}/video/{camera}.mp4")
        assert assembled == reference.read_bytes()

    assert len(sqs.messages) == 1
    job = parse_job_message(json.dumps(sqs.messages[0]["Body"]))
    assert job.job_id == f"prokick_{match.match_id}"
    assert job.inputs.left_video_s3_uri.endswith("/video/cam0.mp4")
    assert job.inputs.camera_intrinsics_s3_uri.endswith("camera_intrinsics.json")
    assert job.inputs.right_offset_frames == -2 and job.inputs.frame_times_s3_uri == ""
    assert job.settings["session_type"] == "practice" and "skip_team_detection" not in job.settings
    argv = build_run_game_argv(
        job, Path("l.mp4"), Path("r.mp4"), Path("c.yaml"), Path("f.yaml"), Path("o"), Path("i.json")
    )
    assert "--frame-times" not in argv
    assert argv[argv.index("--undistort-mode") + 1] == "fisheye"
    assert argv[argv.index("--camera-intrinsics") + 1] == "i.json"
    assert s3.json(f"jobs/prokick_{match.match_id}/job_status.json")["status"] == "QUEUED"

    # A redelivered event does not queue the match twice.
    again = ground_ingest.process_manifest(s3, sqs, BUCKET, manifest_key, config)
    assert again["job_id"] == status["job_id"] and len(sqs.messages) == 1

    # The same match copied off the card and assembled on a laptop gives the same videos.
    local = ground_ingest.assemble_local(match.path, tmp_path / "local")
    assert local["right_offset_frames"] == -2
    assert (tmp_path / "local" / "cam1.mp4").read_bytes() == (tmp_path / "cam1_old_recorder.mp4").read_bytes()


def _record_real_match(tmp_path: Path, right_frames: int = 90, right_lost_at: int = 0):
    """Both cameras record the same 90 frame slots (3 s) as real H.264, the right camera starting two
    frames after the left. From frame `right_lost_at` on, the right camera's sensor has lost
    90 - right_frames slots: its stream stays valid and its timestamps jump, as when frames are
    dropped before the encoder."""
    match = new_match(tmp_path)
    for camera, pattern, origin, count in (
        ("cam0", "testsrc", 7_000_000, 90),
        ("cam1", "testsrc2", 7_000_000 + 2 * FRAME_US, right_frames),
    ):
        units = _access_units(_encode_h264(tmp_path / f"{camera}_full.h264", pattern))[:count]
        slots = [i if i < right_lost_at else i + 90 - count for i in range(count)]
        frames = [(data, key, slot * FRAME_US) for (data, key), slot in zip(units, slots)]
        record(match, camera, frames, segment_seconds=1.0, origin_us=origin)
    spool.finish_match(match)
    return match


@pytest.mark.skipif(not HAVE_FFMPEG, reason="needs ffmpeg and ffprobe")
def test_a_frame_times_ground_pairs_frames_by_sensor_time_after_a_camera_loses_frames(tmp_path: Path) -> None:
    """The uplink's manifest carries no per-frame times. For a ground that pairs frames by time the
    ingest fetches every segment's sidecar, writes frame_times.json next to the videos and gives it to
    the job, so the five frames the right camera lost shift no later pair."""
    match = _record_real_match(tmp_path, right_frames=85, right_lost_at=40)
    s3, sqs = FakeS3(), FakeSqs()
    make_uplink(tmp_path, s3).run_once()
    manifest_key = f"ingest/prokick/{match.match_id}/manifest.json"
    rows = [row for camera in s3.json(manifest_key)["cameras"].values() for row in camera["segments"]]
    assert rows and all("pts_us" not in row and row["sidecar_key"] for row in rows)
    _publish_test_ground(s3, pair_frames_by="frame_times")
    config = ground_ingest.IngestConfig(pipeline_queue_url="https://sqs/jobs", work_root=tmp_path / "work")
    status = ground_ingest.process_manifest(s3, sqs, BUCKET, manifest_key, config)

    times_key = f"matches/prokick/{match.match_id}/video/frame_times.json"
    assert status["status"] == "DISPATCHED" and status["warnings"] == []  # paired by time: no drift warning
    assert status["pair_frames_by"] == "frame_times" and status["frame_times_s3_uri"] == f"s3://{BUCKET}/{times_key}"
    assert status["camera_alignment"]["drift_frames"] == 5 and status["right_offset_frames"] == -2
    assert status["cameras"]["cam1"]["frames"] == 85

    assert len(sqs.messages) == 1
    job = parse_job_message(json.dumps(sqs.messages[0]["Body"]))
    assert job.inputs.frame_times_s3_uri == status["frame_times_s3_uri"]
    local = tmp_path / "frame_times.json"
    s3.download_file(BUCKET, times_key, str(local))
    argv = build_run_game_argv(
        job, Path("l.mp4"), Path("r.mp4"), Path("c.yaml"), Path("f.yaml"), Path("o"), frame_times_path=local
    )
    assert argv[argv.index("--frame-times") + 1] == str(local)

    times = load_frame_times(local)
    assert times["left"].tolist() == [7_000_000 + i * FRAME_US for i in range(90)]
    assert times["right"].size == 85 and int(times["right"][40] - times["right"][39]) == 6 * FRAME_US
    plan = build_alignment_plan(90, 85, job.inputs.right_offset_frames, frame_times=times)
    # Before the loss the pairs are the start offset's: left frame 20 goes with right frame 18.
    assert plan.right_frame(plan.aligned_index("left", 20)) == 18
    # After it the right camera is five frames behind: left frame 60 goes with right frame 53, where
    # the one offset would pair it with right frame 58, taken a sixth of a second later.
    assert plan.right_frame(plan.aligned_index("left", 60)) == 53
    assert plan.pairing["max_shift_from_start_offset_frames"] == 5
    by_offset = build_alignment_plan(90, 85, job.inputs.right_offset_frames)
    assert by_offset.right_frame(by_offset.aligned_index("left", 60)) == 58


@pytest.mark.skipif(not HAVE_FFMPEG, reason="needs ffmpeg and ffprobe")
@pytest.mark.parametrize("breakage", ["wall_clock", "missing_sidecar", "repeated_time", "short_video"])
def test_a_frame_times_ground_falls_back_to_the_offset_with_a_warning(
    tmp_path: Path, monkeypatch, breakage: str
) -> None:
    match = _record_real_match(tmp_path, right_frames=85, right_lost_at=40)
    s3, sqs = FakeS3(), FakeSqs()
    make_uplink(tmp_path, s3).run_once()
    manifest_key = f"ingest/prokick/{match.match_id}/manifest.json"
    if breakage == "wall_clock":  # no encoder timestamp, so the Pi timed the segment by its own clock
        manifest = s3.json(manifest_key)
        manifest["cameras"]["cam1"]["segments"][1]["pts_source"] = "wall_clock"
        s3.put_object(Bucket=BUCKET, Key=manifest_key, Body=json.dumps(manifest).encode())
        reason = "cam1 segment 1 is timed by wall_clock, not the encoder"
    elif breakage == "missing_sidecar":
        del s3.objects[f"{BUCKET}/ingest/prokick/{match.match_id}/cam1/{spool.sidecar_name(1)}"]
        reason = "cam1 segment 1 has no per-frame timestamps"
    elif breakage == "repeated_time":  # run_game refuses times that do not increase, but only after tracking
        sidecar_key = f"ingest/prokick/{match.match_id}/cam1/{spool.sidecar_name(1)}"
        sidecar = s3.json(sidecar_key)
        sidecar["pts_us"][1] = sidecar["pts_us"][0]
        s3.put_object(Bucket=BUCKET, Key=sidecar_key, Body=json.dumps(sidecar).encode())
        reason = "cam1's frame times do not increase"
    else:  # the joined video does not hold the frames the recorder wrote
        real_count = ground_ingest.count_video_packets
        monkeypatch.setattr(
            ground_ingest, "count_video_packets", lambda path: 84 if path.name == "cam1.mp4" else real_count(path)
        )
        reason = "cam1 has 85 frame times for the 84 frames in its video"
    _publish_test_ground(s3, pair_frames_by="frame_times")
    config = ground_ingest.IngestConfig(pipeline_queue_url="https://sqs/jobs", work_root=tmp_path / "work")
    s3.reads.clear()
    status = ground_ingest.process_manifest(s3, sqs, BUCKET, manifest_key, config)

    assert status["status"] == "DISPATCHED"
    assert status["pair_frames_by"] == "offset" and status["frame_times_s3_uri"] is None
    assert f"frame times: {reason}; frames are paired by the start offset -2" in status["warnings"]
    assert any("drift 5 frames" in warning for warning in status["warnings"])  # flagged again
    assert not any(key.endswith("/frame_times.json") for key in s3.objects)
    job = parse_job_message(json.dumps(sqs.messages[0]["Body"]))
    assert job.inputs.frame_times_s3_uri == "" and job.inputs.right_offset_frames == -2
    sidecar_reads = [key for key in s3.reads if ground_ingest.SEGMENT_SIDECAR_RE.match(key)]
    if breakage == "wall_clock":
        assert sidecar_reads == []  # the manifest already shows it: nothing is fetched
    else:
        assert sidecar_reads


def test_ingest_refuses_a_segment_that_does_not_match_its_checksum(tmp_path: Path) -> None:
    match = new_match(tmp_path)
    record(match, "cam0", synthetic_frames(10))
    record(match, "cam1", synthetic_frames(10))
    spool.finish_match(match)
    s3, sqs = FakeS3(), FakeSqs()
    make_uplink(tmp_path, s3).run_once()
    _publish_test_ground(s3)
    key = f"ingest/prokick/{match.match_id}/cam0/seg_00000.h264"
    s3.objects[f"{BUCKET}/{key}"]["Body"] = b"corrupted in transit"

    config = ground_ingest.IngestConfig(pipeline_queue_url="https://sqs/jobs", work_root=tmp_path / "work")
    with pytest.raises(ground_ingest.IngestError, match="does not match the manifest") as failure:
        ground_ingest.process_manifest(s3, sqs, BUCKET, f"ingest/prokick/{match.match_id}/manifest.json", config)
    assert failure.value.permanent and sqs.messages == []
    status = s3.json(f"matches/prokick/{match.match_id}/ingest_status.json")
    assert status["status"] == "FAILED" and status["permanent"] is True


def test_ingest_needs_a_published_ground(tmp_path: Path) -> None:
    match = new_match(tmp_path)
    record(match, "cam0", synthetic_frames(10))
    record(match, "cam1", synthetic_frames(10))
    spool.finish_match(match)
    s3 = FakeS3()
    make_uplink(tmp_path, s3).run_once()
    config = ground_ingest.IngestConfig(pipeline_queue_url="https://sqs/jobs", work_root=tmp_path / "work")
    with pytest.raises(ground_ingest.IngestError, match="no published profile"):
        ground_ingest.process_manifest(s3, FakeSqs(), BUCKET, f"ingest/prokick/{match.match_id}/manifest.json", config)


class ConsumerSqs(FakeSqs):
    def __init__(self) -> None:
        super().__init__()
        self.deleted: list[str] = []

    def delete_message(self, QueueUrl, ReceiptHandle):
        self.deleted.append(ReceiptHandle)

    def change_message_visibility(self, **kwargs):
        pass


def _s3_event(key: str) -> str:
    record = {"eventSource": "aws:s3", "eventName": "ObjectCreated:Put"}
    record["s3"] = {"bucket": {"name": BUCKET}, "object": {"key": key}}
    return json.dumps({"Records": [record]})


def test_a_long_join_does_not_hold_up_other_grounds_and_a_match_is_dispatched_once(tmp_path: Path, monkeypatch) -> None:
    """The ingest joins a match's whole videos off its event thread: another ground's segment is
    handled meanwhile, and a manifest event delivered twice still joins and queues the match once."""
    match = new_match(tmp_path)
    record(match, "cam0", synthetic_frames(10))
    record(match, "cam1", synthetic_frames(10))
    spool.finish_match(match)
    s3 = FakeS3()
    make_uplink(tmp_path, s3).run_once()
    _publish_test_ground(s3)
    other = {
        "schema": ground_ingest.PROFILE_SCHEMA,
        "ground_id": "other",
        "cameras": {"left": "cam0", "right": "cam1"},
        "inputs": {"calibration_points_s3_uri": "s3://b/c.yaml", "field_spec_s3_uri": "s3://b/f.yaml"},
        "processing": {"mode": "live"},
    }
    s3.put_object(Bucket=BUCKET, Key="grounds/other/ground.json", Body=json.dumps(other).encode())
    sidecar_key = "ingest/other/m2/cam0/seg_00000.json"
    sidecar = {"index": 0, "file": "seg_00000.h264", "sha256": "a" * 64, "bytes": 10, "frames": 30}
    s3.put_object(Bucket=BUCKET, Key=sidecar_key, Body=json.dumps(sidecar).encode())

    release, joined = threading.Event(), []

    def slow_join(camera, fetch, work_dir, out_mp4):
        assert release.wait(10)
        joined.append(camera.name)
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        out_mp4.write_bytes(b"mp4")
        return {"fps": 30.0, "fps_source": "sensor_timestamps", "frames": 10, "frame_gaps": {}, "warnings": []}

    monkeypatch.setattr(ground_ingest, "build_camera_video", slow_join)
    sqs = ConsumerSqs()
    config = ground_ingest.IngestConfig(pipeline_queue_url="https://sqs/jobs", work_root=tmp_path / "work")
    consumer = ground_ingest.IngestConsumer(s3, sqs, "https://sqs/ingest", config)
    manifest_key = f"ingest/prokick/{match.match_id}/manifest.json"
    try:
        consumer.handle({"ReceiptHandle": "manifest", "Body": _s3_event(manifest_key)})
        consumer.handle({"ReceiptHandle": "manifest-again", "Body": _s3_event(manifest_key)})
        consumer.handle({"ReceiptHandle": "segment", "Body": _s3_event(sidecar_key)})
        # Pro Kick's videos are still being joined; the other ground's segment is recorded already.
        assert sqs.deleted == ["segment"] and joined == []
        assert s3.json("matches/other/m2/live/state.json")["segments"]["cam0"]["0"]["frames"] == 30
    finally:
        release.set()
    consumer.drain()
    assert sorted(sqs.deleted) == ["manifest", "manifest-again", "segment"]
    assert joined == ["cam0", "cam1"]  # the second delivery found the match dispatched
    assert [message["Body"]["job_id"] for message in sqs.messages] == [f"prokick_{match.match_id}"]
    assert s3.json(f"matches/prokick/{match.match_id}/ingest_status.json")["status"] == "DISPATCHED"


def test_a_join_that_fails_leaves_its_manifest_on_the_queue(tmp_path: Path, monkeypatch) -> None:
    match = new_match(tmp_path)
    record(match, "cam0", synthetic_frames(10))
    record(match, "cam1", synthetic_frames(10))
    spool.finish_match(match)
    s3 = FakeS3()
    make_uplink(tmp_path, s3).run_once()
    _publish_test_ground(s3)

    def broken_join(camera, fetch, work_dir, out_mp4):
        raise ground_ingest.IngestError("ffmpeg could not tag it", permanent=False)

    monkeypatch.setattr(ground_ingest, "build_camera_video", broken_join)
    sqs = ConsumerSqs()
    config = ground_ingest.IngestConfig(pipeline_queue_url="https://sqs/jobs", work_root=tmp_path / "work")
    consumer = ground_ingest.IngestConsumer(s3, sqs, "https://sqs/ingest", config)
    consumer.handle({"ReceiptHandle": "manifest", "Body": _s3_event(f"ingest/prokick/{match.match_id}/manifest.json")})
    consumer.drain()
    assert sqs.deleted == [] and sqs.messages == []  # retried after the visibility timeout
    status = s3.json(f"matches/prokick/{match.match_id}/ingest_status.json")
    assert status["status"] == "FAILED" and status["permanent"] is False


def test_record_match_defaults_to_1080p30_and_supports_cli_presets() -> None:
    record_match = importlib.import_module("record_match")
    parser = record_match.build_parser()

    default_cfg = record_match.apply_args(parser.parse_args(["--ground", "prokick"]))
    assert default_cfg["resolution"] == (1920, 1080)
    assert default_cfg["target_fps"] == 30
    assert default_cfg["frame_us"] == 33333
    assert default_cfg["bitrate"] == 10_000_000
    assert default_cfg["max_shutter_us"] == 4000

    night_cfg = record_match.apply_args(parser.parse_args(["--ground", "prokick", "--floodlights"]))
    assert night_cfg["max_shutter_us"] == 10000

    uncapped_cfg = record_match.apply_args(parser.parse_args(["--ground", "prokick", "--max-shutter-us", "none"]))
    assert uncapped_cfg["max_shutter_us"] is None

    custom_cfg = record_match.apply_args(
        parser.parse_args(
            [
                "--ground",
                "prokick",
                "--resolution",
                "4608x2592",
                "--fps",
                "15",
                "--bitrate",
                "30000000",
                "--max-shutter-us",
                "8333",
            ]
        )
    )
    assert custom_cfg["resolution"] == (4608, 2592)
    assert custom_cfg["target_fps"] == 15
    assert custom_cfg["frame_us"] == 66667
    assert custom_cfg["bitrate"] == 30_000_000
    assert custom_cfg["max_shutter_us"] == 8333

    with pytest.raises(SystemExit):
        parser.parse_args(["--ground", "prokick", "--resolution", "not-a-size"])
    with pytest.raises(ValueError, match="--fps"):
        record_match.apply_args(parser.parse_args(["--ground", "prokick", "--fps", "0"]))

    # Restore defaults so module globals stay clean for any later import in the same process.
    record_match.apply_args(parser.parse_args(["--ground", "prokick"]))


# ---- frame rate -------------------------------------------------------------------------------
def _at_fps(frames, fps: float):
    """synthetic_frames retimed to another frame rate."""
    step = int(round(1_000_000 / fps))
    return [(data, key, i * step) for i, (data, key, _pts) in enumerate(frames)]


def test_check_pipeline_fps_passes_small_drift_and_refuses_other_rates() -> None:
    for fps in (30.0, 29.97, 28.5, 32.0):
        ground_ingest.check_pipeline_fps("cam0", fps, "sensor_timestamps")
    for fps in (15.0, 25.0, 60.0):
        with pytest.raises(ground_ingest.IngestError, match="pipeline assumes 30 fps") as failure:
            ground_ingest.check_pipeline_fps("cam0", fps, "sensor_timestamps")
        assert failure.value.permanent


def test_ingest_refuses_a_match_recorded_at_15_fps_before_queueing_anything(tmp_path: Path) -> None:
    match = new_match(tmp_path)
    record(match, "cam0", _at_fps(synthetic_frames(40), 15))
    record(match, "cam1", _at_fps(synthetic_frames(40), 15))
    spool.finish_match(match)
    s3, sqs = FakeS3(), FakeSqs()
    make_uplink(tmp_path, s3).run_once()
    _publish_test_ground(s3, processing={"mode": "live"})
    config = ground_ingest.IngestConfig(pipeline_queue_url="https://sqs/jobs", work_root=tmp_path / "work")

    # Live: the first segment already shows the rate, so no slice is queued and no GPU starts.
    sidecar = next(k for k in s3.order if ground_ingest.SEGMENT_SIDECAR_RE.match(k))
    with pytest.raises(ground_ingest.IngestError, match=r"15\.00 fps"):
        ground_ingest.process_segment(s3, sqs, BUCKET, sidecar, config)
    # The manifest fails the match, with the reason in its status.
    with pytest.raises(ground_ingest.IngestError, match=r"15\.00 fps") as failure:
        ground_ingest.process_manifest(s3, sqs, BUCKET, f"ingest/prokick/{match.match_id}/manifest.json", config)
    assert failure.value.permanent and sqs.messages == []
    status = s3.json(f"matches/prokick/{match.match_id}/ingest_status.json")
    assert status["status"] == "FAILED" and "30 fps" in status["error"]
