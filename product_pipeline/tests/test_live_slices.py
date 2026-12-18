"""Live split processing: slices queued while a match uploads, run on their own segments, finished once."""

from __future__ import annotations

import importlib
import io
import json
import shutil
import subprocess
import sys
from pathlib import Path

import product_pipeline.gpu.match_chunks as match_chunks_module
import product_pipeline.run_game as run_game_module
import pytest
from product_pipeline.gpu.live_slices import (
    SEND_WAIT_S,
    LivePlan,
    contiguous_segments,
    finish_attempt_key,
    maybe_queue_finish,
    plan_slices,
    process_live_finish,
    process_live_slice,
    record_failure,
    segments_for,
)
from product_pipeline.gpu.match_chunks import Chunk
from product_pipeline.job_worker import process_message, run_worker_loop

from product_pipeline import ground_ingest

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "product_pipeline"
GROUND_DIR = REPO / "deploy" / "ground"
if str(GROUND_DIR) not in sys.path:
    sys.path.insert(0, str(GROUND_DIR))
spool = importlib.import_module("skillytics_ground.spool")
segments_module = importlib.import_module("skillytics_ground.segments")
uplink = importlib.import_module("skillytics_ground.uplink")

BUCKET = "skillytics-test"
FRAME_US = 33_333
HAVE_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


# ---- planning ------------------------------------------------------------------------------------
def test_slices_are_queued_strictly_inside_the_uploaded_frames() -> None:
    plan = LivePlan()
    assert plan_slices(0, 0, 9000, None, plan) == [(Chunk(0, 0, 4440), False), (Chunk(1, 4440, 8880), False)]
    # 8880 frames uploaded: the second slice waits, so the match's last frame is never in a queued slice.
    assert plan_slices(0, 0, 8880, None, plan) == [(Chunk(0, 0, 4440), False)]
    assert plan_slices(2, 8880, 9000, None, plan) == []


def test_the_rest_of_the_match_becomes_tail_slices_when_it_ends() -> None:
    plan = LivePlan()
    tail = plan_slices(2, 8880, 9000, 15000, plan)
    assert [(c.start, c.end) for c, _ in tail] == [
        (8880, 10080),
        (10080, 11280),
        (11280, 12480),
        (12480, 13680),
        (13680, 14880),
        (14880, 15000),
    ]
    assert [final for _, final in tail] == [False] * 5 + [True]
    assert [c.index for c, _ in tail] == [2, 3, 4, 5, 6, 7]
    # After a slow upload the remainder is long: full slices first, tail slices only for the last 6240 frames.
    late = plan_slices(0, 0, 0, 30000, plan)
    starts = [c.start for c, _ in late]
    assert all(start % 120 == 0 for start in starts)
    assert [c.end - c.start for c, _ in late][:5] == [4440] * 5 and late[-1][0].end == 30000 and late[-1][1]
    assert all(c.end - c.start <= 1200 for c, _ in late if c.start >= 30000 - 6240)
    with pytest.raises(ValueError, match="multiple of 120"):
        LivePlan(slice_frames=4000)


def test_a_slice_gets_the_segments_that_cover_it_from_its_warmup() -> None:
    segments = {str(i): {"frames": 1800, "key": f"seg_{i}"} for i in range(5)}
    segments["6"] = {"frames": 1800, "key": "seg_6"}  # 5 is missing: the run stops at 4
    assert len(contiguous_segments(segments)) == 5
    first, items = segments_for(segments, 4440 - 960, 8880)
    assert first == 1800 and [item["key"] for item in items] == ["seg_1", "seg_2", "seg_3", "seg_4"]
    with pytest.raises(ValueError, match="do not cover"):
        segments_for({"1": {"frames": 10, "key": "x"}}, 0, 10)


# ---- fakes ---------------------------------------------------------------------------------------
class FakeClientError(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.response = {"Error": {"Code": code}}


class FakeS3:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.order: list[str] = []

    def upload_file(self, Filename, Bucket, Key, ExtraArgs=None, Config=None):
        self.put_object(Bucket=Bucket, Key=Key, Body=Path(Filename).read_bytes())

    def put_object(self, Bucket, Key, Body, ContentType=None, IfNoneMatch=None, **kwargs):
        if IfNoneMatch == "*" and f"{Bucket}/{Key}" in self.objects:
            raise FakeClientError("PreconditionFailed")
        self.objects[f"{Bucket}/{Key}"] = bytes(Body)
        self.order.append(Key)

    def get_object(self, Bucket, Key):
        if f"{Bucket}/{Key}" not in self.objects:
            raise FakeClientError("NoSuchKey")
        return {"Body": io.BytesIO(self.objects[f"{Bucket}/{Key}"])}

    def download_file(self, Bucket, Key, Filename):
        if f"{Bucket}/{Key}" not in self.objects:
            raise FakeClientError("NoSuchKey")
        Path(Filename).write_bytes(self.objects[f"{Bucket}/{Key}"])

    def list_objects_v2(self, Bucket, Prefix, ContinuationToken=None):
        keys = sorted(k.split("/", 1)[1] for k in self.objects if k.startswith(f"{Bucket}/{Prefix}"))
        return {"Contents": [{"Key": key} for key in keys], "IsTruncated": False}

    def json(self, key: str) -> dict:
        return json.loads(self.objects[f"{BUCKET}/{key}"])


class FakeSqs:
    def __init__(self) -> None:
        self.messages: list[dict] = []
        self.sent_to: list[tuple[str, str]] = []  # (kind, queue) of every message sent

    def send_message(self, QueueUrl, MessageBody):
        self.messages.append(json.loads(MessageBody))
        self.sent_to.append((self.messages[-1].get("kind"), QueueUrl))
        return {"MessageId": f"m-{len(self.sent_to)}"}


class QueueSqs(FakeSqs):
    """A jobs queue with a redrive policy that hands out messages with their receive count."""

    def __init__(self, max_receives: int = 3) -> None:
        super().__init__()
        self.inbox: list[dict] = []
        self.deleted: list[str] = []
        self.max_receives = max_receives

    def get_queue_attributes(self, QueueUrl, AttributeNames):
        policy = {"deadLetterTargetArn": "arn:aws:sqs:ap-south-1:1:jobs-dlq", "maxReceiveCount": self.max_receives}
        return {"Attributes": {"RedrivePolicy": json.dumps(policy)}}

    def receive_message(self, QueueUrl, AttributeNames=(), **kwargs):
        assert "ApproximateReceiveCount" in AttributeNames
        return {"Messages": [self.inbox.pop(0)]} if self.inbox else {}

    def delete_message(self, QueueUrl, ReceiptHandle):
        self.deleted.append(ReceiptHandle)

    def change_message_visibility(self, **kwargs):
        pass


class FlakySqs(QueueSqs):
    """A jobs queue whose first `failures` visibility extensions fail (None: every one)."""

    def __init__(self, failures: int | None = None) -> None:
        super().__init__()
        self.failures = failures
        self.extensions = 0

    def change_message_visibility(self, **kwargs):
        self.extensions += 1
        if self.failures is None or self.extensions <= self.failures:
            raise FakeClientError("ReceiptHandleIsInvalid")


def _s3_event(key: str) -> str:
    record = {"eventSource": "aws:s3", "eventName": "ObjectCreated:Put"}
    record["s3"] = {"bucket": {"name": BUCKET}, "object": {"key": key}}
    return json.dumps({"Records": [record]})


def _tell_the_ingest(s3: FakeS3, key: str, config) -> None:
    """What S3 does with a slice's failed.json: an event the ingest handles."""
    for bucket, event_key, kind in ground_ingest.event_locations(_s3_event(key)):
        assert kind == "slice_failure"
        ground_ingest.process_slice_failure(s3, bucket, event_key, config)


def test_the_finish_is_queued_once_when_every_slice_is_done() -> None:
    s3, sent = FakeS3(), []
    base = "matches/prokick/m1"
    state = {
        "slices": [{"index": 0, "final": False}, {"index": 1, "final": True}],
        "finish_job": {"job_id": "prokick_m1", "kind": "live_finish"},
        "finish_queue_url": "https://sqs/finish",
    }
    s3.put_object(Bucket=BUCKET, Key=f"{base}/live/state.json", Body=json.dumps(state).encode())

    def send(job, queue_url):
        sent.append((job, queue_url))
        return f"m-{len(sent)}"

    s3.put_object(Bucket=BUCKET, Key=f"{base}/live/slices/slice_0000/done.json", Body=b"{}")
    assert maybe_queue_finish(s3, BUCKET, base, send) is None  # slice 1 still running
    s3.put_object(Bucket=BUCKET, Key=f"{base}/live/slices/slice_0001/done.json", Body=b"{}")
    assert maybe_queue_finish(s3, BUCKET, base, send) == "m-1"
    assert maybe_queue_finish(s3, BUCKET, base, send) is None  # a second caller finds the marker
    assert [(job["job_id"], queue_url) for job, queue_url in sent] == [("prokick_m1", "https://sqs/finish")]


def _ready_match(s3: "FakeS3", base: str) -> None:
    """A live match whose every slice is done: its finish is ready to queue."""
    state = {
        "slices": [{"index": 0, "final": True}],
        "finish_job": {"job_id": "prokick_m1", "kind": "live_finish"},
        "finish_queue_url": "https://sqs/finish",
    }
    s3.put_object(Bucket=BUCKET, Key=f"{base}/live/state.json", Body=json.dumps(state).encode())
    s3.put_object(Bucket=BUCKET, Key=f"{base}/live/slices/slice_0000/done.json", Body=b"{}")


def test_a_finish_whose_send_failed_is_sent_by_the_retry() -> None:
    s3, sent, failures = FakeS3(), [], ["SQS throttled"]
    base = "matches/prokick/m1"
    _ready_match(s3, base)

    def send(job, queue_url):
        if failures:
            raise RuntimeError(failures.pop())
        sent.append(job["job_id"])
        return f"m-{len(sent)}"

    # The send fails: the error reaches the caller (so its job is retried) and nothing says "queued".
    with pytest.raises(RuntimeError, match="SQS throttled"):
        maybe_queue_finish(s3, BUCKET, base, send)
    assert f"{BUCKET}/{base}/live/finish_queued.json" not in s3.objects
    first = s3.json(finish_attempt_key(base, 0))
    assert first["status"] == "failed" and first["error"] == "RuntimeError: SQS throttled"

    # The retry claims the next attempt and sends; after that, every caller finds it queued.
    assert maybe_queue_finish(s3, BUCKET, base, send) == "m-1"
    assert s3.json(f"{base}/live/finish_queued.json")["attempt"] == 1
    assert s3.json(finish_attempt_key(base, 1))["status"] == "sent"
    assert maybe_queue_finish(s3, BUCKET, base, send) is None
    assert sent == ["prokick_m1"]


class _Clock:
    """Time for maybe_queue_finish: sleeping moves it on and runs whatever the other caller does meanwhile."""

    def __init__(self, start: float, meanwhile=None) -> None:
        self.t, self.meanwhile, self.slept = start, meanwhile, 0.0

    def now(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.t += seconds
        self.slept += seconds
        if self.meanwhile:
            self.meanwhile(self.t)


def test_a_caller_waits_for_a_send_in_flight_and_takes_over_one_cut_short() -> None:
    base = "matches/prokick/m1"
    claim = {"job_id": "prokick_m1", "attempt": 0, "status": "sending", "claimed_at_s": 1000.0}

    def match_with_a_send_in_flight():
        s3, sent = FakeS3(), []
        _ready_match(s3, base)
        s3.put_object(Bucket=BUCKET, Key=finish_attempt_key(base, 0), Body=json.dumps(claim).encode())
        return s3, sent, lambda job, url: sent.append(job["job_id"]) or f"m-{len(sent)}"

    # Another caller is sending it and is done a few seconds later: this one does not send it again.
    s3, sent, send = match_with_a_send_in_flight()

    def other_caller_finishes(t):
        if t >= 1004.0:
            s3.put_object(Bucket=BUCKET, Key=f"{base}/live/finish_queued.json", Body=b"{}")

    clock = _Clock(1001.0, other_caller_finishes)
    assert maybe_queue_finish(s3, BUCKET, base, send, now=clock.now, sleep=clock.sleep) is None
    assert sent == [] and clock.slept < 10

    # The other caller's machine stopped mid-send: this one waits SEND_WAIT_S, then sends it as try 1.
    s3, sent, send = match_with_a_send_in_flight()
    clock = _Clock(1001.0)
    assert maybe_queue_finish(s3, BUCKET, base, send, now=clock.now, sleep=clock.sleep) == "m-1"
    assert sent == ["prokick_m1"] and SEND_WAIT_S - 10 < clock.slept < SEND_WAIT_S + 10
    assert s3.json(f"{base}/live/finish_queued.json")["attempt"] == 1

    # Redelivered long after the machine stopped: it takes over at once.
    s3, sent, send = match_with_a_send_in_flight()
    clock = _Clock(1000.0 + SEND_WAIT_S + 60)
    assert maybe_queue_finish(s3, BUCKET, base, send, now=clock.now, sleep=clock.sleep) == "m-1"
    assert clock.slept == 0


def test_a_match_queued_before_this_change_is_not_queued_again() -> None:
    s3, sent = FakeS3(), []
    base = "matches/prokick/m1"
    _ready_match(s3, base)
    # The old marker (written before sending, no attempt files): the finish counts as queued.
    old = {"job_id": "prokick_m1", "queued_at_utc": "2026-11-29T10:00:00+00:00"}
    s3.put_object(Bucket=BUCKET, Key=f"{base}/live/finish_queued.json", Body=json.dumps(old).encode())
    assert maybe_queue_finish(s3, BUCKET, base, lambda job, url: sent.append(job) or "m-1") is None
    assert sent == []


def test_the_finish_passes_frame_times_half_time_and_tags_only_when_given(tmp_path: Path, monkeypatch) -> None:
    import product_pipeline.gpu.app_replay as app_replay_module
    from product_pipeline.gpu.live_slices import process_live_finish

    seen = []

    def run_pipeline(args):
        frame_times = args.frame_times.read_text(encoding="utf-8") if args.frame_times else None
        tags = args.identity_seeds.read_text(encoding="utf-8") if args.identity_seeds else None
        seen.append((frame_times, args.period_breaks, tags))
        return {"counts": {}}

    monkeypatch.setattr(match_chunks_module, "merge_chunks", lambda slices_dir, bundle_dir: {})
    monkeypatch.setattr(app_replay_module, "join_pieces", lambda pieces, dest: None)
    monkeypatch.setattr(run_game_module, "run_pipeline", run_pipeline)
    s3 = FakeS3()
    names = {"left_video": "cam0.mp4", "right_video": "cam1.mp4", "calibration_points": "calibration_points.yaml"}
    names.update(field_spec="field_spec.yaml", frame_times="frame_times.json", identity_seeds="seeds.json")
    for name in names.values():
        s3.put_object(Bucket=BUCKET, Key=f"matches/prokick/m1/{name}", Body=name.encode())
    inputs = {f"{label}_s3_uri": f"s3://{BUCKET}/matches/prokick/m1/{name}" for label, name in names.items()}
    job = {
        "job_id": "prokick_m1",
        "kind": "live_finish",
        "match": {"bucket": BUCKET, "base": "matches/prokick/m1"},
        "slices": 0,
        "input": dict(inputs, right_offset_frames=0),
        "settings": {"detection_mode": "mock"},
        "output": {"s3_uri": f"s3://{BUCKET}/jobs/prokick_m1"},
    }
    tags_uri = job["input"].pop("identity_seeds_s3_uri")
    process_live_finish(job, s3, tmp_path / "work")
    del job["input"]["frame_times_s3_uri"]  # a ground that pairs frames by the offset
    process_live_finish(job, s3, tmp_path / "work")
    job["input"]["period_breaks_s"] = [725]  # half-time, 12:05 into the match
    process_live_finish(job, s3, tmp_path / "work")
    job["input"]["period_breaks_s"] = "auto"
    process_live_finish(job, s3, tmp_path / "work")
    job["input"]["identity_seeds_s3_uri"] = tags_uri  # players tagged themselves
    process_live_finish(job, s3, tmp_path / "work")
    del job["input"]["period_breaks_s"]
    job["settings"]["period_breaks_s"] = "auto"  # the ground's setting, when the match gives none
    process_live_finish(job, s3, tmp_path / "work")
    assert seen == [
        ("frame_times.json", None, None),
        (None, None, None),
        (None, [725.0], None),
        (None, "auto", None),
        (None, "auto", "seeds.json"),
        (None, "auto", "seeds.json"),
    ]


def test_the_finish_puts_the_match_in_the_app_after_its_outputs_are_safe(tmp_path: Path, monkeypatch) -> None:
    import product_pipeline.app_publish as app_publish_module
    import product_pipeline.gpu.app_replay as app_replay_module
    from product_pipeline.gpu.live_slices import finish_job, seeded_finish_job

    s3 = FakeS3()
    published = []

    def run_pipeline(args):
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "post_game_report.json").write_text("{}", encoding="utf-8")
        return {"counts": {}}

    def publish_run(**kwargs):
        # The outputs are in S3 before anything goes to the app.
        assert f"{BUCKET}/jobs/prokick_m1/outputs/post_game_report.json" in s3.objects
        published.append(kwargs)
        return {"status": "published", "match": "prokick-m1"}

    monkeypatch.setattr(match_chunks_module, "merge_chunks", lambda slices_dir, bundle_dir: {})
    monkeypatch.setattr(app_replay_module, "join_pieces", lambda pieces, dest: None)
    monkeypatch.setattr(run_game_module, "run_pipeline", run_pipeline)
    monkeypatch.setattr(app_publish_module, "publish_run", publish_run)
    monkeypatch.setattr(app_publish_module, "open_store", lambda uri: f"store at {uri}")
    names = {"left_video": "cam0.mp4", "right_video": "cam1.mp4", "calibration_points": "calibration_points.yaml"}
    names.update(field_spec="field_spec.yaml")
    for name in names.values():
        s3.put_object(Bucket=BUCKET, Key=f"matches/prokick/m1/{name}", Body=name.encode())
    inputs = {f"{label}_s3_uri": f"s3://{BUCKET}/matches/prokick/m1/{name}" for label, name in names.items()}
    state = {"ground_id": "prokick", "match_id": "m1", "slices": []}
    agreed = {"publish": True, "consent": "Ground + players, 1 Nov", "venue": "Pro Kick"}

    job = finish_job(state, BUCKET, "matches/prokick/m1", inputs, {"detection_mode": "mock"}, "jobs")
    assert "app" not in job  # a ground without an app block
    process_live_finish(job, s3, tmp_path / "work")
    status = s3.json("jobs/prokick_m1/job_status.json")
    assert status["status"] == "SUCCEEDED" and status["detail"]["app"]["status"] == "skipped" and not published

    job = finish_job(state, BUCKET, "matches/prokick/m1", inputs, {"detection_mode": "mock"}, "jobs", app=agreed)
    assert job["app"] == {**agreed, "ground": "prokick", "match_id": "m1", "match": "prokick-m1"}
    process_live_finish(job, s3, tmp_path / "work")
    status = s3.json("jobs/prokick_m1/job_status.json")
    assert status["detail"]["app"] == {"status": "published", "match": "prokick-m1", "consent": agreed["consent"]}
    assert published[0]["ground_id"] == "prokick" and published[0]["match_id"] == "m1"
    assert published[0]["venue"] == "Pro Kick" and published[0]["run_name"] == "prokick_m1"
    assert published[0]["store"] == "store at ssm:/skillytics/app-store"
    assert set(published[0]["videos"]) == {"left", "right"}
    # A re-run with player tags publishes the same match again, under its own run.
    assert seeded_finish_job(job, "s3://x/seeds.json", "t1")["app"] == job["app"]


# ---- end to end ----------------------------------------------------------------------------------
def _encode_h264(path: Path, pattern: str, seconds: int) -> bytes:
    """Like the Pi's stream: a keyframe every 30 frames, the headers repeated before each one."""
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi"]
    cmd += ["-i", f"{pattern}=size=320x240:rate=30", "-t", str(seconds), "-c:v", "libx264", "-profile:v", "baseline"]
    cmd += ["-preset", "ultrafast", "-g", "30", "-keyint_min", "30", "-sc_threshold", "0", "-pix_fmt", "yuv420p"]
    cmd += ["-x264-params", "repeat-headers=1"]
    subprocess.run(cmd + ["-f", "h264", str(path)], check=True)
    return path.read_bytes()


def _access_units(stream: bytes) -> list[tuple[bytes, bool]]:
    import re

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
    return units


def _fake_ball(video_path, camera_id, *args, start_frame=0, end_frame=None, **kwargs):
    frames = range(start_frame, end_frame)
    return {
        "camera_id": camera_id,
        "fps": 30.0,
        "total_frames": len(frames),
        "frames": [
            {
                "frame_index": i,
                "camera_id": camera_id,
                "ball_detected": True,
                "ball_xy_m": [10.0 + i * 0.01, 10.0],
                "center_px": [100.0, 100.0],
                "raw_center_px": [100.0, 100.0],
                "bbox_xyxy": [95.0, 95.0, 105.0, 105.0],
                "score": 0.9,
                "source": "detection",
                "mode": "visible",
            }
            for i in frames
        ],
        "stats": {},
        "static_spots": [],
    }


@pytest.mark.skipif(not HAVE_FFMPEG, reason="needs ffmpeg and ffprobe")
def test_a_match_processed_live_gives_the_whole_video_run(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(match_chunks_module, "run_ball_tracking_single_camera", _fake_ball)
    seconds, frames_total = 48, 48 * 30
    match = spool.start_match(
        tmp_path / "spool",
        "prokick",
        {"cam0": {"target_fps": 30}, "cam1": {"target_fps": 30}},
        session_type="match",
        match_id="2026-10-14_18-00-00_live01",
    )
    for camera, pattern in (("cam0", "testsrc"), ("cam1", "testsrc2")):
        units = _access_units(_encode_h264(tmp_path / f"{camera}.h264", pattern, seconds))
        assert len(units) == frames_total
        writer = segments_module.SegmentWriter(match.camera_dir(camera), camera, 1.0, origin_us=7_000_000)
        for i, (data, key) in enumerate(units):
            writer.write(data, key, i * FRAME_US)
        writer.close()
    spool.finish_match(match)

    s3, sqs = FakeS3(), FakeSqs()
    uplink.Uplink(s3, uplink.Settings(bucket=BUCKET, ground_id="prokick", spool=tmp_path / "spool")).run_once()
    for name, source in (
        ("calibration_points.yaml", ROOT / "samples" / "tiny_calibration_points.yaml"),
        ("field_spec.yaml", ROOT / "calibration" / "field_template.yaml"),
    ):
        s3.upload_file(str(source), BUCKET, f"grounds/prokick/{name}")
    weights = tmp_path / "ball.pth"
    weights.write_text("stub", encoding="utf-8")
    profile = {
        "schema": ground_ingest.PROFILE_SCHEMA,
        "ground_id": "prokick",
        "cameras": {"left": "cam0", "right": "cam1"},
        "inputs": {
            "calibration_points_s3_uri": f"s3://{BUCKET}/grounds/prokick/calibration_points.yaml",
            "field_spec_s3_uri": f"s3://{BUCKET}/grounds/prokick/field_spec.yaml",
        },
        "settings": {"detection_mode": "mock", "ball_weights": str(weights)},
        "right_offset_frames": 0,
        "pair_frames_by": "frame_times",
        "processing": {"mode": "live", "plan": {"slice_frames": 360, "tail_frames": 120, "tail_window_frames": 240}},
    }
    s3.put_object(Bucket=BUCKET, Key="grounds/prokick/ground.json", Body=json.dumps(profile).encode())
    config = ground_ingest.IngestConfig(
        pipeline_queue_url="https://sqs/jobs", finish_queue_url="https://sqs/finish", work_root=tmp_path / "ingest"
    )

    # The segments land one by one; slices are queued as soon as both cameras cover them.
    sidecars = [k for k in s3.order if ground_ingest.SEGMENT_SIDECAR_RE.match(k)]
    assert len(sidecars) == 2 * seconds
    for key in sidecars:
        ground_ingest.process_segment(s3, sqs, BUCKET, key, config)
    during = [m for m in sqs.messages if m["kind"] == "live_slice"]
    assert [(m["slice"]["start"], m["slice"]["end"]) for m in during] == [(0, 360), (360, 720), (720, 1080)]
    work = tmp_path / "worker"
    for message in list(during):
        process_message(json.dumps(message), sqs, s3, "https://sqs/jobs", work)
        sqs.messages.remove(message)

    # The manifest: the rest of the match becomes the last slices, then the whole videos are joined.
    status = ground_ingest.process_manifest(s3, sqs, BUCKET, f"ingest/prokick/{match.match_id}/manifest.json", config)
    assert status["status"] == "DISPATCHED" and status["live"]["slices"] == 6
    assert status["live"]["finish_queued"] is False
    assert status["pair_frames_by"] == "frame_times" and status["warnings"] == []
    tail = [m for m in sqs.messages if m["kind"] == "live_slice"]
    assert [(m["slice"]["start"], m["slice"]["end"], m["slice"]["final"]) for m in tail] == [
        (1080, 1200, False),
        (1200, 1320, False),
        (1320, 1440, True),
    ]
    assert [m["segments"]["left"]["first_frame"] for m in tail] == [120, 240, 360]  # only the segments needed
    # Slices queued during the match run with exactly the settings of the ones queued at its end.
    assert all(m["settings"] == tail[0]["settings"] for m in during + tail)
    assert tail[0]["settings"]["session_type"] == "match" and tail[0]["settings"]["skip_team_detection"] is True
    assert tail[0]["settings"]["videos"] == "none"
    for message in tail[:-1]:
        process_message(json.dumps(message), sqs, s3, "https://sqs/jobs", work)
        sqs.messages.remove(message)
    # The last slice fails on every attempt, so SQS moves it to the dead-letter queue. Its failed.json
    # tells the ingest, and the match shows as stalled instead of waiting for its finish silently.
    base = f"matches/prokick/{match.match_id}"
    record_failure(s3, tail[-1], "CUDA error: out of memory", attempt=3, max_attempts=3)
    _tell_the_ingest(s3, f"{base}/live/slices/slice_0005/failed.json", config)
    stalled = s3.json(f"{base}/ingest_status.json")
    assert stalled["status"] == "DISPATCHED" and stalled["stalled"] is True
    assert [(row["index"], row["attempts"]) for row in stalled["failed_slices"]] == [(5, 3)]
    assert "out of memory" in stalled["failed_slices"][0]["error"]
    assert s3.json(f"{base}/live/state.json")["slices"][5]["failed"]["attempts"] == 3
    assert not [m for m in sqs.messages if m["kind"] == "live_finish"]
    # Redriven from the dead-letter queue, it succeeds: the stall clears and the slice queues the finish.
    process_message(json.dumps(tail[-1]), sqs, s3, "https://sqs/jobs", work)
    sqs.messages.remove(tail[-1])
    assert s3.json(f"{base}/live/slices/slice_0005/failed.json")["status"] == "RECOVERED"
    _tell_the_ingest(s3, f"{base}/live/slices/slice_0005/failed.json", config)
    recovered = s3.json(f"{base}/ingest_status.json")
    assert recovered["stalled"] is False and "failed_slices" not in recovered
    finish = [m for m in sqs.messages if m["kind"] == "live_finish"]
    assert len(finish) == 1 and finish[0]["slices"] == 6  # queued by the last slice to finish
    # Slices go to the GPU workers' queue; the finish to its own, served by a machine with the memory.
    # It runs no model, so it runs with the standard profile: no GPU needed.
    assert sorted(set(sqs.sent_to)) == [("live_finish", "https://sqs/finish"), ("live_slice", "https://sqs/jobs")]
    assert finish[0]["settings"]["compute_profile"] == "standard" and "ball_weights" not in finish[0]["settings"]
    # Slices track each camera alone; only the finish pairs the cameras, by the frames' sensor times.
    assert finish[0]["input"]["frame_times_s3_uri"] == status["frame_times_s3_uri"]
    assert all("frame_times_s3_uri" not in m["input"] for m in during + tail)
    process_message(json.dumps(finish[0]), sqs, s3, "https://sqs/jobs", work)

    prefix = f"jobs/prokick_{match.match_id}"
    job_status = s3.json(f"{prefix}/job_status.json")
    assert job_status["status"] == "SUCCEEDED"
    assert job_status["detail"]["calibration_projection"] == "given"  # no held-out claim: nothing to correct
    assert job_status["detail"]["calibration_pose_schedule"] == []
    out = tmp_path / "live_out"
    for key in [k.split("/", 1)[1] for k in s3.objects if k.startswith(f"{BUCKET}/{prefix}/outputs/")]:
        dest = out / key[len(prefix) + len("/outputs/") :]
        dest.parent.mkdir(parents=True, exist_ok=True)
        s3.download_file(BUCKET, key, str(dest))
    assert not list(out.glob("*.mp4"))  # no review videos (ground default)
    run_manifest = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    assert run_manifest["inputs"]["frame_times"].endswith("frame_times.json")
    assert run_manifest["alignment"]["pairing"]["max_shift_from_start_offset_frames"] == 0  # nothing dropped
    from product_pipeline.gpu.app_replay import count_frames

    for side in ("left", "right"):
        assert count_frames(out / "replay" / f"{side}.mp4") == frames_total

    # The same match run whole, the old way, finds the same people in the same frames.
    videos = tmp_path / "whole_videos"
    videos.mkdir()
    for camera in ("cam0", "cam1"):
        s3.download_file(BUCKET, f"matches/prokick/{match.match_id}/video/{camera}.mp4", str(videos / f"{camera}.mp4"))
    whole = tmp_path / "whole"
    game = ["--left-video", str(videos / "cam0.mp4"), "--right-video", str(videos / "cam1.mp4")]
    game += ["--calibration-points", str(ROOT / "samples" / "tiny_calibration_points.yaml")]
    game += ["--field-spec", str(ROOT / "calibration" / "field_template.yaml"), "--right-offset-frames", "0"]
    game += ["--detection-mode", "mock", "--skip-team-detection", "--videos", "none", "--output-dir", str(whole)]
    assert run_game_module.main(game) == 0

    def person_rows(path: Path):
        payload = json.loads(path.read_text(encoding="utf-8"))
        first_seen: dict = {}
        return [
            (f["frame_index"], first_seen.setdefault(t["local_track_id"], len(first_seen)), tuple(t["bbox_xyxy"]))
            for f in payload["frames"]
            for t in f["tracks"]
        ]

    for side in ("left", "right"):
        name = f"detections_{side}_tracks.json"
        assert person_rows(out / name) == person_rows(whole / name)


def _failing_slice_job(s3: FakeS3, base: str = "matches/prokick/m1") -> dict:
    """A slice job whose segment is not the uploaded bytes, so fetching it fails."""
    key = "ingest/prokick/m1/cam0/seg_00000.h264"
    s3.put_object(Bucket=BUCKET, Key=key, Body=b"x" * 1000)
    segment = {"key": key, "bytes": 1000, "sha256": "0" * 64}
    side = {"camera": "cam0", "first_frame": 0, "fps": 30.0, "items": [segment]}
    return {
        "job_id": "prokick_m1_slice_0000",
        "kind": "live_slice",
        "slice": {"index": 0, "start": 0, "end": 120, "final": False},
        "segments": {"left": side, "right": side},
        "match": {"bucket": BUCKET, "base": base},
        "output": {"s3_uri": f"s3://{BUCKET}/{base}/live/slices/slice_0000"},
    }


def test_a_slice_already_done_only_retries_the_finish(tmp_path: Path) -> None:
    s3, sent = FakeS3(), []
    base = "matches/prokick/m1"
    _ready_match(s3, base)  # slice 0's done.json is there: its tracking finished on the earlier attempt
    job = _failing_slice_job(s3, base)  # fetching its segments would fail: it must not be tracked again
    failed = {"job_id": job["job_id"], "kind": "live_slice", "status": "FAILED", "attempt": 1, "gave_up": False}
    s3.put_object(Bucket=BUCKET, Key=f"{base}/live/slices/slice_0000/failed.json", Body=json.dumps(failed).encode())

    def send(finish, queue_url):
        sent.append((finish["job_id"], queue_url))
        return "m-1"

    done = process_live_slice(job, s3, tmp_path / "work", send)
    assert done["finish_message_id"] == "m-1"
    assert sent == [("prokick_m1", "https://sqs/finish")]
    assert s3.json(f"{base}/live/slices/slice_0000/failed.json")["status"] == "RECOVERED"
    assert not (tmp_path / "work").exists()


def test_the_worker_records_each_failed_attempt_and_when_it_was_the_last(tmp_path: Path) -> None:
    s3, sqs = FakeS3(), QueueSqs(max_receives=3)
    job = _failing_slice_job(s3)
    for attempt in (1, 2, 3):
        message = {"ReceiptHandle": f"r{attempt}", "Body": json.dumps(job)}
        sqs.inbox.append({**message, "Attributes": {"ApproximateReceiveCount": str(attempt)}})
        run_worker_loop("https://sqs/jobs", "ap-south-1", tmp_path / "w", 0, 900, 1, once=True, sqs=sqs, s3=s3)
        failed = s3.json("matches/prokick/m1/live/slices/slice_0000/failed.json")
        assert (failed["attempt"], failed["max_attempts"], failed["gave_up"]) == (attempt, 3, attempt == 3)
        assert "does not match" in failed["error"] and failed["slice"]["index"] == 0
    assert sqs.deleted == []  # SQS moves the message to the dead-letter queue itself

    # The ingest ignores an attempt SQS will retry, and marks a match stalled during recording too.
    config = ground_ingest.IngestConfig(pipeline_queue_url="https://sqs/jobs", work_root=tmp_path / "ingest")
    state = {"slices": [{"index": 0, "start": 0, "end": 120, "final": False, "job_id": job["job_id"]}]}
    s3.put_object(Bucket=BUCKET, Key="matches/prokick/m1/live/state.json", Body=json.dumps(state).encode())
    record_failure(s3, job, "a retry", attempt=1, max_attempts=3)
    _tell_the_ingest(s3, "matches/prokick/m1/live/slices/slice_0000/failed.json", config)
    assert "failed" not in s3.json("matches/prokick/m1/live/state.json")["slices"][0]
    record_failure(s3, job, "the last try", attempt=3, max_attempts=3)
    _tell_the_ingest(s3, "matches/prokick/m1/live/slices/slice_0000/failed.json", config)
    status = s3.json("matches/prokick/m1/ingest_status.json")
    assert status["status"] == "RECORDING" and status["stalled"] is True
    assert status["failed_slices"][0]["error"] == "the last try"


def test_a_failed_slice_or_finish_leaves_nothing_on_the_worker_disk(tmp_path: Path) -> None:
    s3, base = FakeS3(), "matches/prokick/m1"
    job = _failing_slice_job(s3, base)
    work = tmp_path / "worker"
    with pytest.raises(ground_ingest.IngestError, match="does not match"):
        process_live_slice(job, s3, work, lambda _job, _queue_url=None: "m-1")
    assert (work / "video").exists() is False and not (work / job["job_id"]).exists()

    # The finish downloads a slice's results, then fails to join them (the slice has no chunk.json).
    s3.put_object(Bucket=BUCKET, Key=f"{base}/live/slices/slice_0000/replay_left.mp4", Body=b"x" * 1000)
    finish = {
        "job_id": "prokick_m1",
        "kind": "live_finish",
        "match": {"bucket": BUCKET, "base": base},
        "slices": 1,
        "output": {"s3_uri": f"s3://{BUCKET}/jobs/prokick_m1"},
    }
    with pytest.raises(FileNotFoundError, match="chunk"):
        process_live_finish(finish, s3, work)
    assert not (work / "prokick_m1").exists()


def _finish_message(attempt: int = 1) -> dict:
    finish = {
        "job_id": "prokick_m1",
        "kind": "live_finish",
        "match": {"bucket": BUCKET, "base": "matches/prokick/m1"},
        "slices": 1,
        "output": {"s3_uri": f"s3://{BUCKET}/jobs/prokick_m1"},
    }
    return {"ReceiptHandle": f"r{attempt}", "Body": json.dumps(finish), "Attributes": {"ApproximateReceiveCount": "1"}}


def test_a_worker_that_cannot_extend_its_message_gives_the_job_up_before_another_gets_it(
    tmp_path: Path, monkeypatch
) -> None:
    """2026-10-30 on AWS: a finish thrashing for memory stopped extending its message, so a second
    machine took the same finish 15 min later. Now the first stops the job before its message can
    become visible again: no failure recorded, the message left for SQS to hand on, its disk cleared."""
    import time

    import product_pipeline.gpu.live_slices as live_slices_module
    import product_pipeline.job_worker as job_worker_module

    monkeypatch.setattr(job_worker_module, "VISIBILITY_MIN_BEAT_S", 0)
    monkeypatch.setattr(job_worker_module, "VISIBILITY_RETRY_S", 0.2)
    stages = []

    def endless_finish(job, s3, work_root):
        (work_root / job["job_id"] / "bundle").mkdir(parents=True)
        try:
            while True:
                try:
                    time.sleep(0.02)
                except Exception:  # the pipeline's own error handling does not keep it running
                    stages.append("swallowed")
        finally:
            stages.append("stopped")

    monkeypatch.setattr(live_slices_module, "process_live_finish", endless_finish)
    s3, sqs = FakeS3(), FlakySqs()
    sqs.inbox.append(_finish_message())
    started = time.monotonic()
    run_worker_loop("https://sqs/finish", "ap-south-1", tmp_path / "w", 0, 3, 1, once=True, sqs=sqs, s3=s3)
    assert 2.0 < time.monotonic() - started < 3.0  # stopped before the 3-s visibility ran out
    assert stages == ["stopped"] and sqs.extensions > 3  # retried before giving up
    assert sqs.deleted == [] and not s3.objects  # not deleted, and no job_status: it did not fail
    assert not (tmp_path / "w" / "prokick_m1").exists()


def test_a_worker_keeps_its_job_through_extensions_that_fail_for_a_while(tmp_path: Path, monkeypatch) -> None:
    import time

    import product_pipeline.gpu.live_slices as live_slices_module
    import product_pipeline.job_worker as job_worker_module

    monkeypatch.setattr(job_worker_module, "VISIBILITY_MIN_BEAT_S", 0)
    monkeypatch.setattr(job_worker_module, "VISIBILITY_RETRY_S", 0.2)
    monkeypatch.setattr(live_slices_module, "process_live_finish", lambda job, s3, work_root: time.sleep(2.5))
    s3, sqs = FakeS3(), FlakySqs(failures=2)
    sqs.inbox.append(_finish_message())
    run_worker_loop("https://sqs/finish", "ap-south-1", tmp_path / "w", 0, 3, 1, once=True, sqs=sqs, s3=s3)
    assert sqs.deleted == ["r1"] and sqs.extensions >= 3  # the third try worked; the job finished


def test_a_saved_feature_store_loads_memory_mapped_and_any_store_is_in_frame_order(tmp_path: Path) -> None:
    import numpy as np
    from product_pipeline.gpu.identity_features import FeatureStore

    vectors = np.arange(12, dtype=np.float32).reshape(3, 4)
    boxes = np.arange(12, dtype=np.float64).reshape(3, 4)
    store = FeatureStore("osnet", np.array([7, 3, 5]), boxes, np.array([1.0, 0.5, 1.0]), vectors)
    assert store.frames.tolist() == [3, 5, 7] and store.vectors[:, 0].tolist() == [4.0, 8.0, 0.0]
    store.save(tmp_path / "store")
    loaded = FeatureStore.load(tmp_path / "store")
    # Not copied into memory to the order it is already in (1.3 GB a camera for a 24-min match).
    assert isinstance(loaded.vectors, np.memmap)
    assert loaded.lookup(5, boxes[2])[0].tolist() == vectors[2].tolist()
    joined = FeatureStore.concatenate([loaded, loaded])
    assert joined.frames.tolist() == [3, 3, 5, 5, 7, 7] and joined.vectors[:, 0].tolist() == [4, 4, 8, 8, 0, 0]
