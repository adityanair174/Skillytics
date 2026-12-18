from __future__ import annotations

import argparse
import json
import shutil
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from .io_models import now_utc_iso
from .run_game import build_parser as build_run_game_parser
from .run_game import run_pipeline


@dataclass(frozen=True)
class JobInputs:
    left_video_s3_uri: str
    right_video_s3_uri: str
    calibration_points_s3_uri: str
    field_spec_s3_uri: str
    right_offset_frames: int
    # Optional: needed by calibrations made in undistorted image space (e.g. fisheye grounds).
    camera_intrinsics_s3_uri: str = ""
    # Optional: each frame's sensor time per camera (ground_ingest), for run_game --frame-times.
    frame_times_s3_uri: str = ""


@dataclass(frozen=True)
class JobOutput:
    bucket: str
    prefix: str


@dataclass(frozen=True)
class PipelineJob:
    job_id: str
    inputs: JobInputs
    output: JobOutput
    settings: Dict[str, Any]


def parse_s3_uri(s3_uri: str) -> Tuple[str, str]:
    if not s3_uri.startswith("s3://"):
        raise ValueError(f"Invalid S3 URI: {s3_uri}")
    suffix = s3_uri[len("s3://") :]
    if "/" not in suffix:
        raise ValueError(f"Missing object key in S3 URI: {s3_uri}")
    bucket, key = suffix.split("/", 1)
    if not bucket or not key:
        raise ValueError(f"Invalid S3 URI: {s3_uri}")
    return bucket, key


def _resolve_output(payload: Dict[str, Any]) -> JobOutput:
    output = payload.get("output") or {}
    if not isinstance(output, dict):
        raise ValueError("output must be an object")

    s3_uri = output.get("s3_uri")
    if s3_uri:
        bucket, prefix = parse_s3_uri(str(s3_uri))
        return JobOutput(bucket=bucket, prefix=prefix.rstrip("/"))

    bucket = str(output.get("bucket", "")).strip()
    prefix = str(output.get("prefix", "")).strip().rstrip("/")
    if not bucket or not prefix:
        raise ValueError("output must provide s3_uri or (bucket and prefix)")
    return JobOutput(bucket=bucket, prefix=prefix)


def parse_job_message(body: str) -> PipelineJob:
    payload = json.loads(body)
    if not isinstance(payload, dict):
        raise ValueError("job message must be a JSON object")

    job_id = str(payload.get("job_id", "")).strip()
    if not job_id:
        raise ValueError("job_id is required")

    input_payload = payload.get("input") or {}
    if not isinstance(input_payload, dict):
        raise ValueError("input must be an object")

    left_video = str(input_payload.get("left_video_s3_uri") or input_payload.get("left_video", "")).strip()
    right_video = str(input_payload.get("right_video_s3_uri") or input_payload.get("right_video", "")).strip()
    calibration = str(
        input_payload.get("calibration_points_s3_uri") or input_payload.get("calibration_points", "")
    ).strip()
    field_spec = str(input_payload.get("field_spec_s3_uri") or input_payload.get("field_spec", "")).strip()

    if not left_video or not right_video or not calibration or not field_spec:
        raise ValueError(
            "input must include left_video_s3_uri, right_video_s3_uri, calibration_points_s3_uri, and field_spec_s3_uri"
        )

    right_offset = int(input_payload.get("right_offset_frames", 0))
    intrinsics = str(
        input_payload.get("camera_intrinsics_s3_uri") or input_payload.get("camera_intrinsics", "")
    ).strip()
    frame_times = str(input_payload.get("frame_times_s3_uri") or input_payload.get("frame_times", "")).strip()
    settings = payload.get("settings") or {}
    if not isinstance(settings, dict):
        raise ValueError("settings must be an object when provided")

    return PipelineJob(
        job_id=job_id,
        inputs=JobInputs(
            left_video_s3_uri=left_video,
            right_video_s3_uri=right_video,
            calibration_points_s3_uri=calibration,
            field_spec_s3_uri=field_spec,
            right_offset_frames=right_offset,
            camera_intrinsics_s3_uri=intrinsics,
            frame_times_s3_uri=frame_times,
        ),
        output=_resolve_output(payload),
        settings=settings,
    )


def _settings_to_cli_args(settings: Dict[str, Any]) -> List[str]:
    mapping = {
        "model_name": "--model-name",
        "detection_mode": "--detection-mode",
        "detection_threshold": "--detection-threshold",
        "assoc_distance_threshold_m": "--assoc-distance-threshold-m",
        "assoc_min_matches": "--assoc-min-matches",
        "min_step_m": "--min-step-m",
        "max_speed_mps": "--max-speed-mps",
        "gap_fill_max_frames": "--gap-fill-max-frames",
        "calibration_rmse_hard_fail_m": "--calibration-rmse-hard-fail-m",
        "overlay_scale": "--overlay-scale",
        "field_map_trail_frames": "--field-map-trail-frames",
        "field_map_pixels_per_meter": "--field-map-pixels-per-meter",
        "compute_profile": "--compute-profile",
        "undistort_mode": "--undistort-mode",
        "fisheye_balance": "--fisheye-balance",
        "session_type": "--session-type",
        "identity_mode": "--identity-mode",
        "ball_weights": "--ball-weights",
        "ball_config": "--ball-config",
        "ball_proposer": "--ball-proposer",
        "ball_tracker": "--ball-tracker",
        "ball_stuck_retry": "--ball-stuck-retry",
        "videos": "--videos",
        "team_seeds": "--team-seeds",
    }

    args: List[str] = []
    for key, cli_flag in mapping.items():
        if key not in settings or settings[key] is None:
            continue
        args.extend([cli_flag, str(settings[key])])

    class_filter = settings.get("class_filter")
    if isinstance(class_filter, list):
        args.extend(["--class-filter", ",".join(str(item) for item in class_filter)])
    elif isinstance(class_filter, str) and class_filter.strip():
        args.extend(["--class-filter", class_filter.strip()])

    if settings.get("skip_team_detection") is True:
        args.append("--skip-team-detection")

    return args


def build_run_game_argv(
    job: PipelineJob,
    left_video_path: Path,
    right_video_path: Path,
    calibration_points_path: Path,
    field_spec_path: Path,
    output_dir: Path,
    camera_intrinsics_path: Path | None = None,
    frame_times_path: Path | None = None,
) -> List[str]:
    argv: List[str] = [
        "--left-video",
        str(left_video_path),
        "--right-video",
        str(right_video_path),
        "--calibration-points",
        str(calibration_points_path),
        "--field-spec",
        str(field_spec_path),
        "--right-offset-frames",
        str(job.inputs.right_offset_frames),
        "--output-dir",
        str(output_dir),
    ]
    if camera_intrinsics_path is not None:
        argv.extend(["--camera-intrinsics", str(camera_intrinsics_path)])
    if frame_times_path is not None:
        argv.extend(["--frame-times", str(frame_times_path)])
    argv.extend(_settings_to_cli_args(job.settings))
    return argv


def _download_s3_file(s3_client: Any, s3_uri: str, out_path: Path) -> Path:
    bucket, key = parse_s3_uri(s3_uri)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    s3_client.download_file(bucket, key, str(out_path))
    return out_path


def _upload_directory_to_s3(
    s3_client: Any,
    source_dir: Path,
    bucket: str,
    prefix: str,
) -> List[str]:
    uploaded: List[str] = []
    for file_path in sorted(source_dir.rglob("*")):
        if not file_path.is_file():
            continue
        rel = file_path.relative_to(source_dir).as_posix()
        key = f"{prefix.rstrip('/')}/outputs/{rel}"
        s3_client.upload_file(str(file_path), bucket, key)
        uploaded.append(f"s3://{bucket}/{key}")
    return uploaded


def _put_status(
    s3_client: Any,
    job: PipelineJob,
    status: str,
    detail: Dict[str, Any],
) -> None:
    payload = {
        "job_id": job.job_id,
        "status": status,
        "updated_at_utc": now_utc_iso(),
        "detail": detail,
    }
    key = f"{job.output.prefix.rstrip('/')}/job_status.json"
    s3_client.put_object(
        Bucket=job.output.bucket,
        Key=key,
        Body=json.dumps(payload, indent=2).encode("utf-8"),
        ContentType="application/json",
    )


def _run_pipeline_from_argv(argv: List[str]) -> Dict[str, Any]:
    parser = build_run_game_parser()
    args = parser.parse_args(argv)
    return run_pipeline(args)


def process_job(job: PipelineJob, s3_client: Any, work_root: Path) -> Dict[str, Any]:
    job_dir = work_root / job.job_id
    if job_dir.exists():
        shutil.rmtree(job_dir)
    input_dir = job_dir / "inputs"
    output_dir = job_dir / "outputs"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    left_path = _download_s3_file(s3_client, job.inputs.left_video_s3_uri, input_dir / "left.mp4")
    right_path = _download_s3_file(s3_client, job.inputs.right_video_s3_uri, input_dir / "right.mp4")
    calib_path = _download_s3_file(
        s3_client,
        job.inputs.calibration_points_s3_uri,
        input_dir / "calibration_points.yaml",
    )
    field_path = _download_s3_file(
        s3_client,
        job.inputs.field_spec_s3_uri,
        input_dir / "field_spec.yaml",
    )
    intrinsics_path = None
    if job.inputs.camera_intrinsics_s3_uri:
        intrinsics_path = _download_s3_file(
            s3_client,
            job.inputs.camera_intrinsics_s3_uri,
            input_dir / "camera_intrinsics.json",
        )
    frame_times_path = None
    if job.inputs.frame_times_s3_uri:
        frame_times_path = _download_s3_file(s3_client, job.inputs.frame_times_s3_uri, input_dir / "frame_times.json")

    _put_status(
        s3_client,
        job,
        status="RUNNING",
        detail={"message": "Inputs downloaded. Pipeline execution started."},
    )

    argv = build_run_game_argv(
        job=job,
        left_video_path=left_path,
        right_video_path=right_path,
        calibration_points_path=calib_path,
        field_spec_path=field_path,
        output_dir=output_dir,
        camera_intrinsics_path=intrinsics_path,
        frame_times_path=frame_times_path,
    )
    manifest = _run_pipeline_from_argv(argv)
    uploaded = _upload_directory_to_s3(
        s3_client=s3_client,
        source_dir=output_dir,
        bucket=job.output.bucket,
        prefix=job.output.prefix,
    )

    _put_status(
        s3_client,
        job,
        status="SUCCEEDED",
        detail={
            "uploaded_outputs": uploaded,
            "counts": manifest.get("counts", {}),
        },
    )
    return manifest


class VisibilityLost(BaseException):
    """The worker could not extend its job's message before the message's visibility ran out, so SQS
    may hand the job to another worker: this worker stops the job instead of running it alongside.
    A BaseException, so the pipeline's own `except Exception` handlers do not swallow it."""


# A message is extended every third of its visibility timeout, but not more often than this; a
# failed extension is retried every VISIBILITY_RETRY_S until the visibility is about to run out.
VISIBILITY_MIN_BEAT_S = 30
VISIBILITY_RETRY_S = 15


def _raise_in_thread(thread_id: int, exc_type: type) -> None:
    """Raise `exc_type` in another thread at its next Python instruction (its `finally` blocks run)."""
    import ctypes

    ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(thread_id), ctypes.py_object(exc_type))


@contextmanager
def _keep_message_visible(
    sqs: Any, queue_url: str, receipt_handle: str, timeout_s: int, give_up: bool = False
) -> Iterator[None]:
    """Keep extending a message's visibility while its job runs: a live slice takes about half an hour,
    longer than the visibility timeout, and must not be handed to a second worker meanwhile.

    The message is extended every third of the timeout, and a failed extension is retried every
    VISIBILITY_RETRY_S. With `give_up`, a worker that has still not extended it a minute (or a tenth of
    the timeout) before it would become visible again stops the job: VisibilityLost is raised in the
    thread running it, and again when it leaves this block, so the caller neither deletes the message
    nor records a failure. Another worker gets the job; the two never run it at once."""
    stop = threading.Event()
    lost = threading.Event()
    guard = threading.Lock()  # the job is stopped only while it is still inside this block
    job_thread = threading.get_ident()
    timeout_s = int(timeout_s)
    beat_s = max(VISIBILITY_MIN_BEAT_S, timeout_s // 3)
    margin_s = min(60.0, timeout_s / 10)
    expires = time.monotonic() + timeout_s  # the receive made the message invisible for timeout_s

    def beat() -> None:
        nonlocal expires
        wait = beat_s
        while not stop.wait(wait):
            try:
                sqs.change_message_visibility(
                    QueueUrl=queue_url, ReceiptHandle=receipt_handle, VisibilityTimeout=timeout_s
                )
                expires, wait = time.monotonic() + timeout_s, beat_s
                continue
            except Exception as exc:  # noqa: BLE001 - retried until the message would become visible
                left_s = expires - time.monotonic()
                print(
                    json.dumps({"status": "visibility_extend_failed", "error": str(exc), "seconds_left": round(left_s)})
                )
            if left_s > margin_s:
                wait = max(0.1, min(VISIBILITY_RETRY_S, left_s - margin_s))  # one last try at the margin
            elif give_up:
                with guard:
                    if not stop.is_set():
                        print(json.dumps({"status": "visibility_lost", "seconds_left": round(left_s)}))
                        lost.set()
                        _raise_in_thread(job_thread, VisibilityLost)
                return
            else:
                wait = VISIBILITY_RETRY_S

    thread = threading.Thread(target=beat, daemon=True)
    thread.start()
    try:
        yield
    finally:
        with guard:
            stop.set()
        thread.join(timeout=5)
    if lost.is_set():
        raise VisibilityLost(receipt_handle)


def process_message(body: str, sqs: Any, s3: Any, queue_url: str, work_root: Path) -> str:
    """Run one queued job: a run_game job, or a live slice or finish (gpu/live_slices.py). Returns its id."""
    payload = json.loads(body)
    kind = payload.get("kind") if isinstance(payload, dict) else None
    if kind in ("live_slice", "live_finish"):
        from .gpu import live_slices

        if kind == "live_slice":

            def send(job: Dict[str, Any], to_queue: Optional[str] = None) -> str:
                # A slice's finish goes where the ingest said (its own queue, live_slices.maybe_queue_finish).
                return str(sqs.send_message(QueueUrl=to_queue or queue_url, MessageBody=json.dumps(job))["MessageId"])

            live_slices.process_live_slice(payload, s3, work_root, send)
        else:
            live_slices.process_live_finish(payload, s3, work_root)
        return str(payload["job_id"])
    job = parse_job_message(body)
    process_job(job=job, s3_client=s3, work_root=work_root)
    return job.job_id


def _record_live_failure(
    s3: Any, body: str, error: str, attempt: Optional[int] = None, max_attempts: Optional[int] = None
) -> None:
    from .gpu import live_slices

    live_slices.record_failure(s3, json.loads(body), error, attempt, max_attempts)


def max_receive_count(sqs: Any, queue_url: str) -> Optional[int]:
    """The queue's maxReceiveCount (its redrive policy): the attempts a job gets before SQS moves it
    to the dead-letter queue. None without a redrive policy, or if the queue cannot be read."""
    try:
        attributes = sqs.get_queue_attributes(QueueUrl=queue_url, AttributeNames=["RedrivePolicy"])
        policy = json.loads(attributes.get("Attributes", {}).get("RedrivePolicy") or "{}")
        return int(policy["maxReceiveCount"]) if policy.get("maxReceiveCount") else None
    except Exception as exc:  # noqa: BLE001 - a worker without the count still runs its jobs
        print(json.dumps({"status": "redrive_policy_unknown", "error": str(exc)}))
        return None


def _job_id(body: str) -> Optional[str]:
    try:
        job_id = json.loads(body).get("job_id")
    except (ValueError, AttributeError):
        return None
    return str(job_id) if job_id and "/" not in str(job_id) and str(job_id) not in (".", "..") else None


def _receive_count(message: Dict[str, Any]) -> Optional[int]:
    count = (message.get("Attributes") or {}).get("ApproximateReceiveCount")
    return int(count) if count else None


def run_worker_loop(
    queue_url: str,
    region: str,
    work_root: Path,
    wait_time_seconds: int,
    visibility_timeout_seconds: int,
    max_messages: int,
    once: bool,
    sqs: Any = None,
    s3: Any = None,
    exit_when_idle_seconds: float = 0,
    clock: Callable[[], float] = time.monotonic,
) -> int:
    """Serve the queue. With `exit_when_idle_seconds`, return once no message has come for that long
    (an autoscaled machine then switches itself off: deploy/aws/pilot/autostop.sh slice)."""
    if sqs is None or s3 is None:
        import boto3

        sqs = sqs or boto3.client("sqs", region_name=region)
        s3 = s3 or boto3.client("s3", region_name=region)

    work_root.mkdir(parents=True, exist_ok=True)
    max_attempts = max_receive_count(sqs, queue_url)
    idle_since = clock()

    while True:
        response = sqs.receive_message(
            QueueUrl=queue_url,
            MaxNumberOfMessages=max_messages,
            WaitTimeSeconds=wait_time_seconds,
            VisibilityTimeout=visibility_timeout_seconds,
            AttributeNames=["ApproximateReceiveCount"],
        )
        messages = response.get("Messages", [])
        if not messages:
            if once:
                return 0
            if exit_when_idle_seconds > 0 and clock() - idle_since >= exit_when_idle_seconds:
                print(json.dumps({"status": "IDLE", "idle_s": round(clock() - idle_since), "time_utc": now_utc_iso()}))
                return 0
            continue

        for message in messages:
            receipt_handle = message["ReceiptHandle"]
            body = message.get("Body", "")

            try:
                with _keep_message_visible(sqs, queue_url, receipt_handle, visibility_timeout_seconds, give_up=True):
                    job_id = process_message(body, sqs, s3, queue_url, work_root)
                sqs.delete_message(QueueUrl=queue_url, ReceiptHandle=receipt_handle)
                print(
                    json.dumps(
                        {"job_id": job_id, "status": "SUCCEEDED", "time_utc": now_utc_iso()},
                        indent=2,
                    )
                )
            except VisibilityLost:
                # Not a failure: SQS hands the job to another worker, which runs it from the start.
                abandoned = _job_id(body)
                if abandoned:
                    shutil.rmtree(work_root / abandoned, ignore_errors=True)
                print(json.dumps({"job_id": abandoned, "status": "ABANDONED", "time_utc": now_utc_iso()}))
            except Exception as exc:
                try:
                    if json.loads(body).get("kind") in ("live_slice", "live_finish"):
                        _record_live_failure(s3, body, str(exc), _receive_count(message), max_attempts)
                    else:
                        job = parse_job_message(body)
                        _put_status(
                            s3,
                            job,
                            status="FAILED",
                            detail={"error": str(exc)},
                        )
                except Exception:
                    pass
                print(
                    json.dumps(
                        {"status": "FAILED", "error": str(exc), "time_utc": now_utc_iso()},
                        indent=2,
                    )
                )

        if once:
            return 0
        idle_since = clock()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SQS -> S3 -> run_game EC2 worker")
    parser.add_argument("--queue-url", type=str, required=True)
    parser.add_argument("--region", type=str, default="us-east-1")
    parser.add_argument("--work-root", type=Path, default=Path("/tmp/product_pipeline_jobs"))
    parser.add_argument("--wait-time-seconds", type=int, default=20)
    parser.add_argument("--visibility-timeout-seconds", type=int, default=900)
    parser.add_argument("--max-messages", type=int, default=1)
    parser.add_argument("--once", action="store_true", help="Process at most one receive loop then exit")
    parser.add_argument(
        "--exit-when-idle-seconds",
        type=float,
        default=0,
        help="exit (status 0) once no message has come for this long; 0 = never",
    )
    return parser


def main(argv: List[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    start = time.time()
    rc = run_worker_loop(
        queue_url=args.queue_url,
        region=args.region,
        work_root=args.work_root,
        wait_time_seconds=args.wait_time_seconds,
        visibility_timeout_seconds=args.visibility_timeout_seconds,
        max_messages=args.max_messages,
        once=bool(args.once),
        exit_when_idle_seconds=args.exit_when_idle_seconds,
    )
    print(json.dumps({"status": "worker_exit", "runtime_s": time.time() - start}, indent=2))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
