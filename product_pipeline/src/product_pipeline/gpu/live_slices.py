"""Live split processing: track a match in slices on several GPUs while it is being recorded.

The Pi uploads each camera's recording as 60-s segments while the match is played (deploy/ground).
The ingest (ground_ingest.py) records every segment as its sidecar lands and queues a slice job as
soon as both cameras' segments cover the slice; when the manifest lands, the rest of the match
becomes short slices so that little work is left after the final whistle. A slice job (job_worker)
fetches only the segments it needs, tracks its frames (match_chunks slice) and encodes its stretch
of the app's footage (app_replay.py). Once the manifest has landed and every slice is done, the
finish job joins the slices (match_chunks merge), runs the whole-match stages
(run_game --reuse-detections-from) and joins the footage. The finish runs no model (the slices carry
the identity features and ball tracks) but needs memory: 6.4 GB at peak for a 24-min match, about
16 GB for 60 min (deploy/aws/pilot/README.md, "Finish memory"). The ingest can send it to a queue of
its own (`--finish-queue-url`), served by a CPU machine with the memory.

S3, under matches/<ground>/<match>/:

    live/state.json                 the ingest's record: segments seen, slices queued, the finish job
    live/slices/slice_KKKK/...      a slice's results; done.json is written last
    live/slices/slice_KKKK/failed.json  its last failed attempt; the ingest marks the match stalled
                                    once a slice has failed on every attempt (record_failure)
    live/finish_send/attempt_NN.json  one try at sending the finish, claimed by a conditional put so
                                    only one caller sends; marked failed if the send raised, which
                                    frees the next attempt for the retry
    live/finish_queued.json         written once the finish has been sent, to state.json's
                                    finish_queue_url if the ingest set one
    video/<camera>.mp4              the whole recordings, joined when the manifest lands

Only the ingest writes state.json (run one ingest consumer); slice jobs read it to queue the finish.
"""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from ..compute_profile import STANDARD
from .match_chunks import CHUNK_ALIGN_FRAMES, Chunk

STATE_SCHEMA = "skillytics.live.state/1"
SLICE_KIND = "live_slice"
FINISH_KIND = "live_finish"
FAILED_NAME = "failed.json"
CAMERAS = ("left", "right")


@dataclass(frozen=True)
class LivePlan:
    """How a match is cut. Every length is a multiple of the chunk alignment (120 frames)."""

    # 2.5 min at 30 fps, as in the QF-1 run on 10 T4s: 24-37 min of work per slice there, about 20-30
    # since the 2026-10-15 ball speed-ups. The slice ending in the match's last 2.5 min is queued
    # around the final whistle, so it, not the tail slices, sets the time to results (about 41 min
    # after the whistle with a GPU free for every slice; deploy/gpu/README.md, "Live").
    slice_frames: int = 4440
    # The frames left when the manifest lands are cut into 40-s slices, which finish in minutes.
    tail_frames: int = 1200
    # At most this much of the match is cut into tail slices (normally the remainder is less than a
    # slice plus a segment); a longer remainder, after a slow upload, gets full slices first.
    tail_window_frames: int = 6240

    def __post_init__(self) -> None:
        for name in ("slice_frames", "tail_frames", "tail_window_frames"):
            value = int(getattr(self, name))
            if value <= 0 or value % CHUNK_ALIGN_FRAMES:
                raise ValueError(f"{name} must be a positive multiple of {CHUNK_ALIGN_FRAMES}, got {value}")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---- planning (pure) -----------------------------------------------------------------------------
def contiguous_segments(segments: Dict[str, Dict[str, Any]]) -> List[Tuple[int, int, Dict[str, Any]]]:
    """(first_frame, end_frame, segment) for segments 0, 1, 2, ... up to the first one not yet seen."""
    spans = []
    frame = 0
    index = 0
    while str(index) in segments:
        segment = segments[str(index)]
        frames = int(segment["frames"])
        spans.append((frame, frame + frames, segment))
        frame += frames
        index += 1
    return spans


def available_frames(segments: Dict[str, Dict[str, Any]]) -> int:
    spans = contiguous_segments(segments)
    return spans[-1][1] if spans else 0


def plan_slices(
    next_index: int, next_start: int, available: int, final_total: Optional[int], plan: LivePlan
) -> List[Tuple[Chunk, bool]]:
    """Slices to queue now, with whether each is the match's last.

    While recording: whole slices the uploaded frames cover. Once the match is complete
    (`final_total`): the rest of the match, the last `tail_window_frames` of it in tail slices.
    """
    out: List[Tuple[Chunk, bool]] = []
    start, index = int(next_start), int(next_index)
    if final_total is None:
        # Strictly inside the uploaded frames: the match's last frame always falls in a slice queued
        # once the manifest lands, so that slice can be marked as the last one.
        while start + plan.slice_frames < available:
            out.append((Chunk(index, start, start + plan.slice_frames), False))
            start, index = start + plan.slice_frames, index + 1
        return out
    total = int(final_total)
    tail_from = max(start, total - plan.tail_window_frames)
    tail_from -= (tail_from - start) % CHUNK_ALIGN_FRAMES  # tail slices start on aligned frames too
    while start < tail_from:
        end = min(start + plan.slice_frames, tail_from)
        out.append((Chunk(index, start, end), False))
        start, index = end, index + 1
    while start < total:
        end = min(start + plan.tail_frames, total)
        out.append((Chunk(index, start, end), end == total))
        start, index = end, index + 1
    return out


def segments_for(segments: Dict[str, Dict[str, Any]], from_frame: int, to_frame: int) -> Tuple[int, List[Dict]]:
    """The first frame and the segments covering frames `from_frame` to `to_frame` (exclusive)."""
    spans = contiguous_segments(segments)
    chosen = [(first, segment) for first, end, segment in spans if end > from_frame and first < to_frame]
    if not chosen or chosen[0][0] > from_frame:
        raise ValueError(f"segments do not cover frame {from_frame}")
    return chosen[0][0], [segment for _first, segment in chosen]


def measured_fps(segments: Dict[str, Dict[str, Any]], fallback: float = 30.0) -> float:
    """Frames over time from the sidecars' sensor timestamps, as ground_ingest.measured_fps."""
    intervals = span = 0
    for _first, _end, segment in contiguous_segments(segments):
        frames, first, last = segment.get("frames"), segment.get("first_pts_us"), segment.get("last_pts_us")
        if frames and frames >= 2 and first is not None and last is not None and last > first:
            intervals += int(frames) - 1
            span += int(last) - int(first)
    return intervals * 1_000_000 / span if intervals and span else float(fallback)


# ---- the ingest's record of a match --------------------------------------------------------------
def state_key(base: str) -> str:
    return f"{base}/live/state.json"


def slice_prefix(base: str, index: int) -> str:
    return f"{base}/live/slices/slice_{int(index):04d}"


def new_state(ground_id: str, match_id: str, roles: Dict[str, str], plan: LivePlan) -> Dict[str, Any]:
    return {
        "schema": STATE_SCHEMA,
        "ground_id": ground_id,
        "match_id": match_id,
        "roles": dict(roles),
        "plan": asdict(plan),
        "segments": {roles["left"]: {}, roles["right"]: {}},
        "slices": [],
        "final_total": None,
        "finish_job": None,
        "updated_at_utc": _utc_now(),
    }


def record_segment(state: Dict[str, Any], camera: str, sidecar: Dict[str, Any], key: str) -> bool:
    """Add a segment from its sidecar; False if it was already recorded or is not one of our cameras."""
    if camera not in state["segments"]:
        return False
    index = str(int(sidecar["index"]))
    if index in state["segments"][camera]:
        return False
    state["segments"][camera][index] = {
        "key": key,
        "sha256": str(sidecar["sha256"]).lower(),
        "bytes": int(sidecar["bytes"]),
        "frames": int(sidecar["frames"]),
        "first_pts_us": sidecar.get("first_pts_us"),
        "last_pts_us": sidecar.get("last_pts_us"),
    }
    return True


def slice_job(
    state: Dict[str, Any], chunk: Chunk, final: bool, bucket: str, base: str, inputs: Dict[str, Any], settings: Dict
) -> Dict[str, Any]:
    """The worker message for one slice: the segments each camera needs, from the ball warm-up on."""
    segments = {}
    for side in CAMERAS:
        camera = state["roles"][side]
        first, items = segments_for(state["segments"][camera], chunk.ball_from, chunk.end)
        segments[side] = {
            "camera": camera,
            "first_frame": first,
            "fps": round(measured_fps(state["segments"][camera]), 3),
            "items": items,
        }
    return {
        "job_id": f"{state['ground_id']}_{state['match_id']}_slice_{chunk.index:04d}",
        "kind": SLICE_KIND,
        "slice": {**asdict(chunk), "final": bool(final)},
        "segments": segments,
        "input": {
            k: inputs[k]
            for k in ("calibration_points_s3_uri", "field_spec_s3_uri", "camera_intrinsics_s3_uri")
            if inputs.get(k)
        },
        "settings": dict(settings),
        "match": {"bucket": bucket, "base": base},
        "output": {"s3_uri": f"s3://{bucket}/{slice_prefix(base, chunk.index)}"},
        "created_at_utc": _utc_now(),
    }


def queue_ready_slices(
    state: Dict[str, Any],
    bucket: str,
    base: str,
    inputs: Dict[str, Any],
    settings: Dict[str, Any],
    send: Callable[[Dict[str, Any]], str],
) -> List[Dict[str, Any]]:
    """Queue every slice the recorded segments allow now; returns the queued jobs."""
    plan = LivePlan(**state["plan"])
    done = state["slices"]
    next_start = done[-1]["end"] if done else 0
    if done and done[-1].get("final"):
        return []
    available = min(available_frames(state["segments"][state["roles"][side]]) for side in CAMERAS)
    queued = []
    for chunk, final in plan_slices(len(done), next_start, available, state.get("final_total"), plan):
        job = slice_job(state, chunk, final, bucket, base, inputs, settings)
        message_id = send(job)
        done.append(
            {
                **asdict(chunk),
                "final": final,
                "job_id": job["job_id"],
                "message_id": message_id,
                "queued_at_utc": _utc_now(),
            }
        )
        queued.append(job)
    return queued


# ---- the finish --------------------------------------------------------------------------------------
def _put_json(s3: Any, bucket: str, key: str, payload: Dict[str, Any], **extra) -> None:
    s3.put_object(
        Bucket=bucket,
        Key=key,
        Body=json.dumps(payload, indent=2, sort_keys=True).encode("utf-8"),
        ContentType="application/json",
        **extra,
    )


def _exists(s3: Any, bucket: str, key: str) -> bool:
    try:
        s3.get_object(Bucket=bucket, Key=key)["Body"].read()
        return True
    except Exception as exc:  # noqa: BLE001 - botocore and the test fake raise differently
        code = str(getattr(exc, "response", {}).get("Error", {}).get("Code", ""))
        if code in ("NoSuchKey", "404", "NotFound"):
            return False
        raise


def _read_json(s3: Any, bucket: str, key: str) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(s3.get_object(Bucket=bucket, Key=key)["Body"].read())
    except Exception as exc:  # noqa: BLE001
        code = str(getattr(exc, "response", {}).get("Error", {}).get("Code", ""))
        if code in ("NoSuchKey", "404", "NotFound"):
            return None
        raise


FINISH_QUEUED = "live/finish_queued.json"
# A caller that finds a send in flight waits for it to end. One claimed this long ago and still not marked
# sent or failed was cut short (its machine stopped): the caller takes it over. A send takes about a second.
SEND_WAIT_S = 300.0
SEND_POLL_S = 2.0


def finish_attempt_key(base: str, attempt: int) -> str:
    return f"{base}/live/finish_send/attempt_{attempt:02d}.json"


def _last_finish_claim(s3: Any, bucket: str, base: str) -> Tuple[int, Optional[Dict[str, Any]]]:
    """The finish's latest send attempt, and the number of the next one."""
    attempt, last = 0, None
    while True:
        claim = _read_json(s3, bucket, finish_attempt_key(base, attempt))
        if claim is None:
            return attempt, last
        attempt, last = attempt + 1, claim


def _lost_the_race(exc: Exception) -> bool:
    """A conditional put refused because the object already exists."""
    code = str(getattr(exc, "response", {}).get("Error", {}).get("Code", ""))
    return code in ("PreconditionFailed", "ConditionalRequestConflict", "412")


def maybe_queue_finish(
    s3: Any,
    bucket: str,
    base: str,
    send: Callable[[Dict[str, Any], Optional[str]], str],
    now: Callable[[], float] = time.time,
    sleep: Callable[[float], None] = time.sleep,
) -> Optional[str]:
    """Queue the finish job once: when the manifest has landed, every slice is done and the whole
    videos exist. Safe to call from every slice job and from the ingest; returns the message id.
    `send(job, queue_url)` sends to the queue the ingest chose for the finish (state.json's
    finish_queue_url), or to the caller's own jobs queue when that is None.

    Exactly one caller sends: each try is claimed first (finish_send/attempt_NN.json, a conditional put).
    A send that raises is marked failed and the error is raised again, so the caller's job is retried and
    claims the next attempt; finish_queued.json is written only once a send has gone through. (Writing that
    marker before sending, as before, left a match whose one send failed waiting for a finish forever.)
    A caller that finds a try in flight waits for it to end, and takes it over after SEND_WAIT_S: its
    machine stopped mid-send. Needs only get and put on the bucket: the cloud workers cannot delete."""
    state = _read_json(s3, bucket, state_key(base))
    if not state or not state.get("finish_job") or not state["slices"] or not state["slices"][-1].get("final"):
        return None
    for row in state["slices"]:
        if not _exists(s3, bucket, f"{slice_prefix(base, row['index'])}/done.json"):
            return None
    while True:
        if _exists(s3, bucket, f"{base}/{FINISH_QUEUED}"):
            return None  # sent already
        attempt, last = _last_finish_claim(s3, bucket, base)
        status = (last or {}).get("status")
        if status == "sent":
            return None
        if status == "sending":
            age = now() - float(last.get("claimed_at_s", 0.0))
            if age <= SEND_WAIT_S:
                sleep(min(SEND_POLL_S, SEND_WAIT_S - age + 0.1))  # another caller is sending it: see how it ends
                continue
        break  # none yet, the last try failed, or it was cut short: claim the next
    key = finish_attempt_key(base, attempt)
    claim = {
        "job_id": state["finish_job"]["job_id"],
        "attempt": attempt,
        "status": "sending",
        "claimed_at_utc": _utc_now(),
        "claimed_at_s": now(),
    }
    try:
        _put_json(s3, bucket, key, claim, IfNoneMatch="*")
    except Exception as exc:  # noqa: BLE001
        if _lost_the_race(exc):
            return None  # another caller claimed this attempt first
        raise
    try:
        message_id = send(state["finish_job"], state.get("finish_queue_url") or None)
    except Exception as exc:
        failed = {**claim, "status": "failed", "error": f"{type(exc).__name__}: {exc}", "failed_at_utc": _utc_now()}
        _put_json(s3, bucket, key, failed)
        raise
    marker = {
        "job_id": state["finish_job"]["job_id"],
        "queued_at_utc": _utc_now(),
        "message_id": message_id,
        "attempt": attempt,
    }
    _put_json(s3, bucket, f"{base}/{FINISH_QUEUED}", marker)
    _put_json(s3, bucket, key, {**claim, "status": "sent", "message_id": message_id})
    return message_id


def record_failure(
    s3: Any, job: Dict[str, Any], error: str, attempt: Optional[int] = None, max_attempts: Optional[int] = None
) -> Dict[str, Any]:
    """A live job's attempt failed. `attempt` is the message's receive count and `max_attempts` the
    queue's maxReceiveCount: after that many failures SQS moves the job to the dead-letter queue.

    A slice writes failed.json next to its results; its S3 event reaches the ingest, which marks the
    slice failed in state.json and the match stalled in ingest_status.json once the slice has
    `gave_up` (the finish waits for every slice, so it would never be queued, silently). A finish
    writes its job_status.json."""
    from ..job_worker import parse_s3_uri

    bucket, prefix = parse_s3_uri(str(job["output"]["s3_uri"]))
    gave_up = attempt is not None and max_attempts is not None and int(attempt) >= int(max_attempts)
    record = {
        "job_id": job.get("job_id"),
        "kind": job.get("kind"),
        "status": "FAILED",
        "attempt": attempt,
        "max_attempts": max_attempts,
        "gave_up": gave_up,
        "error": str(error)[-2000:],
        "updated_at_utc": _utc_now(),
    }
    if job.get("kind") == SLICE_KIND:
        record["slice"] = job.get("slice")
    _put_json(s3, bucket, f"{prefix}/{FAILED_NAME if job.get('kind') == SLICE_KIND else 'job_status.json'}", record)
    return record


# ---- the worker side ---------------------------------------------------------------------------------
def _fetch_segments(s3: Any, bucket: str, items: Sequence[Dict[str, Any]], work: Path, name: str, fps: float) -> Path:
    from ..ground_ingest import Camera, Segment, join_segments, tag_mp4

    camera = Camera(
        name=name,
        segments=tuple(
            Segment(index=i, key=item["key"], bytes=int(item["bytes"]), sha256=str(item["sha256"]))
            for i, item in enumerate(items)
        ),
    )

    def fetch(segment, dest: Path) -> None:
        s3.download_file(bucket, segment.key, str(dest))

    raw = join_segments(camera, fetch, work)
    mp4 = work / f"{name}.mp4"
    try:
        tag_mp4(raw, mp4, fps)
    finally:
        raw.unlink(missing_ok=True)
    return mp4


def _download(s3: Any, uri: str, dest: Path) -> Path:
    from ..job_worker import parse_s3_uri

    bucket, key = parse_s3_uri(uri)
    dest.parent.mkdir(parents=True, exist_ok=True)
    s3.download_file(bucket, key, str(dest))
    return dest


def _common_inputs(s3: Any, job: Dict[str, Any], inputs_dir: Path) -> List[str]:
    """run_game arguments for the calibration tuple and settings (job_worker's mapping)."""
    from ..job_worker import _settings_to_cli_args

    inputs = job["input"]
    argv = [
        "--calibration-points",
        str(_download(s3, inputs["calibration_points_s3_uri"], inputs_dir / "calibration_points.yaml")),
        "--field-spec",
        str(_download(s3, inputs["field_spec_s3_uri"], inputs_dir / "field_spec.yaml")),
    ]
    if inputs.get("camera_intrinsics_s3_uri"):
        argv += [
            "--camera-intrinsics",
            str(_download(s3, inputs["camera_intrinsics_s3_uri"], inputs_dir / "intrinsics.json")),
        ]
    return argv + _settings_to_cli_args(job.get("settings") or {})


def _upload_dir(s3: Any, source: Path, bucket: str, prefix: str) -> List[str]:
    uploaded = []
    for path in sorted(source.rglob("*")):
        if path.is_file():
            key = f"{prefix.rstrip('/')}/{path.relative_to(source).as_posix()}"
            s3.upload_file(str(path), bucket, key)
            uploaded.append(key)
    return uploaded


def _slice_done(
    s3: Any,
    out_bucket: str,
    prefix: str,
    done: Dict[str, Any],
    bucket: str,
    base: str,
    send: Callable[[Dict[str, Any], Optional[str]], str],
) -> Dict[str, Any]:
    """After a slice's done.json: clear a failed attempt's mark, then queue the finish if this was the last."""
    failed = _read_json(s3, out_bucket, f"{prefix}/{FAILED_NAME}")
    if failed and failed.get("status") != "RECOVERED":
        # Done after a failed attempt (perhaps redriven from the dead-letter queue, perhaps after
        # failing there again): the ingest clears the slice's mark and the match's stall, if any.
        recovered = {**failed, "status": "RECOVERED", "gave_up": False, "recovered_at_utc": _utc_now()}
        _put_json(s3, out_bucket, f"{prefix}/{FAILED_NAME}", recovered)
    done["finish_message_id"] = maybe_queue_finish(s3, bucket, base, send)
    return done


# Settings of the slices' ball pass. The finish takes the ball from the bundle and runs no ball pass.
BALL_PASS_SETTINGS = frozenset({"ball_weights", "ball_config", "ball_proposer", "ball_stuck_retry"})


def process_live_slice(
    job: Dict[str, Any],
    s3: Any,
    work_root: Path,
    send: Callable[[Dict[str, Any], Optional[str]], str],
    encode_footage: bool = True,
) -> Dict[str, Any]:
    """Run one slice job: fetch its segments, track it, encode its footage, upload, then maybe the finish.
    A slice already done (its attempt failed afterwards, queueing the finish, or SQS delivered it twice)
    is not tracked again: only the finish is retried."""
    from ..job_worker import parse_s3_uri
    from . import match_chunks
    from .app_replay import encode_piece

    out_bucket, prefix = parse_s3_uri(job["output"]["s3_uri"])
    earlier = _read_json(s3, out_bucket, f"{prefix}/done.json")
    if earlier is not None:
        return _slice_done(s3, out_bucket, prefix, earlier, job["match"]["bucket"], job["match"]["base"], send)
    started = time.time()
    work = work_root / job["job_id"]
    shutil.rmtree(work, ignore_errors=True)
    try:
        out = work / "out"
        bucket = job["match"]["bucket"]
        videos, first_frames = {}, {}
        for side in CAMERAS:
            spec = job["segments"][side]
            videos[side] = _fetch_segments(
                s3, bucket, spec["items"], work / "video", spec["camera"], float(spec["fps"])
            )
            first_frames[side] = int(spec["first_frame"])
        fetched_s = time.time() - started

        chunk = Chunk(int(job["slice"]["index"]), int(job["slice"]["start"]), int(job["slice"]["end"]))
        argv = [
            "--left-video",
            str(videos["left"]),
            "--right-video",
            str(videos["right"]),
            "--right-offset-frames",
            "0",
        ]
        argv += _common_inputs(s3, job, work / "inputs") + ["--output-dir", str(out)]
        from .. import run_game

        meta = match_chunks.run_live_slice(
            run_game.build_parser().parse_args(argv), chunk, first_frames, final=bool(job["slice"]["final"])
        )
        footage_s = 0.0
        if encode_footage:
            t0 = time.time()
            for side in CAMERAS:
                encode_piece(videos[side], first_frames[side], chunk.start, chunk.end, out / f"replay_{side}.mp4")
            footage_s = time.time() - t0

        uploaded = _upload_dir(s3, out, out_bucket, prefix)
        done = {
            "job_id": job["job_id"],
            "slice": job["slice"],
            "timings_s": {
                **meta["timings_s"],
                "fetch_segments": round(fetched_s, 1),
                "app_footage": round(footage_s, 1),
            },
            "outputs": len(uploaded),
            "finished_at_utc": _utc_now(),
        }
        _put_json(s3, out_bucket, f"{prefix}/done.json", done)  # last: the slice counts as done from here
        return _slice_done(s3, out_bucket, prefix, done, bucket, job["match"]["base"], send)
    finally:
        shutil.rmtree(work, ignore_errors=True)  # a failed slice must not fill the worker's disk


def finish_job(
    state: Dict[str, Any],
    bucket: str,
    base: str,
    inputs: Dict[str, Any],
    settings: Dict[str, Any],
    jobs_prefix: str,
    app: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """`app`: the ground profile's app block; with consent recorded there, the finish publishes the
    match to the player app (app_publish.py)."""
    from ..app_publish import finish_app

    job_id = f"{state['ground_id']}_{state['match_id']}"
    # The bundle holds the ball, and the slices the identity features (match_chunks computes a feature
    # for every person box under --identity-mode reid): the finish runs no model, so it runs with the
    # standard profile and needs no GPU. A profile changes how models run, never the results.
    finish_settings = {k: v for k, v in settings.items() if k not in BALL_PASS_SETTINGS}
    finish_settings["compute_profile"] = STANDARD
    job = {
        "job_id": job_id,
        "kind": FINISH_KIND,
        "match": {"bucket": bucket, "base": base},
        "slices": len(state["slices"]),
        "input": dict(inputs),
        "settings": finish_settings,
        "output": {"s3_uri": f"s3://{bucket}/{jobs_prefix.rstrip('/')}/{job_id}"},
        "created_at_utc": _utc_now(),
    }
    target = finish_app(app, state["ground_id"], state["match_id"])
    if target:
        job["app"] = target
    return job


def seeded_finish_job(finish: Dict[str, Any], seeds_s3_uri: str, label: str) -> Dict[str, Any]:
    """The match's finish job again, naming the identities after player tags (identity_seeds/1 at
    `seeds_s3_uri`). Its outputs go next to the first finish's, under `<job id>_tags_<label>`, so the
    first outputs stay. It reads the same slices and videos and runs no model."""
    job = json.loads(json.dumps(finish))
    job["job_id"] = f"{finish['job_id']}_tags_{label}"
    job["input"] = {**finish.get("input", {}), "identity_seeds_s3_uri": seeds_s3_uri}
    job["output"] = {**finish["output"], "s3_uri": f"{finish['output']['s3_uri'].rstrip('/')}_tags_{label}"}
    job["created_at_utc"] = _utc_now()
    return job


def requeue_finish_with_seeds(
    s3: Any,
    bucket: str,
    base: str,
    seeds: Dict[str, Any],
    send: Optional[Callable[[Dict[str, Any], Optional[str]], str]] = None,
    label: Optional[str] = None,
) -> Dict[str, Any]:
    """Re-run a finished live match's finish with player tags (player_tags.py). Reads the finish job
    from state.json; with `send`, uploads the seeds to `<base>/identity_seeds/<label>.json` and sends
    the job to the ingest's finish queue (state.json's finish_queue_url, or the caller's when None).
    Without `send` nothing is written: the job is returned to look at."""
    state = _read_json(s3, bucket, state_key(base))
    if not state or not state.get("finish_job"):
        raise ValueError(f"s3://{bucket}/{state_key(base)} has no finish job")
    if not _exists(s3, bucket, f"{base}/{FINISH_QUEUED}"):
        raise ValueError("the match's first finish was never queued: wait for it before re-running with tags")
    label = label or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    seeds_key = f"{base}/identity_seeds/{label}.json"
    job = seeded_finish_job(state["finish_job"], f"s3://{bucket}/{seeds_key}", label)
    result: Dict[str, Any] = {"job": job, "seeds_s3_uri": f"s3://{bucket}/{seeds_key}", "sent": False}
    if send is not None:
        _put_json(s3, bucket, seeds_key, seeds)
        result.update(sent=True, message_id=send(job, state.get("finish_queue_url") or None))
    return result


def process_live_finish(job: Dict[str, Any], s3: Any, work_root: Path) -> Dict[str, Any]:
    """Join the slices, run the whole-match stages and join the app's footage, then put the match in the
    player app (when the ground allows it); returns run_game's manifest."""
    from .. import run_game
    from ..app_publish import publish_finish
    from ..job_worker import parse_s3_uri
    from .app_replay import join_pieces
    from .match_chunks import merge_chunks

    started = time.time()
    work = work_root / job["job_id"]
    shutil.rmtree(work, ignore_errors=True)
    try:
        bucket, base = job["match"]["bucket"], job["match"]["base"]
        slices_dir = work / "slices"
        for index in range(int(job["slices"])):
            prefix = slice_prefix(base, index)
            listing = s3.list_objects_v2(Bucket=bucket, Prefix=prefix + "/")
            keys = [row["Key"] for row in listing.get("Contents", [])]
            while listing.get("IsTruncated"):
                listing = s3.list_objects_v2(
                    Bucket=bucket, Prefix=prefix + "/", ContinuationToken=listing["NextContinuationToken"]
                )
                keys += [row["Key"] for row in listing.get("Contents", [])]
            for key in keys:
                dest = slices_dir / f"chunk_{index}" / key[len(prefix) + 1 :]
                dest.parent.mkdir(parents=True, exist_ok=True)
                s3.download_file(bucket, key, str(dest))
        fetched_s = time.time() - started
        t0 = time.time()
        merge_chunks(slices_dir, work / "bundle")
        merged_s = time.time() - t0

        inputs = job["input"]
        out = work / "outputs"
        videos = {
            side: _download(s3, inputs[f"{side}_video_s3_uri"], work / "inputs" / f"{side}.mp4") for side in CAMERAS
        }
        argv = [
            "--left-video",
            str(videos["left"]),
            "--right-video",
            str(videos["right"]),
            "--right-offset-frames",
            str(int(inputs.get("right_offset_frames", 0))),
        ]
        if inputs.get("frame_times_s3_uri"):  # the slices are per camera; only the finish pairs the cameras
            argv += [
                "--frame-times",
                str(_download(s3, inputs["frame_times_s3_uri"], work / "inputs" / "frame_times.json")),
            ]
        if inputs.get("identity_seeds_s3_uri"):  # player tags that name the identities
            seeds = _download(s3, inputs["identity_seeds_s3_uri"], work / "inputs" / "identity_seeds.json")
            argv += ["--identity-seeds", str(seeds)]
        # Half-time in seconds, or "auto" to find it: the match's own input, else the ground's setting.
        breaks = inputs.get("period_breaks_s") or (job.get("settings") or {}).get("period_breaks_s")
        if breaks:
            argv += ["--period-breaks", breaks if isinstance(breaks, str) else ",".join(str(float(s)) for s in breaks)]
        argv += _common_inputs(s3, job, work / "inputs")
        argv += ["--reuse-detections-from", str(work / "bundle"), "--output-dir", str(out)]
        t0 = time.time()
        manifest = run_game.run_pipeline(run_game.build_parser().parse_args(argv))
        game_s = time.time() - t0
        pose_check = (manifest.get("distance_quality") or {}).get("calibration_pose_check") or {}

        t0 = time.time()
        for side in CAMERAS:
            pieces = [slices_dir / f"chunk_{i}" / f"replay_{side}.mp4" for i in range(int(job["slices"]))]
            if all(piece.exists() for piece in pieces):
                join_pieces(pieces, out / "replay" / f"{side}.mp4")
        footage_s = time.time() - t0

        out_bucket, prefix = parse_s3_uri(job["output"]["s3_uri"])
        uploaded = _upload_dir(s3, out, out_bucket, f"{prefix}/outputs")
        # Once the outputs are safe in S3; a failed publish is recorded, never fails the finish.
        t0 = time.time()
        app = publish_finish(job, out, videos, work / "app")
        app_s = time.time() - t0
        _put_json(
            s3,
            out_bucket,
            f"{prefix}/job_status.json",
            {
                "job_id": job["job_id"],
                "status": "SUCCEEDED",
                "updated_at_utc": _utc_now(),
                "detail": {
                    "kind": FINISH_KIND,
                    "uploaded_outputs": len(uploaded),
                    "counts": manifest.get("counts", {}),
                    # Whether the calibration's held-out evidence holds for this match (calibration_pose_check).
                    "calibration_pose_check": pose_check.get("status"),
                    # Which calibration the finish projected with: the given one, or the gate's corrected one.
                    # Slices projected the ball with the given one; the finish re-projects it from pixels.
                    "calibration_projection": pose_check.get("projection"),
                    # Corrected cameras projected with a pose per window (per-window pose on for the ground).
                    "calibration_pose_schedule": sorted(pose_check.get("pose_schedule") or {}),
                    "app": app,
                    "timings_s": {
                        "fetch_slices": round(fetched_s, 1),
                        "merge": round(merged_s, 1),
                        "run_game": round(game_s, 1),
                        "of_which_pose_check": round(float(pose_check.get("elapsed_s") or 0.0), 1),
                        "app_footage": round(footage_s, 1),
                        "app_publish": round(app_s, 1),
                    },
                },
            },
        )
        return manifest
    finally:
        shutil.rmtree(work, ignore_errors=True)  # the whole videos alone are gigabytes
