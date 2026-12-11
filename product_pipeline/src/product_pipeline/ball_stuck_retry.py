"""Run a slice camera's ball pass again when its tracker sat on a spare ball (BALL_STUCK_RETRY_2026_12.md).

Spare balls left beside the pitch can hold a camera's ball tracker. On QF-2 (Pro Kick, the pilot ground) the right
camera sat on two balls 0.7 m behind the end line for 46-91% of every 148-s slice, while none of the 30 other
slice-cameras of QF-1 and QF-2 spent more than 27% on any one spot (the kick-off spot, half-time). The still-lock rule
(``static_spot_still_fraction`` with ``static_spot_split_neighbours``) lets go of such balls: on the five labelled
windows it took the stuck clips from 83/74/77% to 0/0/1% on one spot and brought team touch counts within 20% on 10 of
10 team-windows (6 of 10 without it). It failed the per-camera benchmark of record as a default, though: searching
more while the match ball is out of view finds junk on players. So it runs only where a camera is stuck.

After a slice's first ball pass, a camera is *stuck* when one spot (``top_spot``, the post-game report's stuck-camera
measure) holds at least ``STUCK_SHARE`` of the slice's own frames (warm-up left out) and lies off the pitch by the
still-lock rule's own guard (on the pitch the rule changes nothing), and the tracker sat there for at least the rule's
learning time (``static_spot_min_frames``) over the whole pass, warm-up included: the rule can learn a spot only after
that long, and a live match's last slices are 40 s long (gpu/live_slices.py), so their warm-up counts. Only a stuck camera is tracked again, with the still-lock rule on and every other
setting as before. The retry is kept only when the same test no longer finds the camera stuck; otherwise, or when the
retry fails, the first pass stays. Every decision goes into the chunk's record (``report`` below).
"""

from __future__ import annotations

import traceback
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

from .ball_static_object_filter import STUCK_SPOT_RADIUS_PX, top_spot
from .ball_track_manager_v2 import BallTrackConfig
from .field_of_play import FieldOfPlayMask, build_field_of_play_mask
from .io_models import FieldSpec
from .metric_projection import ImagePointTransform

REPORT_VERSION = 1

# Share of a slice's frames on one off-pitch spot that marks a stuck camera. QF-2's stuck right camera: 46-91% on
# every slice; the 30 other slice-cameras of QF-1/QF-2: at most 27% (evidence/benchmarks/stuck-camera-research-
# 2026-11-29/summary.json, aws_runs_per_148_s_slice).
STUCK_SHARE = 0.40

# The still-lock rule as configs/...field_of_play.still_lock_split.json sets it (the setting the window test passed).
STILL_LOCK_SETTINGS: Dict[str, Any] = {
    "static_spot_still_fraction": 0.9,
    "static_spot_still_off_pitch_m": 0.5,
    "static_spot_split_neighbours": True,
}

# The values `--ball-stuck-retry` takes (run_game.py).
MODES = ("off", "on")


def still_lock_config(base: BallTrackConfig) -> Optional[BallTrackConfig]:
    """``base`` with the still-lock rule on, or None when a retry could not change anything: static spots are off
    (the rule works on them) or the rule is already on."""
    if not base.static_spot_memory_enabled:
        return None
    config = replace(base, **STILL_LOCK_SETTINGS)
    return None if config == base else config


def still_guard(
    video: Path,
    homography_img_to_field: np.ndarray,
    field_spec: FieldSpec,
    image_point_transform: ImagePointTransform | None,
    margin_m: float,
) -> FieldOfPlayMask:
    """The still-lock rule's own on-pitch mask for this camera (ball_tracking.run_ball_tracking_single_camera builds
    the same one), so a spot is off the pitch here exactly when the rule treats it as off the pitch."""
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video}")
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()
    if width <= 0 or height <= 0:
        raise RuntimeError(f"Cannot read the frame size of {video}")
    return build_field_of_play_mask(
        width, height, homography_img_to_field, field_spec, image_point_transform, margin_m=float(margin_m)
    )


def slice_points(payload: Mapping[str, Any], start: int, end: int) -> List[Tuple[float, float, int]]:
    """The camera's ball sightings in frames ``[start, end)``: the slice without its warm-up. Frames the tracker
    already dropped on a spot it learned to be still are not sightings."""
    points = []
    for frame in payload.get("frames", []):
        if not frame.get("ball_detected"):
            continue
        index = int(frame["frame_index"])
        centre = frame.get("raw_center_px") or frame.get("center_px")
        if centre is None or not start <= index < end:
            continue
        points.append((float(centre[0]), float(centre[1]), index))
    return points


def judge_camera(
    payload: Mapping[str, Any],
    start: int,
    end: int,
    guard: FieldOfPlayMask,
    min_frames: int,
    share: float = STUCK_SHARE,
) -> Dict[str, Any]:
    """Is this camera stuck on one still object over the slice ``[start, end)``? See the module docstring."""
    slice_frames = max(0, int(end) - int(start))
    spot = top_spot(slice_points(payload, start, end), radius_px=STUCK_SPOT_RADIUS_PX)
    frames = int(spot["frames"])
    spot_share = frames / slice_frames if slice_frames else 0.0
    centre = spot["center_px"]
    off_pitch = centre is not None and not guard.contains(float(centre[0]), float(centre[1]))
    pass_frames = 0  # sightings on the spot over the whole pass, warm-up included
    if centre is not None:
        cx, cy = float(centre[0]), float(centre[1])
        pass_frames = sum(
            1
            for x, y, _ in slice_points(payload, -(2**62), 2**62)
            if (x - cx) ** 2 + (y - cy) ** 2 <= STUCK_SPOT_RADIUS_PX**2
        )
    return {
        "top_spot_px": centre,
        "top_spot_frames": frames,
        "pass_frames_on_spot": pass_frames,
        "slice_frames": slice_frames,
        "share": round(spot_share, 4),
        "off_pitch": bool(off_pitch),
        "stuck": bool(off_pitch and spot_share >= share and pass_frames >= int(min_frames)),
    }


def _guarded(job: Callable[[], Dict[str, Any]]) -> Callable[[], Any]:
    """A camera's retry that returns its failure instead of raising it, so one camera's failure does not cost the
    other camera its retry. Only ordinary errors: an interrupt or a lost job (BaseException) still stops the slice."""

    def run() -> Any:
        try:
            return job()
        except Exception as error:  # noqa: BLE001 - the first pass stands in for any failed retry
            return error

    return run


def retry_stuck_cameras(
    payloads: Mapping[str, Dict[str, Any]],
    start: int,
    end: int,
    base_config: BallTrackConfig,
    guard_for: Callable[[str, float], FieldOfPlayMask],
    retry_job: Callable[[str, BallTrackConfig], Callable[[], Dict[str, Any]]],
    run_jobs: Callable[[Sequence[Callable[[], Any]]], List[Any]],
    share: float = STUCK_SHARE,
    clock: Callable[[], float] | None = None,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """Judge each camera's first pass over the slice ``[start, end)`` and track the stuck ones again.

    ``guard_for(camera, margin_m)`` gives the camera's on-pitch mask; ``retry_job(camera, config)`` a callable that
    runs the camera's ball pass with ``config``; ``run_jobs`` runs callables (both cameras at once or in turn) and
    returns their results in order. Returns the payload to keep per camera (the first pass unless a retry is kept)
    and the record of what was decided."""
    import time

    clock = clock or time.time
    config = still_lock_config(base_config)
    report: Dict[str, Any] = {
        "version": REPORT_VERSION,
        "share": float(share),
        "settings": dict(STILL_LOCK_SETTINGS),
        "cameras": {},
    }
    kept = dict(payloads)
    if config is None:
        report["skipped"] = (
            "static spots are off" if not base_config.static_spot_memory_enabled else "the still-lock rule is on"
        )
        return kept, report

    margin_m = float(config.static_spot_still_off_pitch_m)
    min_frames = int(config.static_spot_min_frames)
    guards = {camera: guard_for(camera, margin_m) for camera in payloads}
    stuck: List[str] = []
    for camera, payload in payloads.items():
        first = judge_camera(payload, start, end, guards[camera], min_frames, share)
        report["cameras"][camera] = {"first_pass": first, "retried": False, "kept": "first_pass"}
        if first["stuck"]:
            stuck.append(camera)
    if not stuck:
        return kept, report

    t0 = clock()
    results = run_jobs([_guarded(retry_job(camera, config)) for camera in stuck])
    report["retry_s"] = round(clock() - t0, 1)
    for camera, result in zip(stuck, results):
        entry = report["cameras"][camera]
        entry["retried"] = True
        if isinstance(result, BaseException):
            entry["error"] = "".join(traceback.format_exception_only(type(result), result)).strip()
            continue
        retry = judge_camera(result, start, end, guards[camera], min_frames, share)
        entry["retry"] = retry
        if not retry["stuck"]:
            entry["kept"] = "retry"
            kept[camera] = result
    return kept, report


def summarize(reports: Sequence[Optional[Mapping[str, Any]]], cameras: Sequence[str]) -> Dict[str, Any] | None:
    """Per camera across a match's chunks: how many slices were stuck, retried, kept the retry, failed."""
    reports = [r for r in reports if r]
    if not reports:
        return None
    out: Dict[str, Any] = {}
    for camera in cameras:
        entries = [r.get("cameras", {}).get(camera) for r in reports]
        entries = [e for e in entries if e]
        out[camera] = {
            "slices_judged": len(entries),
            "slices_stuck": sum(1 for e in entries if e["first_pass"]["stuck"]),
            "retries_kept": sum(1 for e in entries if e.get("kept") == "retry"),
            "retries_failed": sum(1 for e in entries if e.get("error")),
            "retries_still_stuck": sum(1 for e in entries if (e.get("retry") or {}).get("stuck")),
        }
    out["chunks_skipped"] = sum(1 for r in reports if r.get("skipped"))
    out["chunks_failed"] = sum(1 for r in reports if r.get("error"))
    return out
