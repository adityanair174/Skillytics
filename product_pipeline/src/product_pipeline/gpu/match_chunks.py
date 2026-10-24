"""Split a match into time chunks that run on separate GPUs, then stitch them back together.

One GPU is held back by per-frame tracking logic, not by its own speed (a 60-min match takes about
9 h on a T4; GPU_COMPUTE_PROFILE_2026_10_13.md), so a match finishes sooner on more GPUs, each
tracking a stretch of it:

  python -m product_pipeline.gpu.match_chunks chunk --chunk-index K --chunks N <run_game inputs> --output-dir chunks/chunk_K
  python -m product_pipeline.gpu.match_chunks merge --chunks-dir chunks --output-dir bundle
  python -m product_pipeline.run_game <run_game inputs> --reuse-detections-from bundle --output-dir game

A chunk runs player detection + tracking and ball tracking for both cameras over its stretch of
frames plus a warm-up before it, and with ReID identity the appearance features of its person boxes
(identity_features.py), so that each tracker reaches the chunk's first frame in the state
a whole-video run would be in; frames keep their index in the whole video. `merge` stitches the
chunks into a bundle that `run_game --reuse-detections-from` takes for the whole-match stages
(identity, statistics, renders):

- player tracks are linked across each boundary by the detections both chunks reported in the
  warm-up frames. Chunk boundaries fall on whole player batches, so those detections are identical,
  and ids are numbered as one run numbers them (left camera first, in order of first appearance);
- ball frames are joined, and positions on spots any chunk learned to be static are dropped across
  the whole match, as one run drops them after the fact.

Live slices (`slice`, from gpu/live_slices.py) are chunks whose frames are given rather than planned
from the whole video, run on files that hold only the recording's segments they need (the frame
each file starts at is passed in), while the match is still being recorded. `merge` takes them like
planned chunks, once they cover the match end to end.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from ..ball_track_manager_v2 import frames_on_static_spots
from ..ball_tracking import (
    default_product_ball_track_config_path,
    load_ball_track_config,
    load_static_spots,
    make_ball_detector,
    run_ball_tracking_single_camera,
)
from ..calibrate_field import load_field_spec, solve_field_calibration
from ..compute_profile import resolve_compute_profile
from ..parallel_cameras import run_cameras
from ..split_player_impure_tracklets import _make_featurizer
from ..video_frames import set_first_frame
from .identity_features import FeatureStore, compute_feature_store, person_boxes_by_frame

# Chunk boundaries fall on whole player batches (8 frames) and ball surveys (every 30 frames).
CHUNK_ALIGN_FRAMES = 120
# Longer than the player tracker keeps a lost track (90 frames), so every track a whole run could
# still continue at a boundary is already known to the next chunk.
PLAYER_WARMUP_FRAMES = 120
# Longer than the ball tracker's 30-s static-spot rule (900 frames) plus two surveys, so a spot a
# whole run already knows at a boundary is learned again before the next chunk's own frames.
BALL_WARMUP_FRAMES = 960
# Opt-in short ball warm-ups (BALL_WARMUP_SPOTS_2026_10.md). A tracker that starts knowing the static
# spots needs only BALL_SHORT_WARMUP_FRAMES tracked frames before the chunk's own. "survey" learns the
# spots first with the static-spot survey alone, every 30th frame of the BALL_SURVEY_WARMUP_FRAMES
# before those (the 30-s rule plus two surveys); "survey-global" also surveys with the global sweep's tiles,
# which see small objects the full-frame tiles miss; "seeded" is handed them (--ball-static-spots).
# "track", the default, tracks all BALL_WARMUP_FRAMES.
BALL_WARMUPS = ("track", "survey", "survey-global", "seeded")
BALL_SHORT_WARMUP_FRAMES = 120
BALL_SURVEY_WARMUP_FRAMES = 960
# Warm-up frames in which two chunks' tracks must share a detection to be stitched into one.
MIN_LINK_FRAMES = 3
# Each chunk's ball tracker numbers its tracks from 1; the merge moves chunk k's to k * this, so
# track numbers stay unique over the match.
BALL_TRACK_ID_STRIDE = 10_000_000
CAMERAS = ("left", "right")


@dataclass(frozen=True)
class Chunk:
    """Frames `start` to `end` (exclusive) of a match: the stretch one chunk reports."""

    index: int
    start: int
    end: int

    @property
    def player_from(self) -> int:
        return max(0, self.start - PLAYER_WARMUP_FRAMES)

    @property
    def ball_from(self) -> int:
        return max(0, self.start - BALL_WARMUP_FRAMES)


@dataclass(frozen=True)
class BallWarmUp:
    """How a chunk's or slice's ball tracker warms up (BALL_WARMUP_SPOTS_2026_10.md); the default is
    today's: track all BALL_WARMUP_FRAMES. `static_spots` is a JSON of static spots to hand the
    tracker (ball_tracking.load_static_spots), "{camera}" in the path standing for left or right.
    `pitch_guard_m` keeps the survey and the spots handed over to what lies more than that many metres
    off the pitch; `confirm_frames` keeps them provisional over the first tracked frames until the
    tracked rule confirms them (run_ball_tracking_single_camera's warm_up_* arguments)."""

    mode: str = "track"
    static_spots: Optional[Path] = None
    pitch_guard_m: Optional[float] = None
    confirm_frames: Optional[int] = None

    @property
    def is_default(self) -> bool:
        return (
            self.mode == "track"
            and self.static_spots is None
            and self.pitch_guard_m is None
            and not self.confirm_frames
        )


def ball_warm_up_frames(chunk: Chunk, warm_up: str = "track") -> Tuple[Optional[int], int]:
    """The first survey-only frame (None: no survey) and the first tracked frame of a chunk's ball warm-up."""
    if warm_up not in BALL_WARMUPS:
        raise ValueError(f"Unknown ball warm-up {warm_up!r}: use one of {', '.join(BALL_WARMUPS)}")
    if warm_up == "track":
        return None, chunk.ball_from
    track_from = max(0, chunk.start - BALL_SHORT_WARMUP_FRAMES)
    if warm_up in ("survey", "survey-global"):
        return max(0, track_from - BALL_SURVEY_WARMUP_FRAMES), track_from
    return None, track_from


def plan_chunks(frame_count: int, chunks: int) -> List[Chunk]:
    """Split frames 0..frame_count into at most `chunks` near-equal stretches on aligned boundaries."""
    if frame_count <= 0 or chunks <= 0:
        raise ValueError(f"Cannot split {frame_count} frames into {chunks} chunks")
    step = max(1, math.ceil(frame_count / chunks / CHUNK_ALIGN_FRAMES)) * CHUNK_ALIGN_FRAMES
    return [
        Chunk(index, start, min(start + step, frame_count)) for index, start in enumerate(range(0, frame_count, step))
    ]


def _frame_count(video: Path) -> int:
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {video}")
        return int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()


def _write_json(path: Path, payload: Any) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f)


def _settings_and_profile(args: argparse.Namespace):
    from .. import run_game

    settings = run_game._resolve_settings(args, run_game._load_yaml(args.config))
    run_game._validate_inputs(args, identity_config=settings["identity"])
    compute_profile = resolve_compute_profile(settings["compute_profile"])
    if getattr(args, "sequential_cameras", False):
        compute_profile = replace(compute_profile, parallel_cameras=False)
    return settings, compute_profile


def run_chunk(
    args: argparse.Namespace, chunk_index: int, chunks: int, warm_up: BallWarmUp = BallWarmUp()
) -> Dict[str, Any]:
    """Track one chunk of the match (both cameras) and write it to `args.output_dir`."""
    settings, compute_profile = _settings_and_profile(args)
    frame_count = max(_frame_count(args.left_video), _frame_count(args.right_video))
    plan = plan_chunks(frame_count, chunks)
    if not 0 <= chunk_index < len(plan):
        raise ValueError(f"Chunk {chunk_index} does not exist: {frame_count} frames make {len(plan)} chunks")
    chunk = plan[chunk_index]
    meta = {"chunk": asdict(chunk), "chunks": len(plan), "requested_chunks": int(chunks), "frame_count": frame_count}
    return _track_chunk(args, chunk, settings, compute_profile, meta, warm_up)


def run_live_slice(
    args: argparse.Namespace,
    chunk: Chunk,
    first_frames: Dict[str, int],
    final: bool = False,
    warm_up: BallWarmUp = BallWarmUp(),
) -> Dict[str, Any]:
    """Track one live slice: `chunk`'s frames, from files that start at `first_frames[camera]`."""
    if chunk.start % CHUNK_ALIGN_FRAMES:
        raise ValueError(f"A slice must start on a multiple of {CHUNK_ALIGN_FRAMES} frames, not {chunk.start}")
    survey_from, track_from = ball_warm_up_frames(chunk, warm_up.mode)
    first_needed = track_from if survey_from is None else survey_from
    for video, camera in ((args.left_video, "left"), (args.right_video, "right")):
        if int(first_frames[camera]) > first_needed:
            raise ValueError(f"The {camera} file starts at frame {first_frames[camera]}, after {chunk.ball_from}")
        set_first_frame(video, int(first_frames[camera]))
    settings, compute_profile = _settings_and_profile(args)
    meta = {"chunk": asdict(chunk), "plan": "live", "final": bool(final), "first_frames": dict(first_frames)}
    return _track_chunk(args, chunk, settings, compute_profile, meta, warm_up)


def _track_chunk(
    args: argparse.Namespace,
    chunk: Chunk,
    settings: Dict[str, Any],
    compute_profile,
    meta: Dict[str, Any],
    warm_up: BallWarmUp = BallWarmUp(),
) -> Dict[str, Any]:
    from .. import run_game

    args.output_dir.mkdir(parents=True, exist_ok=True)
    videos = [(args.left_video, "left"), (args.right_video, "right")]
    timings: Dict[str, float] = {}

    t0 = time.time()
    detector = run_game.player_detector_for(settings, compute_profile)
    detections = detector.process_videos(
        videos, parallel=compute_profile.parallel_cameras, start_frame=chunk.player_from, end_frame=chunk.end
    )
    timings["detect_track"] = time.time() - t0
    for (_video, camera), payload in zip(videos, detections):
        _write_json(args.output_dir / f"detections_{camera}.json", payload)

    identity: Dict[str, Any] | None = None
    if str(getattr(args, "identity_mode", "geometry")) == "reid":
        # The identity stage's one pass over the video, done here: a feature for every tracked person
        # box this chunk reports (identity_features.py).
        t0 = time.time()
        cfg = settings["identity"]
        feature = str(cfg["split_feature"] if cfg["split_enabled"] else cfg["merge_feature"])
        featurizer = _make_featurizer(
            feature,
            cnn_backbone=str(cfg["cnn_backbone"]),
            num_threads=int(cfg["num_threads"]),
            device=compute_profile.featurizer_device,
        )
        stores = run_cameras(
            [
                partial(
                    compute_feature_store,
                    video,
                    person_boxes_by_frame(payload, chunk.start, chunk.end),
                    chunk.start,
                    chunk.end,
                    featurizer,
                    feature,
                )
                for (video, _camera), payload in zip(videos, detections)
            ],
            compute_profile.parallel_cameras,
        )
        for (_video, camera), store in zip(videos, stores):
            store.save(args.output_dir / f"identity_{camera}")
        timings["identity_features"] = time.time() - t0
        identity = {"feature": feature, "rows": {camera: len(store) for (_video, camera), store in zip(videos, stores)}}

    ball: Dict[str, Any] | None = None
    survey_from, ball_track_from = ball_warm_up_frames(chunk, warm_up.mode)
    if warm_up.mode == "seeded" and warm_up.static_spots is None:
        raise ValueError("The seeded ball warm-up needs static spots to start from (--ball-static-spots)")
    if getattr(args, "ball_weights", None):
        seeds = {
            camera: load_static_spots(Path(str(warm_up.static_spots).replace("{camera}", camera)), camera)
            for camera in CAMERAS
            if warm_up.static_spots is not None
        }
        t0 = time.time()
        field_spec = load_field_spec(args.field_spec)
        calibration = solve_field_calibration(args.calibration_points, args.field_spec)
        _projection_config, transforms = run_game.image_point_transforms_for(args)
        config = load_ball_track_config(getattr(args, "ball_config", None) or default_product_ball_track_config_path())
        model_name = str(getattr(args, "ball_model_name", "rfdetr-base"))
        shared = (
            make_ball_detector(model_name, args.ball_weights, compute_profile)
            if compute_profile.parallel_cameras
            else None
        )
        tracks = run_cameras(
            [
                partial(
                    run_ball_tracking_single_camera,
                    video_path=video,
                    camera_id=camera,
                    weights_path=args.ball_weights,
                    model_name=model_name,
                    homography_img_to_field=np.asarray(
                        calibration[f"{camera}_camera"]["homography_img_to_field"], dtype=np.float64
                    ),
                    field_spec=field_spec,
                    config=config,
                    image_point_transform=transforms.get(f"{camera}_camera"),
                    compute_profile=compute_profile,
                    detector=shared,
                    start_frame=ball_track_from,
                    end_frame=chunk.end,
                    survey_from=survey_from,
                    seed_static_spots=seeds.get(camera),
                    survey_global_tiles=warm_up.mode == "survey-global",
                    warm_up_pitch_guard_m=warm_up.pitch_guard_m,
                    warm_up_confirm_frames=warm_up.confirm_frames,
                )
                for video, camera in videos
            ],
            compute_profile.parallel_cameras,
        )
        timings["ball_tracking"] = time.time() - t0
        for (_video, camera), payload in zip(videos, tracks):
            _write_json(args.output_dir / f"ball_{camera}.json", payload)
        ball = {
            "retroactive_drop": bool(config.static_spot_memory_enabled and config.static_spot_retroactive_drop),
            "static_spot_radius_px": float(config.static_spot_radius_px),
        }
        if not warm_up.is_default:
            ball["warm_up"] = {
                "mode": warm_up.mode,
                "survey_from": survey_from,
                "tracked_from": ball_track_from,
                "static_spots": None if warm_up.static_spots is None else str(warm_up.static_spots),
                **({"pitch_guard_m": float(warm_up.pitch_guard_m)} if warm_up.pitch_guard_m is not None else {}),
                **({"confirm_frames": int(warm_up.confirm_frames)} if warm_up.confirm_frames else {}),
            }

    meta = {
        **meta,
        "player_from": chunk.player_from,
        "ball_from": (ball_track_from if survey_from is None else survey_from) if ball is not None else None,
        "ball": ball,
        "identity": identity,
        "compute_profile": compute_profile.to_dict(),
        "timings_s": timings,
        "inputs": {"left_video": str(args.left_video), "right_video": str(args.right_video)},
    }
    _write_json(args.output_dir / "chunk.json", meta)
    return meta


def check_live_slices(chunks: Sequence[Chunk], finals: Sequence[bool]) -> None:
    """Live slices must cover the match from frame 0 to its end, in order, without gaps."""
    expected = 0
    for position, (chunk, final) in enumerate(zip(chunks, finals)):
        if chunk.index != position or chunk.start != expected or chunk.end <= chunk.start:
            raise ValueError(f"Live slice {chunk.index} ({chunk.start}-{chunk.end}) does not follow frame {expected}")
        if chunk.start % CHUNK_ALIGN_FRAMES:
            raise ValueError(
                f"Live slice {chunk.index} starts at {chunk.start}, not a multiple of {CHUNK_ALIGN_FRAMES}"
            )
        if final != (position == len(chunks) - 1):
            raise ValueError(f"Live slice {chunk.index} is {'marked' if final else 'not marked'} as the last one")
        expected = chunk.end


def _box_key(row: Dict[str, Any]) -> Tuple[Any, ...]:
    return (row.get("class_name"), tuple(float(v) for v in row["bbox_xyxy"]))


def stitch_player_tracks(
    payloads: Sequence[Dict[str, Any]], chunks: Sequence[Chunk]
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """One camera's chunk payloads -> one payload over the whole video, tracks linked across chunks.

    A track of chunk k continues the previous chunk's track whose detections it shares (same frame,
    same box) in at least MIN_LINK_FRAMES of chunk k's warm-up frames, pairs taken by most shared
    frames, one to one. Other tracks get new ids, numbered in order of first appearance as one
    whole-video run numbers them. Detections the tracker has not given an id (-1) keep it.
    """
    frames_out: List[Dict[str, Any]] = []
    boundaries: List[Dict[str, Any]] = []
    previous: Dict[int, List[Dict[str, Any]]] = {}
    next_id = 0
    for payload, chunk in zip(payloads, chunks):
        by_frame = {int(frame["frame_index"]): frame for frame in payload["frames"]}
        votes: Counter = Counter()
        for frame_index in range(chunk.player_from, chunk.start):
            earlier = {
                _box_key(row): row["local_track_id"]
                for row in previous.get(frame_index, [])
                if row["local_track_id"] != -1
            }
            for row in by_frame.get(frame_index, {"tracks": []})["tracks"]:
                if row["local_track_id"] != -1 and _box_key(row) in earlier:
                    votes[(row["local_track_id"], earlier[_box_key(row)])] += 1
        stitched: Dict[int, int] = {}
        continued = set()
        for (raw, earlier_id), shared in sorted(votes.items(), key=lambda item: (-item[1], item[0])):
            if shared >= MIN_LINK_FRAMES and raw not in stitched and earlier_id not in continued:
                stitched[raw] = earlier_id
                continued.add(earlier_id)
        linked = len(stitched)

        kept: List[Dict[str, Any]] = []
        for frame_index in range(chunk.start, chunk.end):
            frame = by_frame.get(frame_index)
            if frame is None:
                continue
            rows = []
            for row in frame["tracks"]:
                row = dict(row)
                raw = row["local_track_id"]
                if raw != -1:
                    if raw not in stitched:
                        stitched[raw] = next_id
                        next_id += 1
                    row["local_track_id"] = stitched[raw]
                rows.append(row)
            kept.append({**frame, "tracks": rows})
        frames_out.extend(kept)
        previous = {int(frame["frame_index"]): frame["tracks"] for frame in kept}
        if chunk.index > 0:
            boundaries.append({"frame": chunk.start, "linked_tracks": linked, "new_tracks": len(stitched) - linked})

    stitched_payload = {**payloads[0], "frames": frames_out}
    return stitched_payload, boundaries


def _renumber_after(payload: Dict[str, Any], first_id: int) -> int:
    """Shift a camera's stitched ids (0..n-1) to start at `first_id`; returns the next free id."""
    ids = {row["local_track_id"] for frame in payload["frames"] for row in frame["tracks"]} - {-1}
    for frame in payload["frames"]:
        for row in frame["tracks"]:
            if row["local_track_id"] != -1:
                row["local_track_id"] += first_id
    return first_id + (max(ids) + 1 if ids else 0)


def join_ball_tracks(
    payloads: Sequence[Dict[str, Any]], chunks: Sequence[Chunk], ball: Dict[str, Any] | None
) -> Tuple[Dict[str, Any], int]:
    """One camera's chunk ball tracks -> one track over the whole video; returns it and the frames
    dropped for sitting on a spot some chunk learned to be static."""
    frames: List[Dict[str, Any]] = []
    for payload, chunk in zip(payloads, chunks):
        for frame in payload["frames"]:
            if chunk.start <= int(frame["frame_index"]) < chunk.end:
                if chunk.index and int(frame.get("track_id", -1)) >= 0:
                    frame = {**frame, "track_id": int(frame["track_id"]) + chunk.index * BALL_TRACK_ID_STRIDE}
                frames.append(frame)
    spots = [
        {**spot, "chunk": chunk.index}
        for payload, chunk in zip(payloads, chunks)
        for spot in payload.get("static_spots", [])
    ]
    dropped: List[int] = []
    if ball and ball.get("retroactive_drop") and spots:
        first = int(frames[0]["frame_index"]) if frames else 0
        centres = {int(f["frame_index"]): tuple(f["center_px"]) for f in frames if f.get("ball_detected")}
        lifetimes = [
            {"x": s["x_px"], "y": s["y_px"], "first": s["first_frame"], "last": s["last_frame"]} for s in spots
        ]
        dropped = frames_on_static_spots(centres, lifetimes, float(ball["static_spot_radius_px"]))
        for index in dropped:
            frame = frames[index - first]
            frames[index - first] = {
                "frame_index": index,
                "camera_id": frame["camera_id"],
                "ball_detected": False,
                "dropped_on_static_spot_px": frame["center_px"],
            }
    stats: Dict[str, float] = {}
    for payload in payloads:
        for key, value in (payload.get("stats") or {}).items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                stats[key] = stats.get(key, 0) + value
    joined = {
        "camera_id": payloads[0]["camera_id"],
        "fps": payloads[0]["fps"],
        "total_frames": len(frames),
        "frames": frames,
        "stats": {**stats, "counted_over": "every chunk's frames, warm-ups included"},
        "field_of_play": payloads[0].get("field_of_play"),
        "static_spots": spots,
    }
    return joined, len(dropped)


def merge_chunks(chunks_dir: Path, output_dir: Path) -> Dict[str, Any]:
    """Stitch `chunks_dir/chunk_*` into a bundle for `run_game --reuse-detections-from`."""
    chunk_dirs = sorted(chunks_dir.glob("chunk_*"), key=lambda path: int(path.name.split("_")[-1]))
    metas = [json.loads((path / "chunk.json").read_text(encoding="utf-8")) for path in chunk_dirs]
    if not metas:
        raise FileNotFoundError(f"No chunk_* results in {chunks_dir}")
    chunks = [Chunk(**meta["chunk"]) for meta in metas]
    live = metas[0].get("plan") == "live"
    if live:
        check_live_slices(chunks, [bool(meta.get("final")) for meta in metas])
        frame_count = chunks[-1].end
    else:
        plan = plan_chunks(int(metas[0]["frame_count"]), int(metas[0]["requested_chunks"]))
        if chunks != plan:
            raise ValueError(f"{chunks_dir} holds chunks {[c.index for c in chunks]}, but the plan has {len(plan)}")
        frame_count = int(metas[0]["frame_count"])
    output_dir.mkdir(parents=True, exist_ok=True)

    report: Dict[str, Any] = {
        "frame_count": frame_count,
        "plan": "live" if live else "even",
        "chunks": [asdict(chunk) for chunk in chunks],
        "warmup_frames": {"player": PLAYER_WARMUP_FRAMES, "ball": BALL_WARMUP_FRAMES},
        "chunk_timings_s": [meta["timings_s"] for meta in metas],
        "players": {},
        "ball": {},
        "identity": {},
    }
    next_id = 0
    for camera in CAMERAS:
        payloads = [json.loads((path / f"detections_{camera}.json").read_text(encoding="utf-8")) for path in chunk_dirs]
        stitched, boundaries = stitch_player_tracks(payloads, chunks)
        if live:  # chunk 0's file held only the first slice's segments
            stitched["video_meta"] = {**stitched.get("video_meta", {}), "num_frames": len(stitched["frames"])}
        next_id = _renumber_after(stitched, next_id)
        _write_json(output_dir / f"detections_{camera}_tracks.json", stitched)
        report["players"][camera] = {"boundaries": boundaries}

    ball = metas[0].get("ball")
    if ball is not None:
        for camera in CAMERAS:
            payloads = [json.loads((path / f"ball_{camera}.json").read_text(encoding="utf-8")) for path in chunk_dirs]
            joined, dropped = join_ball_tracks(payloads, chunks, ball)
            _write_json(output_dir / f"ball_tracks_{camera}_raw.json", joined)
            report["ball"][camera] = {
                "detected_frames": sum(1 for f in joined["frames"] if f.get("ball_detected")),
                "dropped_on_static_spots_across_chunks": dropped,
            }
    if metas[0].get("identity") is not None:
        for camera in CAMERAS:
            store = FeatureStore.concatenate([FeatureStore.load(path / f"identity_{camera}") for path in chunk_dirs])
            store.save(output_dir / f"identity_{camera}")
            report["identity"][camera] = {"feature": store.feature, "rows": len(store)}
    _write_json(output_dir / "match_chunks.json", report)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    from .. import run_game

    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("chunk", "slice", "merge"):
        print(__doc__)
        return 2
    command, rest = argv[0], argv[1:]
    if command == "slice":
        own = argparse.ArgumentParser(prog="match_chunks slice", description="Track one live slice of a match.")
        own.add_argument("--slice-index", type=int, required=True)
        own.add_argument("--start-frame", type=int, required=True)
        own.add_argument("--end-frame", type=int, required=True)
        own.add_argument("--final", action="store_true", help="The last slice of the match.")
        own.add_argument("--left-first-frame", type=int, default=0, help="Frame of the match the left file starts at.")
        own.add_argument(
            "--right-first-frame", type=int, default=0, help="Frame of the match the right file starts at."
        )
        slice_args, game_argv = own.parse_known_args(rest)
        meta = run_live_slice(
            run_game.build_parser().parse_args(game_argv),
            Chunk(slice_args.slice_index, slice_args.start_frame, slice_args.end_frame),
            {"left": slice_args.left_first_frame, "right": slice_args.right_first_frame},
            final=slice_args.final,
        )
        print(json.dumps({key: meta[key] for key in ("chunk", "final", "timings_s")}))
        return 0
    if command == "chunk":
        own = argparse.ArgumentParser(prog="match_chunks chunk", description="Track one chunk of a match.")
        own.add_argument("--chunk-index", type=int, required=True)
        own.add_argument("--chunks", type=int, required=True, help="How many chunks the match is split into.")
        own.add_argument(
            "--ball-warm-up",
            choices=BALL_WARMUPS,
            default="track",
            help=(
                f"track (default): track the {BALL_WARMUP_FRAMES} frames before the chunk. survey: survey "
                f"{BALL_SURVEY_WARMUP_FRAMES} frames for static spots, then track {BALL_SHORT_WARMUP_FRAMES} "
                "(survey-global: survey with the global sweep's tiles as well). "
                f"seeded: track {BALL_SHORT_WARMUP_FRAMES}, knowing the spots in --ball-static-spots. Opt-in trial."
            ),
        )
        own.add_argument(
            "--ball-static-spots",
            type=Path,
            default=None,
            help='JSON of static spots to hand the ball tracker; "{camera}" in the path stands for left or right.',
        )
        own.add_argument(
            "--ball-warm-up-pitch-guard-m",
            type=float,
            default=None,
            help=(
                "With survey, survey-global or seeded: learn or take only static spots more than this many "
                "metres off the pitch (e.g. 0.5), so a ball resting on it for a kick-off is not hidden. Opt-in trial."
            ),
        )
        own.add_argument(
            "--ball-warm-up-confirm-frames",
            type=int,
            default=None,
            help=(
                "With survey, survey-global or seeded: the spots learned or handed over are only watched over "
                "this many tracked frames (e.g. 120), released if their sightings wander past the static-spot "
                "rule's 6 px and confirmed if not. Opt-in trial."
            ),
        )
        chunk_args, game_argv = own.parse_known_args(rest)
        meta = run_chunk(
            run_game.build_parser().parse_args(game_argv),
            chunk_args.chunk_index,
            chunk_args.chunks,
            BallWarmUp(
                mode=chunk_args.ball_warm_up,
                static_spots=chunk_args.ball_static_spots,
                pitch_guard_m=chunk_args.ball_warm_up_pitch_guard_m,
                confirm_frames=chunk_args.ball_warm_up_confirm_frames,
            ),
        )
        print(json.dumps({key: meta[key] for key in ("chunk", "chunks", "timings_s")}))
        return 0
    merge = argparse.ArgumentParser(prog="match_chunks merge", description="Stitch chunk results into a bundle.")
    merge.add_argument("--chunks-dir", type=Path, required=True)
    merge.add_argument("--output-dir", type=Path, required=True)
    merge_args = merge.parse_args(rest)
    report = merge_chunks(merge_args.chunks_dir, merge_args.output_dir)
    print(json.dumps({key: report[key] for key in ("players", "ball")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
