"""Training samples for the ball proposer (BALL_PROPOSER_2026_11.md).

Each sample is a crop of seven consecutive working-size frames (t-6 .. t, so a training step can pick
frame steps 1-3, i.e. 30, 15 or 10 fps) saved as one JPEG strip, with the ball's centre in the crop or
none. Labels come from three places:

- ``human``: the hand-labelled full frames of ``ball_detector_diverse_mining_v1`` (the frames behind
  the RF-DETR fine-tune's diverse crops), with their ``no_ball`` frames as negatives;
- ``gt``: a ball GT pack's labels (``serve_ball_track_v2_gt_labeler``): boxed frames as balls,
  ``out_of_frame`` frames as negatives (occluded and unboxed frames are skipped);
- ``pseudo``: the production tracker's confident detections on a ball timeline (``ball_left.json`` of a
  live slice, ``ball_tracks_left.json`` of a run): a detection, not a prediction, scoring at least
  ``min_score``, on a track that is seen for ``min_track_frames`` frames and moves at least
  ``min_track_travel_px``, with a detection of the same track next to it in time;
- ``static``: the tracker's learned static spots (spare balls, bags) as crops without a ball.

``exclude`` windows (source frames) keep the paired benchmark's clips out of training.

  python -m product_pipeline.research.ball_proposer_data build --spec spec.json --out DIR
  python -m product_pipeline.research.ball_proposer_data locate --clip CLIP.mp4 --source MATCH.mp4
"""

from __future__ import annotations

import argparse
import bisect
import json
import random
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from ..ball_proposer import to_working, working_size

HISTORY = 7  # frames per sample: t-6 .. t
CROP = 384  # working pixels
NEG_MIN_DIST = 96  # a negative crop keeps the labelled ball at least this far (working px) outside it


@dataclass
class Sample:
    frame: int
    ball_xy: Optional[Tuple[float, float]]  # source pixels, None for a crop without a ball
    kind: str  # human / pseudo / human_neg / pseudo_neg / static
    size_px: float = 0.0  # labelled box side (source px), 0 when unknown
    anchor_xy: Optional[Tuple[float, float]] = None  # where a ball-free crop should sit (static spot)
    avoid_xy: Optional[Tuple[float, float]] = None  # the frame's ball, which a ball-free crop must leave out


@dataclass
class VideoJob:
    video: str
    group: str  # match id: dev/train splits and reports are by group
    samples: List[Sample] = field(default_factory=list)


def in_windows(frame: int, windows: Sequence[Sequence[int]]) -> bool:
    return any(int(a) <= frame < int(b) for a, b in windows)


def pseudo_labels(
    frames: Sequence[Dict[str, Any]],
    min_score: float = 0.45,
    min_track_frames: int = 15,
    min_track_travel_px: float = 30.0,
    neighbour_px: float = 60.0,
) -> Dict[int, Tuple[float, float, float]]:
    """Confident tracker detections: frame -> (cx, cy, box side) in source pixels."""
    by_track: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for f in frames:
        if f.get("ball_detected") and f.get("source") == "detection" and f.get("center_px") is not None:
            by_track[int(f.get("track_id", -1))].append(f)
    out: Dict[int, Tuple[float, float, float]] = {}
    for dets in by_track.values():
        if len(dets) < min_track_frames:
            continue
        xy = np.array([d["center_px"] for d in dets], dtype=np.float32)
        travel = float(np.linalg.norm(xy - np.median(xy, axis=0), axis=1).max())
        if travel < min_track_travel_px:
            continue
        at = {int(d["frame_index"]): d for d in dets}
        for frame, d in at.items():
            if float(d.get("score", 0.0)) < min_score:
                continue
            c = np.asarray(d["center_px"], dtype=np.float32)
            near = [at[n] for n in (frame - 1, frame + 1) if n in at]
            if not any(np.linalg.norm(np.asarray(n["center_px"]) - c) <= neighbour_px for n in near):
                continue
            box = d.get("bbox_xyxy") or [c[0] - 5, c[1] - 5, c[0] + 5, c[1] + 5]
            side = 0.5 * ((box[2] - box[0]) + (box[3] - box[1]))
            out[frame] = (float(c[0]), float(c[1]), float(side))
    return out


def _crop_origin(
    rng: random.Random, size: Tuple[int, int], ball: Optional[Tuple[float, float]], avoid: Optional[Tuple[float, float]]
) -> Optional[Tuple[int, int]]:
    w, h = size
    cw, ch = min(CROP, w), min(CROP, h)
    if ball is not None:  # the ball anywhere in the crop but its outer 16 px
        x0 = rng.uniform(max(0, ball[0] - cw + 16), min(w - cw, ball[0] - 16))
        y0 = rng.uniform(max(0, ball[1] - ch + 16), min(h - ch, ball[1] - 16))
        # a ball within 16 px of the frame's edge leaves an empty range: keep the crop inside the frame
        return int(round(min(max(0, x0), w - cw))), int(round(min(max(0, y0), h - ch)))
    for _ in range(50):
        x0, y0 = rng.randint(0, w - cw), rng.randint(0, h - ch)
        if avoid is None:
            return x0, y0
        ax, ay = avoid
        dx = max(x0 - ax, 0, ax - (x0 + cw))
        dy = max(y0 - ay, 0, ay - (y0 + ch))
        if max(dx, dy) >= NEG_MIN_DIST:
            return x0, y0
    return None


def extract_job(job: VideoJob, out_dir: Path, seed: int = 0) -> List[Dict[str, Any]]:
    """Decode the video front to back (seeking over long gaps) and write each sample's 7-frame strip."""
    rng = random.Random(f"{seed}:{job.video}")
    cap = cv2.VideoCapture(job.video)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {job.video}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ww, wh, scale = working_size(width, height)
    sx = sy = scale
    wanted: Dict[int, List[Tuple[int, Sample]]] = defaultdict(list)
    for i, s in enumerate(job.samples):
        wanted[s.frame].append((i, s))
    need = set()
    for f in wanted:
        need.update(range(f - HISTORY + 1, f + 1))
    last = max(wanted) if wanted else -1
    need_sorted = sorted(need)
    history: Dict[int, np.ndarray] = {}
    rows: List[Dict[str, Any]] = []
    stem = Path(job.video).stem
    frame = 0
    while frame <= last:
        if frame not in need:  # seek over long gaps (frame-exact on these recordings, checked 2026-10-30)
            at = bisect.bisect_right(need_sorted, frame)
            if at == len(need_sorted):
                break
            ahead = need_sorted[at]
            if ahead - frame > 60:
                cap.set(cv2.CAP_PROP_POS_FRAMES, ahead)
                frame = ahead
                history.clear()
        if frame in need:
            ok, img = cap.read()
            if not ok:
                break
            history[frame] = to_working(img, (ww, wh))
            for old in [k for k in history if k <= frame - HISTORY]:
                del history[old]
        else:
            if not cap.grab():
                break
        for i, s in wanted.get(frame, []):
            if any(k not in history for k in range(frame - HISTORY + 1, frame + 1)):
                continue
            ball = (s.ball_xy[0] * sx, s.ball_xy[1] * sy) if s.ball_xy is not None else None
            if s.anchor_xy is not None:  # a static spot: centre the crop on it
                ax, ay = s.anchor_xy[0] * sx, s.anchor_xy[1] * sy
                origin = (
                    int(np.clip(ax - CROP / 2 + rng.uniform(-80, 80), 0, ww - CROP)),
                    int(np.clip(ay - CROP / 2 + rng.uniform(-80, 80), 0, wh - CROP)),
                )
            else:
                avoid = (s.avoid_xy[0] * sx, s.avoid_xy[1] * sy) if s.avoid_xy is not None else None
                origin = _crop_origin(rng, (ww, wh), ball, avoid)
            if origin is None:
                continue
            x0, y0 = origin
            strip = np.concatenate(
                [history[k][y0 : y0 + CROP, x0 : x0 + CROP] for k in range(frame - HISTORY + 1, frame + 1)], axis=0
            )
            name = f"{stem}_f{frame:07d}_{i:05d}.jpg"
            cv2.imwrite(str(out_dir / name), strip[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 93])
            rows.append(
                {
                    "file": name,
                    "group": job.group,
                    "video": job.video,
                    "frame": frame,
                    "kind": s.kind,
                    "ball_xy": [ball[0] - x0, ball[1] - y0] if ball is not None else None,
                    "ball_size": s.size_px * sx,
                    "origin": [x0, y0],
                    "scale": [sx, sy],
                }
            )
        frame += 1
    cap.release()
    return rows


def _jobs_from_spec(spec: Dict[str, Any], seed: int) -> List[VideoJob]:
    rng = random.Random(seed)
    jobs: List[VideoJob] = []
    for entry in spec["sources"]:
        job = VideoJob(video=entry["video"], group=entry["group"])
        exclude = entry.get("exclude", [])
        kind = entry["kind"]
        if kind == "human":
            labels = json.loads(Path(entry["labels"]).read_text())["labels"]
            for item in labels.values():
                if item["clip_id"] != entry["clip_id"] or in_windows(int(item["frame_index"]), exclude):
                    continue
                f = int(item["frame_index"])
                if f < HISTORY:
                    continue
                if item["status"] == "labeled":
                    b = item["bbox_xyxy"]
                    c = (0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3]))
                    side = 0.5 * ((b[2] - b[0]) + (b[3] - b[1]))
                    for _ in range(int(entry.get("repeat", 1))):  # several crops of each labelled frame
                        job.samples.append(Sample(f, c, "human", side))
                    job.samples.append(Sample(f, None, "human_neg", avoid_xy=c))
                elif item["status"] == "no_ball":
                    for _ in range(int(entry.get("negatives_per_no_ball", 2))):
                        job.samples.append(Sample(f, None, "human_neg"))
        elif kind == "gt":  # a ball GT pack's labels (serve_ball_track_v2_gt_labeler) on the entry's video
            for item in json.loads(Path(entry["gt_json"]).read_text())["frames"]:
                f = int(item["frame_index"])
                if f < HISTORY or in_windows(f, exclude):
                    continue
                b = item.get("bbox_xyxy")
                if b:
                    c = (0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3]))
                    side = 0.5 * ((b[2] - b[0]) + (b[3] - b[1]))
                    for _ in range(int(entry.get("repeat", 1))):
                        job.samples.append(Sample(f, c, "human", side))
                    job.samples.append(Sample(f, None, "human_neg", avoid_xy=c))
                elif item.get("visibility") == "out_of_frame":
                    for _ in range(int(entry.get("negatives_per_no_ball", 2))):
                        job.samples.append(Sample(f, None, "human_neg"))
        elif kind == "pseudo":
            data = json.loads(Path(entry["ball_json"]).read_text())
            first = int(entry.get("first_frame", 0))
            offset = int(entry.get("frame_offset", 0))  # source frame = timeline frame + offset
            frames = [f for f in data["frames"] if int(f["frame_index"]) >= first]
            labels = pseudo_labels(frames, **entry.get("filter", {}))
            keep = sorted(f for f in labels if not in_windows(f + offset, exclude) and f + offset >= HISTORY)
            stride = int(entry.get("stride", 6))
            keep = keep[rng.randrange(stride) :: stride] if keep else []
            for f in keep:
                cx, cy, side = labels[f]
                # small (far) balls are rare among confident detections: extra crops of them
                extra = int(entry.get("far_extra", 0)) if side < float(entry.get("far_side_px", 8.0)) else 0
                for _ in range(1 + extra):
                    job.samples.append(Sample(f + offset, (cx, cy), "pseudo", side))
                if rng.random() < float(entry.get("negative_share", 0.35)):
                    job.samples.append(Sample(f + offset, None, "pseudo_neg", avoid_xy=(cx, cy)))
            for spot in data.get("static_spots", []):
                lo, hi = int(spot["first_frame"]), int(spot["last_frame"])
                for _ in range(int(entry.get("static_samples_per_spot", 12))):
                    f = rng.randint(max(lo, first, HISTORY), max(lo, first, HISTORY, hi)) + offset
                    if in_windows(f, exclude):
                        continue
                    ball = labels.get(f - offset)
                    s = Sample(f, None, "static", anchor_xy=(float(spot["x_px"]), float(spot["y_px"])))
                    if ball is not None and np.hypot(ball[0] - spot["x_px"], ball[1] - spot["y_px"]) < 500:
                        continue  # the ball is near the spot: the crop could hold it
                    job.samples.append(s)
        else:
            raise ValueError(f"unknown source kind {kind!r}")
        if job.samples:
            jobs.append(job)
    # one decode per video: merge jobs on the same file
    merged: Dict[str, VideoJob] = {}
    for job in jobs:
        if job.video in merged:
            merged[job.video].samples.extend(job.samples)
        else:
            merged[job.video] = job
    return list(merged.values())


def _run(args: Tuple[VideoJob, Path, int]) -> List[Dict[str, Any]]:
    return extract_job(*args)


def build(args: argparse.Namespace) -> int:
    spec = json.loads(Path(args.spec).read_text())
    out = Path(args.out)
    (out / "strips").mkdir(parents=True, exist_ok=True)
    jobs = _jobs_from_spec(spec, args.seed)
    for job in jobs:
        print(json.dumps({"video": Path(job.video).name, "group": job.group, "samples": len(job.samples)}), flush=True)
    rows: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=int(args.workers)) as pool:
        for result in pool.map(_run, [(job, out / "strips", args.seed) for job in jobs]):
            rows.extend(result)
            print(json.dumps({"written": len(rows)}), flush=True)
    with (out / "samples.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    (out / "spec.json").write_text(json.dumps(spec, indent=1))
    counts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for row in rows:
        counts[row["group"]][row["kind"]] += 1
    (out / "summary.json").write_text(json.dumps({"samples": len(rows), "by_group": counts}, indent=1))
    print(json.dumps({"samples": len(rows)}))
    return 0


def _tiny_gray_frames(video: str) -> np.ndarray:
    """Every frame of a video as 64x36 grey, decoded by FFmpeg."""
    import subprocess

    cmd = ["ffmpeg", "-v", "error", "-i", video, "-vf", "scale=64:36,format=gray", "-f", "rawvideo", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, 36, 64).astype(np.float32)


def locate(args: argparse.Namespace) -> int:
    """Where a benchmark clip was cut from its source video: the source frame whose 64x36 grey copy is
    closest to the clip's first frame, checked at 400-frame steps (exclusion windows for build)."""
    clip = _tiny_gray_frames(args.clip)
    source = _tiny_gray_frames(args.source)
    first = ((source - clip[0]) ** 2).mean(axis=(1, 2))
    best = int(np.argmin(first))
    far = np.abs(np.arange(len(first)) - best) > 60
    checks = [
        round(float(((source[best + k] - clip[k]) ** 2).mean()), 2)
        for k in range(0, len(clip), 400)
        if best + k < len(source)
    ]
    out = {
        "clip": args.clip,
        "source": args.source,
        "clip_frames": len(clip),
        "start_frame": best,
        "mse_at_start": round(float(first[best]), 2),
        "next_best_mse_60_frames_away": round(float(first[far].min()), 2) if far.any() else None,
        "mse_every_400_frames": checks,
    }
    print(json.dumps(out))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--spec", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--workers", type=int, default=4)
    b.add_argument("--seed", type=int, default=0)
    loc = sub.add_parser("locate", help="find where a benchmark clip was cut from its source video")
    loc.add_argument("--clip", required=True)
    loc.add_argument("--source", required=True)
    args = parser.parse_args(argv)
    return build(args) if args.cmd == "build" else locate(args)


if __name__ == "__main__":
    raise SystemExit(main())
