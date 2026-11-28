"""Research after the still-lock fix failed the benchmark of record (29 Nov 2026): what the failure means and
whether a camera can be re-tracked only where it is stuck. Everything is read from files of earlier runs (no GPU):

- the benchmark of record run (``ab_still_lock_split_2026_11_28``): false sightings per clip, how much of each clip
  the tracker spent on still objects, track lengths, and a short-chain post-filter tried offline;
- the AWS runs of QF-1 and QF-2: per production slice (148 s), the share of a camera's frames on one spot;
- the Colab window test (T4): the same share with today's settings and with the fix, and the run times;
- ``short_chain_touch_test.json`` (``short_chain_touch_test.py``): the labelled touch windows with and without a
  short-chain filter.

    PYTHONPATH=product_pipeline/src .vision/bin/python \
      evidence/benchmarks/stuck-camera-research-2026-11-29/build_summary.py
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

from product_pipeline.ball_static_object_filter import top_spot

DATA = Path("/Users/adityanair/Dev/skillytics")
BENCH = DATA / "data_output/ball_track_v2_runs/ab_still_lock_split_2026_11_28"
LABELS = DATA / "data_output/ball_track_v2_gt/paired_benchmark_v2/gt_labels"
WINDOWS = DATA / "data_output/ball_track_v2_gt/still_lock_test_colab/results_split_2026_11_28/combined"
TOUCH_TEST = DATA / "output/ball_events_evidence_2026_11_29/short_chain_touch_test.json"
OUT = Path(__file__).with_name("summary.json")
CLIPS = [
    "anchor_jan19_cam0",
    "anchor_jan19_cam1",
    "jan19_g2_cam0",
    "jan19_g2_cam1",
    "night_cam0",
    "night_cam1",
    "prokick_game1_cam0",
    "prokick_game1_cam1",
    "qf1_cam0",
    "qf1_cam1",
]
SLICE_FRAMES = 4440  # gpu/match_chunks.py
TOUCH_WINDOWS = {
    "qf1_touches_v1:w1": "QF-1 03:00",
    "qf1_touches_v1:w2": "QF-1 16:00",
    "qf2_touches_v3:w1": "QF-2 00:00",
    "qf2_touches_v1:w1": "QF-2 05:00",
    "qf2_touches_v2:w1": "QF-2 15:00",
}


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def detections(side: str, clip: str, post: bool = True) -> Tuple[Dict[int, Dict[str, Any]], int]:
    coco = _load(BENCH / side / clip / f"detections_coco_{side}{'.post' if post else ''}.json")
    frame_of = {image["id"]: int(image["frame_index"]) for image in coco["images"]}
    return {frame_of[a["image_id"]]: a for a in coco["annotations"]}, len(coco["images"])


def labels(clip: str) -> Dict[int, Dict[str, Any]]:
    return {int(row["frame_index"]): row for row in _load(LABELS / f"{clip}.gt.json")["frames"]}


def centre(annotation: Dict[str, Any]) -> Tuple[float, float]:
    x, y, w, h = annotation["bbox"]
    return (x + w / 2.0, y + h / 2.0)


def iou(box: List[float], truth: List[float]) -> float:
    x, y, w, h = box
    inter = max(0.0, min(x + w, truth[2]) - max(x, truth[0])) * max(0.0, min(y + h, truth[3]) - max(y, truth[1]))
    union = w * h + (truth[2] - truth[0]) * (truth[3] - truth[1]) - inter
    return inter / union if union else 0.0


def chains(post: Dict[int, Dict[str, Any]], gap: int = 5, speed: float = 60.0) -> List[List[int]]:
    """Sightings in time order; a new chain starts after more than ``gap`` frames or ``speed`` px a frame."""
    out: List[List[int]] = []
    current: List[int] = []
    previous = None
    for frame in sorted(post):
        here = centre(post[frame])
        if previous is not None:
            far = math.dist(here, previous[1]) > speed * (frame - previous[0])
            if frame - previous[0] > gap or far:
                out.append(current)
                current = []
        current.append(frame)
        previous = (frame, here)
    if current:
        out.append(current)
    return out


def score(post: Dict[int, Dict[str, Any]], kept: set, truth: Dict[int, Dict[str, Any]]) -> Dict[str, int]:
    out = {"visible": 0, "hits": 0, "iou_0_25": 0, "centre_2_widths": 0, "not_visible": 0, "false_sightings": 0}
    for frame, row in truth.items():
        if row.get("visibility") == "visible":
            out["visible"] += 1
            if frame in kept:
                out["hits"] += 1
                box = row.get("bbox_xyxy")
                if box:
                    out["iou_0_25"] += iou(post[frame]["bbox"], box) >= 0.25
                    middle = ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)
                    width = max(1.0, box[2] - box[0])
                    out["centre_2_widths"] += math.dist(centre(post[frame]), middle) <= 2 * width
        elif row.get("visibility") in ("occluded", "out_of_frame"):
            out["not_visible"] += 1
            out["false_sightings"] += frame in kept
    return out


def benchmark() -> Dict[str, Any]:
    per_clip: Dict[str, Any] = {}
    lengths: Dict[str, List[int]] = defaultdict(lambda: [0, 0, 0, 0])  # tracks, frames, iou hits, false sightings
    filters: Dict[str, Dict[str, Dict[str, int]]] = {}
    for clip in CLIPS:
        truth = labels(clip)
        per_clip[clip] = {}
        for side in ("baseline", "candidate"):
            raw, frames = detections(side, clip, post=False)
            post, _ = detections(side, clip)
            s = score(post, set(post), truth)
            per_clip[clip][side] = {
                "raw_ball_frames": len(raw),
                "removed_by_post_filter_pct_of_clip": round(100 * (len(raw) - len(post)) / frames, 1),
                "false_sighting_rate_pct": round(100 * s["false_sightings"] / max(1, s["not_visible"]), 1),
                **s,
            }
            for n_min in (1, 5, 10, 15):
                kept = {f for chain in chains(post) if len(chain) >= n_min for f in chain}
                total = filters.setdefault(f"min_{n_min}_frames", {}).setdefault(
                    side, {"hits": 0, "iou_0_25": 0, "centre_2_widths": 0, "false_sightings": 0}
                )
                filtered = score(post, kept, truth)
                for key in total:
                    total[key] += filtered[key]
            if side == "baseline":
                by_track: Dict[Any, List[int]] = defaultdict(list)
                for frame, annotation in post.items():
                    by_track[annotation["track_id"]].append(frame)
                for track_frames in by_track.values():
                    bucket = "under_15_frames" if len(track_frames) < 15 else "15_frames_or_more"
                    kept_score = score(post, set(track_frames), truth)
                    lengths[bucket][0] += 1
                    lengths[bucket][1] += len(track_frames)
                    lengths[bucket][2] += kept_score["iou_0_25"]
                    lengths[bucket][3] += kept_score["false_sightings"]
    # The Pro Kick clip's last stretch: the ball is out of this camera's view from frame 1260 to 1330 (labels).
    last = {}
    for side in ("baseline", "candidate"):
        raw, _ = detections(side, "prokick_game1_cam0", post=False)
        post, _ = detections(side, "prokick_game1_cam0")
        window = [f for f in range(1260, 1331)]
        on_object = [f for f in window if f in raw and math.dist(centre(raw[f]), (879.0, 201.0)) <= 16]
        last[side] = {
            "frames": len(window),
            "raw_on_the_still_object": len(on_object),
            "kept_sightings": sum(1 for f in window if f in post),
        }
    return {
        "per_clip": per_clip,
        "baseline_tracks_by_length": {
            k: dict(zip(("tracks", "frames", "iou_0_25_hits", "false_sightings"), v)) for k, v in lengths.items()
        },
        "short_chain_filter_totals": filters,
        "prokick_game1_cam0_frames_1260_1330": last,
    }


def points(frames: List[Dict[str, Any]], first: int, last: int) -> List[Tuple[float, float, int]]:
    out = []
    for i, frame in enumerate(frames):
        centre_px = frame.get("raw_center_px") or frame.get("center_px")
        index = int(frame.get("frame_index", i))
        if frame.get("ball_detected") and centre_px and first <= index < last:
            out.append((float(centre_px[0]), float(centre_px[1]), index))
    return out


def slices() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for run in ("qf1_heldout_validated", "qf2_auto_teams"):
        for camera in ("left", "right"):
            frames = _load(DATA / "output/aws_pilot" / run / f"ball_tracks_{camera}_raw.json")["frames"]
            shares = []
            for start in range(0, len(frames), SLICE_FRAMES):
                length = min(SLICE_FRAMES, len(frames) - start)
                spot = top_spot(points(frames, start, start + SLICE_FRAMES))
                shares.append(round(100 * spot["frames"] / length))
            out[f"{run}:{camera}"] = {"top_spot_share_pct_per_slice": shares, "max": max(shares), "min": min(shares)}
    return out


def windows() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for path in sorted((WINDOWS / "base").glob("*.json")):
        row = {}
        for label in ("base", "split"):
            track = _load(WINDOWS / label / path.name)
            start = int(track["test"]["window_start"])
            spot = top_spot(points(track["frames"], start, start + 9000))
            row[label] = {
                "top_spot_share_pct": round(100 * spot["frames"] / 9000, 1),
                "t4_wall_s": track["test"].get("wall_s"),
                "frames_run": len(track["frames"]),
            }
        out[path.stem] = row
    return out


def touches() -> Dict[str, Any]:
    test = _load(TOUCH_TEST)
    out: Dict[str, Any] = {}
    for variant, entry in test.items():
        scored = entry["windows"]
        labelled = sum(scored[w]["labelled"] for w in TOUCH_WINDOWS)
        run = sum(scored[w]["run"] for w in TOUCH_WINDOWS)
        errors = {
            f"{name} {team}": round(100 * scored[w]["teams"][team]["touch_count_error"], 1)
            for w, name in TOUCH_WINDOWS.items()
            for team in ("A", "B")
        }
        out[variant] = {
            "found_pct": round(
                100 * sum(scored[w]["found"] * scored[w]["labelled"] for w in TOUCH_WINDOWS) / labelled, 1
            ),
            "real_pct": round(100 * sum(scored[w]["real"] * scored[w]["run"] for w in TOUCH_WINDOWS) / run, 1),
            "team_touch_count_error_pct": errors,
            "team_windows_within_20_pct": sum(abs(v) <= 20 for v in errors.values()),
            "fused_ball_frames_in_windows": sum(entry["bundle"][f"{w}:fused_ball_frames"] for w in TOUCH_WINDOWS),
        }
    return out


def main() -> int:
    summary = {
        "date": "2026-11-29",
        "what": __doc__.split("\n\n")[0],
        "benchmark_of_record": benchmark(),
        "aws_runs_per_148_s_slice": slices(),
        "colab_windows_5_min": windows(),
        "touch_windows": {
            "variants": "base/split = today's settings / the fix; nN = chains under N frames dropped (n0 = none)",
            "results": touches(),
        },
    }
    OUT.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("aws_runs_per_148_s_slice", "touch_windows")}, indent=1)[:3000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
