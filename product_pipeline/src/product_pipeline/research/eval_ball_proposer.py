"""Proposer recall on paired_benchmark_v2 (BALL_PROPOSER_2026_11.md).

Runs the proposer through each held-out clip frame by frame, as the tracker would, and on every
labelled frame records its top proposals. A labelled ball counts as proposed at k when its box centre
lies inside one of the top-k proposal crops: a broad-search tile (the production global grid's tile
size, about 267 x 233 px at 1080p) centred on the proposal and shifted inside the frame, which is the
crop the ball model would then search. Only GT-boxed frames have a position, so recall is on those;
on frames labelled out of frame the top score shows what the proposer fires on without a ball.

  python -m product_pipeline.research.eval_ball_proposer --weights W --out report.json [--clip C ...]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import cv2
import numpy as np

from ..ball_proposer import STRIDE, BallProposer, Proposal, peaks, to_working, working_size
from ..ball_track_manager_v2 import BallTrackConfig, BallTrackManagerV2
from .run_ball_track_v2 import load_ball_track_config

DATA = Path("/Users/adityanair/Dev/skillytics")
KS = (1, 2, 4, 8)
SEEK_GAP = 60  # frames; the proposer's history restarts after a seek, as after any jump
PRODUCTION_CONFIG = Path(
    "product_pipeline/configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.exit_gate.static_spots.field_of_play.json"
)


def tile_size(config: BallTrackConfig, width: int, height: int) -> Tuple[float, float]:
    """Width and height of one global-sweep tile for this frame size."""
    config = dataclasses.replace(config, field_of_play_filter_enabled=False)  # only the tile grid is needed
    manager = BallTrackManagerV2(detector=None, frame_width=width, frame_height=height, config=config)  # type: ignore[arg-type]
    x1, y1, x2, y2 = manager._build_tiles()[0][1]
    return float(x2 - x1), float(y2 - y1)


def crop_around(x: float, y: float, tw: float, th: float, width: int, height: int) -> Tuple[float, float, float, float]:
    """A tile of tw x th centred on (x, y), shifted to lie inside the frame."""
    x1 = min(max(0.0, x - tw / 2), width - tw)
    y1 = min(max(0.0, y - th / 2), height - th)
    return x1, y1, x1 + tw, y1 + th


def in_box(x: float, y: float, box: Sequence[float]) -> bool:
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]


class DiffProposer:
    """No-learning baseline: three-frame differencing (pixels that changed in both of the last two
    steps), at the proposer's working size and stride. Moving players score as high as the ball."""

    def __init__(self, frame_width: int, frame_height: int) -> None:
        width, height, self.scale = working_size(frame_width, frame_height)
        self.size = (width, height)
        self.frame_step = 1
        self.device = "cpu"
        self._frames: List[np.ndarray] = []
        self._index = None

    def push(self, frame_bgr: np.ndarray, frame_index: int) -> None:
        if self._index is not None and frame_index != self._index + 1:
            self._frames = []
        gray = cv2.cvtColor(np.ascontiguousarray(to_working(frame_bgr, self.size)), cv2.COLOR_RGB2GRAY)
        self._frames = (self._frames + [gray.astype(np.float32)])[-3:]
        self._index = frame_index

    def propose(self, top_k: int, min_score: float):
        if len(self._frames) < 3:
            return None
        a, b, c = self._frames
        motion = np.minimum(np.abs(c - b), np.abs(b - a)) / 255.0
        cells = cv2.resize(
            cv2.GaussianBlur(motion, (5, 5), 0),
            (self.size[0] // STRIDE, self.size[1] // STRIDE),
            interpolation=cv2.INTER_AREA,
        )
        separation = 120.0 * self.scale / STRIDE
        return [
            Proposal((x + 0.5) * STRIDE / self.scale, (y + 0.5) * STRIDE / self.scale, score)
            for x, y, score in peaks(cells, top_k, min_score, separation)
        ]


def evaluate_clip(
    proposer: BallProposer, video: Path, gt: Dict[str, Any], tile_wh: Tuple[float, float], max_k: int
) -> Dict[str, Any]:
    labels = {int(f["frame_index"]): f for f in gt["frames"]}
    last = max(labels)
    cap = cv2.VideoCapture(str(video))
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    rows: List[Dict[str, Any]] = []
    ms: List[float] = []
    frame = 0
    labelled = sorted(labels)
    while frame <= last:
        upcoming = next((f for f in labelled if f >= frame), last)
        if upcoming - frame > SEEK_GAP:  # a sparse label in a long video: seek to just before it
            frame = upcoming - 2 * proposer.frame_step
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, img = cap.read()
        if not ok:
            break
        proposer.push(img, frame)
        label = labels.get(frame)
        if label is not None:
            started = time.perf_counter()
            props = proposer.propose(max_k, 0.0) or []
            ms.append((time.perf_counter() - started) * 1000.0)
            row: Dict[str, Any] = {
                "frame": frame,
                "visibility": label.get("visibility"),
                "proposals": [[round(p.x_px, 1), round(p.y_px, 1), round(p.score, 4)] for p in props],
            }
            box = label.get("bbox_xyxy")
            if box:
                cx, cy = 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])
                side = 0.5 * ((box[2] - box[0]) + (box[3] - box[1]))
                row["ball_xy"] = [round(cx, 1), round(cy, 1)]
                row["ball_side_px"] = round(side, 1)
                row["first_hit_rank"] = next(
                    (
                        rank + 1
                        for rank, p in enumerate(props)
                        if in_box(cx, cy, crop_around(p.x_px, p.y_px, *tile_wh, width, height))
                    ),
                    None,
                )
                row["nearest_px"] = (
                    round(min(float(np.hypot(p.x_px - cx, p.y_px - cy)) for p in props), 1) if props else None
                )
            rows.append(row)
        frame += 1
    cap.release()
    return {"frames": rows, "ms": ms, "width": width, "height": height}


def recall(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    boxed = [r for r in rows if "ball_xy" in r]
    out: Dict[str, Any] = {"boxed": len(boxed)}
    for k in KS:
        hit = sum(1 for r in boxed if r["first_hit_rank"] is not None and r["first_hit_rank"] <= k)
        out[f"top{k}"] = hit
        out[f"top{k}_share"] = round(hit / len(boxed), 3) if boxed else None
    return out


def mark_production(rows: List[Dict[str, Any]], coco: Dict[str, Any]) -> None:
    """Tag each boxed frame with whether a production run reported the ball within 2 ball widths of it."""
    reported = {int(a["image_id"]) - 1: a["center_xy"] for a in coco["annotations"]}
    for r in rows:
        if "ball_xy" in r:
            at = reported.get(int(r["frame"]))
            r["production_found"] = bool(
                at is not None and np.hypot(at[0] - r["ball_xy"][0], at[1] - r["ball_xy"][1]) <= 2.0 * r["ball_side_px"]
            )


def summarise(clips: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for clip, result in clips.items():
        rows = result["frames"]
        groups.setdefault(f"clip:{clip}", []).extend(rows)
        for r in rows:
            if "production_found" in r:
                groups.setdefault("production_found" if r["production_found"] else "production_missed", []).append(r)
        groups.setdefault("all", []).extend(rows)
        groups.setdefault("night" if clip.startswith("night") else "day_and_floodlit", []).extend(rows)
        groups.setdefault("camera:" + clip.rsplit("_", 1)[1], []).extend(rows)
    boxed_all = [r for r in groups["all"] if "ball_xy" in r]
    small = [r for r in boxed_all if r["ball_side_px"] < 8.0]
    large = [r for r in boxed_all if r["ball_side_px"] >= 8.0]
    report = {name: recall(rows) for name, rows in sorted(groups.items())}
    report["ball_side_lt_8px (far)"] = recall(small)
    report["ball_side_ge_8px (near)"] = recall(large)
    for visibility in ("out_of_frame", "occluded"):
        report[f"top1_score_{visibility}"] = _quantiles(
            [r["proposals"][0][2] for r in groups["all"] if r["visibility"] == visibility and r["proposals"]]
        )
    report["top1_score_boxed_hit"] = _quantiles(
        [r["proposals"][0][2] for r in boxed_all if r["proposals"] and r["first_hit_rank"] == 1]
    )
    report["nearest_px_boxed"] = _quantiles([r["nearest_px"] for r in boxed_all if r["nearest_px"] is not None])
    return report


def _quantiles(values: Sequence[float]) -> Dict[str, Any]:
    if not values:
        return {"n": 0}
    v = np.asarray(values, dtype=np.float64)
    return {"n": int(len(v)), **{f"p{q}": round(float(np.percentile(v, q)), 4) for q in (10, 25, 50, 75, 90)}}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument(
        "--method", choices=("network", "diff"), default="network", help="diff: the no-learning baseline"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, default=DATA / "data/test_videos/paired_benchmark_v2")
    parser.add_argument(
        "--gt-root", type=Path, default=DATA / "data_output/ball_track_v2_gt/paired_benchmark_v2/gt_labels"
    )
    parser.add_argument("--config-json", type=Path, default=PRODUCTION_CONFIG)
    parser.add_argument("--clip", action="append", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-k", type=int, default=max(KS))
    parser.add_argument(
        "--production-coco",
        default=str(
            DATA
            / "data_output/ball_track_v2_runs/ab_static_spots_30s_2026_10_11/combined/{clip}/detections_coco_combined.post.json"
        ),
        help="A production run's post-filtered detections per clip ({clip} placeholder), to split recall by whether "
        "production reported the ball; empty to skip.",
    )
    parser.add_argument(
        "--frame-step",
        type=int,
        default=1,
        help="Frames between the proposer's inputs: 2 or 3 see 30-fps footage as 15 or 10 fps would show it.",
    )
    args = parser.parse_args(argv)

    config = load_ball_track_config(config_json=args.config_json, config_overrides=[])
    clips = args.clip or sorted(p.stem for p in args.video_root.glob("*.mp4"))
    results: Dict[str, Dict[str, Any]] = {}
    device = None
    for clip in clips:
        video = args.video_root / f"{clip}.mp4"
        gt = json.loads((args.gt_root / f"{clip}.gt.json").read_text())
        cap = cv2.VideoCapture(str(video))
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        if args.method == "diff":
            proposer = DiffProposer(width, height)
        else:
            proposer = BallProposer(args.weights, width, height, device=args.device, frame_step=args.frame_step)
        device = proposer.device
        result = evaluate_clip(proposer, video, gt, tile_size(config, width, height), int(args.max_k))
        if args.production_coco:
            mark_production(result["frames"], json.loads(Path(args.production_coco.format(clip=clip)).read_text()))
        results[clip] = result
        print(json.dumps({"clip": clip, **recall(results[clip]["frames"])}), flush=True)
    ms = [m for r in results.values() for m in r["ms"]]
    report = {
        "weights": str(args.weights),
        "device": device,
        "frame_step": args.frame_step,
        "tile_wh_px_1080p": tile_size(config, 1920, 1080),
        "summary": summarise(results),
        "proposer_ms_per_frame_mac": _quantiles(ms),
        "clips": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report["summary"]["all"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
