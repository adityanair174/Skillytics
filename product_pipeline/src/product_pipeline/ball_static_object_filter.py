"""Static (dead) ball suppression for BallTrackV2 detection outputs.

A real match ball never occupies the same few pixels for hundreds of frames —
but a spare ball left beside the pitch does exactly that, and the detector
(correctly, from its point of view) re-detects it thousands of times. The
manager's online ``static_invalid`` gate misses these because its score
ceiling (0.36) exempts confident detections, and a real dead ball scores
0.4-0.7.

This module implements the validated post-hoc rule (2026-07-02, full
paired_benchmark_v2 pack): cluster detection centers on a coarse pixel grid,
then kill any cluster that

  * has at least ``min_hits`` detections,
  * spans at least ``min_frame_span`` frames first-to-last, and
  * stays within ``max_position_span_px`` of total positional wander.

On the benchmark pack this removed 2,583 stationary detections (one dead ball
per ground plus several unreviewed static objects), halved non-visible
false-positive frames (246 -> 123), and exposed ~0.2 of position-agnostic
recall inflation (dead balls were counted as hits on visible frames).

Known caveat: clustering is per grid cell, so a static object sitting on a
cell boundary splits into adjacent clusters. In practice each half still
clears the thresholds (observed on prokick_game1_cam1), but a leak is
possible if one half falls below ``min_hits``; lower ``cell_px``/``min_hits``
if that is ever observed.

CLI usage (writes a filtered copy, never mutates the input):

    PYTHONPATH=product_pipeline/src python -m product_pipeline.ball_static_object_filter \
      --coco-json .../detections_coco_<tag>.json \
      --out-json  .../detections_coco_<tag>.static_filtered.json
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple


@dataclass(frozen=True)
class StaticObjectFilterConfig:
    """Thresholds for declaring a detection cluster a stationary object.

    ``min_frame_span_fraction`` guards against killing the real match ball at
    rest: a kickoff/free-kick ball can sit still for 10-30s (validated on
    qf1: 331/359-frame bursts, GT visible throughout), while a genuine dead
    ball stays static for most of the clip (observed 65-99% span). A cluster
    is static only if its span also covers at least this fraction of the
    observed frame range.
    """

    cell_px: int = 12
    min_hits: int = 8
    min_frame_span: int = 300
    min_frame_span_fraction: float = 0.5
    max_position_span_px: float = 8.0


def find_static_point_indices(
    points: Sequence[Tuple[float, float, int]],
    config: StaticObjectFilterConfig = StaticObjectFilterConfig(),
) -> Tuple[Set[int], List[Dict[str, Any]]]:
    """Return (indices of static points, cluster summaries).

    ``points`` is a sequence of ``(center_x, center_y, frame_index)``; the
    returned indices refer to positions in that sequence. Works for COCO
    annotations and fused ball timelines alike.
    """
    cells: Dict[Tuple[int, int], List[int]] = {}
    all_frames: List[int] = []
    for idx, (cx, cy, frame) in enumerate(points):
        key = (round(cx / config.cell_px), round(cy / config.cell_px))
        cells.setdefault(key, []).append(idx)
        all_frames.append(frame)
    observed_range = (max(all_frames) - min(all_frames)) if all_frames else 0
    required_span = max(
        config.min_frame_span, int(config.min_frame_span_fraction * observed_range)
    )

    static_indices: Set[int] = set()
    clusters: List[Dict[str, Any]] = []
    for members in cells.values():
        if len(members) < config.min_hits:
            continue
        xs = [points[i][0] for i in members]
        ys = [points[i][1] for i in members]
        frames = sorted(points[i][2] for i in members)
        position_span = max(max(xs) - min(xs), max(ys) - min(ys))
        frame_span = frames[-1] - frames[0]
        if position_span <= config.max_position_span_px and frame_span >= required_span:
            static_indices.update(members)
            clusters.append(
                {
                    "center_xy": [round(sum(xs) / len(xs), 1), round(sum(ys) / len(ys), 1)],
                    "hits": len(members),
                    "frame_span": int(frame_span),
                    "first_frame": int(frames[0]),
                    "median_frame": int(frames[len(frames) // 2]),
                    "last_frame": int(frames[-1]),
                    "position_span_px": round(float(position_span), 2),
                }
            )
    clusters.sort(key=lambda c: -c["hits"])
    return static_indices, clusters


def filter_coco_detections(
    coco: Dict[str, Any],
    config: StaticObjectFilterConfig = StaticObjectFilterConfig(),
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Return (filtered copy of a detections COCO payload, removal report)."""
    id_to_frame = {im["id"]: int(im["frame_index"]) for im in coco.get("images", [])}
    annotations = coco.get("annotations", [])
    points: List[Tuple[float, float, int]] = []
    for ann in annotations:
        x, y, w, h = ann["bbox"]
        points.append((x + w / 2.0, y + h / 2.0, id_to_frame.get(ann["image_id"], 0)))

    static_indices, clusters = find_static_point_indices(points, config)
    kept = [ann for idx, ann in enumerate(annotations) if idx not in static_indices]

    filtered = dict(coco)
    filtered["annotations"] = kept
    report = {
        "config": asdict(config),
        "input_annotations": len(annotations),
        "removed_annotations": len(annotations) - len(kept),
        "static_clusters": clusters,
    }
    return filtered, report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Remove stationary (dead-ball) detections from a BallTrackV2 detections COCO JSON."
    )
    parser.add_argument("--coco-json", type=Path, required=True, help="Input detections_coco_*.json.")
    parser.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Filtered output path (default: <input>.static_filtered.json).",
    )
    parser.add_argument("--report-json", type=Path, default=None, help="Optional removal report path.")
    parser.add_argument("--cell-px", type=int, default=StaticObjectFilterConfig.cell_px)
    parser.add_argument("--min-hits", type=int, default=StaticObjectFilterConfig.min_hits)
    parser.add_argument("--min-frame-span", type=int, default=StaticObjectFilterConfig.min_frame_span)
    parser.add_argument(
        "--max-position-span-px", type=float, default=StaticObjectFilterConfig.max_position_span_px
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    config = StaticObjectFilterConfig(
        cell_px=int(args.cell_px),
        min_hits=int(args.min_hits),
        min_frame_span=int(args.min_frame_span),
        max_position_span_px=float(args.max_position_span_px),
    )
    coco = json.loads(args.coco_json.read_text())
    filtered, report = filter_coco_detections(coco, config)

    out_path = args.out_json or args.coco_json.with_suffix(".static_filtered.json")
    out_path.write_text(json.dumps(filtered, indent=2))
    if args.report_json:
        args.report_json.write_text(json.dumps(report, indent=2))

    print(
        f"Removed {report['removed_annotations']} / {report['input_annotations']} detections "
        f"in {len(report['static_clusters'])} static cluster(s) -> {out_path}"
    )
    for cluster in report["static_clusters"]:
        print(
            f"  static object at {tuple(cluster['center_xy'])}: {cluster['hits']} hits, "
            f"frame span {cluster['frame_span']}, wander {cluster['position_span_px']}px"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


def filter_confirmed_static_locations(
    coco: Dict[str, Any],
    locations: Sequence[Tuple[float, float]],
    tolerance_px: float = 14.0,
) -> Tuple[Dict[str, Any], int]:
    """Drop detections at human-confirmed stationary-ball locations.

    ``locations`` are per-clip sideline/dead-ball spots confirmed in review
    (fixed-mount cameras make these stable within a recording). Returns a
    filtered copy and the number of removed annotations.
    """
    id_to_frame = {im["id"]: int(im["frame_index"]) for im in coco.get("images", [])}  # noqa: F841
    kept = []
    removed = 0
    for ann in coco.get("annotations", []):
        x, y, w, h = ann["bbox"]
        cx, cy = x + w / 2.0, y + h / 2.0
        if any(abs(cx - lx) <= tolerance_px and abs(cy - ly) <= tolerance_px for lx, ly in locations):
            removed += 1
            continue
        kept.append(ann)
    filtered = dict(coco)
    filtered["annotations"] = kept
    return filtered, removed


def filter_track_excursions(
    coco: Dict[str, Any],
    jump_px_per_frame: float = 180.0,
    max_excursion_detections: int = 3,
) -> Tuple[Dict[str, Any], int]:
    """Drop short teleport excursions from a single-ball timeline.

    Splits the detection timeline into segments wherever consecutive
    detections move implausibly fast (> ``jump_px_per_frame`` x frame gap),
    then removes interior segments of <= ``max_excursion_detections``
    detections — the 1-3 frame junk captures that make the trail teleport
    and snap back. Long segments (a real track) are never touched, so the
    recall cost is bounded and measurable.
    """
    id_to_frame = {im["id"]: int(im["frame_index"]) for im in coco.get("images", [])}
    anns = sorted(coco.get("annotations", []), key=lambda a: id_to_frame[a["image_id"]])
    segments: List[List[Dict[str, Any]]] = []
    prev = None
    for ann in anns:
        x, y, w, h = ann["bbox"]
        cx, cy, f = x + w / 2.0, y + h / 2.0, id_to_frame[ann["image_id"]]
        if prev is not None:
            gap = max(1, f - prev[2])
            dist = ((cx - prev[0]) ** 2 + (cy - prev[1]) ** 2) ** 0.5
            if dist > jump_px_per_frame * gap:
                segments.append([])
        if not segments:
            segments.append([])
        segments[-1].append(ann)
        prev = (cx, cy, f)
    removed_ids = set()
    for i, seg in enumerate(segments):
        if 0 < i < len(segments) - 1 and len(seg) <= max_excursion_detections:
            removed_ids.update(a["id"] for a in seg)
    filtered = dict(coco)
    filtered["annotations"] = [a for a in anns if a["id"] not in removed_ids]
    return filtered, len(removed_ids)
