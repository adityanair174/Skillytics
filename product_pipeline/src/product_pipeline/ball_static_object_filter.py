"""Static (dead) ball suppression for BallTrackV2 detection outputs.

A real match ball never occupies the same few pixels for hundreds of frames —
but a spare ball left beside the pitch does exactly that, and the detector
(correctly, from its point of view) re-detects it thousands of times. The
manager's online ``static_invalid`` gate misses these because its score
ceiling (0.36) exempts confident detections, and a real dead ball scores
0.4-0.7.

This module implements the validated post-hoc rule (2026-07-02, full
paired_benchmark_v2 pack): cluster detection centers on a coarse pixel grid,
then use qualifying clusters as conservative spatial seeds. A seed must:

  * have at least ``min_hits`` detections,
  * span at least ``min_frame_span`` frames first-to-last, and
  * stay within ``max_position_span_px`` of total positional wander.

After a seed qualifies, a single non-recursive pass also removes detections
within ``seed_expansion_radius_px`` of its centroid. This closes coarse-grid
boundary leaks without allowing recovered points to seed a chain along a real
moving-ball trajectory.

On the benchmark pack this removed 2,583 stationary detections (one dead ball
per ground plus several unreviewed static objects), halved non-visible
false-positive frames (246 -> 123), and exposed ~0.2 of position-agnostic
recall inflation (dead balls were counted as hits on visible frames).

CLI usage (writes a filtered copy, never mutates the input):

    PYTHONPATH=product_pipeline/src python -m product_pipeline.ball_static_object_filter \
      --coco-json .../detections_coco_<tag>.json \
      --out-json  .../detections_coco_<tag>.static_filtered.json
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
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
    # One-pass Chebyshev radius around a proven seed centroid. Four pixels is
    # deliberately tighter than the eight-pixel seed wander ceiling: it
    # recovers quantization-boundary members without discovering new objects.
    seed_expansion_radius_px: float = 4.0


def find_static_point_indices(
    points: Sequence[Tuple[float, float, int]],
    config: StaticObjectFilterConfig = StaticObjectFilterConfig(),
    observed_range: Optional[int] = None,
) -> Tuple[Set[int], List[Dict[str, Any]]]:
    """Return (indices of static points, cluster summaries).

    ``points`` is a sequence of ``(center_x, center_y, frame_index)``; the
    returned indices refer to positions in that sequence. Works for COCO
    annotations and fused ball timelines alike. ``observed_range`` (frames)
    is what ``min_frame_span_fraction`` is a fraction of; by default the
    range from the first to the last point.
    """
    cells: Dict[Tuple[int, int], List[int]] = {}
    all_frames: List[int] = []
    for idx, (cx, cy, frame) in enumerate(points):
        key = (round(cx / config.cell_px), round(cy / config.cell_px))
        cells.setdefault(key, []).append(idx)
        all_frames.append(frame)
    if observed_range is None:
        observed_range = (max(all_frames) - min(all_frames)) if all_frames else 0
    required_span = max(config.min_frame_span, int(config.min_frame_span_fraction * observed_range))

    static_indices: Set[int] = set()
    seed_clusters: List[Dict[str, Any]] = []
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
            center_x = sum(xs) / len(xs)
            center_y = sum(ys) / len(ys)
            seed_clusters.append(
                {
                    "members": list(members),
                    "center_x": float(center_x),
                    "center_y": float(center_y),
                    "seed_summary": {
                        "center_xy": [round(center_x, 1), round(center_y, 1)],
                        "hits": len(members),
                        "frame_span": int(frame_span),
                        "first_frame": int(frames[0]),
                        "median_frame": int(frames[len(frames) // 2]),
                        "last_frame": int(frames[-1]),
                        "position_span_px": round(float(position_span), 2),
                    },
                }
            )

    # Expand only from proven seed centroids. Expanded points are never added
    # to the seed list, so this cannot recursively walk across nearby points.
    expansion_radius = max(0.0, float(config.seed_expansion_radius_px))
    expanded_by_cluster: List[List[int]] = [[] for _ in seed_clusters]
    if expansion_radius > 0.0:
        for point_index, (cx, cy, _frame) in enumerate(points):
            if point_index in static_indices:
                continue
            candidates: List[Tuple[float, int]] = []
            for cluster_index, seed in enumerate(seed_clusters):
                distance = max(
                    abs(float(cx) - seed["center_x"]),
                    abs(float(cy) - seed["center_y"]),
                )
                if distance <= expansion_radius:
                    candidates.append((distance, cluster_index))
            if not candidates:
                continue
            _, cluster_index = min(candidates)
            static_indices.add(point_index)
            expanded_by_cluster[cluster_index].append(point_index)

    clusters: List[Dict[str, Any]] = []
    for seed, expanded_members in zip(seed_clusters, expanded_by_cluster):
        seed_members = seed["members"]
        members = seed_members + expanded_members
        xs = [points[i][0] for i in members]
        ys = [points[i][1] for i in members]
        frames = sorted(points[i][2] for i in members)
        position_span = max(max(xs) - min(xs), max(ys) - min(ys))
        seed_summary = seed["seed_summary"]
        clusters.append(
            {
                "center_xy": [round(sum(xs) / len(xs), 1), round(sum(ys) / len(ys), 1)],
                "hits": len(members),
                "frame_span": int(frames[-1] - frames[0]),
                "first_frame": int(frames[0]),
                "median_frame": int(frames[len(frames) // 2]),
                "last_frame": int(frames[-1]),
                "position_span_px": round(float(position_span), 2),
                "seed_center_xy": seed_summary["center_xy"],
                "seed_hits": len(seed_members),
                "seed_frame_span": seed_summary["frame_span"],
                "seed_position_span_px": seed_summary["position_span_px"],
                "expanded_hits": len(expanded_members),
                "expansion_radius_px": expansion_radius,
            }
        )
    clusters.sort(key=lambda c: -c["hits"])
    return static_indices, clusters


def filter_coco_detections(
    coco: Dict[str, Any],
    config: StaticObjectFilterConfig = StaticObjectFilterConfig(),
    whole_clip: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Return (filtered copy of a detections COCO payload, removal report).

    ``whole_clip``: a still spot must span ``min_frame_span_fraction`` of all the payload's frames (its
    images), not of the range from its first to its last detection. A tracker that reports nothing near a
    clip's ends would otherwise shrink that range until a match ball resting through a stoppage counts as a
    dead ball (ball V3 round 3, qf1_13m_cam1)."""
    id_to_frame = {im["id"]: int(im["frame_index"]) for im in coco.get("images", [])}
    annotations = coco.get("annotations", [])
    points: List[Tuple[float, float, int]] = []
    for ann in annotations:
        x, y, w, h = ann["bbox"]
        points.append((x + w / 2.0, y + h / 2.0, id_to_frame.get(ann["image_id"], 0)))

    observed_range = None
    if whole_clip and id_to_frame:
        observed_range = max(id_to_frame.values()) - min(id_to_frame.values())
    static_indices, clusters = find_static_point_indices(points, config, observed_range)
    kept = [ann for idx, ann in enumerate(annotations) if idx not in static_indices]

    filtered = dict(coco)
    filtered["annotations"] = kept
    report = {
        "config": asdict(config),
        "whole_clip": bool(whole_clip),
        "input_annotations": len(annotations),
        "removed_annotations": len(annotations) - len(kept),
        "removed_seed_annotations": sum(cluster["seed_hits"] for cluster in clusters),
        "removed_expanded_annotations": sum(cluster["expanded_hits"] for cluster in clusters),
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
    parser.add_argument("--max-position-span-px", type=float, default=StaticObjectFilterConfig.max_position_span_px)
    parser.add_argument(
        "--seed-expansion-radius-px",
        type=float,
        default=StaticObjectFilterConfig.seed_expansion_radius_px,
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    config = StaticObjectFilterConfig(
        cell_px=int(args.cell_px),
        min_hits=int(args.min_hits),
        min_frame_span=int(args.min_frame_span),
        max_position_span_px=float(args.max_position_span_px),
        seed_expansion_radius_px=float(args.seed_expansion_radius_px),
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


def find_short_excursion_indices(
    points: Sequence[Tuple[float, float, int]],
    jump_px_per_frame: float = 180.0,
    max_excursion_detections: int = 3,
) -> Set[int]:
    """Return indices belonging to short, interior teleport excursions.

    The returned indices refer to ``points`` in its original order.  Sorting is
    internal so callers can use this helper with COCO annotations or product
    per-frame ball tracks without first reshaping either payload.
    """
    ordered = sorted(range(len(points)), key=lambda idx: int(points[idx][2]))
    segments: List[List[int]] = []
    previous: Tuple[float, float, int] | None = None
    for point_index in ordered:
        cx, cy, frame = points[point_index]
        if previous is not None:
            gap = max(1, int(frame) - int(previous[2]))
            distance = ((cx - previous[0]) ** 2 + (cy - previous[1]) ** 2) ** 0.5
            if distance > float(jump_px_per_frame) * gap:
                segments.append([])
        if not segments:
            segments.append([])
        segments[-1].append(point_index)
        previous = (cx, cy, int(frame))

    removed: Set[int] = set()
    for segment_index, segment in enumerate(segments):
        if 0 < segment_index < len(segments) - 1 and len(segment) <= int(max_excursion_detections):
            removed.update(segment)
    return removed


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
    points: List[Tuple[float, float, int]] = []
    for ann in anns:
        x, y, w, h = ann["bbox"]
        points.append(
            (
                x + w / 2.0,
                y + h / 2.0,
                id_to_frame[ann["image_id"]],
            )
        )
    removed_indices = find_short_excursion_indices(
        points,
        jump_px_per_frame=jump_px_per_frame,
        max_excursion_detections=max_excursion_detections,
    )
    filtered = dict(coco)
    filtered["annotations"] = [
        annotation for annotation_index, annotation in enumerate(anns) if annotation_index not in removed_indices
    ]
    return filtered, len(removed_indices)


def _product_track_center(frame: Dict[str, Any]) -> Tuple[float, float] | None:
    center = frame.get("raw_center_px") or frame.get("center_px")
    if not isinstance(center, Sequence) or isinstance(center, (str, bytes)) or len(center) < 2:
        return None
    try:
        cx, cy = float(center[0]), float(center[1])
    except (TypeError, ValueError):
        return None
    if not math.isfinite(cx) or not math.isfinite(cy):
        return None
    return cx, cy


# Wide enough to hold two balls side by side as one spot: QF-2's two spare balls sat about 10 px apart.
STUCK_SPOT_RADIUS_PX = 16.0


def top_spot(
    points: Sequence[Tuple[float, float, int]],
    cell_px: int = 12,
    radius_px: float = STUCK_SPOT_RADIUS_PX,
    candidates: int = 5,
) -> Dict[str, Any]:
    """The spot holding the most of a camera's ball sightings, and how many: of the ``candidates`` most crowded
    ``cell_px`` cells, the one whose sightings' median has the most sightings within ``radius_px``.

    A tracker that sits on a still object (a spare ball beside the pitch) piles its sightings there for as long as it
    sits. The static-object rule above removes them only when one cell stays within ``max_position_span_px`` for at
    least half the recording; on QF-2 one of four cells around two spare balls did. This count needs neither."""
    if not points:
        return {"center_px": None, "frames": 0, "radius_px": float(radius_px)}
    keys = [(round(x / cell_px), round(y / cell_px)) for x, y, _ in points]
    best_frames, best_centre = 0, (0.0, 0.0)
    for key, _ in Counter(keys).most_common(candidates):
        xs = sorted(points[i][0] for i, k in enumerate(keys) if k == key)
        ys = sorted(points[i][1] for i, k in enumerate(keys) if k == key)
        centre = (xs[len(xs) // 2], ys[len(ys) // 2])
        frames = sum(1 for x, y, _ in points if math.hypot(x - centre[0], y - centre[1]) <= radius_px)
        if frames > best_frames:
            best_frames, best_centre = frames, centre
    return {
        "center_px": [round(best_centre[0], 1), round(best_centre[1], 1)],
        "frames": int(best_frames),
        "radius_px": float(radius_px),
    }


def filter_product_ball_tracks(
    ball_tracks: Dict[str, Any],
    static_config: StaticObjectFilterConfig = StaticObjectFilterConfig(),
    *,
    jump_px_per_frame: float = 180.0,
    max_excursion_detections: int = 3,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Apply the general Phase2i post-filters to product ball-track frames.

    This is the product-pipeline adapter for the already validated COCO
    filters.  It never drops timeline rows or detector metadata: rejected rows
    remain present, are marked ``ball_detected=False``, and retain their pixel,
    box, score, projection, and original-source evidence.  The caller can also
    persist the unmodified input payload as a raw audit artifact.

    Human-confirmed per-recording static locations are deliberately excluded;
    only the general long-window static-object rule and bounded short-excursion
    rule are applied here.
    """
    frames = [dict(frame) for frame in ball_tracks.get("frames", [])]
    detected_row_indices: List[int] = []
    points: List[Tuple[float, float, int]] = []
    unfilterable_frame_indices: List[int] = []

    for row_index, frame in enumerate(frames):
        if not bool(frame.get("ball_detected")):
            continue
        center = _product_track_center(frame)
        frame_index = int(frame.get("frame_index", row_index))
        if center is None:
            unfilterable_frame_indices.append(frame_index)
            continue
        detected_row_indices.append(row_index)
        points.append((center[0], center[1], frame_index))

    static_point_indices, static_clusters = find_static_point_indices(points, static_config)
    static_row_indices = {detected_row_indices[point_index] for point_index in static_point_indices}

    remaining_point_indices = [
        point_index for point_index in range(len(points)) if point_index not in static_point_indices
    ]
    remaining_points = [points[point_index] for point_index in remaining_point_indices]
    excursion_remaining_indices = find_short_excursion_indices(
        remaining_points,
        jump_px_per_frame=jump_px_per_frame,
        max_excursion_detections=max_excursion_detections,
    )
    excursion_row_indices = {
        detected_row_indices[remaining_point_indices[remaining_index]]
        for remaining_index in excursion_remaining_indices
    }

    def reject(row_index: int, reason: str) -> None:
        row = frames[row_index]
        row["ball_detected_before_post_filter"] = bool(row.get("ball_detected"))
        row["post_filter_original_source"] = row.get("source")
        row["post_filter_rejection_reason"] = reason
        row["ball_detected"] = False
        row["source"] = f"rejected_{reason}"

    for row_index in sorted(static_row_indices):
        reject(row_index, "static_object")
    for row_index in sorted(excursion_row_indices):
        reject(row_index, "short_excursion")

    removed_static_frames = sorted(
        int(frames[row_index].get("frame_index", row_index)) for row_index in static_row_indices
    )
    removed_excursion_frames = sorted(
        int(frames[row_index].get("frame_index", row_index)) for row_index in excursion_row_indices
    )
    input_detected_frames = sum(1 for frame in ball_tracks.get("frames", []) if bool(frame.get("ball_detected")))
    output_detected_frames = sum(1 for frame in frames if bool(frame.get("ball_detected")))
    sample_limit = 25
    report: Dict[str, Any] = {
        "schema_version": 1,
        "filter_order": ["static_object", "short_excursion"],
        "confirmed_location_filter_applied": False,
        "config": {
            "static_object": asdict(static_config),
            "short_excursion": {
                "jump_px_per_frame": float(jump_px_per_frame),
                "max_excursion_detections": int(max_excursion_detections),
            },
        },
        "track_frames": len(ball_tracks.get("frames", [])),
        "input_detected_frames": int(input_detected_frames),
        "filterable_detected_frames": len(points),
        # Before any filter: where the tracker reported the ball most (post_game_report's stuck-camera check).
        "top_spot": top_spot(points, cell_px=static_config.cell_px),
        "unfilterable_detected_frames": len(unfilterable_frame_indices),
        "unfilterable_frame_index_sample": unfilterable_frame_indices[:sample_limit],
        "removed_static_object_frames": len(static_row_indices),
        "removed_static_seed_frames": sum(int(cluster["seed_hits"]) for cluster in static_clusters),
        "removed_static_expanded_frames": sum(int(cluster["expanded_hits"]) for cluster in static_clusters),
        "removed_short_excursion_frames": len(excursion_row_indices),
        "removed_total_frames": len(static_row_indices) + len(excursion_row_indices),
        "output_detected_frames": int(output_detected_frames),
        "static_clusters": static_clusters,
        "removed_static_frame_index_sample": removed_static_frames[:sample_limit],
        "removed_short_excursion_frame_index_sample": removed_excursion_frames[:sample_limit],
        "removed_frame_samples_truncated": (
            len(removed_static_frames) > sample_limit or len(removed_excursion_frames) > sample_limit
        ),
    }

    filtered = dict(ball_tracks)
    filtered["frames"] = frames
    filtered["post_filter"] = report
    return filtered, report
