"""Oracle (ceiling) evaluation for cross-camera global player identity.

This measures the best global identity achievable *given the current local tracks*,
by assigning each ``(clip_id, local_track_id)`` to the GT id it overlaps with most
(its dominant GT), then treating that as a perfect cross-camera association.

It exists to answer one question before investing in a heavy ReID build:

- How much of the global-identity gap is recoverable by better cross-camera
  association alone (``association_headroom_idf1``), versus
- How much is a hard floor imposed by tracker fragmentation / within-track ID swaps
  that association cannot fix (``tracker_floor_idf1_gap``)?

The oracle uses GT to assign ids, so it is a diagnostic ceiling, not a runnable
product path. Compare its metrics against the real ``global_player_id`` baseline
scored on the same matches.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from product_pipeline.evaluate_player_tracking_global_identity_gt_pack import (
    _conflict_summary,
    _promotion_gate,
    _visible_players,
)
from product_pipeline.evaluate_player_tracking_gt import (
    _filter_ignored_predictions,
    _identity_summary,
    _load_detection_frames,
    _load_gt_frames,
    _match_frame,
    _safe_int,
)
from product_pipeline.evaluate_player_tracking_gt_pack import _load_manifest


def _collect_matches(
    manifest_json: Path,
    *,
    iou_threshold: float,
    score_min: Optional[float],
    ignore_overlap_threshold: float,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], int, List[Dict[str, Any]]]:
    """Collect GT/prediction matches across every labeled clip in the pack.

    Each match keeps both its source frame index (for cross-camera conflict grouping)
    and an interleaved ``sequence_index`` (for switch counting), so baseline and oracle
    scenarios are scored on exactly the same matches.
    """
    manifest = _load_manifest(manifest_json)
    clips = manifest.get("clips", [])
    clip_count = max(1, len(clips))
    matches_all: List[Dict[str, Any]] = []
    clip_rows: List[Dict[str, Any]] = []
    visible_gt_count = 0

    for clip_order, clip in enumerate(clips):
        clip_id = str(clip.get("clip_id", "unknown"))
        camera = str(clip.get("camera", "unknown"))
        gt_json = Path(str(clip.get("gt_json", "")))
        detections_json = Path(str(clip.get("detections_json", "")))
        if not gt_json.exists() or not detections_json.exists():
            clip_rows.append(
                {
                    "clip_id": clip_id,
                    "camera": camera,
                    "status": "missing_input",
                    "gt_json": str(gt_json),
                    "detections_json": str(detections_json),
                }
            )
            continue

        detections_by_frame, _video_meta = _load_detection_frames(
            detections_json,
            score_min=clip.get("score_min", score_min),
        )
        gt_frames, _gt_metadata = _load_gt_frames(gt_json)
        clip_visible = 0
        clip_matched = 0
        for frame in sorted(gt_frames.values(), key=lambda row: int(row["frame_index"])):
            if str(frame.get("status")) != "labeled":
                continue
            source_frame_index = int(frame["frame_index"])
            visible_players = _visible_players(frame)
            clip_visible += int(len(visible_players))
            predictions = list(detections_by_frame.get(source_frame_index, []))
            predictions, _ignored = _filter_ignored_predictions(
                predictions,
                list(frame.get("ignore_regions_xyxy", [])),
                ignore_overlap_threshold=float(
                    clip.get("ignore_overlap_threshold", ignore_overlap_threshold)
                ),
            )
            matches, _missed, _false_positives = _match_frame(
                visible_players,
                predictions,
                iou_threshold=float(clip.get("iou_threshold", iou_threshold)),
                prediction_id_field="global_player_id",
            )
            clip_matched += int(len(matches))
            for match in matches:
                matches_all.append(
                    {
                        "gt_id": str(match["gt_id"]),
                        "clip_id": clip_id,
                        "camera": camera,
                        "source_frame_index": int(source_frame_index),
                        "sequence_index": int(source_frame_index * clip_count + int(clip_order)),
                        "pred_local_track_id": int(match.get("pred_local_track_id", -1)),
                        "pred_global_player_id": match.get("pred_global_player_id"),
                        "iou": float(match.get("iou", 0.0)),
                    }
                )
        visible_gt_count += int(clip_visible)
        clip_rows.append(
            {
                "clip_id": clip_id,
                "camera": camera,
                "status": "evaluated",
                "visible_gt_player_frames": int(clip_visible),
                "matched_detection_count": int(clip_matched),
            }
        )
    return manifest, matches_all, int(visible_gt_count), clip_rows


def _oracle_assignment(
    matches: List[Dict[str, Any]],
) -> Tuple[Dict[Tuple[str, int], Counter], Dict[str, int]]:
    """Map each local track to the GT id it overlaps with most, and number those GT ids.

    Returns the per-track GT match histogram and a stable ``dominant_gt_id -> oracle id``
    map (1-based, sorted by GT id).
    """
    track_gt_counts: Dict[Tuple[str, int], Counter] = defaultdict(Counter)
    for match in matches:
        local_track_id = int(match["pred_local_track_id"])
        if local_track_id < 0:
            continue
        track_gt_counts[(str(match["clip_id"]), local_track_id)][str(match["gt_id"])] += 1

    dominant_gt_ids = {
        counts.most_common(1)[0][0] for counts in track_gt_counts.values() if counts
    }
    gt_to_oracle = {gt_id: index + 1 for index, gt_id in enumerate(sorted(dominant_gt_ids))}
    return track_gt_counts, gt_to_oracle


def _score_scenario(
    matches: List[Dict[str, Any]],
    *,
    pred_id_of: Callable[[Dict[str, Any]], int],
    visible_gt_count: int,
    target_idf1: float,
    max_id_switches_total: int,
    max_conflict_rate: float,
) -> Dict[str, Any]:
    """Score one identity scenario (baseline or oracle) over the shared matches."""
    scored: List[Dict[str, Any]] = []
    observations_by_gt_frame: Dict[Tuple[str, int], List[Dict[str, Any]]] = defaultdict(list)
    for match in matches:
        pred_id = int(pred_id_of(match))
        scored.append(
            {
                "gt_id": str(match["gt_id"]),
                "pred_track_id": pred_id,
                "pred_local_track_id": int(match["pred_local_track_id"]),
                # _identity_summary orders by frame_index for switch counting; use the
                # interleaved sequence index so cameras alternate as in the product run.
                "frame_index": int(match["sequence_index"]),
                "iou": float(match["iou"]),
            }
        )
        observations_by_gt_frame[(str(match["gt_id"]), int(match["source_frame_index"]))].append(
            {"camera": str(match["camera"]), "pred_track_id": pred_id}
        )

    identity = _identity_summary(scored, visible_gt_count=int(visible_gt_count))
    conflicts = _conflict_summary(observations_by_gt_frame)
    gate = _promotion_gate(
        identity,
        target_idf1=float(target_idf1),
        max_id_switches_total=int(max_id_switches_total),
        max_conflict_rate=float(max_conflict_rate),
        conflict_rate=float(conflicts["conflict_rate"]),
    )
    return {
        "global_idf1": float(identity["identity_assignment_approx"]["idf1"]),
        "global_id_switches_total": int(identity["id_switches_total"]),
        "cross_camera_conflict_count": int(conflicts["conflict_count"]),
        "shared_gt_frame_count": int(conflicts["shared_gt_frame_count"]),
        "cross_camera_conflict_rate": float(conflicts["conflict_rate"]),
        "promotion_gate": gate,
        "identity_metrics": identity,
        "cross_camera_consistency": conflicts,
    }


def _track_purity_rows(
    track_gt_counts: Dict[Tuple[str, int], Counter],
    gt_to_oracle: Dict[str, int],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for (clip_id, local_track_id), counts in track_gt_counts.items():
        if not counts:
            continue
        dominant_gt, dominant_count = counts.most_common(1)[0]
        total = int(sum(counts.values()))
        rows.append(
            {
                "clip_id": str(clip_id),
                "local_track_id": int(local_track_id),
                "dominant_gt_id": str(dominant_gt),
                "oracle_global_id": int(gt_to_oracle[dominant_gt]),
                "matched_frame_count": int(total),
                "dominant_match_count": int(dominant_count),
                "dominant_share": float(dominant_count / total) if total else 0.0,
                "distinct_gt_count": int(len(counts)),
                "gt_match_histogram": {str(k): int(v) for k, v in counts.most_common()},
            }
        )
    rows.sort(key=lambda row: (row["dominant_share"], -row["matched_frame_count"]))
    return rows


def evaluate_global_identity_oracle(
    manifest_json: Path,
    *,
    iou_threshold: float = 0.5,
    score_min: Optional[float] = None,
    ignore_overlap_threshold: float = 0.5,
    target_idf1: float = 0.90,
    max_id_switches_total: int = 0,
    max_conflict_rate: float = 0.0,
    top_impure_tracks: int = 20,
) -> Dict[str, Any]:
    manifest, matches, visible_gt_count, clip_rows = _collect_matches(
        manifest_json,
        iou_threshold=float(iou_threshold),
        score_min=score_min,
        ignore_overlap_threshold=float(ignore_overlap_threshold),
    )
    track_gt_counts, gt_to_oracle = _oracle_assignment(matches)

    def _baseline_id(match: Dict[str, Any]) -> int:
        return _safe_int(match.get("pred_global_player_id"), -1)

    def _oracle_id(match: Dict[str, Any]) -> int:
        local_track_id = int(match["pred_local_track_id"])
        key = (str(match["clip_id"]), local_track_id)
        counts = track_gt_counts.get(key)
        if not counts:
            return -1
        return int(gt_to_oracle[counts.most_common(1)[0][0]])

    common = dict(
        visible_gt_count=int(visible_gt_count),
        target_idf1=float(target_idf1),
        max_id_switches_total=int(max_id_switches_total),
        max_conflict_rate=float(max_conflict_rate),
    )
    baseline = _score_scenario(matches, pred_id_of=_baseline_id, **common)
    oracle = _score_scenario(matches, pred_id_of=_oracle_id, **common)

    purity_rows = _track_purity_rows(track_gt_counts, gt_to_oracle)
    impure_rows = [row for row in purity_rows if row["dominant_share"] < 1.0]

    # How many distinct local tracks (across cameras) map onto each player.
    tracks_per_gt: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in purity_rows:
        tracks_per_gt[row["dominant_gt_id"]].append(row)
    gt_rows = [
        {
            "gt_id": gt_id,
            "oracle_global_id": int(gt_to_oracle[gt_id]),
            "local_track_count": int(len(rows)),
            "camera_count": int(len({row["clip_id"] for row in rows})),
            "matched_frame_count": int(sum(row["matched_frame_count"] for row in rows)),
        }
        for gt_id, rows in sorted(tracks_per_gt.items())
    ]

    interpretation = {
        "baseline_global_idf1": float(baseline["global_idf1"]),
        "oracle_global_idf1": float(oracle["global_idf1"]),
        # Gain unlocked purely by perfectly associating the *current* local tracks
        # across cameras and time. This is what a better association/ReID layer can win.
        "association_headroom_idf1": float(oracle["global_idf1"] - baseline["global_idf1"]),
        # The residual gap the oracle still cannot close: local tracks that themselves
        # mix players (fragmentation / within-track ID swaps). Needs better tracking,
        # not just better association.
        "tracker_floor_idf1_gap": float(max(0.0, 1.0 - oracle["global_idf1"])),
        "baseline_cross_camera_conflicts": int(baseline["cross_camera_conflict_count"]),
        "oracle_cross_camera_conflicts": int(oracle["cross_camera_conflict_count"]),
        "association_recoverable_conflicts": int(
            baseline["cross_camera_conflict_count"] - oracle["cross_camera_conflict_count"]
        ),
        # Conflicts that survive even the oracle => same-frame disagreement caused by
        # impure local tracks, i.e. the tracker floor on cross-camera consistency.
        "oracle_residual_conflicts": int(oracle["cross_camera_conflict_count"]),
        "impure_local_track_count": int(len(impure_rows)),
        "notes": (
            "Oracle assigns each (clip_id, local_track_id) to its dominant GT id, an upper "
            "bound on global identity given the current local tracks. association_headroom_idf1 "
            "is recoverable by a better cross-camera association/ReID layer; tracker_floor_idf1_gap "
            "is blocked by local tracker fragmentation and cannot be fixed by association alone."
        ),
    }

    return {
        "manifest_json": str(manifest_json),
        "benchmark_set": str(manifest.get("benchmark_set", "")),
        "candidate_id": str(manifest.get("candidate_id", manifest.get("preset", ""))),
        "evaluated_clip_count": int(sum(1 for row in clip_rows if row.get("status") == "evaluated")),
        "visible_gt_player_frames": int(visible_gt_count),
        "matched_detection_count": int(len(matches)),
        "local_track_count": int(len(track_gt_counts)),
        "oracle_global_id_count": int(len(gt_to_oracle)),
        "interpretation": interpretation,
        "baseline": baseline,
        "oracle": oracle,
        "gt_rows": gt_rows,
        # Full mapping is intentionally retained for failure decomposition. The previous
        # impure-only head hid pure fragments that were merged into the wrong cluster.
        "local_track_assignments": purity_rows,
        "impure_local_tracks_head": impure_rows[: int(top_impure_tracks)],
        "clips": clip_rows,
    }


def _print_summary(summary: Dict[str, Any]) -> None:
    interp = summary["interpretation"]
    print("== Player Tracking Global Identity Oracle (ceiling) ==")
    print(
        f"clips={summary['evaluated_clip_count']} "
        f"matches={summary['matched_detection_count']} "
        f"local_tracks={summary['local_track_count']} "
        f"oracle_players={summary['oracle_global_id_count']}"
    )
    print(
        f"baseline_idf1={interp['baseline_global_idf1']:.3f} -> "
        f"oracle_idf1={interp['oracle_global_idf1']:.3f}"
    )
    print(
        f"association_headroom_idf1={interp['association_headroom_idf1']:.3f} "
        f"tracker_floor_idf1_gap={interp['tracker_floor_idf1_gap']:.3f}"
    )
    print(
        f"conflicts baseline={interp['baseline_cross_camera_conflicts']} "
        f"oracle={interp['oracle_cross_camera_conflicts']} "
        f"(recoverable={interp['association_recoverable_conflicts']}, "
        f"residual={interp['oracle_residual_conflicts']})"
    )
    print(
        f"impure_local_tracks={interp['impure_local_track_count']} "
        f"oracle_gate={summary['oracle']['promotion_gate']['status']}"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Measure the cross-camera global identity ceiling for a labeled GT pack by "
            "assigning each local track to its dominant GT id."
        )
    )
    parser.add_argument("--manifest-json", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--score-min", type=float, default=None)
    parser.add_argument("--ignore-overlap-threshold", type=float, default=0.5)
    parser.add_argument("--target-idf1", type=float, default=0.90)
    parser.add_argument("--max-id-switches-total", type=int, default=0)
    parser.add_argument("--max-conflict-rate", type=float, default=0.0)
    parser.add_argument("--top-impure-tracks", type=int, default=20)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    summary = evaluate_global_identity_oracle(
        manifest_json=args.manifest_json,
        iou_threshold=float(args.iou_threshold),
        score_min=args.score_min,
        ignore_overlap_threshold=float(args.ignore_overlap_threshold),
        target_idf1=float(args.target_idf1),
        max_id_switches_total=int(args.max_id_switches_total),
        max_conflict_rate=float(args.max_conflict_rate),
        top_impure_tracks=int(args.top_impure_tracks),
    )
    _print_summary(summary)
    out_json = args.out_json or args.manifest_json.with_name(
        "player_tracking_global_identity_oracle_summary.json"
    )
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved summary: {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
