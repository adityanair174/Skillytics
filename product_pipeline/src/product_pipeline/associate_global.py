from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .frame_alignment import build_frame_map, check_frame_counts
from .io_models import AlignmentPlan


def build_alignment_plan(
    left_frame_count: int,
    right_frame_count: int,
    right_offset_frames: int,
    frame_times: Optional[Dict[str, np.ndarray]] = None,
) -> AlignmentPlan:
    """One offset for the whole match, or, given each frame's sensor time (`frame_times`, see
    frame_alignment.py), each left frame paired with the right frame taken nearest to it."""
    if frame_times is not None:
        mismatch = check_frame_counts(frame_times, left_frame_count, right_frame_count)
        if mismatch:
            raise ValueError(f"frame times do not match the videos: {mismatch}")
        frame_map = build_frame_map(frame_times["left"], frame_times["right"])
        return AlignmentPlan(
            left_start_frame=frame_map.left_start,
            right_start_frame=frame_map.right_frames[0],
            aligned_frames=len(frame_map.right_frames),
            right_offset_frames=frame_map.right_frames[0] - frame_map.left_start,
            right_frames=frame_map.right_frames,
            right_aligned=frame_map.right_aligned,
            pairing=frame_map.summary,
        )
    left_start = max(0, -int(right_offset_frames))
    right_start = max(0, int(right_offset_frames))

    aligned = min(left_frame_count - left_start, right_frame_count - right_start)
    if aligned <= 0:
        raise ValueError("No overlapping aligned frames. Adjust right_offset_frames or verify video lengths.")

    return AlignmentPlan(
        left_start_frame=left_start,
        right_start_frame=right_start,
        aligned_frames=aligned,
        right_offset_frames=int(right_offset_frames),
    )


def _frame_person_tracks(frame: Dict[str, Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for track in frame.get("tracks", []):
        if track.get("class_name") != "person":
            continue
        if int(track.get("local_track_id", -1)) < 0:
            continue
        field_xy = track.get("field_xy_m")
        if not field_xy:
            continue
        out.append(track)
    return out


def _collect_person_track_counts(detections: Dict[str, Any]) -> Dict[int, int]:
    counts: Dict[int, int] = defaultdict(int)
    for frame in detections.get("frames", []):
        for track in _frame_person_tracks(frame):
            counts[int(track["local_track_id"])] += 1
    return dict(counts)


def _resolve_mutual_best(
    evidence: Dict[Tuple[int, int], Dict[str, Any]],
    left_track_ids: List[int],
    right_track_ids: List[int],
    distance_threshold_m: float,
    min_matches: int,
) -> Tuple[Dict[int, int], Dict[int, int], List[Tuple[int, int, int, float]]]:
    candidate_map: Dict[Tuple[int, int], Tuple[int, float, float]] = {}

    for (left_id, right_id), ev in evidence.items():
        count = int(ev["count"])
        if count < min_matches:
            continue
        med_dist = float(np.median(ev["distances"])) if ev["distances"] else float("inf")
        if med_dist > distance_threshold_m:
            continue
        score = count / (med_dist + 1e-6)
        candidate_map[(left_id, right_id)] = (count, med_dist, score)

    best_right_for_left: Dict[int, Tuple[int, float]] = {}
    best_left_for_right: Dict[int, Tuple[int, float]] = {}

    for (left_id, right_id), (_count, _dist, score) in candidate_map.items():
        prev = best_right_for_left.get(left_id)
        if prev is None or score > prev[1]:
            best_right_for_left[left_id] = (right_id, score)

        prev = best_left_for_right.get(right_id)
        if prev is None or score > prev[1]:
            best_left_for_right[right_id] = (left_id, score)

    mutual_matches: List[Tuple[int, int, int, float]] = []
    for left_id, (right_id, _score) in best_right_for_left.items():
        back = best_left_for_right.get(right_id)
        if back and back[0] == left_id:
            count, med_dist, _ = candidate_map[(left_id, right_id)]
            mutual_matches.append((left_id, right_id, count, med_dist))

    left_to_global: Dict[int, int] = {}
    right_to_global: Dict[int, int] = {}
    next_gid = 1

    matched_left = set()
    matched_right = set()
    for left_id, right_id, _count, _med in mutual_matches:
        left_to_global[left_id] = next_gid
        right_to_global[right_id] = next_gid
        matched_left.add(left_id)
        matched_right.add(right_id)
        next_gid += 1

    for left_id in sorted(left_track_ids):
        if left_id in matched_left:
            continue
        left_to_global[left_id] = next_gid
        next_gid += 1

    for right_id in sorted(right_track_ids):
        if right_id in matched_right:
            continue
        right_to_global[right_id] = next_gid
        next_gid += 1

    return left_to_global, right_to_global, mutual_matches


def _build_global_track_map(
    left_to_global: Dict[int, int],
    right_to_global: Dict[int, int],
    left_counts: Dict[int, int],
    right_counts: Dict[int, int],
    mutual_matches: List[Tuple[int, int, int, float]],
) -> List[Dict[str, Any]]:
    pair_stats: Dict[Tuple[int, int], Tuple[int, float]] = {
        (left_id, right_id): (count, distance) for (left_id, right_id, count, distance) in mutual_matches
    }

    left_inv: Dict[int, int] = {gid: ltid for ltid, gid in left_to_global.items()}
    right_inv: Dict[int, int] = {gid: rtid for rtid, gid in right_to_global.items()}

    all_gid = sorted(set(left_inv.keys()) | set(right_inv.keys()))
    rows: List[Dict[str, Any]] = []

    for gid in all_gid:
        left_id = left_inv.get(gid)
        right_id = right_inv.get(gid)

        if left_id is not None and right_id is not None:
            support = "both"
            match_count, med_dist = pair_stats.get((left_id, right_id), (0, None))
        elif left_id is not None:
            support = "left"
            match_count, med_dist = 0, None
        else:
            support = "right"
            match_count, med_dist = 0, None

        rows.append(
            {
                "global_player_id": int(gid),
                "left_track_id": int(left_id) if left_id is not None else None,
                "left_frames": int(left_counts.get(left_id, 0)) if left_id is not None else 0,
                "right_track_id": int(right_id) if right_id is not None else None,
                "right_frames": int(right_counts.get(right_id, 0)) if right_id is not None else 0,
                "match_count": int(match_count),
                "median_distance_m": float(med_dist) if med_dist is not None else None,
                "camera_support": support,
            }
        )

    return rows


def _annotate_detections_with_global_ids(
    detections: Dict[str, Any],
    local_to_global: Dict[int, int],
) -> None:
    for frame in detections.get("frames", []):
        for track in frame.get("tracks", []):
            if track.get("class_name") != "person":
                track["global_player_id"] = None
                continue
            local_id = int(track.get("local_track_id", -1))
            track["global_player_id"] = int(local_to_global[local_id]) if local_id in local_to_global else None


def _build_timeline(
    left: Dict[str, Any],
    right: Dict[str, Any],
    alignment: AlignmentPlan,
) -> Dict[str, Any]:
    frames: List[Dict[str, Any]] = []

    for i in range(alignment.aligned_frames):
        left_idx = alignment.left_frame(i)
        right_idx = alignment.right_frame(i)

        left_frame = left["frames"][left_idx]
        right_frame = right["frames"][right_idx]

        entries: List[Dict[str, Any]] = []
        for camera_id, frame_idx, frame in (
            ("left", left_idx, left_frame),
            ("right", right_idx, right_frame),
        ):
            for track in frame.get("tracks", []):
                gid = track.get("global_player_id")
                if gid is None:
                    continue
                entries.append(
                    {
                        "camera_id": camera_id,
                        "frame_index": int(frame_idx),
                        "aligned_frame_index": int(i),
                        "global_player_id": int(gid),
                        "local_track_id": int(track.get("local_track_id", -1)),
                        "field_xy_m": track.get("field_xy_m"),
                        "field_xy_m_unclamped": track.get("field_xy_m_unclamped"),
                        "bbox_xyxy": track.get("bbox_xyxy"),
                        "bottom_center_px": track.get("bottom_center_px"),
                        "score": float(track.get("score", 0.0)),
                        "inside_anchor_hull": track.get("inside_anchor_hull"),
                        "distance_to_anchor_hull_px": track.get("distance_to_anchor_hull_px"),
                        "below_anchor_band_px": track.get("below_anchor_band_px"),
                        "projection_quality": track.get("projection_quality"),
                        "projection_support_score": track.get("projection_support_score"),
                        "projection_clamp_distance_m": track.get("projection_clamp_distance_m"),
                        "projection_in_field_unclamped": track.get("projection_in_field_unclamped"),
                        "on_field_player_candidate": track.get("on_field_player_candidate"),
                        "field_role": track.get("field_role"),
                        "field_role_reason": track.get("field_role_reason"),
                        "field_role_track_frames": track.get("field_role_track_frames"),
                        "field_role_track_off_field_pct": track.get("field_role_track_off_field_pct"),
                    }
                )

        frames.append(
            {
                "aligned_frame_index": int(i),
                "left_frame_index": int(left_idx),
                "right_frame_index": int(right_idx),
                "tracks": entries,
            }
        )

    return {
        "alignment": alignment.to_dict(),
        "frames": frames,
    }


def associate_global_tracks(
    left_detections: Dict[str, Any],
    right_detections: Dict[str, Any],
    alignment: AlignmentPlan,
    distance_threshold_m: float,
    min_matches: int,
) -> Dict[str, Any]:
    evidence: Dict[Tuple[int, int], Dict[str, Any]] = defaultdict(lambda: {"count": 0, "distances": [], "frames": []})

    left_track_ids: set[int] = set()
    right_track_ids: set[int] = set()

    for i in range(alignment.aligned_frames):
        left_idx = alignment.left_frame(i)
        right_idx = alignment.right_frame(i)

        left_tracks = _frame_person_tracks(left_detections["frames"][left_idx])
        right_tracks = _frame_person_tracks(right_detections["frames"][right_idx])

        for track in left_tracks:
            left_track_ids.add(int(track["local_track_id"]))
        for track in right_tracks:
            right_track_ids.add(int(track["local_track_id"]))

        if not left_tracks or not right_tracks:
            continue

        candidates: List[Tuple[float, int, int]] = []
        for l_track in left_tracks:
            l_id = int(l_track["local_track_id"])
            lx, ly = l_track["field_xy_m"]
            for r_track in right_tracks:
                r_id = int(r_track["local_track_id"])
                rx, ry = r_track["field_xy_m"]
                dist = float(np.linalg.norm(np.asarray([lx, ly]) - np.asarray([rx, ry])))
                if dist <= distance_threshold_m:
                    candidates.append((dist, l_id, r_id))

        if not candidates:
            continue

        candidates.sort(key=lambda x: x[0])
        used_left = set()
        used_right = set()

        for dist, l_id, r_id in candidates:
            if l_id in used_left or r_id in used_right:
                continue
            used_left.add(l_id)
            used_right.add(r_id)
            ev = evidence[(l_id, r_id)]
            ev["count"] += 1
            ev["distances"].append(float(dist))
            if len(ev["frames"]) < 10:
                ev["frames"].append(i)

    left_counts = _collect_person_track_counts(left_detections)
    right_counts = _collect_person_track_counts(right_detections)

    left_to_global, right_to_global, matches = _resolve_mutual_best(
        evidence=evidence,
        left_track_ids=sorted(left_track_ids),
        right_track_ids=sorted(right_track_ids),
        distance_threshold_m=float(distance_threshold_m),
        min_matches=int(min_matches),
    )

    _annotate_detections_with_global_ids(left_detections, left_to_global)
    _annotate_detections_with_global_ids(right_detections, right_to_global)

    global_map = _build_global_track_map(
        left_to_global=left_to_global,
        right_to_global=right_to_global,
        left_counts=left_counts,
        right_counts=right_counts,
        mutual_matches=matches,
    )

    timeline = _build_timeline(left_detections, right_detections, alignment)

    return {
        "left_to_global": left_to_global,
        "right_to_global": right_to_global,
        "global_track_map": global_map,
        "timeline": timeline,
    }
